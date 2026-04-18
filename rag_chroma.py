# rag_chroma.py — Sistema RAG base de Week 8 (punto de partida para Week 9)
import chromadb
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from pathlib import Path
import os

load_dotenv()

CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "cafe_aurora"


def load_documents(directory="./docs"):
    """Carga documentos TXT y PDF de un directorio."""
    print(f"📄 Cargando documentos de {directory}...")
    documents = []

    # Cargar TXTs
    txt_loader = DirectoryLoader(directory, glob="**/*.txt", loader_cls=TextLoader)
    documents.extend(txt_loader.load())

    # Cargar PDFs
    for pdf_path in Path(directory).rglob("*.pdf"):
        loader = PyPDFLoader(str(pdf_path))
        documents.extend(loader.load())

    print(f"✅ {len(documents)} documentos cargados")
    return documents


def split_documents(documents):
    print("✂️  Dividiendo en chunks...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300, chunk_overlap=50,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = splitter.split_documents(documents)
    print(f"✅ {len(chunks)} chunks creados")
    return chunks


def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )


def load_or_create_vectorstore(chunks):
    embeddings = get_embeddings()

    if Path(CHROMA_PATH).exists() and any(Path(CHROMA_PATH).iterdir()):
        print("📂 Cargando vector store existente de ChromaDB...")
        vectorstore = Chroma(
            persist_directory=CHROMA_PATH,
            embedding_function=embeddings,
            collection_name=COLLECTION_NAME
        )
        print(f"✅ Vector store cargado ({vectorstore._collection.count()} chunks)")
    else:
        print(f"🔢 Creando embeddings para {len(chunks)} chunks...")
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=CHROMA_PATH,
            collection_name=COLLECTION_NAME
        )
        print("✅ Vector store creado y guardado en ChromaDB")

    return vectorstore


def get_llm():
    return ChatOpenAI(
        model=os.getenv("MODEL_NAME", "gpt-4o-mini"),
        temperature=0,
        api_key=os.getenv("OPENAI_API_KEY", "not-needed"),
        base_url=os.getenv("OPENAI_BASE_URL") or None
    )


def create_qa_chain(vectorstore):
    print("🔗 Creando QA chain...")
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    system_prompt = (
        "Usa SOLAMENTE el siguiente contexto para responder la pregunta. "
        "Si la información no está en el contexto, responde: "
        "'No tengo esa información en los documentos proporcionados.' "
        "NO inventes información. NO uses tu conocimiento general. "
        "Cuando cites información, menciona de qué parte del contexto proviene.\n\n"
        "Contexto:\n{context}"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    question_answer_chain = create_stuff_documents_chain(get_llm(), prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)

    print("✅ Sistema RAG listo\n")
    return rag_chain


def ask_question(rag_chain, question, show_chunks=False):
    print(f"\n❓ Pregunta: {question}\n")
    result = rag_chain.invoke({"input": question})
    print(f"💬 Respuesta:\n{result['answer']}\n")

    if result.get("context"):
        print("📚 Fuentes utilizadas:")
        seen_sources = set()
        for doc in result["context"]:
            source = doc.metadata.get("source", "Desconocida")
            if source not in seen_sources:
                seen_sources.add(source)
                print(f"  - {source}")

        if show_chunks:
            print("\n📄 Chunks recuperados (debugging):")
            for i, doc in enumerate(result["context"], 1):
                print(f"\n  --- Chunk {i} ---")
                print(f"  Fuente: {doc.metadata.get('source', 'N/A')}")
                print(f"  Texto: {doc.page_content[:150]}...")


def main():
    print("🚀 Iniciando sistema RAG con ChromaDB...\n")

    documents = load_documents("./docs")
    if not documents:
        print("❌ No se encontraron documentos en ./docs")
        return

    chunks = split_documents(documents)
    vectorstore = load_or_create_vectorstore(chunks)
    rag_chain = create_qa_chain(vectorstore)

    print("Escribe 'salir' para terminar.\n")
    while True:
        try:
            question = input("🔍 Tu pregunta: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 ¡Hasta luego!")
            break

        if question.lower() in ["salir", "exit", "quit", ""]:
            print("👋 ¡Hasta luego!")
            break

        ask_question(rag_chain, question)


if __name__ == "__main__":
    main()
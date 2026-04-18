import chromadb
import shutil
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()

CHROMA_PATH_ADVANCED = "./chroma_db_advanced"
COLLECTION_NAME = 'cafe_aurora_v2'

def get_embeddings():
  return HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
  )

def get_semantic_splitter():
  """Semantic chunking con separadores inteligentes"""
  return RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", ". ", " ", ""],
    length_function=len
  )

def main():
  print("🚀  Reindexando Café AUrora con semantic chunking...\n")
  print("📄 Cargando documentos de ./docs...")
  documents = []

  # Cargar TXTs
  text_loader =DirectoryLoader("./docs", glob="**/*.txt", loader_cls=TextLoader)
  documents.extend(text_loader.load())

  # Cargar PDFs
  for pdf_path in Path("./docs").rglob("*.pdf"):
    pdf_loader = PyPDFLoader(str(pdf_path))
    documents.extend(pdf_loader.load())

  print(f"✅ {len(documents)} documentos cargados")

  print("✂️  Aplicando semantic chunking...")
  splitter = get_semantic_splitter()
  chunks = splitter.split_documents(documents)
  print(f"✅ {len(chunks)} chunks creados")

  print(f"\n📊 Comparación de chunking:")
  print(f"   Week 8 (chunk_size=300): ~15-20 chunks pequeños")
  print(f"   Week 9 (chunk_size=1000): {len(chunks)} chunks ricos en contexto")
  print(f"   → Menos chunks, pero cada uno tiene más información relacionada")

  if chunks:
    print(f"\n   Ejemplo - Chunk 1 ({len(chunks[0].page_content)} chars):")
    preview = chunks[0].page_content[:200].replace("\n", "↵")
    print(f"   '{preview}...'")

  print("\n🔢 Creando embeddings y guardando en ChromaDB...")

  if Path(CHROMA_PATH_ADVANCED).exists():
    shutil.rmtree(CHROMA_PATH_ADVANCED)
    print(f"✅ Vectorstore {CHROMA_PATH_ADVANCED} snterior eliminada")

  embeddings = get_embeddings()
  vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=CHROMA_PATH_ADVANCED,
    collection_name=COLLECTION_NAME
  )

  print(f"✅ Vector store creado: {vector_store._collection.count()} chunks en {CHROMA_PATH_ADVANCED}")

  print("\n🔍 Verificando con búsqueda de prueba...")

  results = vector_store.similarity_search("precio latte mazapán", k=2)
  for i, doc in enumerate(results):
    source = doc.metadata.get("source", "?").split("/")[-1]
    print(f"\n   Resultado {i+1} [{source}] ({len(doc.page_content)} chars):")
    print(f"   '{doc.page_content[:150]}...'")

  print("\n✅ Reindexación completa.")
  return vector_store

if __name__ == "__main__":
  main()









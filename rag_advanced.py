import chromadb
import os
import time

from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import LLMChainExtractor
from dotenv import load_dotenv

load_dotenv()

CHROMA_PATH = "./chroma_db_advanced"
COLLECTION_NAME = "cafe_aurora_v2"

# ──────────────────────────────────────────────────────────────
# Helpers: componentes base
# ──────────────────────────────────────────────────────────────

def get_embeddings():
  return HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
  )

def get_llm():
  return ChatOpenAI(
    model=os.getenv("MODEL_NAME", "gpt-4o-mini"),
    temperature=0,
    api_key=os.getenv("OPENAI_API_KEY", "not-needed"),
    base_url=os.getenv("OPENAI_BASE_URL") or None
  )

def get_vectorestore(embeddings):
  chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)

  return Chroma(
    client=chroma_client,
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings
  )

def format_docs(docs) -> str:
  """Fromatea docuemtnso para el promt con fuente visible"""
  if not docs:
    return "No se encontraron documentos relevantes."
  
  parts =  []
  for doc in docs:
    source = doc.metadata.get("source", "?").split("/")[-1]
    parts.append(f"[{source}]\n{doc.page_content}")

  return "\n\n--\n\n".join(parts)

def deduplicate_docs(docs):
  """Elimina documentos duplicados preservando el orden"""
  seen  = set()
  unique = []

  for doc in docs:
    content_hash = hash(doc.page_content.strip())
    if content_hash not in seen:
      seen.add(content_hash)
      unique.append(doc)

  return unique

# ──────────────────────────────────────────────────────────────
# Adaptive k: ajusta el número de chunks según la complejidad
# ──────────────────────────────────────────────────────────────

def get_adaptive_k(query: str) -> int:
  """Elige k según complejidad estimada de la query"""
  words = query.split()
  query_lower = query.lower()

  # Query muy corta -> pobablemente simple
  if len(words) <= 3:
    return 3

  # Query comparativa -> necesita recuperar múltiples items para comparar
  comparison_words = ["diferencia", "comparar", "vs", "más caro", "más barato", "mejor", "cuál es el mejor", "más popular"]
  if any (word in query_lower for word in comparison_words):
    return 8

  # QUery de lista -> varios items
  list_words = ["cuáles", "qué opciones", "listar", "todos los", "todas las"]
  if any(word in query_lower for word in list_words):
    return 7

  # Query tipo "cómo" -> necesita pasos, contexto extra
  if "cómo" in query_lower:
    return 6

  # Default razonable
  return 4

# ──────────────────────────────────────────────────────────────
# Query rewriter (inline, no depende de query_optimizer.py)
# ──────────────────────────────────────────────────────────────

def build_query_rewriter(llm):
  parser = StrOutputParser()
  prompt = ChatPromptTemplate.from_template(
    "Convierte la siguiente query en una pregunta clara y completa sobre Café Aurora, una cafetería artesanal en la Ciudad de México.\n"
    "- Si la query es una sola palabra o frase corta, convieértela en una pregunta específica\n"
    "- Si la query ya es una pregunta clara, devuélvela sin cambios\n"
    "- Responde SOLO con la pregunta, sin comillas ni explicaciones\n\n"
    "Query: {query}"
  )
  return prompt | llm | parser

# ──────────────────────────────────────────────────────────────
# Pipeline 1: Básico (equivalente a Week 8, para comparar)
# ──────────────────────────────────────────────────────────────

def build_basic_pipeline(vector_store, llm):
  """Pipelina sin optimizaciones"""
  retriever = vector_store.as_retriever(search_kwargs={"k": 4})
  parser = StrOutputParser()

  prompt = ChatPromptTemplate.from_template(
    "Usa SOLAMENTE el siguiente contexto para responde la pregunta."
    "Si la información no estña en el contexto, di 'No tengo esa información.'\n\n"
    "Contexto:\n{contexto}\n\nPregunta: {question}\nRespuesta:"
  )

  chain = (
    { "contexto": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | parser
  )

  return chain, retriever

# ──────────────────────────────────────────────────────────────
# Pipeline 2: Avanzado (Week 9 con todas las optimizaciones)
# ──────────────────────────────────────────────────────────────

def build_advanced_runner(vector_store, llm):
  """
  Pipeline avanzado con:
  1.- Query rewriting (clarifica la query antes de buscar)
  2.- Adaptive k (ajusta número de chunks segñun complejidad)
  3.- Contextual compression (extrae solo oraciones relevantes)
  4.- Deduplicación (elimina chunks repetidos)
  """

  query_rewriter = build_query_rewriter(llm)
  compressor = LLMChainExtractor.from_llm(llm)
  parser = StrOutputParser()

  prompt = ChatPromptTemplate.from_template(
    "Eres el asistente de Café Aurora."
    "Responde usando SOLO la información de los documentos proporcionados."
    "Si no está en los documentos, di 'No tengo esa información.'\n\n"
    "Documentos:\n{contexto}\n\nPregunta: {question}\nRespuesta:"
  )

  def run(query: str) -> dict:
    """Ejecuta el pipeline completo y devuelve respuesta + metadata"""  

    # 1.- Reescribir query
    improved_query = query_rewriter.invoke({"query": query}).strip()

    # 2.- Adaptive k
    k = get_adaptive_k(improved_query)

    # 3.- Retrieval base
    base_retriever = vector_store.as_retriever(search_kwargs={"k": k})

    # 4.- Compression retriever
    compression_retriever = ContextualCompressionRetriever(
      base_compressor=compressor,
      base_retriever=base_retriever
    )

    start = time.time()
    docs = compression_retriever.invoke(improved_query)
    retrieval_time = time.time() - start

    # 5.- Fallback si compression devuelve vacio o demasiado corto
    total_tokens = sum(len(document.page_content.split()) for document in docs) if docs else 0
    if not docs or total_tokens < 50:
      docs = base_retriever.invoke(improved_query)

    # 6.- Deduplicación
    docs = deduplicate_docs(docs)

    # 7.- Generar respuesta (usa la query mejorada, no la original)
    contexto = format_docs(docs)
    chain = prompt | llm | parser
    answer = chain.invoke({"contexto": contexto, "question": improved_query})

    # 8.- Metadata
    sources = list(set(
      doc.metadata.get("source", "?").split("/")[-1]
      for doc in docs
    ))
    tokens_used = sum(len(doc.page_content.split()) for doc in docs)

    return {
      "answer": answer,
      "improved_query": improved_query,
      "k_used": k,
      "sources": sources,
      "tokens_used": tokens_used,
      "chunks_retrieved": len(docs),
      "retrieval_time": retrieval_time,
    }

  return run

# ──────────────────────────────────────────────────────────────
# Demo comparativa: básico vs avanzado
# ──────────────────────────────────────────────────────────────

def main():
  print("🚀 RAG Avanzado — Demo comparativa\n")

  embeddings = get_embeddings()
  llm = get_llm()
  vector_store = get_vectorestore(embeddings)

  print(f"✅ Vectorstore cargado: {vector_store._collection.count()} chunks\n")

  # Contruir pipelines
  basic_chain, _ = build_basic_pipeline(vector_store, llm)
  advanced_run = build_advanced_runner(vector_store, llm)

  # Queries que demuestran la mejora
  test_queries = [
    "precio",
    "¿Cuál es la bebida más cara del menú?",
    "¿Cuántos días de vacaciones tengo?"
  ]

  for query in test_queries:
    print(f"{'='*65}")
    print(f"❓ Query: '{query}'")

    # Básico
    start = time.time()
    basic_answer = basic_chain.invoke(query)
    basic_time = time.time() - start

    # Avanzado
    advanced = advanced_run(query)

    print(f"\n  📦 BÁSICO:")
    print(f"     Respuesta: {basic_answer[:150]}...")
    print(f"     Tiempo: {basic_time:.2f}s")

    print(f"\n  🚀 AVANZADO:")
    print(f"     Query mejorada: '{advanced['improved_query']}'")
    print(f"     k usado: {advanced['k_used']} | Chunks: {advanced['chunks_retrieved']} | Tokens: {advanced['tokens_used']}")
    print(f"     Fuentes: {advanced['sources']}")
    print(f"     Respuesta: {advanced['answer'][:150]}...")
    print(f"     Tiempo retrieval: {advanced['retrieval_time']:.2f}s\n")

if __name__ == "__main__":
  main()



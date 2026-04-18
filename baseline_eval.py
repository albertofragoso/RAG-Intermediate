# Mide el rendimiento del sistema RAG
import json
import time
import chromadb
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from dotenv import load_dotenv
import os

load_dotenv()

CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "cafe_aurora" 

def get_embeddings():
  return HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
  )

def get_llm():
  return ChatOpenAI(
    model=os.getenv("MODEL_NAME", "gpt-40-mini"),
    temperature=0,
    api_key=os.getenv("OPENAI_API_KEY", "not-needed"),
    base_url=os.getenv("OPENAI_BASE_URL") or None
  )

def check_hit(retrieved_sources: list, relevant_docs: list) -> bool:
  """¿Encontró al menos un documento relevante en los resultados?"""
  for source in retrieved_sources:
    for relevant in relevant_docs:
      return True
  return False

def check_keywords(answer: str, keywords: list) -> bool:
  """¿La respuesta contiene la mayoría de las palabaras clave esperadas?"""
  if not keywords:
    return True
  answer_lower = answer.lower()
  hits = sum(1 for kw in keywords if kw.lower() in answer_lower)
  return hits >= len(keywords) // 2 + 1 # Más de la mitad

def format_docs(docs):
  return "\n\n".join([doc.page_content for doc in docs])

def evaluate_system(vector_store, llm, golden_dataset, k=4, label="sistema"):
  """Evalúa un retriever contra el golde dataset"""

  retriever = vector_store.as_retriever(search_kwargs={"k": k})
  parser = StrOutputParser()

  prompt = ChatPromptTemplate.from_template(
    "Usa SOLAMENTE el siguiente contexto para responder."
    "Si la información no está, dí 'No tengo esa información'\n\n"
    "Contexto:\n{context}\n\nPregunta: {question}\nRespuesta:"
  )

  chain = (
    { "context": retriever | format_docs, "question": RunnablePassthrough() }
    | prompt
    | llm
    | parser
  )

  hits = 0
  keyword_hits = 0
  total_tokens = 0
  total_time = 0

  print(f"\n📊 Evaluando {label} (k={k})...")

  for i, test_case in enumerate(golden_dataset):
    query = test_case["query"]
    relevant_docs = test_case["relevant_docs"]
    keywords = test_case.get("expected_answer_keywords", [])

    # Retrieval (medimos tiempo de esto)
    start = time.time()
    retrieved  = retriever.invoke(query)
    elapsed = time.time() - start

    # Generar respuesta
    answer = chain.invoke(query)

    # Métricas
    sources = [
      doc.metadata.get("source", "").split("/")[-1]
      for doc in retrieved
    ]

    hit = check_hit(sources, relevant_docs)
    kw_hit = check_keywords(answer, keywords)

    hits += 1 if hit else 0
    keyword_hits += 1 if kw_hit else 0
    total_tokens += sum(len(doc.page_content.split()) for doc in retrieved)
    total_time += elapsed

    status = "✅" if hit else "❌"
    kw_status = "✅" if kw_hit else "⚠️"

    print(f"  {i+1:2}. {status} {kw_status} '{query[:55]}...'")
    print(f"        Fuentes: {sources[:2]} | Tokens: {sum(len(d.page_content.split()) for d in retrieved)}")

  n = len(golden_dataset)

  return {
    "label": label,
    "hit_rate": hits / n,
    "keyword_accuracy": keyword_hits / n,
    "avg_tokens": total_tokens / n,
    "avg_time": total_time / n,
    "hits": hits,
    "keyword_hits": keyword_hits,
    "total": n,
    "k": k
  }

def print_summary(results):
  print(f"\n{'='*55}")
  print(f"📊 RESULTADOS: {results['label']}")
  print(f"{'='*55}")
  print(f"Hit Rate (recuperó doc correcto):  {results['hit_rate']:.0%}  ({results['hits']}/{results['total']})")
  print(f"Precisión en respuestas:           {results['keyword_accuracy']:.0%}  ({results['keyword_hits']}/{results['total']})")
  print(f"Tokens promedio por query:         {results['avg_tokens']:.0f} tokens")
  print(f"Tiempo promedio de retrieval:      {results['avg_time']:.2f}s")
  print(f"{'='*55}")

if __name__ == "__main__":
  with open("golden_dataset.json", "r") as f:
    golden_dataset = json.load(f)

  print(f"📋 Golden dataset cargado: {len(golden_dataset)} test cases")

  embeddings = get_embeddings()
  llm = get_llm()

  chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)

  vector_store = Chroma(
    client=chroma_client,
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings
  )

  print(f"✅ Vectorstore: {vector_store._collection.count()} chunks")

  results = evaluate_system(vector_store, llm, golden_dataset, k=4, label="Week 8 Baseline")
  print_summary(results)

  with open("results_baseline.json", "w") as f:
    json.dump(results, f, indent=2)

  print("\n✅ Baseline guardado en results_baseline.json")
  



import json
import time
import chromadb
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors import LLMChainExtractor
from dotenv import load_dotenv
import os

load_dotenv()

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

def check_hit(retrieved_sources: list, relevant_docs: list) -> bool:
  """¿Encontró al menos un documento relevante?"""
  for source in retrieved_sources:
    for relevant in relevant_docs:
      if relevant in source:
        return True
  return False

def check_keywords(answer: str, keywords: list) -> bool:
  """¿La respuesta contiene la mayoría de las palabras clave?"""
  if not keywords:
    return True
  answer_lower = answer.lower()
  hits = sum(1 for kw in keywords if kw.lower() in answer_lower)
  return hits >= len(keywords) // 2 + 1

def format_docs(docs):
  return "\n\n".join([doc.page_content for doc in docs])

# ──────────────────────────────────────────────────────────────
# Evaluación del sistema básico
# ──────────────────────────────────────────────────────────────

def evaluate_basic(vector_store, llm, golden_dataset):
  """Evalua retriever básico: fixed chunking, k=4, sin optimizaciones"""
  retriever = vector_store.as_retriever(search_kwargs={"k": 4})
  parser = StrOutputParser()
  prompt = ChatPromptTemplate.from_template(
    "Contexto:\n{contexto}\n\nPregunta: {question}\nRespuesta:"
  )
  chain = (
    {"contexto": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt | llm | parser
  )

  hits = 0
  kw_hits = 0
  total_tokens = 0
  total_time = 0

  print("📦 Evaluando sistema básico...")

  for test_case in golden_dataset:
    start = time.time()
    retrieved = retriever.invoke(test_case["query"])
    total_time += time.time() - start

    answer = chain.invoke(test_case["query"])

    sources = [doc.metadata.get("source", "").split("/")[-1] for doc in retrieved]
    hits += 1 if check_hit(sources, test_case["relevant_docs"]) else 0
    kw_hits += 1 if check_keywords(answer, test_case.get("expected_answer_keywords", [])) else 0
    total_tokens += sum(len(doc.page_content.split()) for doc in retrieved)

  n = len(golden_dataset)

  return {
    "hit_rate": hits / n,
    "keyword_accuracy": kw_hits / n,
    "avg_tokens": total_tokens / n,
    "avg_time": total_time / n,
    "hits": hits,
    "kw_hits": kw_hits,
    "total": n
  }


# ──────────────────────────────────────────────────────────────
# Evaluación del sistema avanzado
# ──────────────────────────────────────────────────────────────

def evaluate_advanced(vectorstore, llm, golden_dataset):
    """Evalúa pipeline avanzado: semantic chunking, rewriting, compression, adaptive k"""

    # Query rewriter (mismo prompt que rag_advanced.py)
    rewrite_prompt = ChatPromptTemplate.from_template(
        "Convierte la siguiente query en una pregunta clara y completa "
        "sobre Café Aurora, una cafetería artesanal en la Ciudad de México.\n"
        "- Si es una sola palabra o frase corta, conviértela en una pregunta específica\n"
        "- Si ya es una pregunta clara, devuélvela sin cambios\n"
        "- Responde SOLO con la pregunta, sin comillas ni explicaciones\n\n"
        "{query}"
    )
    query_rewriter = rewrite_prompt | llm | StrOutputParser()

    # Compressor
    compressor = LLMChainExtractor.from_llm(llm)

    prompt = ChatPromptTemplate.from_template(
        "Documentos:\n{context}\n\nPregunta: {question}\nRespuesta:"
    )

    def get_k(query):
        words = query.split()
        if len(words) <= 3:
            return 3
        if any(w in query.lower() for w in ["diferencia", "comparar", "vs", "más caro", "más barato"]):
            return 8
        return 4

    hits = 0
    kw_hits = 0
    total_tokens = 0
    total_time = 0

    print("🚀 Evaluando sistema avanzado...")

    for tc in golden_dataset:
        # Rewrite + adaptive k
        improved = query_rewriter.invoke({"query": tc["query"]}).strip()
        k = get_k(improved)

        # Retrieval con compression
        base_retriever = vectorstore.as_retriever(search_kwargs={"k": k})
        compression_retriever = ContextualCompressionRetriever(
            base_compressor=compressor,
            base_retriever=base_retriever
        )

        start = time.time()
        docs = compression_retriever.invoke(improved)
        total_time += time.time() - start

        # Fallback si compression devuelve vacío o demasiado corto
        total_tokens = sum(len(d.page_content.split()) for d in docs) if docs else 0
        if not docs or total_tokens < 50:
            docs = base_retriever.invoke(improved)

        # Respuesta (usa la query mejorada, no la original)
        context = "\n\n".join([d.page_content for d in docs])
        chain = prompt | llm | StrOutputParser()
        answer = chain.invoke({"context": context, "question": improved})

        sources = [d.metadata.get("source", "").split("/")[-1] for d in docs]
        hits += 1 if check_hit(sources, tc["relevant_docs"]) else 0
        kw_hits += 1 if check_keywords(answer, tc.get("expected_answer_keywords", [])) else 0
        total_tokens += sum(len(d.page_content.split()) for d in docs)

    n = len(golden_dataset)
    return {
        "hit_rate": hits / n,
        "keyword_accuracy": kw_hits / n,
        "avg_tokens": total_tokens / n,
        "avg_time": total_time / n,
        "hits": hits,
        "kw_hits": kw_hits,
        "total": n
    }

# def evaluate_advanced(vector_store, llm , golden_dataset):
#   """Evalúa el pipeline avanzado: semantic chinking, rewriting, compression,  adaptive k"""

#   # Query rewrite (mismo prompt que rag_advanced.py)
#   parser = StrOutputParser()
#   rewrite_prompt = ChatPromptTemplate.from_template(
#     "Convierte la siguiente query en una pregunta clara y completa"
#     "sobre Café Aurora, una cafetería artesanal en la Ciudad de México\n"
#     "- Si la query es una sola palabra o frase corta, conviértela en una pregunta específica\n"
#     "- Si la query ya es una pregunta clara, devuélvela sin cambios\n"
#     "- Responde SOLO con la pregunta, sin comillas ni explicaciones\n\n"
#     "Query: {query}"
#   )
#   query_rewriter = rewrite_prompt | llm | parser

#   # Compressor
#   compressor = LLMChainExtractor.from_llm(llm)

#   prompt = ChatPromptTemplate.from_template(
#     "Documentos:\n{contexto}\n\nPregunta: {question}\n\nRespuesta:"
#   )

#   def get_adaptive_k(query):
#     words = query.split()
#     if len(words) <= 3:
#       return 3
#     if any(word in query.lower() for word in ["diferencia", "comparar", "vs", "más caro", "más barato"]):
#       return 8
#     return 4

#   hits = 0
#   kw_hits = 0
#   total_tokens = 0
#   total_time = 0

#   print("🚀 Evaluando sistema avanzado...")

#   for test_case in golden_dataset:
#     # Rewrite + adaptive k
#     improved_query = query_rewriter.invoke({"query": test_case["query"]}).strip()
#     k = get_adaptive_k(improved_query)

#     # Retrieval con compression
#     base_retriever = vector_store.as_retriever(search_kwargs={"k": k})
#     compression_retriever = ContextualCompressionRetriever(
#       base_compressor=compressor,
#       base_retriever=base_retriever
#     )

#   start = time.time()
#   docs = compression_retriever.invoke(improved_query)
#   total_time += time.time() - start

#   # Fallback si compression devuelve vacio o demasiado corto
#   total_tokens = sum(len(doc.page_content.split()) for doc in docs) if docs else 0
#   if not docs or total_tokens < 50:
#     docs = base_retriever.invoke(improved_query)

#   # Respuesta (usa la query mejorada, no la original)
#   contexto = "\n\n".join([doc.page_content for doc in docs])
#   chain = prompt | llm | parser
#   answer = chain.invoke({"contexto": contexto, "question": improved_query})

#   sources = [doc.metadata.get("source", "").split("/")[-1] for doc in docs]
#   hits += 1 if check_hit(sources, test_case["relevant_docs"]) else 0
#   kw_hits += 1 if check_keywords(answer, test_case.get("expected_answer_keywords", [])) else 0
#   total_tokens += sum(len(doc.page_content.split()) for doc in docs)

#   n = len(golden_dataset)

#   return {
#     "hit_rate": hits / n,
#     "keyword_accuracy": kw_hits / n,
#     "avg_tokens": total_tokens / n,
#     "avg_time": total_time / n,
#     "hits": hits,
#     "kw_hits": kw_hits,
#     "total": n
#   }

# ──────────────────────────────────────────────────────────────
# Reporte comparativo
# ──────────────────────────────────────────────────────────────

def print_comparison(basic, advanced):
  """Imprime table comparativa de resultados"""

  def delta(a, b, is_pct=True):
    diff = b - a
    sign = "+" if diff >= 0 else ""
    if is_pct:
      return f"{sign}{diff:.0%}"
    return f"{sign}{diff:0f}"

  token_improvement = (basic["avg_tokens"] - advanced["avg_tokens"]) / basic["avg_tokens"] * 100

  print(f"\n{'='*65}")
  print(f"📊 COMPARACIÓN: Week 8 vs Week 9")
  print(f"{'='*65}")
  print(f"\n{'Métrica':<32} {'Week 8':>9} {'Week 9':>9} {'Mejora':>10}")
  print(f"{'─'*65}")
  print(f"{'Hit Rate (doc correcto)':<32} {basic['hit_rate']:>8.0%} {advanced['hit_rate']:>8.0%} {delta(basic['hit_rate'], advanced['hit_rate']):>10}")
  print(f"{'Precisión en respuestas':<32} {basic['keyword_accuracy']:>8.0%} {advanced['keyword_accuracy']:>8.0%} {delta(basic['keyword_accuracy'], advanced['keyword_accuracy']):>10}")
  print(f"{'Tokens promedio':<32} {basic['avg_tokens']:>8.0f} {advanced['avg_tokens']:>8.0f} {-token_improvement:>+9.0f}%")
  print(f"{'─'*65}")

  print(f"\n🏆 Resumen:")

  if advanced["hit_rate"] > basic["hit_rate"]:
    print(f"   ↑ Hit Rate: {basic['hits']}/{basic['total']} → {advanced['hits']}/{advanced['total']} (+{advanced['hits'] - basic['hits']} queries correctas)")
  elif advanced["hit_rate"] == basic["hit_rate"]:
    print(f"   = Hit Rate sin cambios ({advanced['hit_rate']:.0%})")

  if advanced["keyword_accuracy"] > basic["keyword_accuracy"]:
    print(f"   ↑ Precisión: {basic['kw_hits']}/{basic['total']} → {advanced['kw_hits']}/{advanced['total']} keywords correctos")

  if token_improvement > 0:
    print(f"   ↓ Tokens: {basic['avg_tokens']:.0f} → {advanced['avg_tokens']:.0f} ({token_improvement:.0f}% menos)")
    cost_reduction = token_improvement
    print(f"   💰 Reducción de costo estimada: ~{cost_reduction:.0f}%")

  print(f"\n{'='*65}")

# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
  with open("golden_dataset.json", "r") as f:
    golden_dataset = json.load(f)

  print(f"📋 Golden dataset: {len(golden_dataset)} test cases\n")

  embeddings = get_embeddings()
  llm = get_llm()

  # Vectorstore avanzado (con semantic chinkin - creado por reindex_advanced.py)
  chroma_client = chromadb.PersistentClient(path="./chroma_db_advanced")
  vector_store = Chroma(
    client=chroma_client,
    collection_name="cafe_aurora_v2",
    embedding_function=embeddings
  )
  print(f"✅ Vectorstore: {vector_store._collection.count()} chunks\n")

  # Evaluar ambos sistemas con el MISMO vectorstore y mismo modelo
  # (para aislar el efecto de las optimizaciones de pipeline, no del chunking)
  basic_results = evaluate_basic(vector_store, llm, golden_dataset)
  print()
  advanced_results = evaluate_advanced(vector_store, llm, golden_dataset)

  # Comprar
  print_comparison(basic_results, advanced_results)

  # Guardar
  with open("results_comparison.json", "w") as f:
    json.dump({
      "basic": basic_results,
      "advanced": advanced_results
    }, f, indent=2)

  print("\n✅ Resultados guardados en results_comparison.json")

  





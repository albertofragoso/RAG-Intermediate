from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os

load_dotenv()

def get_llm(temperature=0.3):
  return ChatOpenAI(
    model=os.getenv("MODEL_NAME", "gpt-4o-mini"),
    temperature=temperature,
    api_key=os.getenv("OPENAI_API_KEY", "not-needed"),
    base_url=os.getenv("OPENAI_BASE_URL") or None
  )

llm = get_llm()
parser = StrOutputParser()

# ──────────────────────────────────────────────────────────────
# Técnica 1: Query Rewriting
# Clarifica o expande la query original para búsqueda más precisa
# ──────────────────────────────────────────────────────────────

rewrite_prompt = ChatPromptTemplate.from_template("""
Eres un asistente de búsqueda para Café Aurora, una cafetería artesanal en México.

Tu tarea es mejorar la query del usuario para que sea más útil en una busqueda semántica.

Reglas:
- Si la query es corta o vaga, expándela con contexto de Café Aurora.
- Si la query tiene pronombres son referente ("eso", "aquello"), reemplazalos con el término correcto.
- Si la query ya es clara y especifica, devuélvela sin cambios.
- Devuelve SOLO la query mejorada, sin explicaciones ni comillas.

Query original: {query}
Query mejorada: ''
""")

rewrite_chain = rewrite_prompt | llm | parser

def rewrite_query(query: str) -> str:
  """Mejora una query antes de buscar"""
  return rewrite_chain.invoke({"query": query}).strip()

# ──────────────────────────────────────────────────────────────
# Técnica 2: HyDE (Hypothetical Document Embeddings)
# Genera un "documento hipotético" que respondería la query
# y busca con ese documento en lugar de con la query original
# ──────────────────────────────────────────────────────────────

hyde_prompt = ChatPromptTemplate.from_template("""
Eres experto en Café Aurora, una cafetería artesanal en México.
Escribe un párrafo corto (2-4 oraciones) que contendría la respuesta a esta pregunta.
Escribe como si fuera un fragmento de un documento real de Café Aurora.
Sé específico: incluye numero, nombre y detalles concretos cuando corresponda.
Devuelve SOLO el párrafo, sin introducción.

Pregunta: {query}
Párrafo que responderia esta pregunta:
""")

hyde_chain = hyde_prompt | llm | parser

def generate_hyde_doc(query: str) -> str:
  """Genera un dcumento hipotético para mejorar el embedding de búsqueda"""
  return hyde_chain.invoke({ "query": query }).strip()

# ──────────────────────────────────────────────────────────────
# Técnica 3: Query Expansion
# Genera variaciones de la query para aumentar recall
# ──────────────────────────────────────────────────────────────

expansion_prompt = ChatPromptTemplate.from_template("""
Genera exactamente 3 variaciones de estas query que buscarían la misma información.
Contexto: base de conocimiento de Café Aurora (cafetería artesanal en México).

Query: {query}

Devuelve exactamente 3 líneas, una variación por línea, sin numeración ni guiones:
""")

expansion_chain = expansion_prompt | llm | parser

def expand_query(query: str) -> list[str]:
  """Genera variaciones de la query para aumentar recall"""
  response = expansion_chain.invoke({ "query": query })
  variations = [
    line.strip()
    for line in response.strip().split("\n")
    if line.strip()
  ][:3]

  return [query] + variations

# ──────────────────────────────────────────────────────────────
# Demo
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
  test_queries = [
    "precio",
    "¿Y el matcha?",
    "vacaciones",
    "¿Cuánto tuesta el café?"
  ]

  for query in test_queries:
    print(f"\n{'─'*60}")
    print(f"Original:  '{query}'")
    print(f"Rewritten: '{rewrite_query(query)}'")
    
    hyde_doc = generate_hyde_doc(query)
    print(f"HyDE doc: '{hyde_doc[:129]}...'")

    expanded = expand_query(query)
    print(f"Expanded ({len(expanded)}) variaciones:")
    for eq in expanded:
      print(f" - {eq}")

def demo_comparison():
  """Compara retrieval básico vs con reqritin vs con HyDE"""
  import chromadb
  from langchain_community.vectorstores import Chroma
  from langchain_huggingface import HuggingFaceEmbeddings

  embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
  )

  chroma_client = chromadb.PersistentClient(path="./.chroma_db_advanced")

  vector_store = Chroma(
    client=chroma_client,
    collection_name="cafe_aurora_v2",
    embedding_function=embeddings
  )

  test_query = "¿Y el matcha?"
  print(f"\n{'='*60}")
  print(f"Query original: '{test_query}'")
  print(f"{'='*60}")

  print("\n📦 BÁSICO — busca con la query original:")
  basic = vector_store.similarity_search(test_query, k=2)  
  for doc in basic:
    src = doc.metadata.get("source", "?").split("/")[-1]
    print(f"  [{src}] {doc.page_content[:100]}...")

  print("\n🔄 CON REWRITING:")
  rewritten = rewrite_query(test_query)
  print(f"  Query mejorada: '{rewritten}'")
  rewritten_results = vector_store.similarity_search(rewritten, k=2)
  for doc in rewritten_results:
    src = doc.metadata.get("source", "?").split("/")[-1]
    print(f"  [{src}] {doc.page_content[:100]}...")

  print("\n🔬 CON HyDE:")
  hyde_doc = generate_hyde_doc(test_query)
  print(f"  Doc hipotético: '{hyde_doc[:80]}...'")
  hyde_results = vector_store.similarity_search(hyde_doc, k=2)
  for doc in hyde_results:
        src = doc.metadata.get("source", "?").split("/")[-1]
        print(f"  [{src}] {doc.page_content[:100]}...")

demo_comparison()

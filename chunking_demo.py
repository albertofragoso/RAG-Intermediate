# chunking_demo.py
# Muestra la diferencia entre fixed-size y semantic chunking
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Fragmento real del menú de Café Aurora
MENU_TEXT = """Bebidas calientes de Café Aurora:

Café de olla Aurora: $55 MXN — café de grano tostado con piloncillo, canela y anís estrella.
Es la bebida más tradicional, preparada con la receta original de la abuela Aurora Mendoza.
Disponible en todas las sucursales, todo el día.

Latte de mazapán: $72 MXN — espresso doble con leche vaporizada y mazapán artesanal.
Es la bebida más popular del menú desde su introducción en 2020.
El mazapán es elaborado por una cooperativa de Tlaxcala.

Chocolate oaxaqueño: $65 MXN — chocolate de mesa con agua o leche, batido con molinillo.
Preparado con cacao 100% de Tabasco, directo del productor.

Matcha ceremonial: $78 MXN — matcha grado ceremonial de Uji, Japón.
Es la bebida más cara y la favorita de los clientes de la sucursal de Condesa."""

print("=" * 65)
print("FIXED-SIZE (Week 8): chunk_size=200, overlap=30")
print("=" * 65)

fixed_splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=30,
    separators=["\n\n", "\n", ". ", " ", ""]
)
fixed_chunks = fixed_splitter.split_text(MENU_TEXT)

for i, chunk in enumerate(fixed_chunks):
    print(f"\nChunk {i+1} ({len(chunk)} chars):")
    print(f"  >>> {chunk[:100].replace(chr(10), '↵')}...")

print(f"\nTotal: {len(fixed_chunks)} chunks")

print("\n" + "=" * 65)
print("SEMANTIC (Week 9): chunk_size=600, overlap=100, separators inteligentes")
print("=" * 65)

semantic_splitter = RecursiveCharacterTextSplitter(
    chunk_size=600,       # Más grande: más contexto por chunk
    chunk_overlap=100,    # Overlap generoso: reduce fragmentación
    separators=[
        "\n\n",           # Párrafos    ← prioridad 1 (siempre intenta dividir aquí)
        "\n",             # Líneas      ← prioridad 2
        ". ",             # Oraciones   ← prioridad 3
        " ",              # Palabras    ← prioridad 4
        ""                # Caracteres  ← último recurso (nunca debería llegar aquí)
    ],
    length_function=len,
)
semantic_chunks = semantic_splitter.split_text(MENU_TEXT)

for i, chunk in enumerate(semantic_chunks):
    print(f"\nChunk {i+1} ({len(chunk)} chars):")
    print(f"  >>> {chunk[:130].replace(chr(10), '↵')}...")

print(f"\nTotal: {len(semantic_chunks)} chunks")

# Análisis
print("\n" + "=" * 65)
print("ANÁLISIS:")
print("=" * 65)
print(f"Fixed-size:  {len(fixed_chunks)} chunks (promedio: {sum(len(c) for c in fixed_chunks)//len(fixed_chunks)} chars/chunk)")
print(f"Semantic:    {len(semantic_chunks)} chunks (promedio: {sum(len(c) for c in semantic_chunks)//len(semantic_chunks)} chars/chunk)")
print()

# Verificar si el café de olla está completo (precio + descripción + disponibilidad)
cafe_olla_fields = ["$55", "piloncillo", "Disponible en todas"]

for chunk in semantic_chunks:
    hits = sum(1 for f in cafe_olla_fields if f in chunk)
    if hits == len(cafe_olla_fields):
        print("✅ Semantic: Café de olla COMPLETO en un solo chunk (precio + descripción + disponibilidad)")
        break
else:
    print("❌ Semantic: Café de olla FRAGMENTADO — la info está repartida entre chunks")

for chunk in fixed_chunks:
    hits = sum(1 for f in cafe_olla_fields if f in chunk)
    if hits == len(cafe_olla_fields):
        print("✅ Fixed: Café de olla completo en un solo chunk")
        break
else:
    print("❌ Fixed: Café de olla FRAGMENTADO — la info está repartida entre chunks")

# Verificar cuántas bebidas completas (nombre + precio) hay por chunk
print(f"\n📊 Bebidas completas por chunk:")
beverages = [("Café de olla", "$55"), ("Latte de mazapán", "$72"),
             ("Chocolate oaxaqueño", "$65"), ("Matcha ceremonial", "$78")]
for label, chunks in [("Fixed", fixed_chunks), ("Semantic", semantic_chunks)]:
    for i, chunk in enumerate(chunks):
        found = [name for name, price in beverages if name in chunk and price in chunk]
        if found:
            print(f"  {label} chunk {i+1}: {', '.join(found)}")
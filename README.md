# Resumen del Proyecto: RAG Avanzado - Café Aurora

### 🎯 Propósito del Proyecto
El proyecto es la evolución de un asistente virtual (un sistema **RAG** - *Retrieval-Augmented Generation*) para "Café Aurora". Pasa de una versión "Básica" (Week 8) a una "Avanzada" (Week 9). El objetivo principal de esta actualización es **reducir drásticamente los costos de IA (tokens)** y hacer el sistema más inteligente, sin sacrificar la exactitud de las respuestas.

---

### 🧠 Conceptos Clave (Explicados de forma simple)

*   **RAG (Generación Aumentada por Recuperación):** Es como darle a la IA un "libro de reglas" de la cafetería para que lea la información antes de contestar, evitando que invente cosas (alucinaciones).
*   **Query Rewriting (Reescritura de Búsqueda):** Si un cliente pregunta *"¿precio?"*, el sistema primero lo traduce internamente a *"¿Cuál es el precio de los productos en Café Aurora?"* antes de buscar en los documentos. Esto asegura encontrar la información correcta.
*   **Adaptive k (Búsqueda Adaptativa):** El sistema decide cuántos documentos necesita leer según la dificultad de la pregunta. Para algo simple busca poco (`k=3`), pero si le piden *"comparar el precio del matcha vs café"*, buscará más documentos (`k=8`).
*   **Contextual Compression (Compresión de Contexto):** Es la técnica **más importante de esta semana**. En vez de pasarle a la IA páginas completas de texto, un "mini-robot" lee los documentos y extrae *únicamente la oración exacta* que sirve. Esto quita toda la "paja" o texto inútil.
*   **Deduplicación:** Si la búsqueda encuentra la misma información en el menú y en un PDF, elimina los repetidos para que la IA no lea lo mismo dos veces.
*   **HyDE & Query Expansion (Optimizadores Extras):** Técnicas donde la IA inventa una "respuesta hipotética ideal" o busca sinónimos de la pregunta para mejorar cómo "pesca" la información en la base de datos de texto (ChromaDB).

---

### 📊 Tabla Comparativa: Sistema Básico vs. Avanzado

Aquí se muestra por qué la actualización de la Week 9 es tan importante basándonos en la evaluación realizada (`evaluate.py`):

| Métrica | Week 8 (Básico) | Week 9 (Avanzado) | ¿Qué significa esto? |
| :--- | :---: | :---: | :--- |
| **Hit Rate** (Encuentra el doc correcto) | 83% | 83% | Ambos sistemas son igual de buenos encontrando el archivo correcto. |
| **Precisión en Respuestas** | 92% | 92% | Ambos sistemas dan la respuesta correcta con el mismo nivel de exactitud. |
| **Tokens Promedio** (Costo real) | **494 tokens** | **40 tokens** | El sistema avanzado lee un **92% menos de texto** gracias a la compresión. |
| 💰 **Costo / Eficiencia** | Caro y Lento | **Súper optimizado** | Ahorras un ~92% de dinero en llamadas de IA logrando el mismo resultado. |

### 🚀 Flujo de Trabajo Final (Cómo funciona una pregunta ahora)
1. El usuario hace una pregunta.
2. El sistema "mejora" y reescribe la pregunta.
3. Decide cuántos fragmentos de texto buscar (`Adaptive k`).
4. Busca en la base de datos vectorial (`ChromaDB`).
5. Comprime lo encontrado, quitando duplicados y texto basura (`Contextual Compression`).
6. Le manda ese pedacito súper limpio a la IA para que redacte la respuesta final.

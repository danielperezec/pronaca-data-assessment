"""
Cadena RAG: recupera chunks relevantes y genera respuesta con Groq (gratuito).
"""
from groq import Groq
from chatbot.retriever import search

GROQ_MODEL = "llama-3.3-70b-versatile"
MIN_SCORE = 0.3

SYSTEM_PROMPT = (
    "Eres un asistente jurídico especializado en las resoluciones del Pleno del "
    "Consejo de la Judicatura del Ecuador. Respondes únicamente en español formal. "
    "Basas tus respuestas exclusivamente en el contexto de resoluciones proporcionado. "
    "Si no encuentras información suficiente en el contexto, indicas que no dispones "
    "de esa resolución en la base de datos y sugieres consultar directamente el sitio "
    "oficial (https://www.funcionjudicial.gob.ec/resoluciones-pleno/). "
    "Siempre citas el número de resolución, la fecha y proporcionas el hipervínculo "
    "al documento original."
)

NO_INFO_RESPONSE = (
    "Lamentablemente, no dispongo de información suficiente en la base de datos "
    "para responder a su consulta. Le sugiero consultar directamente el sitio oficial "
    "del Consejo de la Judicatura: "
    "https://www.funcionjudicial.gob.ec/resoluciones-pleno/"
)

_client: Groq | None = None


def _get_client() -> Groq:
    global _client
    if _client is None:
        _client = Groq()
    return _client


def _build_context(chunks: list[dict]) -> str:
    parts = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk["metadata"]
        parts.append(
            f"[Fuente {i}]\n"
            f"Resolución: {meta.get('titulo', 'Sin título')}\n"
            f"Año: {meta.get('año', '')}\n"
            f"URL: {meta.get('url_pdf', '')}\n\n"
            f"{chunk['text']}"
        )
    return "\n\n---\n\n".join(parts)


def ask(question: str) -> dict:
    """
    Procesa una pregunta y retorna dict con 'answer' y 'sources'.
    'sources' es lista de metadatas de los chunks usados (deduplicada por doc_id).
    """
    chunks = search(question)

    if not chunks or chunks[0]["score"] < MIN_SCORE:
        return {"answer": NO_INFO_RESPONSE, "sources": []}

    context = _build_context(chunks)
    user_message = (
        f"Contexto de resoluciones:\n\n{context}\n\n"
        f"Pregunta: {question}"
    )

    client = _get_client()
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        max_tokens=1024,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
    )

    answer = response.choices[0].message.content
    seen = set()
    sources = []
    for chunk in chunks:
        doc_id = chunk["metadata"].get("doc_id", "")
        if doc_id not in seen:
            seen.add(doc_id)
            sources.append(chunk["metadata"])

    return {"answer": answer, "sources": sources}

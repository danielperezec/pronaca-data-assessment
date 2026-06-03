"""
Interfaz web Chainlit para el chatbot RAG de resoluciones del CJ.
"""
import chainlit as cl
from dotenv import load_dotenv

load_dotenv()

from chatbot.chain import ask

WELCOME_MESSAGE = (
    "**Bienvenido al Asistente de Resoluciones del Pleno del Consejo de la "
    "Judicatura del Ecuador.**\n\n"
    "Puede realizar consultas en lenguaje natural sobre las resoluciones públicas "
    "disponibles en nuestra base de datos. Por ejemplo:\n"
    "- *¿Cuáles son las resoluciones sobre nombramientos de jueces en 2024?*\n"
    "- *¿Qué resolvió el Pleno sobre las licencias de funcionarios judiciales?*\n\n"
    "Las respuestas se basan exclusivamente en el contenido oficial de las "
    "resoluciones del Pleno."
)


@cl.on_chat_start
async def on_chat_start():
    await cl.Message(content=WELCOME_MESSAGE).send()


@cl.on_message
async def on_message(message: cl.Message):
    async with cl.Step(name="Buscando resoluciones relevantes..."):
        result = await cl.make_async(ask)(message.content)

    answer = result["answer"]
    sources = result["sources"]

    sources_text = ""
    if sources:
        lines = ["\n\n---\n**Fuentes consultadas:**"]
        for src in sources:
            titulo = src.get("titulo", "Resolución")[:120]
            url = src.get("url_pdf", "#")
            año = src.get("año", "")
            lines.append(f"- [{titulo} ({año})]({url})")
        sources_text = "\n".join(lines)

    await cl.Message(content=answer + sources_text).send()

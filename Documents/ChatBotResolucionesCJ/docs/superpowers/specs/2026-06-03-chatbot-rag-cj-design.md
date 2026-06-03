# Diseño: ChatBot RAG — Resoluciones del Pleno del Consejo de la Judicatura del Ecuador

**Fecha:** 2026-06-03
**Autor:** Daniel Pérez
**Estado:** Aprobado

---

## Contexto y objetivo

El Consejo de la Judicatura del Ecuador publica resoluciones del Pleno en formato PDF en `https://www.funcionjudicial.gob.ec/resoluciones-pleno/`. El objetivo es que cualquier ciudadano pueda consultar estas resoluciones en lenguaje natural y recibir respuestas en español formal con hipervínculo al documento original.

---

## Hallazgos del sitio web

- El sitio usa HTML estático puro — no requiere JavaScript ni Playwright.
- Estructura de dos niveles: landing page → páginas por año (2008–2026) → PDFs directos.
- URL patrón de PDFs: `https://www.funcionjudicial.gob.ec/resources/pdf/resoluciones/{año}/{numero}-{año}.pdf`
- Metadata disponible en HTML: número de resolución, título/resumen corto.
- No hay fecha explícita por resolución más allá del año (solo el año en la URL y en la página).
- Sin paginación interna. Cada página de año lista todas las resoluciones de ese año.

---

## Stack técnico

| Componente | Tecnología |
|---|---|
| Scraping | `requests` + `BeautifulSoup4` |
| OCR | `surya-ocr` (PDFs escaneados), `pdfminer.six` (PDFs nativos) |
| Vector DB | ChromaDB (local, persistente) |
| Embeddings | `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` |
| LLM | Anthropic Claude `claude-sonnet-4-20250514` vía `langchain-anthropic` |
| RAG framework | LangChain |
| UI | Chainlit |
| Scheduler | APScheduler (contenedor separado) |
| Contenedores | Docker Compose (2 servicios: `chatbot`, `scheduler`) |
| Python | 3.11+ |

---

## Arquitectura

```
┌─────────────────────────────────────────────────────────┐
│                  Docker Compose                          │
│                                                          │
│  ┌──────────────┐    ┌──────────────┐                   │
│  │  chatbot     │    │  scheduler   │                   │
│  │  (Chainlit)  │    │  (APScheduler│                   │
│  │  port 8000   │    │   2 AM UTC)  │                   │
│  └──────┬───────┘    └──────┬───────┘                   │
│         │                   │                            │
│         └─────────┬─────────┘                           │
│                   │ volúmenes Docker compartidos         │
│         ┌─────────▼─────────┐                           │
│         │   data/           │                           │
│         │   ├── pdfs/       │  PDFs descargados         │
│         │   ├── texts/      │  Texto extraído / OCR     │
│         │   ├── chroma_db/  │  Vector DB persistente    │
│         │   └── resoluciones_index.json                 │
│         └───────────────────┘                           │
└─────────────────────────────────────────────────────────┘
```

---

## Estructura del proyecto

```
chatbot-cj/
├── scraper/
│   ├── scraper.py          # descarga PDFs e índice de metadata
│   └── ocr_processor.py   # extracción de texto (nativo + OCR)
├── ingestion/
│   └── ingest.py           # chunks, embeddings, ChromaDB
├── chatbot/
│   ├── retriever.py        # búsqueda semántica
│   ├── chain.py            # cadena RAG LangChain + Claude
│   └── app.py              # interfaz Chainlit
├── scheduler/
│   └── scheduler.py        # APScheduler cron diario
├── data/                   # montado como volumen Docker
│   ├── pdfs/
│   ├── texts/
│   └── chroma_db/
├── .env                    # ANTHROPIC_API_KEY
├── requirements.txt
└── docker-compose.yml
```

---

## Componentes detallados

### 1. `scraper/scraper.py`

**Responsabilidad:** Descargar todos los PDFs disponibles y mantener un índice de metadata.

**Flujo:**
1. Fetch de la landing page → extrae URLs de páginas por año.
2. Para cada año, fetch de la página → extrae por resolución: número, título, URL del PDF.
3. Descarga el PDF a `data/pdfs/{año}/{numero}-{año}.pdf`.
4. **Idempotencia:** si el archivo ya existe con el mismo tamaño en bytes, se omite la descarga.
5. Actualiza `data/resoluciones_index.json` con: `{id, numero, año, titulo, url_pdf, path_local, ocr_procesado}`.

**Manejo de errores:**
- Reintentos con backoff exponencial (3 intentos) por request fallido.
- URLs con caracteres especiales (ej. espacios en `076-2025%20y%20Fe%20de%20erratas.pdf`) se manejan tal como vienen del HTML.
- Log a stdout con nivel INFO/WARNING/ERROR vía el módulo `logging`.

---

### 2. `scraper/ocr_processor.py`

**Responsabilidad:** Convertir PDFs a texto plano, usando OCR solo cuando el PDF es imagen escaneada.

**Flujo por PDF:**
1. Intenta extraer texto con `pdfminer.six`.
2. Si el texto extraído tiene < 100 caracteres significativos → el PDF es imagen escaneada.
3. Aplica `surya-ocr` en ese caso.
4. Guarda texto en `data/texts/{año}/{numero}-{año}.txt`.
5. Actualiza flag `ocr_procesado` en `resoluciones_index.json`.

**Solo procesa PDFs nuevos** (no presentes en `data/texts/`).

---

### 3. `ingestion/ingest.py`

**Responsabilidad:** Indexar textos en ChromaDB.

**Flujo:**
1. Lee textos desde `data/texts/` y metadata desde `resoluciones_index.json`.
2. Divide texto en chunks con `RecursiveCharacterTextSplitter` (800 tokens, 100 overlap).
3. Genera embeddings con `paraphrase-multilingual-mpnet-base-v2`.
4. Inserta chunks en ChromaDB con metadata: `{numero, año, titulo, url_pdf}`.
5. **Incremental:** verifica por ID de documento si ya está en ChromaDB; solo inserta los nuevos.
6. ChromaDB persiste en `data/chroma_db/` (survive reinicios).

---

### 4. `chatbot/retriever.py`

**Responsabilidad:** Búsqueda semántica de los 5 chunks más relevantes para una consulta.

- Retorna lista de `{texto, metadata}` ordenados por relevancia.
- Expone score de similitud para que `chain.py` pueda detectar ausencia de información.

---

### 5. `chatbot/chain.py`

**Responsabilidad:** Orquestar la cadena RAG.

- Usa `langchain_anthropic.ChatAnthropic` con modelo `claude-sonnet-4-20250514`.
- Si el score máximo de los chunks recuperados < 0.3 → responde con mensaje de "no encontrado" sin llamar al LLM.
- Incluye las fuentes (chunks con metadata) en el objeto de respuesta para que Chainlit las muestre.

**System prompt:**
> "Eres un asistente jurídico especializado en las resoluciones del Pleno del Consejo de la Judicatura del Ecuador. Respondes únicamente en español formal. Basas tus respuestas exclusivamente en el contexto de resoluciones proporcionado. Si no encuentras información suficiente en el contexto, indicas que no dispones de esa resolución en la base de datos y sugieres consultar directamente el sitio oficial (https://www.funcionjudicial.gob.ec/resoluciones-pleno/). Siempre citas el número de resolución, la fecha y proporcionas el hipervínculo al documento original."

---

### 6. `chatbot/app.py` (Chainlit)

**Responsabilidad:** Interfaz de usuario web.

- Input del usuario → `chain.py` → muestra respuesta.
- Debajo de cada respuesta muestra las fuentes: número de resolución, título, enlace clickeable al PDF.
- Mensaje de bienvenida en español formal al iniciar sesión.

---

### 7. `scheduler/scheduler.py`

**Responsabilidad:** Automatizar actualización diaria.

- APScheduler con cron: `hour=2, minute=0` (2:00 AM UTC).
- Ejecuta en secuencia: `scraper.main()` → `ocr_processor.main()` → `ingest.main()`.
- Logs a stdout (visibles con `docker compose logs scheduler -f`).
- También puede ejecutarse manualmente: `docker exec chatbot-cj-scheduler-1 python scheduler/scheduler.py --run-now`.

---

## Docker Compose

Dos servicios:

| Servicio | Imagen | Puerto | Volúmenes |
|---|---|---|---|
| `chatbot` | Python 3.11 slim | 8000:8000 | `./data:/app/data` |
| `scheduler` | Python 3.11 slim | — | `./data:/app/data` |

Ambos comparten `./data` para acceso concurrente al índice y ChromaDB. La escritura concurrente es segura porque el scheduler escribe cuando Chainlit solo lee (2 AM) y ChromaDB tiene locking propio.

Variable de entorno: `ANTHROPIC_API_KEY` leída desde `.env`.

---

## Manejo de casos edge

| Caso | Comportamiento |
|---|---|
| PDF no descargable (403, timeout) | Log WARNING, continuar con siguiente |
| PDF sin texto extraíble y OCR falla | Log ERROR, marcar como `ocr_error` en índice, omitir ingesta |
| Consulta sin resoluciones relevantes | Respuesta educada sugiriendo sitio oficial |
| ChromaDB bloqueado durante escritura | APScheduler reintenta en próxima ejecución (24h después) |
| Resolución con título que contiene URL-encoded chars | `urllib.parse.unquote` al construir metadata |

---

## Lo que NO incluye este diseño (YAGNI)

- Autenticación de usuarios en Chainlit (el CJ puede añadirlo si lo necesita).
- Base de datos relacional para metadata (el JSON es suficiente para este volumen).
- Multi-idioma (solo español, como requerido).
- API REST separada (Chainlit es suficiente para la UI).
- Tests automatizados (el CJ puede añadirlos; el enfoque actual es entregabilidad).

FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive

# Forzar HTTPS en repositorios apt (resuelve bloqueos de HTTP en algunos entornos)
RUN sed -i 's|http://|https://|g' /etc/apt/sources.list

# Dependencias del sistema para Python, pdfminer, surya-ocr y pdf2image
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-dev \
    python3-pip \
    poppler-utils \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Usar python3.11 como python3 por defecto
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1

WORKDIR /app

COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

COPY . .

# Pre-descarga el modelo de embeddings durante el build
RUN python3 -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('paraphrase-multilingual-mpnet-base-v2')"

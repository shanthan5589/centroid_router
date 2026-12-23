FROM node:22-slim AS frontend

WORKDIR /build/frontend
COPY centroid_router/frontend/package.json centroid_router/frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY centroid_router/frontend/ ./
RUN npm run build


FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface

COPY requirements.txt ./
COPY centroid_router/requirements.txt ./centroid_router/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Pre-bake BAAI/bge-small-en-v1.5 ONNX weights before copying app code so
# regular code/UI edits reuse both pip and model cache layers.
COPY centroid_router/embedder.py ./centroid_router/embedder.py
RUN python centroid_router/embedder.py

COPY centroid_router ./centroid_router
COPY --from=frontend /build/frontend/dist ./centroid_router/frontend/dist
RUN python -m compileall -q centroid_router

ENV PORT=8080
EXPOSE 8080

CMD ["sh", "-c", "uvicorn centroid_router.app:app --host 0.0.0.0 --port ${PORT:-8080}"]

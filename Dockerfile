FROM node:22-slim AS frontend

WORKDIR /build/frontend
COPY centroid_router/frontend/package.json centroid_router/frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY centroid_router/frontend/ ./
RUN npm run build


FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

COPY requirements.txt ./
COPY centroid_router/requirements.txt ./centroid_router/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY centroid_router ./centroid_router
COPY --from=frontend /build/frontend/dist ./centroid_router/frontend/dist

ENV PORT=8080
EXPOSE 8080

CMD ["sh", "-c", "uvicorn centroid_router.app:app --host 0.0.0.0 --port ${PORT:-8080}"]

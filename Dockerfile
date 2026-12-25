FROM node:22-slim AS web
WORKDIR /web
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends fonts-dejavu-core libglib2.0-0 && rm -rf /var/lib/apt/lists/*
WORKDIR /srv/backend
COPY backend/requirements.txt .
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt "psycopg[binary]>=3.2"
COPY backend/app ./app
COPY backend/models ./models
COPY backend/experiments ./experiments
COPY --from=web /web/dist /srv/frontend/dist
RUN useradd -r -u 10001 skinora && mkdir -p /data/uploads && chown -R skinora /data /srv/backend
USER skinora
ENV SKINORA_UPLOAD_DIR=/data/uploads DATABASE_URL=sqlite:////data/skinora.db
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/api/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

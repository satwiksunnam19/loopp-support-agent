# Backend image. Built from the repo root:  docker build -t loopp-support-api .
FROM python:3.12-slim

# Hosts like Hugging Face Spaces run containers as a non-root user (uid 1000).
RUN useradd -m -u 1000 app \
 && mkdir -p /home/app/backend /home/app/model_cache \
 && chown -R app:app /home/app
WORKDIR /home/app/backend

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    EMBEDDING_CACHE_DIR=/home/app/model_cache \
    PORT=7860
# PORT is a default only: Render and similar hosts set their own and the CMD below honours it.

COPY --chown=app:app backend/requirements.txt .
RUN pip install -r requirements.txt

USER app
# Fetch the embedding model (~130 MB) at build time. Otherwise the first visitor after every
# deploy would wait for the download, and the first request could time out.
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5', cache_dir='/home/app/model_cache')"

COPY --chown=app:app backend/ .

EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]

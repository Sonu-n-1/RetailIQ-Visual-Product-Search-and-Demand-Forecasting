FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md ./
COPY retailiq ./retailiq
RUN pip install --no-cache-dir .
COPY app ./app
# Build demo data + index inside the image so the container is self-contained.
RUN retailiq build --n-products 300 --embedder histogram --n-iter 3 --no-mlflow
EXPOSE 8000 8501
CMD ["uvicorn", "retailiq.api.main:app", "--host", "0.0.0.0", "--port", "8000"]

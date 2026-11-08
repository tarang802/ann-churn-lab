# Python 3.12 with the comparison baselines (hnswlib builds from source here).
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*
WORKDIR /lab
RUN pip install --no-cache-dir numpy pyyaml matplotlib pytest h5py pyarrow "psycopg[binary]" hnswlib
ENV PYTHONPATH=/lab/src ANNLAB_PG_DSN=postgresql://postgres:postgres@db:5432/postgres

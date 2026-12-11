FROM python:3.11.9-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app/src \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt .

RUN python -m pip install \
    -r requirements.txt \
    && python -m pip check

COPY src/ src/
COPY tests/ tests/
COPY scripts/ scripts/
COPY artifacts/ artifacts/

COPY data/bond_sample.parquet data/bond_sample.parquet
COPY data/sample_requests.csv data/sample_requests.csv
COPY data/README.md data/README.md

CMD ["bash", "scripts/run_demo_v2.sh"]

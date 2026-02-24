FROM apache/airflow:2.10.4-python3.11

USER root

# System deps for psycopg2 and torch
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

USER airflow

# Copy project files
COPY pyproject.toml /opt/airflow/pyproject.toml
COPY src/ /opt/airflow/src/
COPY config/ /opt/airflow/config/
COPY alembic.ini /opt/airflow/alembic.ini
COPY migrations/ /opt/airflow/migrations/

# Install project with airflow extras
RUN pip install --no-cache-dir -e "/opt/airflow[airflow]"

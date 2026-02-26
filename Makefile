.PHONY: up down restart logs test lint fmt migrate shell train backtest compare features

# Docker
up:
	docker compose up -d

down:
	docker compose down

restart:
	docker compose down && docker compose up -d

logs:
	docker compose logs -f

logs-worker:
	docker compose logs -f airflow-worker

# Database
migrate:
	docker compose exec airflow-worker alembic -c /opt/airflow/alembic.ini upgrade head

migrate-local:
	alembic upgrade head

revision:
	docker compose exec airflow-worker alembic -c /opt/airflow/alembic.ini revision --autogenerate -m "$(msg)"

# Testing
test:
	python -m pytest tests/ -v --tb=short

test-cov:
	python -m pytest tests/ -v --cov=src/nss --cov-report=html

# Linting
lint:
	ruff check src/ tests/ dags/
	mypy src/nss/

fmt:
	ruff check --fix src/ tests/ dags/
	ruff format src/ tests/ dags/

# Shell
shell:
	docker compose exec airflow-worker bash

psql:
	docker compose exec postgres psql -U nss -d nss

# ML Pipeline
train:
	nss train --model $(MODEL)

backtest:
	nss backtest --model $(MODEL)

compare:
	nss compare

features:
	nss features

# Backfill
backfill:
	docker compose exec airflow-worker python -m nss.ingestion.backfill

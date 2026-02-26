-- Create airflow database (nss is auto-created by POSTGRES_USER)
CREATE DATABASE airflow;

-- Connect to nss and create staging schema
\c nss;
CREATE SCHEMA IF NOT EXISTS staging;

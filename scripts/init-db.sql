-- Create both databases
CREATE DATABASE airflow;
CREATE DATABASE nss;

-- Connect to nss and create staging schema
\c nss;
CREATE SCHEMA IF NOT EXISTS staging;

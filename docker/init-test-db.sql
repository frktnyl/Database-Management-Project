-- Create isolated test database alongside primary database on initial container boot
SELECT 'CREATE DATABASE churn_test'
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'churn_test')\gexec

# Vector Distance Benchmarking

Benchmark PostgreSQL pgvector performance with different configurations.

## Setup

1. **Install dependencies:**
```bash
uv sync
# or
pip install -e .
```

2. **Setup PostgreSQL with pgvector (Docker):**
```bash
# Use pgvector Docker image
docker run -d \
  --name postgres-pgvector \
  -e POSTGRES_PASSWORD=postgres \
  -p 5432:5432 \
  pgvector/pgvector:pg16

# Create database
docker exec -it postgres-pgvector psql -U postgres -c "CREATE DATABASE vector_benchmark;"
docker exec -it postgres-pgvector psql -U postgres -d vector_benchmark -c "CREATE EXTENSION vector;"
```

3. **Configure environment:**
```bash
cp env.example .env
# Edit .env if your credentials differ
```

## Usage

```bash
# Generate test data
python vector.py

# Run benchmark
python pgvector_benchmark.py
```

Results saved to `benchmark_results/` directory.


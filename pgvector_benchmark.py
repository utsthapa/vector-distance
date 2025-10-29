"""
Comprehensive pgvector benchmarking and optimization system.

This module implements Steps 5-8:
- Step 5: IVFFlat and HNSW index configuration
- Step 6: Performance benchmarking with statistical analysis
- Step 7: Database optimization and tuning
- Step 8: Results analysis and decision framework
"""

import json
import os
import statistics
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psycopg2
from dotenv import load_dotenv
from psycopg2.extras import execute_values
from tabulate import tabulate

# Load environment variables
load_dotenv()


@dataclass
class IndexConfig:
    """Configuration for vector index."""

    index_type: str  # 'ivfflat' or 'hnsw'
    distance_metric: str  # 'l2', 'cosine', 'inner_product'

    # IVFFlat parameters
    lists: Optional[int] = None
    probes: Optional[int] = None

    # HNSW parameters
    m: Optional[int] = None
    ef_construction: Optional[int] = None
    ef_search: Optional[int] = None


@dataclass
class BenchmarkResult:
    """Results from a single benchmark run."""

    config: IndexConfig
    build_time_seconds: float
    memory_mb: float
    query_latencies_ms: List[float]
    p50_ms: float
    p95_ms: float
    p99_ms: float
    recall_at_10: float
    queries_per_second: float
    timestamp: str


class PgVectorBenchmark:
    """Main benchmarking system for pgvector."""

    def __init__(self, db_config: Optional[Dict] = None):
        """
        Initialize benchmark system.

        Args:
            db_config: Database connection configuration. If None, reads from environment.
        """
        if db_config is None:
            db_config = {
                "host": os.getenv("DB_HOST", "localhost"),
                "port": os.getenv("DB_PORT", "5432"),
                "database": os.getenv("DB_NAME", "vector_benchmark"),
                "user": os.getenv("DB_USER", "utsavthapa"),
                "password": os.getenv("DB_PASSWORD", "admin"),
            }

        self.db_config = db_config
        self.conn = None
        self.results: List[BenchmarkResult] = []

    def connect(self):
        """Establish database connection."""
        try:
            self.conn = psycopg2.connect(**self.db_config)
            self.conn.autocommit = True
            print(f"✓ Connected to PostgreSQL at {self.db_config['host']}")
        except Exception as e:
            print(f"✗ Failed to connect: {e}")
            raise

    def close(self):
        """Close database connection."""
        if self.conn:
            self.conn.close()
            print("✓ Database connection closed")

    def setup_database(self):
        """Initialize database with pgvector extension."""
        with self.conn.cursor() as cur:
            # Enable pgvector extension
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            print("✓ pgvector extension enabled")

            # Drop existing tables
            cur.execute("DROP TABLE IF EXISTS embeddings CASCADE;")
            cur.execute("DROP TABLE IF EXISTS benchmark_results CASCADE;")

            # Create embeddings table
            cur.execute(
                """
                CREATE TABLE embeddings (
                    id SERIAL PRIMARY KEY,
                    vector vector(768),
                    vector_normalized vector(768)
                );
            """
            )
            print("✓ Created embeddings table")

            # Create results tracking table
            cur.execute(
                """
                CREATE TABLE benchmark_results (
                    id SERIAL PRIMARY KEY,
                    config JSONB,
                    build_time_seconds FLOAT,
                    memory_mb FLOAT,
                    p50_ms FLOAT,
                    p95_ms FLOAT,
                    p99_ms FLOAT,
                    recall_at_10 FLOAT,
                    queries_per_second FLOAT,
                    timestamp TIMESTAMP DEFAULT NOW()
                );
            """
            )
            print("✓ Created benchmark_results table")

    def load_vectors(self, embeddings: np.ndarray, batch_size: int = 1000):
        """
        Load vectors into database.

        Args:
            embeddings: NumPy array of embeddings (n_samples, n_dims)
            batch_size: Number of vectors to insert per batch
        """
        print(f"Loading {len(embeddings)} vectors into database...")

        # Normalize vectors
        embeddings_norm = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

        start_time = time.time()
        with self.conn.cursor() as cur:
            # Prepare data
            data = [
                (emb.tolist(), emb_norm.tolist())
                for emb, emb_norm in zip(embeddings, embeddings_norm)
            ]

            # Batch insert
            for i in range(0, len(data), batch_size):
                batch = data[i : i + batch_size]
                execute_values(
                    cur,
                    "INSERT INTO embeddings (vector, vector_normalized) VALUES %s",
                    batch,
                    template="(%s, %s)",
                )

                if (i + batch_size) % 10000 == 0:
                    print(
                        f"  Inserted {min(i + batch_size, len(data))}/{len(data)} vectors"
                    )

        load_time = time.time() - start_time
        print(f"✓ Loaded {len(embeddings)} vectors in {load_time:.2f}s")

        # Analyze table
        with self.conn.cursor() as cur:
            cur.execute("ANALYZE embeddings;")
        print("✓ Table analyzed")

    def create_ivfflat_index(
        self, lists: int, distance_metric: str = "l2", use_normalized: bool = False
    ) -> float:
        """
        Create IVFFlat index.

        Args:
            lists: Number of IVF lists (try sqrt(n_rows))
            distance_metric: 'l2', 'cosine', or 'inner_product'
            use_normalized: Whether to index normalized vectors

        Returns:
            Build time in seconds
        """
        vector_col = "vector_normalized" if use_normalized else "vector"

        # Map distance metric to pgvector operator
        ops_map = {
            "l2": "vector_l2_ops",
            "cosine": "vector_cosine_ops",
            "inner_product": "vector_ip_ops",
        }
        ops = ops_map.get(distance_metric, "vector_l2_ops")

        index_name = f"idx_ivfflat_{distance_metric}_{vector_col}"

        print(f"\nCreating IVFFlat index: {index_name}")
        print(f"  Lists: {lists}, Metric: {distance_metric}")

        with self.conn.cursor() as cur:
            # Drop existing index
            cur.execute(f"DROP INDEX IF EXISTS {index_name};")

            # Increase maintenance_work_mem for index building
            cur.execute("SET maintenance_work_mem = '256MB';")

            # Create index
            start_time = time.time()
            cur.execute(
                f"""
                CREATE INDEX {index_name}
                ON embeddings
                USING ivfflat ({vector_col} {ops})
                WITH (lists = {lists});
            """
            )
            build_time = time.time() - start_time

        print(f"✓ Index built in {build_time:.2f}s")
        return build_time

    def set_ivfflat_probes(self, probes: int):
        """
        Set IVFFlat probes for query time.

        Args:
            probes: Number of lists to probe during search
        """
        with self.conn.cursor() as cur:
            cur.execute(f"SET ivfflat.probes = {probes};")
        print(f"  Set probes to {probes}")

    def create_hnsw_index(
        self,
        m: int,
        ef_construction: int,
        distance_metric: str = "l2",
        use_normalized: bool = False,
    ) -> float:
        """
        Create HNSW index.

        Args:
            m: Number of connections per layer
            ef_construction: Size of dynamic candidate list for construction
            distance_metric: 'l2', 'cosine', or 'inner_product'
            use_normalized: Whether to index normalized vectors

        Returns:
            Build time in seconds
        """
        vector_col = "vector_normalized" if use_normalized else "vector"

        ops_map = {
            "l2": "vector_l2_ops",
            "cosine": "vector_cosine_ops",
            "inner_product": "vector_ip_ops",
        }
        ops = ops_map.get(distance_metric, "vector_l2_ops")

        index_name = f"idx_hnsw_{distance_metric}_{vector_col}"

        print(f"\nCreating HNSW index: {index_name}")
        print(
            f"  m: {m}, ef_construction: {ef_construction}, Metric: {distance_metric}"
        )

        with self.conn.cursor() as cur:
            # Drop existing index
            cur.execute(f"DROP INDEX IF EXISTS {index_name};")

            # Increase maintenance_work_mem for index building
            cur.execute("SET maintenance_work_mem = '256MB';")

            # Create index
            start_time = time.time()
            cur.execute(
                f"""
                CREATE INDEX {index_name}
                ON embeddings
                USING hnsw ({vector_col} {ops})
                WITH (m = {m}, ef_construction = {ef_construction});
            """
            )
            build_time = time.time() - start_time

        print(f"✓ Index built in {build_time:.2f}s")
        return build_time

    def set_hnsw_ef_search(self, ef_search: int):
        """
        Set HNSW ef_search for query time.

        Args:
            ef_search: Size of dynamic candidate list for search
        """
        with self.conn.cursor() as cur:
            cur.execute(f"SET hnsw.ef_search = {ef_search};")
        print(f"  Set ef_search to {ef_search}")

    def get_index_size(self, index_name: str) -> float:
        """
        Get index size in MB.

        Args:
            index_name: Name of the index

        Returns:
            Size in megabytes
        """
        with self.conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT pg_size_pretty(pg_relation_size('{index_name}'::regclass)),
                       pg_relation_size('{index_name}'::regclass) / (1024.0 * 1024.0)
            """
            )
            result = cur.fetchone()
            if result:
                return result[1]
        return 0.0

    def warmup_cache(self, num_queries: int = 10):
        """
        Warm up PostgreSQL cache before benchmarking.

        Args:
            num_queries: Number of warmup queries to run
        """
        print("\nWarming up cache...")
        with self.conn.cursor() as cur:
            for _ in range(num_queries):
                cur.execute(
                    """
                    SELECT id FROM embeddings
                    ORDER BY vector <-> (SELECT vector FROM embeddings LIMIT 1)
                    LIMIT 10;
                """
                )
                cur.fetchall()
        print("✓ Cache warmed up")

    def benchmark_queries(
        self,
        queries: np.ndarray,
        distance_metric: str = "l2",
        use_normalized: bool = False,
        num_rounds: int = 3,
        ground_truth: Optional[np.ndarray] = None,
    ) -> Dict:
        """
        Benchmark query performance.

        Args:
            queries: Query vectors (n_queries, n_dims)
            distance_metric: 'l2', 'cosine', or 'inner_product'
            use_normalized: Whether to use normalized vectors
            num_rounds: Number of test rounds for statistical significance
            ground_truth: Ground truth top-10 indices for recall calculation

        Returns:
            Dictionary with latency statistics and recall
        """
        vector_col = "vector_normalized" if use_normalized else "vector"

        # Map distance metric to pgvector operator
        ops_map = {"l2": "<->", "cosine": "<=>", "inner_product": "<#>"}
        op = ops_map.get(distance_metric, "<->")

        print(f"\nBenchmarking {len(queries)} queries ({num_rounds} rounds)...")

        all_latencies = []
        all_results = []

        for round_num in range(num_rounds):
            round_latencies = []

            with self.conn.cursor() as cur:
                for i, query in enumerate(queries):
                    query_list = query.tolist()

                    start_time = time.time()
                    cur.execute(
                        f"""
                        SELECT id
                        FROM embeddings
                        ORDER BY {vector_col} {op} %s::vector
                        LIMIT 10;
                    """,
                        (query_list,),
                    )
                    results = [row[0] for row in cur.fetchall()]
                    latency_ms = (time.time() - start_time) * 1000

                    round_latencies.append(latency_ms)
                    if round_num == 0:  # Only store results from first round
                        all_results.append(results)

            all_latencies.extend(round_latencies)
            print(
                f"  Round {round_num + 1}: {statistics.mean(round_latencies):.2f}ms avg"
            )

        # Calculate statistics
        all_latencies.sort()
        p50 = statistics.median(all_latencies)
        p95 = all_latencies[int(len(all_latencies) * 0.95)]
        p99 = all_latencies[int(len(all_latencies) * 0.99)]

        # Calculate recall if ground truth provided
        recall = 0.0
        if ground_truth is not None and len(all_results) > 0:
            recalls = []
            for pred, true in zip(all_results, ground_truth):
                overlap = len(set(pred) & set(true))
                recalls.append(overlap / 10.0)
            recall = statistics.mean(recalls) if recalls else 0.0

        qps = 1000.0 / statistics.mean(all_latencies)

        print(f"✓ Latencies - p50: {p50:.2f}ms, p95: {p95:.2f}ms, p99: {p99:.2f}ms")
        print(f"✓ Throughput: {qps:.2f} queries/second")
        if ground_truth is not None:
            print(f"✓ Recall@10: {recall:.3f}")

        return {
            "latencies_ms": all_latencies,
            "p50_ms": p50,
            "p95_ms": p95,
            "p99_ms": p99,
            "recall_at_10": recall,
            "qps": qps,
        }

    def get_database_stats(self) -> Dict:
        """
        Get PostgreSQL configuration and statistics.

        Returns:
            Dictionary with database statistics
        """
        stats = {}

        with self.conn.cursor() as cur:
            # Shared buffers
            cur.execute("SHOW shared_buffers;")
            stats["shared_buffers"] = cur.fetchone()[0]

            # Work memory
            cur.execute("SHOW work_mem;")
            stats["work_mem"] = cur.fetchone()[0]

            # Effective cache size
            cur.execute("SHOW effective_cache_size;")
            stats["effective_cache_size"] = cur.fetchone()[0]

            # Max connections
            cur.execute("SHOW max_connections;")
            stats["max_connections"] = cur.fetchone()[0]

            # Cache hit ratio
            cur.execute(
                """
                SELECT
                    CASE
                        WHEN sum(heap_blks_hit) + sum(heap_blks_read) = 0 THEN 0
                        ELSE sum(heap_blks_hit)::float / (sum(heap_blks_hit) + sum(heap_blks_read))
                    END AS cache_hit_ratio
                FROM pg_statio_user_tables;
            """
            )
            result = cur.fetchone()
            stats["cache_hit_ratio"] = result[0] if result[0] else 0.0

            # Database size
            cur.execute(
                f"""
                SELECT pg_size_pretty(pg_database_size('{self.db_config['database']}'));
            """
            )
            stats["database_size"] = cur.fetchone()[0]

        return stats

    def tune_database(self, memory_mb: int = 4096):
        """
        Apply recommended PostgreSQL tuning for vector workloads.

        Args:
            memory_mb: Available system memory in MB
        """
        print("\nApplying database tuning recommendations...")

        with self.conn.cursor() as cur:
            # Set shared_buffers to 25% of RAM
            shared_buffers_mb = memory_mb // 4
            cur.execute(f"ALTER SYSTEM SET shared_buffers = '{shared_buffers_mb}MB';")
            print(f"✓ shared_buffers = {shared_buffers_mb}MB")

            # Set effective_cache_size to 75% of RAM
            effective_cache_mb = (memory_mb * 3) // 4
            cur.execute(
                f"ALTER SYSTEM SET effective_cache_size = '{effective_cache_mb}MB';"
            )
            print(f"✓ effective_cache_size = {effective_cache_mb}MB")

            # Set work_mem based on expected connections
            work_mem_mb = max(64, memory_mb // 100)
            cur.execute(f"ALTER SYSTEM SET work_mem = '{work_mem_mb}MB';")
            print(f"✓ work_mem = {work_mem_mb}MB")

            # Set maintenance_work_mem for index building
            maintenance_work_mem_mb = memory_mb // 16
            cur.execute(
                f"ALTER SYSTEM SET maintenance_work_mem = '{maintenance_work_mem_mb}MB';"
            )
            print(f"✓ maintenance_work_mem = {maintenance_work_mem_mb}MB")

        print("\n⚠ Note: Restart PostgreSQL for some settings to take effect")

    def save_result(self, result: BenchmarkResult):
        """Save benchmark result to database and memory."""
        self.results.append(result)

        with self.conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO benchmark_results
                (config, build_time_seconds, memory_mb, p50_ms, p95_ms, p99_ms, recall_at_10, queries_per_second)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s);
            """,
                (
                    json.dumps(asdict(result.config)),
                    result.build_time_seconds,
                    result.memory_mb,
                    result.p50_ms,
                    result.p95_ms,
                    result.p99_ms,
                    result.recall_at_10,
                    result.queries_per_second,
                ),
            )

    def generate_report(self, output_dir: str = "benchmark_results"):
        """
        Generate comprehensive benchmark report.

        Args:
            output_dir: Directory to save report files
        """
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        if not self.results:
            print("No results to report")
            return

        # Convert results to DataFrame
        data = []
        for r in self.results:
            row = {
                "Index Type": r.config.index_type.upper(),
                "Distance Metric": r.config.distance_metric,
                "Build Time (s)": f"{r.build_time_seconds:.2f}",
                "Memory (MB)": f"{r.memory_mb:.1f}",
                "P50 (ms)": f"{r.p50_ms:.2f}",
                "P95 (ms)": f"{r.p95_ms:.2f}",
                "P99 (ms)": f"{r.p99_ms:.2f}",
                "Recall@10": f"{r.recall_at_10:.3f}",
                "QPS": f"{r.queries_per_second:.1f}",
            }

            if r.config.index_type == "ivfflat":
                row["Lists"] = r.config.lists
                row["Probes"] = r.config.probes
            else:
                row["m"] = r.config.m
                row["ef_construction"] = r.config.ef_construction
                row["ef_search"] = r.config.ef_search

            data.append(row)

        df = pd.DataFrame(data)

        # Print table
        print("\n" + "=" * 80)
        print("BENCHMARK RESULTS")
        print("=" * 80)
        print(tabulate(df, headers="keys", tablefmt="grid", showindex=False))

        # Save CSV
        csv_path = os.path.join(output_dir, f"benchmark_results_{timestamp}.csv")
        df.to_csv(csv_path, index=False)
        print(f"\n✓ Results saved to {csv_path}")

        # Create visualizations
        self._create_visualizations(df, output_dir, timestamp)

        # Generate decision guide
        self._generate_decision_guide(output_dir, timestamp)

    def _create_visualizations(self, df: pd.DataFrame, output_dir: str, timestamp: str):
        """Create performance visualization charts."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        # Group by index type
        for idx_type in df["Index Type"].unique():
            subset = df[df["Index Type"] == idx_type]

            # P50 Latency
            axes[0, 0].bar(
                [
                    f"{row['Index Type']}\n{row['Distance Metric']}"
                    for _, row in subset.iterrows()
                ],
                [float(row["P50 (ms)"]) for _, row in subset.iterrows()],
                label=idx_type,
            )

            # P99 Latency
            axes[0, 1].bar(
                [
                    f"{row['Index Type']}\n{row['Distance Metric']}"
                    for _, row in subset.iterrows()
                ],
                [float(row["P99 (ms)"]) for _, row in subset.iterrows()],
                label=idx_type,
            )

            # Recall@10
            axes[1, 0].bar(
                [
                    f"{row['Index Type']}\n{row['Distance Metric']}"
                    for _, row in subset.iterrows()
                ],
                [float(row["Recall@10"]) for _, row in subset.iterrows()],
                label=idx_type,
            )

            # QPS
            axes[1, 1].bar(
                [
                    f"{row['Index Type']}\n{row['Distance Metric']}"
                    for _, row in subset.iterrows()
                ],
                [float(row["QPS"]) for _, row in subset.iterrows()],
                label=idx_type,
            )

        axes[0, 0].set_title("P50 Latency (ms)", fontsize=12, fontweight="bold")
        axes[0, 0].set_ylabel("Milliseconds")
        axes[0, 0].tick_params(axis="x", rotation=45)

        axes[0, 1].set_title("P99 Latency (ms)", fontsize=12, fontweight="bold")
        axes[0, 1].set_ylabel("Milliseconds")
        axes[0, 1].tick_params(axis="x", rotation=45)

        axes[1, 0].set_title("Recall@10", fontsize=12, fontweight="bold")
        axes[1, 0].set_ylabel("Recall")
        axes[1, 0].set_ylim([0, 1])
        axes[1, 0].tick_params(axis="x", rotation=45)

        axes[1, 1].set_title("Queries Per Second", fontsize=12, fontweight="bold")
        axes[1, 1].set_ylabel("QPS")
        axes[1, 1].tick_params(axis="x", rotation=45)

        plt.tight_layout()

        plot_path = os.path.join(output_dir, f"performance_comparison_{timestamp}.png")
        plt.savefig(plot_path, dpi=300, bbox_inches="tight")
        print(f"✓ Visualization saved to {plot_path}")
        plt.close()

    def _generate_decision_guide(self, output_dir: str, timestamp: str):
        """Generate decision framework guide."""
        guide = """
# pgvector Decision Framework Guide

## Distance Metric Selection

### Use L2 (Euclidean) Distance When:
- Vector magnitudes are meaningful and should influence similarity
- Working with non-normalized embeddings
- Absolute distances between points matter
- Use case: Computer vision features, raw sensor data

### Use Cosine Distance When:
- Only vector direction matters, not magnitude
- Comparing text embeddings or document similarity
- Vectors have varying magnitudes that should be ignored
- Use case: Semantic search, document retrieval, NLP

### Use Inner Product When:
- Working with pre-normalized vectors (L2 norm = 1)
- Equivalent to cosine for normalized vectors but faster
- Matrix factorization or recommendation systems
- Use case: Pre-normalized embeddings, collaborative filtering

## Index Type Selection

### Use IVFFlat When:
- Memory efficiency is critical
- Dataset is very large (>1M vectors)
- Can tolerate slightly lower recall for faster queries
- Have sufficient data for training (lists << n_rows)
- **Pros**: Lower memory, faster build time, good for large datasets
- **Cons**: Requires training phase, lower recall, needs tuning

### Use HNSW When:
- Query latency is critical
- High recall requirements (>0.95)
- Smaller to medium datasets (<1M vectors)
- Have memory to spare
- **Pros**: Excellent recall, consistent performance, no training
- **Cons**: Higher memory usage, slower build time

## IVFFlat Parameter Tuning

### Lists Parameter:
- **Starting point**: sqrt(n_rows)
  - 1000 rows → lists=32
  - 10,000 rows → lists=100
  - 100,000 rows → lists=316
  - 1,000,000 rows → lists=1000
- **More lists**: Better recall, slower queries
- **Fewer lists**: Faster queries, lower recall

### Probes Parameter (Query Time):
- **Starting point**: lists/10
- **Range to test**: 1 to lists
- **More probes**: Higher recall, slower queries
- **Trade-off**: Sweet spot usually between 10-50 probes

## HNSW Parameter Tuning

### m Parameter (Connections Per Layer):
- **Default**: 16
- **Range**: 4 to 64
- **Lower m (4-8)**: Less memory, faster build, lower recall
- **Higher m (32-64)**: More memory, slower build, higher recall
- **Recommendation**: Start with 16, increase if recall insufficient

### ef_construction Parameter (Build Time):
- **Default**: 64
- **Range**: 40 to 400
- **Lower ef_construction**: Faster build, lower recall
- **Higher ef_construction**: Slower build, higher recall
- **Recommendation**: Start with 64, increase to 128-200 for better quality

### ef_search Parameter (Query Time):
- **Default**: 40
- **Range**: 10 to 500
- **Lower ef_search**: Faster queries, lower recall
- **Higher ef_search**: Slower queries, higher recall
- **Recommendation**: Tune based on latency requirements (40-100 typical)

## Normalization Guidelines

### When to Normalize:
1. Using cosine distance → Always normalize
2. Using inner product → Normalize for equivalence to cosine
3. Text/document embeddings → Usually normalize
4. Pre-normalized from model → Already done

### When NOT to Normalize:
1. Using L2 distance where magnitude matters
2. Computer vision features with meaningful scales
3. Physical measurements or sensor data
4. Already normalized embeddings

## Performance Optimization Checklist

### Database Configuration:
- [ ] shared_buffers = 25% of RAM
- [ ] effective_cache_size = 75% of RAM
- [ ] work_mem = 64MB+ per connection
- [ ] maintenance_work_mem = 2GB+ for index builds

### Application Best Practices:
- [ ] Use connection pooling (pgBouncer)
- [ ] Prepare statements for repeated queries
- [ ] Batch inserts during data loading
- [ ] Run ANALYZE after bulk inserts
- [ ] Monitor cache hit ratio (target >0.99)

### Query Optimization:
- [ ] Warm up cache before benchmarking
- [ ] Use appropriate LIMIT for your use case
- [ ] Consider filtering with WHERE before vector search
- [ ] Use covering indexes when possible

## Typical Configuration Recommendations

### Small Dataset (<10K vectors):
- **Index**: HNSW
- **Parameters**: m=16, ef_construction=64, ef_search=40
- **Memory**: ~2-3x vector data size

### Medium Dataset (10K-100K vectors):
- **Index**: HNSW or IVFFlat
- **HNSW**: m=16, ef_construction=128, ef_search=64
- **IVFFlat**: lists=sqrt(n), probes=20
- **Memory**: HNSW=2-3x, IVFFlat=1.5-2x

### Large Dataset (100K-1M vectors):
- **Index**: IVFFlat or HNSW
- **IVFFlat**: lists=1000, probes=30-50
- **HNSW**: m=16, ef_construction=200, ef_search=100
- **Choose**: IVFFlat if memory constrained, HNSW if recall critical

### Very Large Dataset (>1M vectors):
- **Index**: IVFFlat (recommended)
- **Parameters**: lists=sqrt(n), probes=50-100
- **Consider**: Sharding or approximate methods
- **Memory**: Critical factor at this scale

## Monitoring and Maintenance

### Key Metrics to Track:
- Query latency (p50, p95, p99)
- Recall@k for your use case
- Cache hit ratio
- Index size vs data size
- Queries per second

### When to Reindex:
- Data distribution changes significantly
- Insert >10% new vectors
- Query patterns change
- Performance degrades over time

## Common Pitfalls to Avoid

1. **Not training IVFFlat**: Must have data inserted before creating index
2. **Under-provisioning probes/ef_search**: Start higher and tune down
3. **Ignoring normalization**: Critical for cosine/inner product
4. **Not warming cache**: Cold cache gives misleading results
5. **Single query testing**: Run multiple rounds for statistical validity
6. **Wrong distance metric**: Match metric to your use case
7. **Insufficient memory**: Especially problematic for HNSW
8. **Not analyzing after inserts**: PostgreSQL needs statistics

## Performance vs Accuracy Trade-offs

### High Recall (>0.95) Requirements:
- Use HNSW with higher m and ef_search
- IVFFlat needs many probes (50+)
- Accept slower queries for accuracy

### Low Latency (<10ms) Requirements:
- Use HNSW with moderate ef_search (40-64)
- IVFFlat with fewer probes (10-20)
- Accept lower recall for speed

### Memory Constrained:
- Use IVFFlat exclusively
- Lower m for HNSW if must use
- Consider dimensionality reduction

### Balanced Approach:
- HNSW: m=16, ef_construction=128, ef_search=64
- IVFFlat: lists=sqrt(n), probes=30
- Target recall ~0.90-0.95
"""

        guide_path = os.path.join(output_dir, f"decision_guide_{timestamp}.md")
        with open(guide_path, "w") as f:
            f.write(guide)
        print(f"✓ Decision guide saved to {guide_path}")


def run_comprehensive_benchmark(
    embeddings_path: str = "embeddings_1m.npy",
    queries_path: str = "queries.npy",
    sample_size: int = 100000,
):
    """
    Run comprehensive benchmark covering all configurations.

    Args:
        embeddings_path: Path to embeddings file
        queries_path: Path to queries file
        sample_size: Number of vectors to use (for faster testing)
    """
    print("=" * 80)
    print("COMPREHENSIVE PGVECTOR BENCHMARK")
    print("=" * 80)

    # Load data
    print("\nLoading data...")
    embeddings = np.load(embeddings_path)[:sample_size]
    queries = np.load(queries_path)[:10]
    print(f"✓ Loaded {len(embeddings)} embeddings and {len(queries)} queries")

    # Initialize benchmark
    benchmark = PgVectorBenchmark()

    try:
        # Connect and setup
        benchmark.connect()
        benchmark.setup_database()

        # Display initial stats
        print("\n" + "-" * 80)
        print("Initial Database Configuration:")
        stats = benchmark.get_database_stats()
        for key, value in stats.items():
            print(f"  {key}: {value}")
        print("-" * 80)

        # Load vectors
        benchmark.load_vectors(embeddings)

        # Calculate ground truth for recall
        print("\nCalculating ground truth...")
        embeddings_norm = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        queries_norm = queries / np.linalg.norm(queries, axis=1, keepdims=True)
        ground_truth = []
        for q in queries_norm:
            distances = np.linalg.norm(embeddings_norm - q, axis=1)
            top10 = np.argsort(distances)[:10] + 1  # +1 for 1-based DB IDs
            ground_truth.append(top10.tolist())
        print("✓ Ground truth calculated")

        # Configuration matrix
        n_rows = len(embeddings)
        lists_value = int(np.sqrt(n_rows))

        configs = [
            # IVFFlat configurations
            {
                "type": "ivfflat",
                "lists": lists_value,
                "probes": [10, 20, 50],
                "metrics": ["l2", "cosine", "inner_product"],
            },
            # HNSW configurations
            {
                "type": "hnsw",
                "m": 16,
                "ef_construction": 128,
                "ef_search": [40, 64, 100],
                "metrics": ["l2", "cosine", "inner_product"],
            },
        ]

        # Run benchmarks
        for config in configs:
            if config["type"] == "ivfflat":
                for metric in config["metrics"]:
                    use_norm = metric in ["cosine", "inner_product"]

                    # Create index
                    build_time = benchmark.create_ivfflat_index(
                        lists=config["lists"],
                        distance_metric=metric,
                        use_normalized=use_norm,
                    )

                    # Get index size
                    vector_col = "vector_normalized" if use_norm else "vector"
                    index_name = f"idx_ivfflat_{metric}_{vector_col}"
                    memory_mb = benchmark.get_index_size(index_name)

                    # Test different probes
                    for probes in config["probes"]:
                        benchmark.set_ivfflat_probes(probes)
                        benchmark.warmup_cache()

                        query_data = queries_norm if use_norm else queries
                        results = benchmark.benchmark_queries(
                            queries=query_data,
                            distance_metric=metric,
                            use_normalized=use_norm,
                            num_rounds=3,
                            ground_truth=np.array(ground_truth),
                        )

                        # Save result
                        result = BenchmarkResult(
                            config=IndexConfig(
                                index_type="ivfflat",
                                distance_metric=metric,
                                lists=config["lists"],
                                probes=probes,
                            ),
                            build_time_seconds=build_time,
                            memory_mb=memory_mb,
                            query_latencies_ms=results["latencies_ms"],
                            p50_ms=results["p50_ms"],
                            p95_ms=results["p95_ms"],
                            p99_ms=results["p99_ms"],
                            recall_at_10=results["recall_at_10"],
                            queries_per_second=results["qps"],
                            timestamp=datetime.now().isoformat(),
                        )
                        benchmark.save_result(result)

            elif config["type"] == "hnsw":
                for metric in config["metrics"]:
                    use_norm = metric in ["cosine", "inner_product"]

                    # Create index
                    build_time = benchmark.create_hnsw_index(
                        m=config["m"],
                        ef_construction=config["ef_construction"],
                        distance_metric=metric,
                        use_normalized=use_norm,
                    )

                    # Get index size
                    vector_col = "vector_normalized" if use_norm else "vector"
                    index_name = f"idx_hnsw_{metric}_{vector_col}"
                    memory_mb = benchmark.get_index_size(index_name)

                    # Test different ef_search
                    for ef_search in config["ef_search"]:
                        benchmark.set_hnsw_ef_search(ef_search)
                        benchmark.warmup_cache()

                        query_data = queries_norm if use_norm else queries
                        results = benchmark.benchmark_queries(
                            queries=query_data,
                            distance_metric=metric,
                            use_normalized=use_norm,
                            num_rounds=3,
                            ground_truth=np.array(ground_truth),
                        )

                        # Save result
                        result = BenchmarkResult(
                            config=IndexConfig(
                                index_type="hnsw",
                                distance_metric=metric,
                                m=config["m"],
                                ef_construction=config["ef_construction"],
                                ef_search=ef_search,
                            ),
                            build_time_seconds=build_time,
                            memory_mb=memory_mb,
                            query_latencies_ms=results["latencies_ms"],
                            p50_ms=results["p50_ms"],
                            p95_ms=results["p95_ms"],
                            p99_ms=results["p99_ms"],
                            recall_at_10=results["recall_at_10"],
                            queries_per_second=results["qps"],
                            timestamp=datetime.now().isoformat(),
                        )
                        benchmark.save_result(result)

        # Generate report
        benchmark.generate_report()

        # Final stats
        print("\n" + "-" * 80)
        print("Final Database Statistics:")
        final_stats = benchmark.get_database_stats()
        for key, value in final_stats.items():
            print(f"  {key}: {value}")
        print("-" * 80)

    finally:
        benchmark.close()

    print("\n✓ Comprehensive benchmark completed!")


if __name__ == "__main__":
    # Example usage
    print("pgvector Comprehensive Benchmarking System")
    print("\nBefore running, ensure:")
    print("1. PostgreSQL is running with pgvector extension installed")
    print("2. Database credentials are set in .env file or environment variables")
    print("3. Sufficient disk space for indexes")
    print("\nStarting benchmark in 3 seconds...")
    time.sleep(3)

    run_comprehensive_benchmark()

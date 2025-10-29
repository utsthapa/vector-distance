import os
import time

import numpy as np

# Load or generate embeddings
if not os.path.exists("embeddings_1m.npy"):
    np.random.seed(42)
    centers = np.random.randn(100, 768).astype(np.float32)
    embeddings = (
        centers[np.random.randint(0, 100, 1_000_000)]
        + np.random.randn(1_000_000, 768).astype(np.float32) * 0.3
    )
    queries = embeddings[:100]
    np.save("embeddings_1m.npy", embeddings)
    np.save("queries.npy", queries)
else:
    embeddings = np.load("embeddings_1m.npy")
    queries = np.load("queries.npy")

# Create normalized versions
embeddings_norm = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
queries_norm = queries / np.linalg.norm(queries, axis=1, keepdims=True)


# Distance functions
def euclidean(q, e):
    return np.sqrt(
        np.sum(q**2, axis=1, keepdims=True) - 2 * q @ e.T + np.sum(e**2, axis=1)
    )


def cosine(q, e):
    return (
        1
        - (q / np.linalg.norm(q, axis=1, keepdims=True))
        @ (e / np.linalg.norm(e, axis=1, keepdims=True)).T
    )


def inner_product(q, e):
    return -q @ e.T


# Test subset
test_embeddings = embeddings[:50000]
test_embeddings_norm = embeddings_norm[:50000]
test_queries = queries[:20]
test_queries_norm = queries_norm[:20]

# Calculate all distances
print("Original vectors:")
euclidean_orig = euclidean(test_queries, test_embeddings)
cosine_orig = cosine(test_queries, test_embeddings)
inner_product_orig = inner_product(test_queries, test_embeddings)

print("Normalized vectors:")
euclidean_norm = euclidean(test_queries_norm, test_embeddings_norm)
cosine_norm = cosine(test_queries_norm, test_embeddings_norm)
inner_product_norm = inner_product(test_queries_norm, test_embeddings_norm)

# Get top-10s
top10_euclidean_orig = np.argsort(euclidean_orig, axis=1)[:, :10]
top10_cosine_orig = np.argsort(cosine_orig, axis=1)[:, :10]
top10_inner_product_orig = np.argsort(inner_product_orig, axis=1)[:, :10]

top10_euclidean_norm = np.argsort(euclidean_norm, axis=1)[:, :10]
top10_cosine_norm = np.argsort(cosine_norm, axis=1)[:, :10]
top10_inner_product_norm = np.argsort(inner_product_norm, axis=1)[:, :10]

# Calculate overlaps
euclidean_before_after = [
    len(set(o) & set(n)) for o, n in zip(top10_euclidean_orig, top10_euclidean_norm)
]
cosine_before_after = [
    len(set(o) & set(n)) for o, n in zip(top10_cosine_orig, top10_cosine_norm)
]
inner_product_before_after = [
    len(set(o) & set(n))
    for o, n in zip(top10_inner_product_orig, top10_inner_product_norm)
]

cosine_vs_inner_product_norm = [
    len(set(c) & set(i)) for c, i in zip(top10_cosine_norm, top10_inner_product_norm)
]
euclidean_vs_cosine_norm = [
    len(set(l) & set(c)) for l, c in zip(top10_euclidean_norm, top10_cosine_norm)
]

# Timing
times = {}
for i in range(3):  # 3 runs for average
    t = time.time()
    _ = euclidean(test_queries, test_embeddings)
    times.setdefault("euclidean_orig", []).append(time.time() - t)
    t = time.time()
    _ = cosine(test_queries, test_embeddings)
    times.setdefault("cosine_orig", []).append(time.time() - t)
    t = time.time()
    _ = inner_product(test_queries, test_embeddings)
    times.setdefault("inner_product_orig", []).append(time.time() - t)
    t = time.time()
    _ = euclidean(test_queries_norm, test_embeddings_norm)
    times.setdefault("euclidean_norm", []).append(time.time() - t)
    t = time.time()
    _ = cosine(test_queries_norm, test_embeddings_norm)
    times.setdefault("cosine_norm", []).append(time.time() - t)
    t = time.time()
    _ = inner_product(test_queries_norm, test_embeddings_norm)
    times.setdefault("inner_product_norm", []).append(time.time() - t)

# Print results
print(
    f"\nEuclidean original vs normalized overlap: {np.mean(euclidean_before_after):.1f}/10"
)
print(f"Cosine original vs normalized overlap: {np.mean(cosine_before_after):.1f}/10")
print(
    f"Inner product original vs normalized overlap: {np.mean(inner_product_before_after):.1f}/10"
)

print(f"\nOn normalized vectors:")
print(
    f"Cosine vs Inner product overlap: {np.mean(cosine_vs_inner_product_norm):.1f}/10"
)
print(f"Euclidean vs Cosine overlap: {np.mean(euclidean_vs_cosine_norm):.1f}/10")

print(f"\nTiming (ms):")
for k, v in times.items():
    print(f"{k}: {np.mean(v)*1000:.1f}")

# Save everything
np.savez(
    "normalization_results.npz",
    euclidean_orig=euclidean_orig,
    cosine_orig=cosine_orig,
    inner_product_orig=inner_product_orig,
    euclidean_norm=euclidean_norm,
    cosine_norm=cosine_norm,
    inner_product_norm=inner_product_norm,
    top10_euclidean_orig=top10_euclidean_orig,
    top10_cosine_orig=top10_cosine_orig,
    top10_inner_product_orig=top10_inner_product_orig,
    top10_euclidean_norm=top10_euclidean_norm,
    top10_cosine_norm=top10_cosine_norm,
    top10_inner_product_norm=top10_inner_product_norm,
)

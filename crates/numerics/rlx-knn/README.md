# rlx-knn

Nearest-neighbour search for RLX, ported from
[rinnd](https://github.com/eugenehp/rinnd) and PyNNDescent. Its only
dependency is Rayon.

| module | what |
|---|---|
| `distance` | NEON / AVX2+FMA kernels: one pair, one query × four rows, a 2×4 register tile, `f32 × u8` codes |
| `exact` | exact k-NN with distance and top-k fused (no distance matrix); `exact_knn_gemm` takes dot products from a caller's BLAS and rescores exactly |
| `nndescent` | RP-forest seeded NN-Descent, parallel and deterministic for any thread count |
| `graph` | k-NN graphs, diversified search graphs, reverse Cuthill–McKee order |
| `search` | best-first graph search (reusable workspace, batched distances, prefetch, `ε` stop) and `SearchIndex` |
| `quant` | per-feature 8-bit codes, scored asymmetrically and reranked exactly |

```rust
use rlx_knn::{IndexParams, Metric, NnDescentParams, SearchIndex, Workspace, nn_descent};

let graph = nn_descent(&data, dim, Metric::Euclidean, &NnDescentParams::new(15));
let index = SearchIndex::build(&data, dim, Metric::Euclidean, &IndexParams::default());
let mut ws = Workspace::default();
let hits = index.search(&query, 10, 32, 0.1, &mut ws); // (row, distance), nearest first
```

`rlx-runtime`'s HNSW and `rlx-umap`'s fit k-NN are built on it.

## Measurements

Apple M4 Pro (14 threads), Gaussian mixture of 1024 overlapping centres
(`cargo run --release -p rlx-knn --example knn_bench -- <n> <dim>`):

| | 20k × 64 | 100k × 128 | MNIST 60k × 784¹ |
|---|---|---|---|
| exact 15-NN graph, fused | 0.27 s (matrix + top-k: 1.14 s, 1.5 GB) | 12.6 s | 25.9 s |
| exact, `exact_knn_gemm` on Accelerate | 0.21 s | — | 13.4 s (identical result) |
| NN-Descent, k = 15 | 0.16 s, recall 0.862 (rinnd: 0.18 s, 0.845) | 1.5 s, recall 0.991 | 1.2 s, recall 0.993 |
| search, ef = 64, 1 thread | 0.947 at 30k QPS | 0.999 at 21k QPS | 0.991 at 10k QPS |
| search, ef = 10, ε = 0.1 | 0.908 at 74k QPS | 0.988 at 40k QPS | 0.952 at 23k QPS |

¹ Measured with the machine under unrelated load.

The 8-bit codes speed up low-`ef` searches at 128 dimensions (89k vs 57k QPS
at `ef = 10`) and are roughly neutral at 64.

Reducing maximum inner product search to euclidean search (augmenting every
point to a common norm) was tried in the HNSW and dropped: recall@10 at
`ef = 64` fell from 0.986 to 0.786. `Metric::InnerProduct` builds graphs on
inner products directly.
## License

MIT OR Apache-2.0.

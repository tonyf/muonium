# Muonium versus TorchTitan DistMuon

Measured on **2× NVIDIA H100 80GB HBM3** (`world_size = 2`, PyTorch `2.12.1+cu130`, NCCL). This compares full synthetic optimizer steps, including momentum, orthogonalization, redistribution, and parameter writes. It does not measure model training throughput or convergence.

## Results

On **2× H100 80GB HBM3**, Muonium beats TorchTitan `DistMuon` (default cuBLAS and `--triton` kernels) across all three workloads — **1.18×** on small dense (vs. `all` bucket), **1.04×** on large dense (vs. `DistMuon Triton` `layer`), and **1.16×** on stacked experts — at higher peak step scratch memory on large dense (`864` vs. `392 MiB`) and experts (`1280` vs. `144 MiB`) due to cross-layer batching (`18.0` vs. `24.5–32.5 MiB` on small dense).

| Workload | DistMuon default, best bucket (ms) | DistMuon Triton, best bucket (ms) | Muonium NS (ms) | Muonium PE (ms) | vs. best DistMuon |
| --- | ---: | ---: | ---: | ---: | ---: |
| Small dense, 12.6M parameters | 4.536 (`all`) | 5.048 (`all`) | **3.830** | **3.976** | **1.18×** |
| Large dense, 604M parameters | 37.239 (`layer`) | 35.323 (`layer`) | **33.965** | **33.908** | **1.04×** |
| Stacked experts, 268M parameters | 11.899 | 10.947 | **9.416** | **9.407** | **1.16×** |

The primary run used one DistMuon bucket per layer. A separate sensitivity run also tested one bucket containing the entire dense workload:

| Workload | DistMuon layer (ms) | DistMuon all (ms) | DistMuon Triton layer (ms) | DistMuon Triton all (ms) |
| --- | ---: | ---: | ---: | ---: |
| Small dense | 5.560 | 4.536 | 6.066 | 5.048 |
| Large dense | 37.239 | 37.673 | 35.323 | 35.773 |

The headline comparison uses the faster tested DistMuon setting for each workload. This is a two-setting sensitivity check, not an exhaustive bucket search. No extra compiler wrapping or custom kernels were added to DistMuon.

Raw measurements: [primary H100 run](comm_results/distmuon_h100.json) and [bucket sensitivity](comm_results/distmuon_bucket_h100.json). All variants completed all three trials, with 30 measured steps per trial.

### Numerical check

Eighteen update-direction comparisons passed across `distmuon` and `distmuon_triton`: three successive fresh-gradient steps on each of `(64,128)`, `(128,64)`, and `(4,64,128)`. Relative L2 differences between Muonium NS and DistMuon were **2.12–2.41%** (`max_rel_l2 = 0.024103`), and cosine similarity was at least **0.999711**. The benchmark checks the actual parameter deltas, aggregated across both ranks, with gates of relative L2 < 0.10 and cosine > 0.995. These are sanity checks for approximate agreement, not proof of identical updates, full-size numerical parity, or equivalent convergence. Polar Express is not included in the NS parity check.

### What the profiles establish

These are rank-0 counts for one additional untimed step in the primary run:

| Workload | DistMuon all-to-all calls | Muonium NS all-to-all calls | DistMuon matrix operations | Muonium NS matrix operations |
| --- | ---: | ---: | --- | --- |
| Small dense | 8 | 8 | 40 `mm` + 80 `addmm` | 40 Triton `gram_nd` kernels + 20 `baddbmm` |
| Large dense | 24 | 8 | 120 `mm` + 240 `addmm` | 40 Triton `gram_nd` kernels + 20 `baddbmm` |
| Stacked experts | 0 | 0 | 40 `bmm` + 80 `baddbmm` | 10 Triton `gram_nd` kernels + 5 `baddbmm` |

Muonium batches same-shaped parameters into larger matrix batches. Its 2D path
casts the stacked input to BF16 before redistribution, whereas DistMuon's packed
transport uses the FP32 parameter-storage dtype in this benchmark. DistMuon
pipelines transfers and computation across buckets. Both operate locally when
the 3D expert dimension already distributes whole matrices. In particular, our
collective-free fast path does **not** apply to ordinary row-sharded 2D weights.

The small-case gain is consistent with batching reducing launch/dispatch costs.
However, fewer calls and lower transport precision do not establish faster
execution at larger sizes: the expert case has no communication and DistMuon
still wins. These counts are not a component-level attribution of the timing gap.

## Revisions and hardware

- Muonium: `e6e7adc` (`e6e7adc815adabef8abf5d3c6e223ee26a13cfa0`) plus working-tree `torch.compile`-friendliness improvements.
- TorchTitan: `97230c20a4c69f225df654ad7ddbad4e624eff7f`.
- Two NVIDIA H100 80GB HBM3 GPUs (`world_size = 2`), PyTorch `2.12.1+cu130`, NCCL, `TORCHINDUCTOR_COMPILE_THREADS=4`.

The upstream `flex_shard` package is loaded directly from the pinned checkout,
without modifying its implementation. This avoids importing unrelated TorchTitan
training dependencies (the regular package import requires `spmd_types`, which is
not installed in this environment). This is a benchmark of the actual optimizer
and redistribution code, not a reimplementation.

## Matched configuration

All parameters and gradients are FP32 DTensors stored as `Shard(0)` over both
GPUs. Both optimizers have FP32 momentum, learning rate 0.01, momentum 0.95,
Nesterov enabled, original aspect-ratio learning-rate scaling, and five BF16
Newton–Schulz iterations. Muonium uses its compiled foreach driver and Triton
Gram kernel; DistMuon uses its upstream implementation without added compilation.

Our default Polar Express strategy is also timed separately. It has a different
coefficient schedule and is not a numerically matched Newton–Schulz result.

Weight decay is disabled to avoid different decay semantics: Muonium applies
its aspect-ratio learning-rate multiplier to decay, whereas DistMuon applies
decay with the base learning rate. Muonium also defaults to cautious decay.
The momentum recurrences differ by a positive scalar that normalization cancels
in exact arithmetic. BF16 rounding, normalization epsilon treatment, and the
different GEMM schedules prevent bitwise equivalence.

For dense 2D weights, DistMuon uses `Owned()` compute layouts with one bucket per
synthetic layer. For native 3D expert weights, it uses `Shard(0)` compute layouts,
so complete matrices stay local. Muonium uses its corresponding general 2D
redistribution path and local 3D fast path.

In this benchmark, Muonium parameters are grouped by shape via its public parameter-group API (`muonium_groups='shape'`). DistMuon accepts a single mixed group and buckets parameters by layer or globally via `bucket_configs`.

## Workloads and measurement

| Workload | Global parameters | Layout |
| --- | ---: | --- |
| Small dense | 12,582,912 | 4 layers × `(512,1536)`, `(512,512)`, `(512,2048)`, `(2048,512)` |
| Large dense | 603,979,776 | 12 layers × `(2048,6144)`, `(2048,2048)`, `(2048,8192)`, `(8192,2048)` |
| Stacked experts | 268,435,456 | 8 tensors of `(16,2048,1024)`, eight complete matrices per tensor per rank |

Ten warmup steps precede measurements for each variant. Each variant gets three
trials of 30 steps; variant order rotates each trial. Gradient refills, barriers,
and compilation are outside timing. Each measured step uses host wall time through
`torch.cuda.synchronize()`, including Python dispatch and all CUDA streams. Each
sample takes the maximum time across ranks. The reported value is the median of
the three trial medians. These are trials within one process launch, not independent
hardware replicates. Dynamo's recompile limit is raised to 64 to accommodate the
validation and algorithm specializations without silently falling back to eager.

An additional untimed optimizer step is profiled after measurements. The raw JSON
contains every timing sample, per-trial medians, validation metrics, and selected
rank-0 profile event counts. `peak_step_extra_mib` only measures allocations above
the already initialized state/buffers; it is not total optimizer memory and should
not be interpreted as a total-memory comparison.

## Reproduce

```bash
modal run benchmark/modal_bench.py --suites distmuon
```

Or on any local 2-GPU machine:

```bash
git clone https://github.com/pytorch/torchtitan.git /tmp/torchtitan-distmuon
git -C /tmp/torchtitan-distmuon checkout 97230c20a4c69f225df654ad7ddbad4e624eff7f
.venv/bin/torchrun --standalone --nproc-per-node=2 benchmark/bench_distmuon.py \
  --torchtitan /tmp/torchtitan-distmuon \
  --output benchmark/comm_results/distmuon_h100.json --profile
```

To test mixed-shape grouping explicitly:

```bash
.venv/bin/torchrun --standalone --nproc-per-node=2 benchmark/bench_distmuon.py \
  --torchtitan /tmp/torchtitan-distmuon \
  --output /tmp/distmuon-mixed.json --cases small --variants muonium_ns \
  --skip-validation --muonium-groups mixed --warmup 2 --reps 3 --trials 1
```

The PR's published 93.12 → 92.54 ms GPU span used four AMD MI250s and a Kimi
FSDP+EP workload. Its reported 0.6% reduction is not a cross-implementation
speedup and cannot be compared directly with this hardware or these workloads.

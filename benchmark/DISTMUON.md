# Muonium versus TorchTitan DistMuon

Measured September 8, 2026. This compares full synthetic optimizer steps, including
momentum, orthogonalization, redistribution, and parameter writes. It does not
measure model training throughput or convergence.

## Results

Muonium is about **1.6× faster on the small dense workload**, essentially tied
on large dense weights, and about **8% slower on stacked experts** when matching
the Newton–Schulz algorithm. There is no general performance win over DistMuon.

| Workload | DistMuon, best tested bucket (ms) | Muonium Newton–Schulz (ms) | Muonium default Polar Express (ms) | DistMuon / Muonium NS |
| --- | ---: | ---: | ---: | ---: |
| Small dense, 12.6M parameters | 5.382 | 3.379 | 3.495 | 1.59× |
| Large dense, 604M parameters | 95.813 | 96.471 | 96.436 | 0.99× |
| Stacked experts, 268M parameters | 21.797 | 23.549 | 23.521 | 0.93× |

The primary run used one DistMuon bucket per layer. A separate sensitivity run
also tested one bucket containing the entire dense workload:

| Workload | One bucket per layer (ms) | One bucket for all weights (ms) |
| --- | ---: | ---: |
| Small dense | 6.381 | 5.382 |
| Large dense | 95.813 | 129.251 |

The headline comparison uses the faster tested DistMuon setting for each workload.
This is a two-setting sensitivity check, not an exhaustive bucket search. The
large bucket reduces collectives but removes inter-bucket pipelining; the result
shows that simply minimizing collective count is insufficient. No extra compiler
wrapping or custom kernels were added to DistMuon.

Raw measurements: [primary run](distmuon_results.json) and
[bucket sensitivity](distmuon_bucket_results.json). All variants completed all
three trials, with 30 measured steps per trial, without eager-fallback warnings.

### Numerical check

Nine update-direction comparisons passed: three successive fresh-gradient steps
on each of `(64,128)`, `(128,64)`, and `(4,64,128)`. Relative L2 differences between
Muonium NS and DistMuon were **2.40–2.69%**, and cosine similarity was at least
**0.999638**. The benchmark checks the actual parameter deltas, aggregated across
both ranks, with gates of relative L2 < 0.10 and cosine > 0.995. These are sanity
checks for approximate agreement, not proof of identical updates, full-size
numerical parity, or equivalent convergence. Polar Express is not included in
the NS parity check.

### What the profiles establish

These are rank-0 counts for one additional untimed step in the primary run:

| Workload | DistMuon all-to-all calls | Muonium NS all-to-all calls | DistMuon matrix operations | Muonium NS matrix operations |
| --- | ---: | ---: | --- | --- |
| Small dense | 8 | 8 | 40 `mm` + 80 `addmm` | 40 Triton Gram kernels + 20 `bmm` |
| Large dense | 24 | 8 | 120 `mm` + 240 `addmm` | 40 Triton Gram kernels + 20 `bmm` |
| Stacked experts | 0 | 0 | 40 `bmm` + 80 `baddbmm` | 10 Triton Gram kernels + 5 `bmm` |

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

- Muonium: `6fea40a` (working tree optimizer source unchanged).
- TorchTitan: `10cc9ffbb93b99318dd33c4e618d9ac67441c2c3`, the merge commit of
  [PR #4250](https://github.com/pytorch/torchtitan/pull/4250).
- Two NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition GPUs, 96 GB each,
  300 W power limits, PCIe Gen4 x16; `nvidia-smi topo -m` reports `NODE`, no NVLink.
- AMD Ryzen Threadripper PRO 5975WX; one PyTorch CPU thread per worker.
- PyTorch `2.12.1+cu130`, NCCL, NVIDIA driver `580.95.05`.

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

**Configuration limitation found during benchmarking:** a single Muonium group
containing the four differently shaped DTensor matrix types fails during Dynamo
compilation with `Cannot construct ConstantVariable ... torch.SymInt`, reached
through `get_dtensor_metadata(...): tensor.stride()`. This reproduced in a fresh
process without the correctness checks. The benchmark explicitly groups Muonium
parameters by shape using its public parameter-group API; this runs successfully
without changing optimizer source. The reported performance requires that
configuration on this PyTorch version. DistMuon accepts its single mixed group.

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
git clone https://github.com/pytorch/torchtitan.git /tmp/torchtitan-distmuon-4250
git -C /tmp/torchtitan-distmuon-4250 checkout 10cc9ffbb93b99318dd33c4e618d9ac67441c2c3
.venv/bin/torchrun --standalone --nproc-per-node=2 benchmark/bench_distmuon.py \
  --torchtitan /tmp/torchtitan-distmuon-4250 \
  --output benchmark/distmuon_results.json --profile
```

To reproduce the mixed-group compilation failure:

```bash
.venv/bin/torchrun --standalone --nproc-per-node=2 benchmark/bench_distmuon.py \
  --torchtitan /tmp/torchtitan-distmuon-4250 \
  --output /tmp/distmuon-mixed.json --cases small --variants muonium_ns \
  --skip-validation --muonium-groups mixed --warmup 2 --reps 3 --trials 1
```

The PR's published 93.12 → 92.54 ms GPU span used four AMD MI250s and a Kimi
FSDP+EP workload. Its reported 0.6% reduction is not a cross-implementation
speedup and cannot be compared directly with this hardware or these workloads.

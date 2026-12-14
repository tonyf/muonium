# Benchmark results

Regenerate with `uv run python benchmark/run.py`.

- **Device:** 2x NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition
- **CUDA:** 13.0
- **PyTorch:** 2.12.1+cu130
- **Python:** 3.12.9
- **Platform:** Linux-6.8.0-149-generic-x86_64-with-glibc2.35
- **Commit:** e6e7adc

## Triton kernels

### Gram kernel (`gram` vs `x @ x.mT`)

| shape | dtype | torch (ms) | triton (ms) | speedup |
| --- | --- | --- | --- | --- |
| (32, 2048, 1024) | bfloat16 | 3.9512 | 0.6994 | 5.65x |
| (32, 1024, 1024) | bfloat16 | 0.3031 | 0.1885 | 1.61x |
| (2048, 2048) | bfloat16 | 0.0778 | 0.0450 | 1.73x |
| (32, 2048, 4096) | bfloat16 | 17.9549 | 9.5785 | 1.87x |
| (32, 2048, 1024) | float32 | 8.6857 | 1.7910 | 4.85x |
| (32, 1024, 1024) | float32 | 0.6042 | 0.3995 | 1.51x |
| (2048, 2048) | float32 | 0.1672 | 0.0878 | 1.90x |
| (32, 2048, 4096) | float32 | 30.2946 | 21.9428 | 1.38x |

### Orthogonalization loops (5 steps, bf16; eager vs compiled torch vs triton)

| strategy | shape | eager-torch (ms) | compiled-torch (ms) | triton (ms) | triton vs compiled |
| --- | --- | --- | --- | --- | --- |
| newton_schulz | (32, 2048, 1024) | 42.5021 | 35.7141 | 32.6534 | 1.09x |
| newton_schulz | (32, 1024, 1024) | 24.2746 | 21.7467 | 15.9759 | 1.36x |
| newton_schulz | (16, 4096, 1024) | 16.9930 | 16.7878 | 14.6004 | 1.15x |
| polar_express | (32, 2048, 1024) | 30.2238 | 24.0077 | 25.0492 | 0.96x |
| polar_express | (32, 1024, 1024) | 22.5367 | 24.7202 | 17.4593 | 1.42x |
| polar_express | (16, 4096, 1024) | 35.4394 | 33.5186 | 34.5172 | 0.97x |

## Single-device optimizers

Device: **cuda**. Workload: 48 weight matrices (shapes [(2048, 2048), (2048, 6144), (2048, 8192), (8192, 2048)]). Timing a full `optimizer.step()`; speedup vs the naive reference. Newton-Schulz variants verified against naive: Muon (ns), Muon-foreach (ns).

| optimizer | step (ms) | speedup |
| --- | --- | --- |
| naive (ns) | 281.3776 | 1.00x (ref) |
| Muon (ns) | 251.2297 | 1.12x |
| Muon (pe) | 596.8953 | 0.47x |
| Muon-foreach (ns) | 484.2988 | 0.58x |
| Muon-foreach (pe) | 620.4693 | 0.45x |

_`MuonLP` (4/8-bit/fp8 states) is omitted: it optimizes optimizer-state memory, not step time, and its quantized buffers don't support the in-place update path (see `tests/optim/test_optim_lp.py`)._

## Distributed orthogonalization

Backend **nccl** on **cuda**, world_size **2**, 5 steps. Workload: 8 × (16, 2048, 1024) buffers sharded on dim 0. Same tensors for all paths; speedup vs the single-device replicated baseline. The FSDP fast path orthogonalizes each rank's local shard with no collectives (~1.5× the single-device baseline by splitting the batch across ranks) and is **1.8× faster than the general path**, which pays for the redistribute all-gather/scatter. The general path's collective time is noisy run-to-run; the fast path is stable.

| path | per-call (ms) | speedup |
| --- | --- | --- |
| single-device (replicated, no collectives) | 82.9500 | 1.00x (ref) |
| FSDP fast path (foreach_zeropower_3d_fsdp) | 54.0693 | 1.53x |
| general path (foreach_zeropower + redistribute) | 98.3245 | 0.84x |

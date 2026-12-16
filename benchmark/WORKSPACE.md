# Muon foreach workspace

Automatic batching uses global shape and placement information so all ranks choose the same chunk sizes, including uneven shards. With the default `batch_size=None`, it applies to multi-rank DTensors. Set `batch_size="auto"` to include single-device groups, or pass a positive `max_workspace_bytes` to set a target and enable chunking on either. An explicit integer `batch_size` takes priority.

For chunk sizing, the planner estimates three BF16 matrices and two square Gram buffers per matrix on the busiest compute rank. It takes the larger of that estimate and twice the local BF16 staging size. The existing 256 MiB staging target still applies. The default workspace targets are 128 MiB for local work and normally 192 MiB per communicating batch.

For scheduling, rotating owners compute on disjoint ranks. A packed wave therefore costs the **largest compute allocation plus the sum of all staging allocations**. Each communicating batch stages twice its largest local BF16 shard size times the tensor count. Local batches have zero communication staging. During overlap, the previous reverse and next forward contribute only their staging to the current wave's peak. Two transfers can overlap even when the earlier reverse must finish before the next computation.

The default pipeline window starts at 576 MiB and grows to accommodate the largest wave peak plus twice the largest wave staging size. For example, on eight ranks the four single-matrix `1T` dense groups can share one wave with a 1,792 MiB compute maximum and 320 MiB of combined staging. Its estimated peak is 2,112 MiB. An explicit `max_workspace_bytes` never grows. The scheduler splits packed waves and drains transfers to respect that budget.

These are planning estimates. One tensor is the minimum chunk. A single oversized tensor, a fixed integer batch size, allocator overhead, communication padding and algorithm-specific temporaries can push measured allocation above the estimate. A small target can reduce overlap.

A metadata-only check used [the scale harness](bench_scale.py) with eight FSDP ranks, FP32 parameters, 80 GiB per rank and its default 35% layer-sizing fraction. With the previous accounting, the one-layer `1T` case planned four communication waves and the 40-layer `10B_dense` case planned 55. The revised planner groups the same batches into one and 20 communication waves respectively. These counts describe scheduling only. The number of collectives per batch is unchanged.

On eligible CUDA tensors Muon and MuonC write momentum updates directly into one packed BF16 allocation, one kernel launch per tensor. The state update retains its original dtype and the Nesterov calculation uses the unrounded FP32 intermediate. Aligned tall matrices can be stored transposed when no redistribution is required. The distributed pipeline packs in its prepare phase, including when that phase is compiled. Plain eager foreach also packs. The [FP16 strategies](PRECISION.md) bypass BF16 packing for local work, including DTensor waves without communication. Split weights, unsupported layouts and monolithic compiled foreach retain the existing path. In the single-device compiled Polar Express expert benchmark, forcing an earlier BF16 store changed sampled updates by 5.5–6.4% relative L2. Retaining the original compiled path restored zero sampled difference across three steps.

## Local measurements

Two RTX PRO 6000 Blackwell Max-Q GPUs, PyTorch 2.12.1+cu130, NCCL, FP32 parameters sharded on dimension 0, five Newton–Schulz steps. Times cover synchronized optimizer steps, excluding gradient preparation. Scratch is the maximum increase in PyTorch allocated memory over the pre-step level on either rank, excluding warmup. Each comparison used five warmups and six alternating trials of ten steps. Times are medians of trial medians of the slower rank per step.

| Workload | Prior Muonium ms | Packed + auto ms | Prior MiB | Packed + auto MiB |
| --- | ---: | ---: | ---: | ---: |
| Small dense | 8.359 | 7.711 | 26 | 26 |
| Large dense | 73.145 | 60.355 | 1,248 | 368 |
| Stacked experts | 20.572 | 16.676 | 1,024 | 128 |

The baseline was a copy of the working tree immediately before packing and workspace changes, including earlier uncommitted kernel work. The runs used separate warmed workers and fresh seeded gradients per step. On both ranks, up to 8,192 evenly spaced values per parameter, momentum buffer and gradient matched exactly after each of the first three steps. This check samples the full workloads. Kernel tests compare entire packed tensors and states.

## Direct comparison with TorchTitan

With the final **128 MiB local default**, a separate per-layer expert rerun measured **16.61 ms and 128 MiB for Muonium versus 21.14 ms and 144 MiB for DistMuon** (1.27× speedup). Both fresh and repeated gradients favored the smaller expert chunks. Changing the local default leaves the communicating dense plan unchanged.

The original bucket comparison below used a 256 MiB local target before the expert sweep. It restores the same gradients before every timed step and uses one group per shape in Muonium. The table shows Muonium / DistMuon within each run. The single-bucket column changes only the DistMuon configuration. The [trial medians](comm_results/workspace_sm120.json) include both comparisons and the workspace sweep.

| Workload | Per-layer ms | Per-layer MiB | Single bucket ms | Single bucket MiB |
| --- | ---: | ---: | ---: | ---: |
| Small dense | 7.79 / 8.09 | 24 / 26.5 | 14.47 / 10.72 | 24 / 32.5 |
| Large dense | 61.44 / 75.44 | 368 / 392 | 61.34 / 97.28 | 368 / 1,288 |
| Stacked experts | 18.85 / 21.36 | 256 / 144 | 18.99 / 21.13 | 256 / 144 |

The machine was shared and host load varied. A separate small-only repeat with one bucket also favored DistMuon (9.27 / 6.84 ms). For experts, an interleaved per-layer run measured **17.28 ms and 128 MiB** at `max_workspace_bytes=128 * 2**20`, **18.87 ms and 256 MiB** at 256 MiB, and **21.05 ms and 144 MiB** for DistMuon. The 128 MiB local default leaves the 576 MiB communicating window intact. Explicitly setting a 128 MiB global target can serialize dense communication.

Across three small validation shapes and three steps each, the maximum relative L2 difference in update direction against DistMuon was 0.02411 or less, with minimum cosine similarity 0.99971. This measures synthetic optimizer steps on SM120. The earlier [H100 numbers](DISTMUON.md) predate this change and use a different TorchTitan revision.

## Reproduction

Run from the repository root with a TorchTitan checkout containing `torchtitan/distributed/flex_shard`. For a single DistMuon bucket, replace `layer` with `all`. The comparison below uses the default DistMuon backend in TorchTitan `c0ac68beaa22070467f52c60304b48cdd0cd69da`.

```bash
.venv/bin/torchrun --standalone --nproc-per-node=2 -m benchmark.bench_distmuon \
  --torchtitan ../torchtitan --variants distmuon muonium_ns --bucket-mode layer \
  --cases experts dense small --warmup 5 --trials 6 --reps 10 --profile \
  --output /tmp/distmuon-local.json

.venv/bin/torchrun --standalone --nproc-per-node=2 -m benchmark.bench_distmuon \
  --skip-validation --variants muonium_ns --cases experts \
  --workspace-mib 128 256 512 --output /tmp/workspace.json
```

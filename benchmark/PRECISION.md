# Experimental FP16 Polar Express and restarted Gram iteration

Pass either strategy to Muon or to `zeropower`. BF16 remains the default for Muon.

```python
optimizer = Muon(params, foreach=True, orthogonalization_strategy="polar_express_fp16")
optimizer = Muon(params, foreach=True, orthogonalization_strategy="gram_restart_fp16")
```

Both options normalize the supplied directions in FP32 before the FP16 iteration. Eager and compiled local foreach updates preserve FP32 momentum directions through normalization, including DTensor waves without communication. Communicating waves still transport directions in BF16. The Triton loop reuses two separate square buffers for the Gram matrix and its polynomial. Output directions are FP16. Both options accept 0–5 steps from the built-in Polar Express schedule. Neither supports custom coefficients or uses the BF16 fused parameter epilogue.

The restarted version follows [Dion3 Algorithm 3](https://arxiv.org/pdf/2608.11612) with the existing Muonium 1.02 normalization factor and epsilon clamp. It accumulates a square transform for two iterations, applies it to the rectangular input, forms a fresh Gram matrix, and accumulates three more iterations. It skips the unused last Gram update of each segment. The initial and polynomial Gram products use the existing symmetric dispatcher. Mixed products use full GEMMs with residuals and an explicit symmetry correction before reusing the Gram matrix. This trades rectangular multiplies for square ones and adds launches. Aspect ratio matters.

## Local buffer reuse check

On SM120, reusing the two Gram outputs and shortening the lifetime of the restarted iteration's intermediate reduced eager allocations for a 2×1024×2048 input. Plain FP16 went from 22 to 14 allocations with peak scratch unchanged at 24 MiB. Restarted Gram went from 42 to 31 allocations and peak scratch fell from 48 to 40 MiB. These measurements used the raw `fp16_polar` function after a warmup.

The isolated compiled plain loop held both buffers live and its peak grew from 20 to 24 MiB. The compiled restarted loop stayed at 28 MiB. For a full compiled Muon step on a single FP32 parameter of the same shape, both strategies stayed at 36 MiB. For 2×1024×1024, the full steps stayed at 20 MiB for plain and 24 MiB for restarted Gram. Peak scratch counts PyTorch allocated bytes above the live allocation at entry. Outputs matched the previous loop bitwise in these checks.

## Hopper cold comparison

The [original timing run](FUSION.md) used H200. Fresh H100 80 GB runs compared the same compiled BF16 baseline and experimental CuTeDSL residual and update epilogues on 48 matrices. Each process started with a separate Inductor cache, parameter seed 123 and gradient seed 223. A warm replay reset parameters, momentum and step counters. Captures hook the PyTorch 2.12.1 Inductor Triton launcher and require the large dense Triton Gram path. The plain control skips hooks and replays.

The first differing value was visible at the normalized input to the first Gram product. That bounds the source to the preparation and normalization path. The capture does not distinguish a particular reduction schedule or compiler transformation. The decay-mask reconstruction replays the final residual before applying weight decay, then subtracts the signed difference between the inferred masks times 0.001 times the original parameter. The remaining fraction is a squared norm ratio. A zero-error comparison has no defined fraction.

| Fresh process | Cold update L2 | Warm update L2 | Changed normalized entries | Decay-mask flips | Remaining squared difference |
|---|---:|---:|---:|---:|---:|
| Traced 1 | 2.075% | 0 | 2,173 | 164,209 | 0.086% |
| Plain | 2.203% | 0 | — | — | — |
| Traced 2 | 1.866% | 0 | 1,894 | 132,380 | 0.108% |

All 80 identical-input residual comparisons matched bitwise across the two traces, cold and warm. The last comparison uses a separate residual replay because the actual candidate folds its final product into the parameter write. The exact source of the earlier H200 discrepancy remains unobserved.

## Full optimizer step timings

[Measurements](precision_results.json) use PyTorch 2.12.1+cu130. The single-device comparison uses the [fusion workloads](FUSION.md) and the default compiled Muon baseline with optional GEMM fusion disabled. It measures synchronized wall time around the optimizer step after five warmups, with four rotating trials of eight steps. The table reports the median of trial medians in milliseconds and peak additional allocated memory in MiB, ordered by column.

| GPU | Workload | BF16 PE | FP16 PE | Restarted FP16 | Scratch in the same order |
|---|---|---:|---:|---:|---|
| H100 | Large dense | 56.155 | 69.310 | 54.274 | 1632 / 1536 / 1536 |
| H100 | Small dense | 4.151 | 4.357 | 5.145 | 24 / 24 / 26 |
| H100 | Experts | 9.542 | 12.997 | 11.595 | 1152 / 1152 / 1152 |
| B200 | Large dense | 27.053 | 31.018 | 24.595 | 1536 / 1536 / 1536 |
| B200 | Small dense | 1.775 | 1.526 | 1.888 | 24 / 24 / 26 |
| B200 | Experts | 5.042 | 5.083 | 4.947 | 1152 / 1152 / 1152 |

Restarted Gram beat the large dense baseline in all four trials on each GPU. Small B200 timings varied substantially. The optional fused BF16 path previously measured 24.77 ms on B200 large dense in a different run, too close to claim a win over that path. Momentum matched exactly for the three checked steps in every case. The maximum full update relative L2 per FP16 variant and workload was 6.15–7.59% against BF16 with cautious decay enabled. These are algorithm choices, not bitwise replacements.

## Two-GPU distributed comparison

Two RTX PRO 6000 Blackwell Max-Q GPUs used row-sharded FP32 parameters, five warmups and four rotating trials of twelve steps each. Each step records the slower rank. The comparison uses fixed synthetic gradient shards, no decay and one DistMuon bucket per layer. The benchmark skips its NS-only validation. DistMuon uses Newton-Schulz, Muonium uses Polar Express, and Microsoft Dion3 uses 25% local selection with its own error feedback and neuron normalization. These are optimizer timing comparisons with different update rules.

| Optimizer | Small ms | Small MiB/rank | Large ms | Large MiB/rank |
|---|---:|---:|---:|---:|
| DistMuon | 12.233 | 25 | 76.393 | 392 |
| DistMuon Triton | 12.341 | 25 | 75.121 | 392 |
| Muonium BF16 | 11.516 | 24 | 62.125 | 368 |
| Muonium FP16 | 13.936 | 23 | 63.759 | 352 |
| Muonium restarted FP16 | 14.791 | 23 | 54.816 | 368 |
| Microsoft Dion3 | 11.608 | 23.3 | 23.712 | 1068.1 |

The final run is `dual_compiled` in the results file. Restarted Gram reduced large dense step time by 11.8% against BF16 and 27.0% against DistMuon Triton. Plain FP16 used the least large dense scratch. The preliminary `dual` run preceded compilation of the FP16 iteration in the distributed pipeline and used three trials of eight steps. Small workload timings varied enough across runs to reverse the BF16 versus DistMuon ranking. Avoid generalizing the small-case lead.

## Quality checks

The local SM120 regression check trains a bias-free 128–512–128 GELU network to imitate a frozen teacher for 100 steps. Three seeds share the teacher, initial student, minibatches and held-out data across methods. Mean held-out MSE decreased from 0.078839 to 0.011303 for BF16 PE, 0.011301 for FP16 PE, 0.011298 for restarted Gram and 0.040885 for Dion3. The shared nominal learning rate of 0.003 and decay of 0.01 leave each optimizer's LR scaling, decay semantics and selection intact. No tuning or language-model convergence study was performed.

A CPU stress check with a rank-one 128×512 input (seed 99) illustrates sensitivity to nearly zero singular values. Against five direct FP32 iterations, relative L2 was 2.448 for eager BF16, 0.223 for FP16 PE and 0.220 for restarted Gram. FP16 improves this case but still has appreciable error.

## Reproduction

Use the optional fusion dependencies described in [FUSION.md](FUSION.md). For each cold capture, use a fresh Python process and an empty Inductor cache. Use the pinned [Dion checkout](https://github.com/microsoft/dion/tree/7692479288f928a3d61d1cc58137b4dbe4f71000) on PYTHONPATH for Dion3 and [TorchTitan](https://github.com/pytorch/torchtitan/tree/97230c20a4c69f225df654ad7ddbad4e624eff7f) for DistMuon.

```sh
TORCHINDUCTOR_CACHE_DIR=$(mktemp -d) python -m benchmark.trace_fusion --output /tmp/trace.json
TORCHINDUCTOR_CACHE_DIR=$(mktemp -d) python -m benchmark.trace_fusion --plain --output /tmp/plain.json
python -m benchmark.bench_fusion --case large --variants polar_express_fp16 gram_restart_fp16 --trials 4 --steps 8 --output /tmp/large.json
python -m torch.distributed.run --standalone --nproc-per-node=2 -m benchmark.bench_distmuon --torchtitan "$TORCHTITAN" --output /tmp/dual.json --cases small dense --variants distmuon distmuon_triton muonium_pe muonium_fp16 muonium_restart dion3 --warmup 5 --trials 4 --reps 12 --skip-validation
python -m benchmark.bench_precision_training --dion3 --output /tmp/training.json
```

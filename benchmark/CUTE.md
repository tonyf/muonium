# Gram backend measurements

The five-step Polar Express and Newton–Schulz loops issue two Gram products and one dense update per iteration. The second Gram rounds its FP32 accumulator to the output dtype before applying the FP32 polynomial. The separate `sym_mm_` operator does not run in either loop.

## H100 and B200

[Trial medians, error checks, profiler counts and isolated timings](gram_datacenter.json) come from single-GPU Modal runs with PyTorch 2.12.1+cu130 and CUTLASS DSL 4.9.0. Each pair compares forced Triton with automatic dispatch on the same device. The initial run includes the arithmetic and synchronization fixes. The retest includes the routing changes and runtime pointer alignment checks. Each worker took five warmup steps followed by six trials of twelve steps, alternating first position. Compare within each pair because the host and clocks can change between rentals.

| GPU and Polar Express workload | Initial Triton / auto ms | Retest Triton / auto ms | Retest auto Gram path |
|---|---:|---:|---|
| H100 dense | 3.880 / 4.165 | 2.754 / 2.745 | 40 Triton |
| H100 experts | 9.001 / 12.217 | 8.969 / 8.976 | 10 Triton |
| H100 large dense | 56.306 / 68.701 | 55.975 / 56.023 | 40 Triton |
| B200 dense | 2.931 / 2.985 | 1.286 / 1.239 | 40 Triton |
| B200 experts | 5.043 / 5.068 | 5.038 / 5.094 | 10 CuTe |
| B200 large dense | 28.094 / 29.460 | 28.249 / 27.323 | 40 CuTe |

The H100 expert profile attributed 5.57 ms to CuTe Gram versus 2.36 ms to Triton. The 3.21 ms difference accounted for nearly the whole regression. Default SM90 dispatch now favors Triton for BF16 Gram with 512, 1024, 2048, 4096 or 8192 rows and at least as many columns. This prioritizes compiled optimizer throughput. Small eager batches can behave differently. For example, two 2048-square matrices measured 52 µs through the public CuTe wrapper and 87 µs through eager Triton. Set `MUONIUM_GRAM_BACKEND=cute` to force supported kernels.

On B200 the 512-row BF16 plain product used cuBLAS in the first two runs. The second dense comparison measured 2.753 / 2.934 ms. The dense-only retest uses Triton for both products. It ran with a fresh local compiler cache, one compiler thread and a different host. The lower absolute time does not imply a 2× improvement. The B200 expert run was 1.1% slower than Triton with overlapping trial ranges. The large dense step improved by 3.3% and reduced peak allocation from 8579 to 8483 MiB. These measurements do not establish a general speedup.

On a 148-SM B200 the BF16 selector now uses 256×256 tiles and 2×1 clusters for aligned multiples of 256 from 2048 rows. With two 2048-square matrices this schedules 72 jobs on 74 workers, compared with 20 jobs across two waves of 18 workers with 4×2 clusters. The measured public Gram time fell from 37.9 to 23.6 µs. With twelve 2048×8192 matrices the same change reduced it from 756.6 to 403.9 µs. A tail of up to 128 rows favors 128×128 tiles with 1×1 clusters in this policy, based on the 1032-row case. Other sizes within those ranges are extrapolations. Rubin retains its original selector and has cross-compilation coverage only.

The focused verification compared forced CuTe, Triton and initial auto on the same five BF16 1024×2048 matrices. Both five-step schedules produced zero relative L2 error against Triton on both GPUs. All three sampled FP32 parameter deltas matched in each optimizer comparison. Only the initial runs include five-step comparisons and isolated sweeps. The symmetric-product sweep uses proportional operands. The original 1024-row BF16 reference test passed on both GPUs in both layouts. At batch four, 144 tiles clear the H100 threshold of 132 but fall below the B200 threshold of 148. Separate forced tests on 1032 rows use distinct operands with rounding asymmetry, both right-hand layouts, and exact symmetry checks.

Before the revision below, the additional diagonal pass measured 9–11 µs on small inputs and 67–71 µs for the selected tile on 64×1024×2048 inputs. It averages already rounded entries in FP32, while Triton averages before conversion. The original pass was separate because a diagonal tile can span multiple epilogue subtiles and CTAs. Neither optimizer loop calls it. At 64×1024×2048 the public symmetric product still trails Triton on both GPUs.

## CuTeDSL revision

[Paired measurements](cute_revision.json) compare the source immediately after the routing and numerical fixes above with the revision on one H100 and one B200. The BF16 kernel sweep times compiled executors including any diagonal fixup, excluding wrapper overhead. Each value is the median of six alternating Triton benchmark medians. `before` uses the original kernels, `old_order` adds the new MMA and epilogue logic with the original scheduler, and `after` also replaces the strip scan with a triangular inverse. Both schedulers visit tiles in the same order.

All 12 H100 and 48 B200 shape, operation and configuration combinations matched the previous output exactly and were exactly symmetric. The independent operands in the symmetric-product sweep check the previous triangular convention. The separate forced tests use products that are symmetric in exact arithmetic.

| GPU and operation | Batch × M × K | Tile and cluster | Before µs | Original scheduler µs | Revised µs |
|---|---|---|---:|---:|---:|
| H100 symmetric | 4×1032×512 | 128-1x1 | 21.9 | 17.9 | 17.8 |
| H100 symmetric | 64×1024×2048 | 128-1x1 | 905.3 | 843.1 | 843.1 |
| H100 Gram | 12×2048×8192 | 128-1x1 | 1533.4 | 1528.5 | 1496.7 |
| B200 symmetric | 4×1032×512 | 128-1x1 | 19.5 | 15.4 | 17.4 |
| B200 symmetric | 64×1024×2048 | 256-2x1 | 335.9 | 336.8 | 337.9 |
| B200 symmetric | 12×2048×8192 | 128-2x2 | 766.6 | 837.0 | 840.6 |
| B200 polynomial | 2×2048×2048 | 256-2x1 | 29.5 | 29.6 | 28.0 |
| B200 Gram | 12×2048×8192 | 256-2x1 | 482.1 | 487.7 | 496.7 |

Single-CTA symmetric products stage rounded values in a padded 128×132 shared tile (33 KiB per CTA) and average in FP32. SM100 and SM107 give up one input pipeline stage for that tile. The 256-wide two-CTA path keeps the separate pass because opposite entries can be owned by different CTAs. The 128-2x2 override regressed on large inputs. The faster 256-2x1 configuration remains the B200 BF16 default for the aligned large shapes shown here.

SM100 and SM107 omit MMA instructions for lower and out-of-range subtiles while preserving multicast loads and pipeline synchronization. For a 2048-square product with a 256-4x2 configuration, 36 of 40 scheduled tile products issue MMA. The 256-2x1 configuration already schedules 36, so it has no such savings. The measurements show mixed scheduler effects across shapes.

### Matched Polar Express optimizer steps

Each pair alternated six trials of twelve warmed steps. The table reports medians of trial medians. Negative changes mean less time. The profiler counted Gram launches on a separate step. Both workers used the same launch path and peak allocated memory in each row.

| GPU | Requested backend | Case | Gram launches | Before ms | Revised ms | Time change | Peak MiB |
|---|---|---|---|---:|---:|---:|---:|
| H100 | cute | dense | 40 Triton | 5.683 | 5.450 | -4.10% | 201.0 |
| H100 | cute | experts | 10 CuTe | 11.877 | 11.882 | +0.04% | 2720.5 |
| H100 | cute | large | 40 CuTe | 67.247 | 66.808 | -0.65% | 8483.0 |
| H100 | auto | experts | 10 Triton | 8.947 | 8.915 | -0.36% | 2720.5 |
| H100 | auto | large | 40 Triton | 56.111 | 55.798 | -0.56% | 8579.0 |
| B200 | cute | dense | 40 Triton | 6.224 | 5.851 | -5.99% | 201.0 |
| B200 | cute | experts | 10 CuTe | 5.193 | 5.103 | -1.72% | 2720.5 |
| B200 | cute | large | 40 CuTe | 28.139 | 27.913 | -0.80% | 8483.0 |
| B200 | auto | experts | 10 CuTe | 5.159 | 5.103 | -1.07% | 2720.5 |
| B200 | auto | large | 40 CuTe | 27.987 | 28.177 | +0.68% | 8483.0 |

All three sampled parameter updates matched for every pair. The five-step checks against Triton had zero relative L2 error on both GPUs. The focused tests passed on H100 (34 passed, four unsupported tile cases skipped) and B200 (38 passed). Rubin was cross-compiled only.

The small dense controls used Triton despite the CuTe request. The timing differences there show host and run variability. H100 auto also used Triton for both larger cases. On B200 the two expert comparisons favored the revision with overlapping trial ranges. The large dense comparisons changed direction between runs. These trials support keeping the architecture-specific routing and provide no evidence of reduced optimizer scratch. The peak column includes live tensors and optimizer state. The two-GPU [DistMuon comparison](DISTMUON.md) is a separate experiment.

## SM120

[Trial medians and diagnostic measurements](gram_sm120.json) cover a single RTX PRO 6000 Blackwell Max-Q, PyTorch 2.12.1+cu130 and Triton 3.7.1. The baseline uses the same optimizer and orthogonalization code with only `src/muonium/kernels/gram.py` restored from `e6e7adc`. Both paths use Triton. Each worker takes five warmup steps, then alternates first position with the other worker across trials. Timings cover synchronized public optimizer steps with fresh seeded gradients. Gradient generation, warmup and profiling are excluded.

| Workload | Baseline ms | Current ms | Gram launches per step | Peak MiB |
|---|---:|---:|---:|---:|
| Dense Polar Express | 2.947 | 2.741 | 40 | 201.0 |
| Expert Polar Express | 19.099 | 19.100 | 10 | 2720.5 |
| Large dense Polar Express | 120.299 | 120.028 | 40 | 8579.0 |
| Dense Newton–Schulz | 2.753 | 2.691 | 40 | 201.0 |

Values are medians of eight trial medians, twenty steps each. Launch counts came from one additional profiled step. Peak allocation and sampled parameter deltas matched in both workers. The first three updates sample evenly spaced FP32 coordinates in every parameter. A shorter six-trial Polar Express run measured 2.691 vs 2.683 ms on dense and changes below 0.4% for all three workloads. The observed dense improvement varies with the run.

The host-only registration comparison used a no-op executor with fallback disabled, real CUDA tensors, and eleven rounds of 4,000 calls. The median fell from 21.67 to 8.00 µs per call, or 8.23 µs with additional pointer alignment checks. The diagonal pass test compared the row implementation with the triangular 32×32 subtile implementation using twelve alternating rounds of twenty BF16 CUDA graph launches. These are isolated diagnostics. Neither CuTe GEMMs nor the diagonal pass execute in the SM120 optimizer measurements.

## Running comparisons

To compare a second source root on the same GPU, point `--baseline-src` at its `src` directory. To compare two backends within one tree, use `--baseline-backend triton` and set the candidate with `MUONIUM_GRAM_BACKEND`. Both options can be combined. Profiling requires CUPTI.

```sh
python -m benchmark.bench_kernel_steps --case dense --baseline-src /path/to/base/src --profile-kernels --trials 8 --steps 20 --output /tmp/dense.json
```

The Modal runner rents one GPU per invocation. It uses a container-local compiler cache and defaults to one Inductor compilation thread. The original screens used a mounted cache and four compiler threads. One H100 worker hung on compiler pool shutdown after its expert results were written. Terminating the idle pool let the controller validate the saved results and continue. Use `modal run benchmark/modal_cute.py --gpu b200 --mode screen` for focused parity gates followed by whole-step and isolated measurements. Use `h100` for Hopper. The `verify` and `full` modes include the broader kernel tests. The `bench` mode runs timings only, including sampled update checks. Use `steps` or `kernels` to run just the optimizer trials or the isolated sweep. Results are written to `benchmark/cute_results_<gpu>_<mode>.json`. Review the raw errors even when they pass the 0.015 relative L2 screening cutoff. The cutoff does not establish bitwise equivalence or training quality.

For SM100 and SM107, `MUONIUM_SM100_TILE` accepts the independent tile/cluster overrides `128-1x1`, `128-2x2`, `256-2x1`, and `256-4x2`. The existing `128` and `256` modes leave cluster choice to the selector. The microbenchmarks alternate execution order and report four median samples per configuration. In this sweep executor timing excludes view construction and any separate symmetric diagonal pass. Registered and public timings include any required pass. Wave fill assumes equal-cost macro-tiles. The historical data counts all scheduled MMA work. The revised runner reports that figure as `scheduled_flops` and excludes skipped tile products from `mma_flops`. Both include padding within tiles.

For the revision comparison, set `MUONIUM_CUTE_BASELINE_SRC` to the previous source directory containing `muonium/`. The runner mounts that directory in the container. The isolated sweep assumes the previous kernels need the standalone symmetric pass and share the candidate's executor ABI. Whole-step trials import each tree in its own worker.

```sh
export MUONIUM_CUTE_BASELINE_SRC=/path/to/previous/src
modal run benchmark/modal_cute.py --gpu h100 --mode revision
modal run benchmark/modal_cute.py --gpu b200 --mode revision
```

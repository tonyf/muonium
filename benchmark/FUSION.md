# Muon optimizer fusion

Set the per-group flag before the first compiled step. It defaults to `False`.

```python
from muonium.optim import Muon

optimizer = Muon(
    [{"params": matrices, "algorithm": "muon", "fused_gemm": True}],
    foreach=True,
    orthogonalization_strategy="polar_express",
)
```

The first four dense products write `B @ X + beta * X` directly into a fresh BF16 output. The last product rounds the update to BF16 in registers and applies it to each FP32 parameter with its own adjusted learning rate. Weight decay uses the unadjusted learning rate. The two Gram products per iteration and the initial normalization stay in the compiled graph. This option changes no optimizer state tensors.

## Dispatch

The option applies to compiled local Muon foreach updates with the standard five-step Polar Express schedule. The optimizer groups parameters by shape before selection. Each batch must have one shape, contiguous FP32 tensors on the same CUDA device and two positive matrix dimensions divisible by 128. The flattened matrix count `len(params) * prod(shape[:-2])` must be between 1 and 65,535 inclusive. DTensors, split matrices, custom schedules, eager execution and other algorithms keep their existing implementations.

| GPU | Shorter matrix side | Epilogue |
|---|---|---|
| SM120 | All eligible sizes | Triton |
| SM90, SM100 | Up to 512 | Triton |
| SM90 | 1,024 or more, 2D parameters | Original cuBLAS |
| SM90, SM100 | Other eligible sizes above 512, including stacked experts | CuTeDSL when available |

CuTeDSL requires active cautious weight decay, the `fusion-cu13` extra and automatic or CuTe Gram selection. It uses Quack 0.6.5 with its default GEMM configurations. If any requirement is missing, including when `MUONIUM_GRAM_BACKEND=triton`, those cases retain the original dense GEMMs. The Triton epilogues do not require Quack. Other architectures keep the original path.

For example, a group of 32 matrices of shape 4096×14336 qualifies for Triton on SM120 and, with those prerequisites, CuTeDSL on SM100. SM90 keeps cuBLAS for this group due to the cold-start discrepancy below. These routing rules extrapolate from the measured workloads. New geometries need their own performance and numerical checks.

On SM120, the public flag produced bitwise-identical parameters and momentum buffers to the compiled baseline for three steps on each of three additional batches. These used one 4096×14336 tensor, three 2×1024×2048 tensors and two 2×3×768×384 tensors. The 32-layer example above was checked for dispatch only.

## Matched optimizer steps

The timing runs used the following batches.

* Small dense used four tensors each of 512×1536, 512×512, 512×2048 and 2048×512.
* Large dense used twelve tensors each of 2048×6144, 2048×2048, 2048×8192 and 8192×2048.
* Experts used eight tensors of shape 8×2048×1024.

[Trial data](fusion_results.json) includes the measured alternatives. Each comparison used an independent optimizer per variant, identical FP32 parameters and seeded gradients, five warmups and synchronized wall time around `opt.step()`. Times are medians of trial medians. Timed steps exclude gradient generation, compilation, verification and the extra profiler step. Six trials of eight steps rotated and reversed execution order. SM120 also ran eight paired trials of twelve steps with the public flag. Scratch is peak allocated memory above live allocations at step entry. Device event counts include copies. The profiler measures copy duration, not total HBM traffic.


| GPU | Workload | Selected epilogues | Baseline ms | Fused ms | Time saved | Trials faster | Scratch MiB before / after | GPU events before / after |
|---|---|---|---:|---:|---:|---:|---:|---:|
| H200 | Small dense | Triton | 3.131 | 2.586 | 17.4% | 6/6 | 25 / 25 | 177 / 137 |
| H200 | Experts | CuTeDSL | 7.945 | 6.703 | 15.6% | 6/6 | 1152 / 1152 | 74 / 48 |
| H200 | Large dense | Original cuBLAS | 50.702 | — | — | — | 1632 / — | 381 / — |
| B200 | Small dense | Triton | 3.021 | 2.483 | 17.8% | 6/6 | 24 / 24 | 177 / 137 |
| B200 | Experts | CuTeDSL | 5.074 | 4.391 | 13.5% | 6/6 | 1152 / 1024 | 69 / 48 |
| B200 | Large dense | CuTeDSL | 27.351 | 24.770 | 9.4% | 6/6 | 1536 / 1536 | 361 / 281 |
| SM120 | Small dense | Triton | 2.716 | 2.273 | 16.3% | 8/8 | 24 / 24 | 177 / 137 |
| SM120 | Experts | Triton | 19.381 | 16.939 | 12.6% | 8/8 | 1152 / 1152 | 69 / 48 |
| SM120 | Large dense | Triton | 120.886 | 111.094 | 8.1% | 8/8 | 1632 / 1632 | 361 / 281 |

The selected paths had zero relative L2 error on all three full update comparisons. A single backend did not win everywhere. On B200, using both Triton epilogues for large dense increased time by 26.8%, while CuTeDSL for small dense increased time by 42.7%. On SM120 experts the isolated residual substitution saved 3.1% and final application saved 4.9% in the six-trial sweep. Combining them removed all five device copies and cut the count of GPU events from 69 to 48.

## Experiments and limits

`baseline` uses the regular compiled optimizer. `residual` substitutes all five residual GEMMs. `apply` substitutes only the last GEMM and update. `gemms` combines both Triton epilogues. `cute` combines both CuTeDSL epilogues. `pack` fuses momentum, optional Nesterov, layout conversion and FP32 partial squared norms. `all` combines partial norms with the Triton GEMMs. `direct` combines direct FP32 packing with a compiler-generated norm and the Triton GEMMs. `native` uses the public flag. Each `extra_` comparison has a separate matched baseline.

SM90 large dense stays on cuBLAS. On H200, the paired CuTeDSL epilogues reduced the median from 50.70 to 44.04 ms and scratch from 1,632 to 1,536 MiB, but the first full update differed by 2.02% relative L2. Triton also missed parity. Avoid extrapolating results between matrix shapes or GPU generations.

The partial norm changes summation order. Small differences before BF16 conversion can grow over five iterations. On SM120 experts, combining all three reduced time from 19.03 to 14.96 ms but changed one of the first three parameter deltas by 2.13% relative L2. Direct packing also changed some updates on dense cases. Both packing experiments remain benchmark-only. The optimizer keeps the original reduction. Each comparison checks every parameter delta and momentum buffer on the first three steps. The reported relative L2 uses the norm of the difference between full FP32 update tensors divided by the baseline update norm, aggregated over the parameters. It does not measure long-run convergence.

The target runs measured the actual kernels through a compiled experimental Muon algorithm before integration into the public selector. SM120 also exercised the public path and a forced local check of the optional CuTeDSL integration. The first step can take seconds to compile. First-step samples include compiler cache effects and depend on variant order. Hardware results cover one GPU per run. Separate two-GPU correctness tests check DTensor fallback. These measurements do not compare distributed throughput with DistMuon or measure training throughput.

## Large dense numerical checks

[Cold-start captures and FP16 comparisons](PRECISION.md) follow up on these measurements.

The original Modal request specified H100, but PyTorch reported H200 for the timing table. A separate H100 80GB diagnostic used PyTorch 2.12.1+cu130, 48 matrices, parameter seed 123 and gradient seeds 223–225. The first uninstrumented update differed by 0.465% relative L2. After compilation we reset parameters, momentum and step counters and captured the inputs and outputs of both Triton Gram operations per iteration. All three instrumented updates then matched exactly. Across four shape groups, five iterations and three steps, all 60 identical-input CuTeDSL residual replays matched eager BF16 `torch.baddbmm`. The fifth residual was replayed separately because the candidate folds it into the parameter update. The captures do not identify the first difference in either cold run.

For seed 223, starting at the same normalized BF16 input, both H100 paths differed from an eager BF16 PyTorch loop using full Gram products and `baddbmm` by 1.04–1.39% across shapes. This compares the final orthogonalized tensors before decay. Replacing just the first residual with a fused multiply-add control changed 2,569 BF16 elements across the batch and moved the full update by 4.44%. The unmodified replays matched separate multiply and add.

On SM120, advancing one normalized BF16 element per matrix toward positive infinity changed the orthogonalized result by 0.484% and the full update by 3.96%. The cautious decay decision changed at 596,283 entries. Subtracting the resulting signed decay difference left 0.0602% of the squared update discrepancy. This is a sensitivity test, not a measurement of the H200 discrepancy.

A separate SM120 eager PyTorch comparison from the same normalized inputs used FP32 matmul precision `highest`. Relative to the five-step FP32 calculation, eager BF16 differed by 0.846–0.878% and eager FP16 by 0.104–0.109%. This tests one batch and the standard Polar Express recurrence. It does not establish training quality or test the restarted Gram recurrence in [Dion3, Appendix B](https://arxiv.org/pdf/2608.11612).

## Reproduction

Install the project with `uv sync --extra fusion-cu13` for the optional epilogues. The two Modal commands each start a paid single-GPU job. For the local benchmark substitute `dense` or `large` for `experts` as needed.

```sh
python -m benchmark.bench_fusion --case experts --output /tmp/experts.json
python -m benchmark.bench_fusion --case experts --variants direct cute --output /tmp/extra_experts.json
python -m benchmark.bench_fusion --case experts --variants native --trials 8 --steps 12 --output /tmp/native_experts.json
MUONIUM_FUSION=1 modal run benchmark/modal_cute.py --gpu h100 --mode fusion
MUONIUM_FUSION=1 modal run benchmark/modal_cute.py --gpu b200 --mode fusion
```

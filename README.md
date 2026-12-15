# muonium

[![PyPI](https://img.shields.io/pypi/v/muonium)](https://pypi.org/project/muonium/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE.md)

A performant, distributed-ready implementation of the **Muon** optimizer — and a base for
Muon research — built on PyTorch
[`DTensor`](https://docs.pytorch.org/docs/stable/distributed.tensor.html).
Formerly published as `dtensor-muon`.

- **Distributed by construction.** Orthogonalization runs across sharded parameters
  (FSDP / tensor-parallel meshes), with a collective-free fast path when parameters are
  sharded along dim 0 (the FSDP layout). For expert-parallel MoEs, orthogonalization runs
  directly on the local sharded parameters with no collectives at all.
- **A base for Muon variants.** The update rule is pluggable per param group: baseline
  Muon, [NorMuon](https://arxiv.org/abs/2510.05491), Hyperball's
  [MuonH/NorMuonH/AdamH](https://arxiv.org/abs/2606.16899),
  [Dimuon](https://github.com/catid/dimuon), and corrected-weight-decay
  [MuonC/AdamC](https://arxiv.org/abs/2506.02285) are built in, and third parties
  register their own variants with a few dozen lines — the optimizer supplies state
  allocation, batching, CPU offload, DTensor handling, and `torch.compile` around your
  math. Variant names persist in checkpoints.
- **One optimizer for the whole model.** Weight matrices go to a Muon-family algorithm;
  norms, biases, embeddings, and the LM head fall back to PyTorch's fused Adam/AdamW —
  all selected per param group on a single optimizer instance.
- **Performant.** Compiled update kernels, a batched `foreach` driver, a fused Triton
  Gram-matrix kernel inside Newton-Schulz, and optional 4-bit/8-bit/fp8 optimizer state
  (`MuonLP`).

## What is Muon?

Muon updates 2D+ parameters by replacing the momentum-smoothed gradient with its nearest
semi-orthogonal matrix (the matrix-sign, or "zero power", of the gradient) before applying
it. The orthogonalization is computed iteratively on the GPU, with two schemes available:
classic Newton-Schulz iteration (backed by a fused Triton Gram-matrix kernel) and
[Polar Express](https://arxiv.org/pdf/2505.16932), which uses precomputed coefficients for
faster convergence. Learning rates are scaled by each matrix's shape automatically
(configurable via `adjust_lr_fn`, defaulting to `sqrt(max(1, M/N))`).

Muon only applies to weight matrices. A single `Muon` instance handles the remaining
parameters (norms, biases, embeddings, the LM head) with PyTorch's fused Adam/AdamW,
selected per param group.

## Installation

```bash
uv pip install muonium
```

Requires Python ≥ 3.12 and PyTorch ≥ 2.12.1. The `lp` extra (`muonium[lp]`) pulls in
[`torchao`](https://github.com/pytorch/ao), needed only for `MuonLP`.

## Usage

Route weight matrices to Muon and everything else to Adam with the `"algorithm"` key on
param groups:

```python
import torch
from muonium import Muon

model = ...

muon_params = [p for n, p in model.named_parameters() if p.ndim >= 2 and "embed" not in n]
adam_params = [p for n, p in model.named_parameters() if p.ndim < 2 or "embed" in n]

optimizer = Muon(
    [
        {"params": muon_params},                      # "muon" is the default
        {"params": adam_params, "algorithm": "adamw"},
    ],
    lr=1e-3,
    wd=0.1,
)

for batch in dataloader:
    loss = model(batch).loss
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
```

For compiled local FP32 Muon groups using five-step Polar Express, set
`"fused_gemm": True` in the parameter group to opt into residual and final-update
fusion for aligned matrices. The H100 and B200 CuTeDSL paths use the optional
`fusion-cu13` extra. Unsupported shapes and DTensors keep the existing path.
See [fusion measurements and supported shapes](benchmark/FUSION.md).

The update runs through one of two drivers, selected by the `foreach` flag (constructor
default or per param group): the per-parameter reference loop, or a batched driver that
groups params by (device, dtype, shape) and uses `torch._foreach_*` ops for higher
throughput. The default (`None`) picks the batched driver automatically for groups whose
params all live on CUDA; passing `foreach=True` explicitly also opts CPU-offloaded params
into a per-batch CUDA round trip (`batch_size` caps how many tensors move at once).
For contiguous plain CPU parameters and state (across all Muon-family algorithms and dtypes),
updates copy back with one CUDA stream wait per batch. CPU callers can read them immediately
after `step()`.
Muon keeps CPU-offloaded optimizer state and its learning-rate tensor in pinned
memory, including after checkpoint loading. Already-pinned weights and gradients
can transfer directly. For pageable weights or gradients, Muon uses pinned staging
for the transfer and writes updates back into the original parameter storage, so
shared views remain valid.

`MuonLP` (experimental, requires the `lp` extra) stores momentum in 4-bit, 8-bit, or fp8
for groups with selection disabled. Selected groups keep FP32 feedback. The default is
`foreach=False` because the quantized state subclasses don't support the batched ops.

Weight decay is *cautious* by default — applied only where the update and the parameter
agree in sign (`u * p > 0`), following the Cautious Optimizers technique. The original Muon
has no cautious variant; set `use_cautious_wd=False` for plain decoupled weight decay.

The update kernels are compiled internally by default (`compile=True`, customizable via
`compile_options`). Scheduled hyperparameters (`lr`, `momentum`, `wd`, and variant scalars)
are passed through device scalar tensors so schedules trigger zero recompiles. Pass
`capturable=True` and call `optimizer.init_state()` before capture when wrapping
`optimizer.step()` in a CUDA Graph or compiling `optimizer.step()` externally with
`torch.compile(optimizer.step, fullgraph=True, dynamic=False)`. Keep shapes and
the set of active gradients fixed for a single graph. Differentiating through
the optimizer step is not supported.

### Options

| Option | Default | Description |
| --- | --- | --- |
| `lr` | `1e-3` | Learning rate. |
| `wd` | `0.1` | Weight decay. |
| `use_cautious_wd` | `True` | Apply decay only where update and param share a sign; `False` for plain decay. |
| `momentum` | `0.95` | Muon momentum. |
| `nesterov` | `True` | Use Nesterov momentum. |
| `select_fraction` | `None` | Opt in to [row or column selection with error feedback](#row-and-column-selection). |
| `ns_steps` | `5` (or `len(ns_coefficients)`) | Orthogonalization iteration steps. |
| `ns_coefficients` | `None` | Optional custom `(a, b, c)` coefficient schedule (supports >5 steps, e.g. 8-step Polar Express; no implicit `1.02` norm factor). |
| `orthogonalization_strategy` | `"polar_express"` | `"newton_schulz"`, `"polar_express"` or the experimental [FP16 strategies](benchmark/PRECISION.md) `"polar_express_fp16"` and `"gram_restart_fp16"`. |
| `adjust_lr_fn` | `"original"` | Shape-based LR scaling for Muon groups: `"original"` (`sqrt(max(1, M/N))`), `"spectral_unclamped"` (`sqrt(M/N)`), or `"match_rms_adamw"` (`0.2 * sqrt(max(M, N))`). `None` maps to `"original"`. |
| `adam_betas` | `(0.9, 0.95)` | Betas for the Adam path. |
| `is_adamw` | `True` | Decoupled (AdamW) vs. coupled weight decay for the Adam path. |
| `fused_adam` | `None` | Select the fused Adam kernel explicitly; `None` uses PyTorch's default dispatch. |
| `foreach_adam` | `None` | Select the foreach Adam kernel explicitly; `None` uses PyTorch's default dispatch. |
| `foreach` | `None` | Batched Muon driver. `None` = auto (on for all-CUDA groups); `True` also opts CPU-offloaded groups into the CUDA round trip. |
| `batch_size` | `None` | Maximum tensors per foreach batch. `None` auto-chunks multi-rank DTensors. `"auto"` also chunks single-device groups. An explicit positive integer overrides automatic limits. |
| `max_workspace_bytes` | `None` | Per-rank BF16 scratch target for Muon foreach. Setting it also enables single-device chunking. Auto uses 128 MiB for local work and a 576 MiB pipeline window that grows for large waves. Explicit budgets stay fixed. A single tensor or extra temporaries may exceed the estimate. See [workspace tuning](benchmark/WORKSPACE.md). |
| `capturable` | `False` | Keep `step` and single-device CUDA `lr` tensors on CUDA for CUDA Graph capture (pair with `optimizer.init_state()`). |
| `compile` | `True` | Enable internal `torch.compile` on homogeneous Muon batches; set `False` for eager execution. |
| `compile_options` | `None` | Optional kwargs dict forwarded to `torch.compile` on internal Muon batches. |

Most options can also be overridden per param group.

Muon groups additionally accept `flatten` (default `False`): 3D+ tensors are treated as
batches of 2D matrices, each orthogonalized independently (leading dims fold into the
batch). This is what you want for stacked/FSDP-sharded weights — it is also what lets them
take the sharded fast path (see Benchmarks). Set `flatten=True` — e.g. for convolutional
weights — to collapse them to a single `(dim0, -1)` matrix instead.

### Algorithm variants

The `"algorithm"` key selects the update rule per param group. `"muon"` (default) and the
`"adam"`/`"adamw"` fallback are built in, plus:

| Algorithm | Extra group options | Description |
| --- | --- | --- |
| `"muonc"` | `max_lr` (the group's `lr`) | Muon with corrected weight decay, from [Why Gradients Rapidly Increase Near the End of Training](https://arxiv.org/abs/2506.02285) (Defazio et al., 2025): `wd` is scaled by `lr / max_lr`, so each step decays by `lr² / max_lr · wd` instead of `lr · wd`. Under a decaying schedule this keeps the weight norm of normalized layers in equilibrium instead of letting decay die out with the LR. Set `max_lr` to the schedule's peak if the group's initial `lr` isn't it (e.g. with warmup from 0). |
| `"normuon"` | `muon_beta2` (`0.95`) | [NorMuon](https://arxiv.org/abs/2510.05491): normalizes the orthogonalized update by a per-neuron second-moment EMA, then rescales to preserve its Frobenius norm. Adds a `variance_neuron` state buffer (one value per row). |
| `"muonh"` | — | MuonH, from [Hyperball Optimization](https://arxiv.org/abs/2606.16899) (Wen et al., 2026): normalizes the orthogonalized update to unit Frobenius norm, steps by `lr * ‖W‖_F`, then projects each matrix back to its initial norm. `lr` is an angular step size; `wd` is ignored (the projection replaces it). Don't use with zero-initialized weights. |
| `"normuonh"` | `muon_beta2` (`0.95`) | NorMuonH: the [NorMuon](https://arxiv.org/abs/2510.05491) direction (orthogonalize, then per-neuron normalization) followed by the [Hyperball](https://arxiv.org/abs/2606.16899) step. Same caveats as `"muonh"`; adds NorMuon's `variance_neuron` buffer. |
| `"adamh"` | `beta2` (`0.95`), `eps` (`1e-8`) | AdamH, from the same [paper](https://arxiv.org/abs/2606.16899): the same Hyperball projection around the Adam direction `m / (√v + eps)` instead of the orthogonalized update; `momentum` is beta1. Adds `exp_avg` / `exp_avg_sq` state buffers. Like `"muonh"`, it is for weight matrices; embeddings, norms and scalars stay on `"adam"`/`"adamw"`, as in the paper. |
| `"dimuon"` | `dimuon_damping` (`1e-4`) | [Dimuon](https://github.com/catid/dimuon): two-sided diagonal preconditioning around the orthogonalization. Row/column conditioners `(energy / max + damping)^-1/4` from the previous momentum wrap the EMA momentum before and after orthogonalizing; the result is normalized and stepped by `lr * √r * (r/32)^0.175` (`r = min(rows, cols)`) in place of `lr_ratio`. `momentum` is the EMA beta1 (the reference uses `0.9`) and `nesterov` is ignored. The reference has no weight decay (set `wd=0` to match) or built-in grad clipping (use `clip_grad_norm_`). |

`"adamc"` is the same correction on the Adam path (AdamC, Algorithm 1 of the same paper):
AdamW whose decoupled decay is `lr² / max_lr · wd`, with `max_lr` defaulting to the group's
`lr`. The paper applies the correction only to layers followed by a normalization layer, which
is the user's choice of group here; keep plain `"adamw"` for the rest.

Variant-specific hyperparameters travel in the group dict, next to the `algorithm` key that
selects them:

```python
optimizer = Muon(
    [
        {"params": hidden_weights},                                    # baseline muon
        {"params": qkv_weights, "algorithm": "normuon", "muon_beta2": 0.95},
        {"params": adam_params, "algorithm": "adamw"},
    ]
)
```

Muon-family groups with selection disabled also accept `split_sizes` (2D params only): row blocks of a fused weight
(e.g. a QKV projection, `split_sizes=(q_rows, k_rows, v_rows)`) are orthogonalized — and,
for NorMuon and Dimuon, normalized — independently, matching the update separate per-block parameters
would receive, while the model keeps the single wide GEMM. When a row-sharded DTensor
keeps each block entirely on one rank, Muonium orthogonalizes — and, for NorMuon, MuonH,
NorMuonH, Dimuon, and AdamH, normalizes or projects — those blocks locally.
If a shard boundary cuts through a block or the columns are sharded, it gathers the input.

#### Row and column selection

Selection is off by default. Set `select_fraction` on individual groups or
on `Muon` or `MuonLP` as a default for all groups. If you enable it on the
optimizer, set `"select_fraction": None` on every Adam group and every group
that uses `split_sizes`.

This example uses full Muon for attention, selected Muon for MLPs and selected
NorMuon for experts. The experts also use the restarted FP16 Gram iteration.

```python
optimizer = Muon(
    [
        {"params": attention_weights},
        {"params": mlp_weights, "algorithm": "muon", "select_fraction": 0.25},
        {
            "params": expert_weights,
            "algorithm": "normuon",
            "select_fraction": 0.25,
            "orthogonalization_strategy": "gram_restart_fp16",
        },
    ],
    lr=0.01,
    foreach=True,
)
```

| Constructor or group option | Default | Behavior |
| --- | --- | --- |
| `select_fraction` | `None` | Disable selection or give a fraction in `(0, 1]`. A group can override an enabled default with `None`. |
| `select_method` | `"topk"` | Rank by squared L2 norm. `"cyclic"` rotates a fixed window with wraparound. `"random"` uses the step and parameter position to reproduce the same subset on TP peers. |
| `select_dim` | `"auto"` | Select rows (`-2`) for `Shard(0)`, otherwise the shorter matrix axis, with rows winning ties. Override with `"row"` or `"col"`. |
| `select_align` | `64` | Round the count up to a positive multiple, capped at the available extent. Set `1` to use the exact ceiling on small weights. |
| `select_scope` | `"local"` | Select and orthogonalize each shard independently with zero optimizer collectives. `"global"` jointly orthogonalizes fixed per-shard quotas, exchanging the compact matrices. |
| `select_wd_scope` | `"all"` | Apply decay to all entries or only `"selected"` entries. Cautious decay requires a positive weight–direction product, so unselected entries remain unchanged. |

Each matrix in an expert stack selects independently. The optimizer adds the
signed gradient to an FP32 buffer, takes the selected signal, then multiplies
only those buffer entries by `momentum`. Unselected entries retain the full sum.
This recurrence replaces Nesterov even at fraction `1`. Selected groups keep
FP32 feedback on low-precision optimizers and bypass `fused_gemm`.
`max_workspace_bytes` uses the reduced shape.

- **Muon and MuonC** keep full-matrix LR scaling. MuonC also applies its
  `lr / max_lr` decay multiplier.
- **NorMuon and NorMuonH** update the `muon_beta2` second-moment EMA only
  for the selected vectors. Row selection keeps one statistic per row and
  column selection keeps one per column. Keep the same axis when restoring
  an optimizer checkpoint.
- **MuonH and NorMuonH** project the selected slice back to its original
  Frobenius radius. They preserve the other entries and ignore weight decay.
- **Dimuon** builds its conditioners from the previous buffer on the chosen
  slice, then uses the compact matrix rank for its step size.

Use `select_fraction=None` for Adam, AdamW, AdamC, AdamH and `split_sizes`
groups. For external full-graph compilation, call `optimizer.init_state()`
before capture and keep shapes and the set of active gradients fixed.

For the [Microsoft Dion3 comparison](benchmark/DION3.md), use `"normuon"` with
`select_fraction=0.25`, `select_dim="row"`, `select_scope="global"`,
`adjust_lr_fn="spectral_unclamped"` and `use_cautious_wd=False`.
Local orthogonalization trades cross-shard orthogonality for speed and can
produce a different update even when every row is selected.

#### Registering your own variant

Third-party packages can add algorithms without forking: subclass `MuonAlgorithm`,
implement the per-tensor `update` (and optionally a batched `foreach_update` using
`torch._foreach_*` ops — the default loops the per-tensor reference), and register it. The
optimizer supplies everything around the math: state allocation from `state_spec`
(including `MuonLP` quantization), batching, CPU offload, DTensor orthogonalization via the
`orthogonalize_single` / `orthogonalize_batch` helpers, and `torch.compile`.

```python
from muonium import BufferSpec, MuonAlgorithm, register_muon_algorithm
from muonium.optim.algorithms import orthogonalize_single


@register_muon_algorithm
class MyVariant(MuonAlgorithm):
    name = "my_variant"
    options = {"alpha": 0.5}  # per-group hyperparams and their defaults
    state_spec = {
        "momentum_buffer": BufferSpec(like="grad", signed=True),
        # add extra per-param buffers here ("grad" or "grad_rows" shaped)
    }

    def update(self, param, grad, state, lr_ratio, *, lr, alpha, ns_steps,
               orthogonalization_strategy, split_sizes, **kwargs):
        buf = state["momentum_buffer"]
        ...  # your math; call orthogonalize_single(g, ns_steps=..., strategy=..., split_sizes=...)


optimizer = Muon([{"params": params, "algorithm": "my_variant", "alpha": 0.7}])
```

The `algorithm` name is stored in checkpoints, so `load_state_dict` restores the right
variant (register it before loading).

## Breaking changes in 0.5.0

- **EMA (`lerp`) momentum & Nesterov recurrence (`muon`, `muonc`, `normuon`, `muonh`, `normuonh`):**
  `momentum_buffer` now updates via `lerp(buf, grad, 1 - momentum)` (`m * buf + (1 - m) * grad`)
  and Nesterov uses `lerp(grad, buf, momentum)` (`(1 - m) * grad + m * buf`), matching upstream
  Muon and TorchTitan `DistMuon` (previously `m * buf + grad` and `grad + m * buf`).
  - *Checkpoints from `<= 0.4.0`:* saved `momentum_buffer` tensors are `1 / (1 - momentum)×`
    larger (`20×` at `momentum=0.95`) than the new EMA scale. Multiply loaded `momentum_buffer`
    tensors by `1 - momentum` when resuming a `0.4.x` optimizer checkpoint, or reset optimizer
    state.
  - *Near-zero gradients:* starting from zero state, the `(1 - momentum)` factor cancels under
    Frobenius normalization, except that tiny gradients hit the `clamp_min(eps)` floor (`1e-7`
    for Newton-Schulz, `1e-6` for Polar Express) `1 / (1 - momentum)×` earlier.
- **First-moment state dtype follows `grad.dtype`:**
  `momentum_buffer` and `exp_avg` now allocate in `grad.dtype` instead of always `float32`
  (second-moment and per-row buffers `variance_neuron` and `exp_avg_sq` remain `float32`).
  The EMA math still runs in `float32` before writing back, so `float32` gradients are
  unaffected, while `bfloat16`/`float16` gradients store lower-precision momentum state (halving
  state memory/bandwidth, with reduced precision on small `bfloat16` updates and possible
  underflow on very small `float16` gradients). Keep gradients in `float32` if you require
  `float32` momentum state.

## Benchmarks

### Muonium vs. TorchTitan DistMuon (2× H100)

Full synthetic optimizer steps on **2× NVIDIA H100 80GB HBM3** (PyTorch `2.12.1+cu130`,
NCCL), comparing Muonium (`e6e7adc` + working-tree `torch.compile` updates) against
upstream TorchTitan `DistMuon` (`97230c2`, `compute_dtype=torch.bfloat16`), using the
faster tested bucket schedule (`layer` vs. `all`) for each `DistMuon` configuration:

| Workload | DistMuon default (ms) | DistMuon Triton (ms) | Muonium NS (ms) | Muonium PE (ms) | vs. best DistMuon |
| --- | ---: | ---: | ---: | ---: | ---: |
| Small dense (12.6M params) | 4.54 (`all`) | 5.05 (`all`) | **3.83** | 3.98 | **1.18×** |
| Large dense (604M params) | 37.24 (`layer`) | 35.32 (`layer`) | **33.97** | **33.91** | **1.04×** |
| Stacked experts (268M params) | 11.90 | 10.95 | **9.42** | **9.41** | **1.16×** |

All workloads use FP32 `Shard(0)` DTensors, FP32 momentum, Nesterov enabled, and 5 BF16
orthogonalization iterations (3 trials × 30 steps; 18/18 direction-parity checks passed with
max relative L2 `0.0241` and min cosine `0.99971`). Cross-layer batching trades higher peak
step scratch memory on large workloads (`864` vs. `392 MiB` on large dense, `1280` vs.
`144 MiB` on stacked experts; `18.0` vs. `24.5–32.5 MiB` on small dense). See
[`benchmark/DISTMUON.md`](benchmark/DISTMUON.md) for full methodology and raw counts.

### Aligned DTensor `split_sizes` & CPU Offload (H100)

- **Aligned `split_sizes` (2× H100**, 12 layers × `4096×2048` split `(2048, 1024, 1024)`):
  local shard-aligned orthogonalization runs in **`5.78 ms`** with **0** `all_gather`
  collectives (`480 MiB` peak extra memory) vs. `8.98 ms` with 12 `all_gather`s (`672 MiB`
  extra) — **1.55× faster**.
- **CPU offload (1× H100**, 8 × `1024×1024`, `batch_size=4`, vs. pre-offload `099bae1`):
  pinned state + batched `_offload_copy_back_` cuts stream syncs from 17 to **3** with
  **0** pageable transfer bytes:

| Configuration | Baseline (ms) | Muonium (ms) | Speedup |
| --- | ---: | ---: | ---: |
| FP32, pageable params/grads | 28.81 | **9.83** | **2.93×** |
| FP32, pinned params/grads | 16.56 | **4.86** | **3.41×** |
| BF16, pageable params/grads | 11.52 | **6.07** | **1.90×** |
| BF16, pinned params/grads | 8.86 | **3.27** | **2.71×** |

### Distributed orthogonalization (2× RTX PRO 6000 Blackwell)

The suite in [`benchmark/`](benchmark/) covers the kernels, single-device optimizers, and
the distributed orthogonalization paths; `uv run python benchmark/run.py` writes results and
methodology to [`benchmark/RESULTS.md`](benchmark/RESULTS.md) (`--quick` for a fast smoke
run). The [Blackwell optimizer-step benchmarks](benchmark/KERNEL_STEPS.md) compare the fused
Gram and AdamHyperball updates with their previous compiled implementations.

Measured on 2× NVIDIA RTX PRO 6000 Blackwell (PyTorch `2.12.1+cu130`, NCCL, params sharded on
dim 0):

| path | per-call (ms) | vs single-device |
| --- | --- | --- |
| single-device (replicated, no collectives) | 82.95 | 1.00× (ref) |
| FSDP fast path (`foreach_zeropower_3d_fsdp`) | 54.07 | 1.53× |
| general path (`foreach_zeropower` + redistribute) | 98.32 | 0.84× |

The fast path applies when parameters are sharded only along dim 0 (the FSDP layout): each
rank orthogonalizes its local shard with no collectives, running **1.53× faster** than the
single-device baseline (**1.82× faster** than the general path, which pays for PCIe
redistribution).

## Development

```bash
git clone https://github.com/tonyf/muonium.git
cd muonium
uv sync --extra lp   # --extra lp is only needed for MuonLP/torchao

uv run pytest        # test suite
uv run ruff check    # lint
uv run ty            # type check
```

```
src/muonium/
├── optim/            # Muon (+ MuonLP) optimizers and the algorithm registry
├── orthogonalize/    # zeropower dispatch, Newton-Schulz & Polar Express, DTensor handling
├── kernels/          # Triton Gram-matrix and AdamH kernels
└── utils/            # DTensor and foreach helpers
```

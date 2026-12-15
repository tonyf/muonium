# Row and column selection versus Microsoft Dion3

[Selection](../README.md#row-and-column-selection) is optional on the existing
Muon algorithms. **Global NorMuon with 25% row selection** is the closest
match to Microsoft Dion3. On two RTX PRO 6000 Blackwell Max-Q GPUs (SM120),
it took **17.14 ms and 264 MiB** with BF16 Polar Express or **20.15 ms and
312 MiB** with restarted FP16 Gram. Microsoft's faster Triton setting took
**21.48 ms and 1,068 MiB**. Local selection was faster and changes the math
by orthogonalizing shards independently.

## Dense optimizer steps

Each of 12 layers has four matrices of shape 2048 × 6144, 2048 × 2048,
2048 × 8192 and 8192 × 2048, totaling 603,979,776 parameters. The mesh
shards rows across two ranks. Alignment at 64 yields exactly one quarter
of each shard's rows. The final comparison used 10 warmup steps, then
20 rotating trials of 20 measured steps for each variant. Muonium rows labeled
local or global use 25% selection. Full Muon has selection disabled.

| Optimizer | Median ms | Trial medians, min–max ms | Peak scratch MiB | All-to-all / all-reduce per step |
| --- | ---: | ---: | ---: | ---: |
| Microsoft Dion3 | 23.18 | 22.62–23.48 | 1,068.07 | 8 / 0 |
| Microsoft Dion3, Triton post-processing | 21.48 | 20.97–21.88 | 1,068.07 | 8 / 0 |
| Full Muon, BF16 Polar Express | 61.57 | 59.65–62.53 | 368.01 | 34 / 0 |
| Full Muon, restarted FP16 Gram | 54.48 | 52.69–55.36 | 384.01 | 34 / 0 |
| Local Muon, restarted FP16 Gram | 10.19 | 10.11–13.15 | 108.05 | 0 / 0 |
| Local NorMuon, restarted FP16 Gram | 11.48 | 11.39–14.67 | 108.05 | 0 / 0 |
| Global Muon, restarted FP16 Gram | 18.40 | 18.14–22.22 | 312.13 | 10 / 0 |
| Global NorMuon, restarted FP16 Gram | 20.15 | 19.86–27.70 | 312.13 | 10 / 5 |
| Global Muon, BF16 Polar Express | 16.17 | 15.92–21.37 | 264.13 | 10 / 0 |
| Global NorMuon, BF16 Polar Express | 17.14 | 16.83–21.21 | 264.13 | 10 / 5 |

- **Global NorMuon, BF16** reduced median step time by 20.2% against
  Microsoft's Triton post-processing variant. It won all 20 paired trials
  and used 24.7% of the scratch.
- **Global NorMuon, restarted FP16** won 18 of 20 trials against Microsoft's
  default and 14 of 20 against its Triton post-processing variant. Its
  median was 6.2% lower than the latter and it used 29.2% of the scratch.
  This speed margin varied more between runs than the BF16 result.
- **Local NorMuon, restarted FP16** won all 20 trials against both upstream
  variants and used 10.1% of their scratch. Each rank orthogonalizes only
  its own rows. Both scopes can select different rows if shard boundaries
  change.
- **Muon with and without selection** shows why the best strategy depends
  on the matrix size. Restarted FP16 Gram was faster for full Muon. BF16
  Polar Express was faster on the smaller global submatrices. Global 25%
  Muon took 16.17 ms versus 61.57 ms for full Muon with BF16, and 18.40 ms
  versus 54.48 ms with restarted FP16.
- Global selection reduces the BF16 exchange input per rank from 576 MiB
  to 144 MiB per direction, including the rank's own portion. This is a
  reduction in elements per step. The number of collectives also depends on
  workspace chunking. Local selection eliminates these transfers.

The workstation was shared. In a separate 16-trial comparison, global NorMuon
took 18.16 ms with BF16 and 21.13 ms with restarted FP16. Microsoft took
23.14 ms by default and 21.33 ms with Triton post-processing. Against the
latter, BF16 won 15 of 16 paired trials and restarted FP16 won 10 of 16.

Earlier, shorter runs included other GPU activity and visible outliers.
They gave 21.87 ms for global restarted NorMuon versus
23.01 ms for Microsoft, and 18.88 ms for global BF16 NorMuon versus 23.10 ms
or 21.36 ms with Microsoft's Triton post-processing. The shorter BF16 run
also measured local Muon at 9.56 ms and local NorMuon at 11.05 ms, both at
109.53 MiB. [The results](dion3_results.json) include all 8,704 timed
samples from the reported comparisons, including outliers. The final
comparison also records source hashes for the changed Python modules and
benchmark scripts.

### Selector and expert comparisons

On the same dense workload, changing only the selection method for local
BF16 NorMuon gave 10.96 ms for top-k, 10.39 ms for cyclic and 12.46 ms for
random, each at about 110 MiB. This comparison changes the update rule.
Cyclic selection was fastest here. The training check below uses top-k.

For 268,435,456 stacked expert parameters we used eight tensors of shape
`(16, 2048, 1024)`, sharded across experts. Each rank owns complete matrices.
The selected variants update 512 of 2,048 rows per matrix, with independent
top-k choices. The Microsoft selected-row path requires 2D weights, so the
controls here are full Muon.

| Expert optimizer | Median step (ms) | Peak scratch (MiB) |
| --- | ---: | ---: |
| Full Muon, BF16 Polar Express | 16.02 | 128.00 |
| Full Muon, restarted FP16 Gram | 18.83 | 176.00 |
| Local 25% Muon, restarted FP16 Gram | 4.12 | 108.10 |
| Local 25% NorMuon, restarted FP16 Gram | 4.14 | 108.10 |

## Three-seed teacher–student regression

The [training harness](bench_precision_training.py) fits a frozen
128 → 512 → 128 GELU teacher on one GPU. Each seed uses the same teacher,
initial student, 100 minibatches of 256 and 1,024 validation examples across
optimizers. LR is 0.003 and weight decay is 0.01. Feedback runs use rows,
unclamped spectral LR scaling and plain decoupled decay. Muonium sets
`select_align=1` so even the 128-row layer updates exactly one quarter.
The 100% controls use the same feedback recurrence with every row selected.
Full Muon has selection disabled and retains Nesterov, clamped LR scaling
and cautious decay.

| Validation MSE at step 100 ↓ | Seed 0 | Seed 1 | Seed 2 | Mean |
| --- | ---: | ---: | ---: | ---: |
| Full Muon, BF16 Polar Express | 0.011228 | 0.011431 | 0.011252 | 0.011303 |
| Full Muon, FP16 Polar Express | 0.011226 | 0.011429 | 0.011249 | 0.011301 |
| Full Muon, restarted FP16 Gram | 0.011224 | 0.011424 | 0.011245 | 0.011298 |
| 100% Muon, restarted FP16 Gram | 0.016096 | 0.016613 | 0.016416 | 0.016375 |
| 100% NorMuon, restarted FP16 Gram | 0.016003 | 0.016548 | 0.016337 | 0.016296 |
| 25% Muon, BF16 Polar Express | 0.038498 | 0.039795 | 0.039188 | 0.039160 |
| 25% NorMuon, BF16 Polar Express | 0.040178 | 0.041471 | 0.040922 | 0.040857 |
| 25% Muon, restarted FP16 Gram | 0.038505 | 0.039739 | 0.039196 | 0.039147 |
| 25% NorMuon, restarted FP16 Gram | 0.040151 | 0.041491 | 0.040900 | 0.040847 |
| Microsoft Dion3 | 0.040256 | 0.041499 | 0.040899 | 0.040885 |

Both 25% NorMuon results are within 0.1% of Microsoft's mean. The seedwise
differences are small and change sign. With restarted FP16 Gram and the
same feedback settings, the mean step-100 error at 25% coverage was
2.39× that at 100% for Muon and 2.51× for NorMuon.

### Does a longer run close the gap?

A separate 400-step run used the same seeds. The harness draws validation
examples after sampling all training inputs, so this run has a different
validation set. The table compares mean validation MSE within this run.
Repeating both experiments with the final source reproduced all 810
validation values across the ten variants and three seeds.

| Optimizer | Step 100 | Step 200 | Step 300 | Step 400 |
| --- | ---: | ---: | ---: | ---: |
| Full Muon, restarted FP16 Gram | 0.011317 | 0.007175 | 0.006355 | 0.005712 |
| 100% Muon, restarted FP16 Gram | 0.016347 | 0.008112 | 0.006928 | 0.006376 |
| 100% NorMuon, restarted FP16 Gram | 0.016259 | 0.008107 | 0.006925 | 0.006366 |
| 25% Muon, restarted FP16 Gram | 0.039049 | 0.019883 | 0.012400 | 0.009609 |
| 25% NorMuon, restarted FP16 Gram | 0.040729 | 0.020711 | 0.012764 | 0.009787 |
| Microsoft Dion3 | 0.040755 | 0.020751 | 0.012779 | 0.009798 |

For each seed, use full restarted Muon's step-100 loss as a target. All 25%
variants first reached that target at the step-340 checkpoint. Both 100%
controls reached it at the step-140 checkpoint. Validation ran every 20 steps.
The step-count gap narrows the case for sparse updates in this task. The
synthetic two-GPU optimizer timings and the one-GPU regression solve different
workloads, so combining them to estimate wall-clock time to target would be
misleading.

## What the comparison measures

The [pinned Microsoft checkout](https://github.com/microsoft/dion/tree/7692479288f928a3d61d1cc58137b4dbe4f71000)
exports [Dion3](https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/dion3.py)
as [NorDion2](https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/nordion2.py#L346-L414).
The closest distributed match is **Muonium global NorMuon versus Microsoft
Dion3 with its default local selector**. Both orthogonalize the union of
fixed per-shard row quotas. Microsoft's alternative global selector moves
the full signal before selection.

| Choice | Microsoft Dion3 | Muonium in these runs |
| --- | --- | --- |
| [Ranking and feedback](https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/dion2.py#L501-L557) | L1 row norm | Squared L2 row norm for top-k |
| [LR multiplier](https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/megabatch_base.py#L1089-L1096) | √(M/N) | Same full shape via `adjust_lr_fn="spectral_unclamped"` |
| [Neuron normalization](https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/normuon.py#L521-L548) | Rescale to preserve each shard's Frobenius norm after redistribution | NorMuon preserves the norm of each independently orthogonalized matrix, joint for global and per shard for local. Muon omits this step. |
| Orthogonalization | BF16 Polar Express | BF16 Polar Express or restarted FP16 Gram as labeled |
| Geometry | 2D row selection in the pinned path | Rows or columns, with independent selection per matrix in a stack |

For feedback, add the signed gradient to the FP32 buffer, extract the selected
signal `S = B[I]`, then write `B[I] = momentum * S`. The other entries retain
their entire accumulated gradient. Summing the removed signals
`(1 - momentum) * S` at their original indices and adding the final buffer
recovers the cumulative signed gradient up to FP32 rounding. This replaces
Nesterov, including at a fraction of one. NorMuon updates only the selected
EMA slots using `V = 0.95 * V + 0.05 * mean(U²)` and divides each selected
vector by `sqrt(V) + 1e-8` before the norm correction. Column selection tracks
one value per column. See the [configuration guide](../README.md#row-and-column-selection)
for weight decay, Hyperball and Dimuon behavior.

For a positive extent D, the quota is
`min(D, align * ceil(fraction * D / align))`. Joint selection uses the largest
shard to determine the quota and pads missing slots on short or empty shards
with zero. The compact DTensor preserves the original placements. Its static
shape feeds the existing multi-axis owner exchanges and depth-two scheduler.
If TP splits a vector, global top-k reduces partial scores across the vector.
NorMuon also combines partial sums of squares and reduces two norm statistics
per matrix. The scheduler issues a pending norm correction before the next
reverse exchange so that unrelated traffic doesn't delay it. Local selection
runs the entire update on the shard. Changing the sharding can change the
result, even with a fraction of one.

The [Triton kernels](../src/muonium/kernels/bookend.py) fuse accumulation with
scoring, pack the pre-decay signal while decaying feedback, and combine
indexed application with weight decay. Contiguous cyclic selection uses
arithmetic offsets without index buffers, starting at `((step - 1) * r) % D`.
Random selection uses stateless keys based on the step, parameter position
in its group and vector index. TP peers must keep their group order and
active steps consistent. The [selection helpers](../src/muonium/optim/algorithms/selection.py)
also provide a PyTorch gather/scatter path for strided inputs and per-parameter
updates.

The workspace planner uses the compact extent for the packed input, two
iterates, two Gram buffers and communication staging. Local FP16 strategies
retain the FP32 signal through normalization. Communicating groups use the
existing BF16 transport. As in full Muon, `max_workspace_bytes` is a chunking
target. A single indivisible tensor or additional temporary buffers can exceed
it.

## Measurement and reproduction

The [two-GPU harness](bench_distmuon.py) uses NCCL, FP32 parameters and
gradients, LR 0.01, zero weight decay, momentum 0.95 and five orthogonalization
iterations. Muonium uses compiled foreach updates, groups by shape and the
default workspace planner. The Microsoft checkout runs unchanged with
`use_triton=True`. The additional upstream post-processing variant also uses
`triton_post_ortho=True`.

Each variant has its own parameters and state. The harness restores identical
gradient shards and synchronizes outside timing, then times `step()` through
device synchronization. Each sample takes the slower rank, each trial takes
the median of its samples, and the table reports the median of those trial
medians. Trial order rotates. Scratch is the largest increase in PyTorch
allocated memory above the pre-step level across ranks and timed steps. It
excludes parameters, gradients, persistent state, allocator reservations
and cold compilation. Profiler counts come from a separate untimed rank-zero
step. These are optimizer timings. End-to-end training speed depends on the
forward, backward and input pipeline.

The [data file](dion3_results.json) includes individual samples, all trial
medians, peak scratch, collective counts and validation trajectories. The
full-gradient DistMuon validation in this harness assumes every vector is
updated. The commands skip that separate check. The [selection tests](../tests/optim/test_selection.py)
and [distributed tests](../tests/optim/test_selection_dtensor.py) check the
error-feedback recurrence, per-variant math, captured steps, payload sizes,
collective order and parity against explicit shard quotas.

The runs used Python 3.12.9, PyTorch 2.12.1+cu130, Triton 3.7.1, NVIDIA
driver 615.71.09 and NumPy 2.5.5 for the upstream checkout.
Set `DION` to the pinned repository root. From the Muonium root run

```bash
export PYTHONPATH="$PWD/src:$PWD:$DION:$PYTHONPATH"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=2
function measure_selection {
  python -m torch.distributed.run --standalone --nproc-per-node=2 \
    -m benchmark.bench_distmuon --skip-validation --profile "$@"
}
measure_selection --cases dense --warmup 10 --trials 20 --reps 20 \
  --variants dion3 dion3_triton_post muonium_pe muonium_restart \
    muonium_muon_25_restart muonium_normuon_25_restart \
    muonium_muon_25_global_restart muonium_normuon_25_global_restart \
    muonium_muon_25_global muonium_normuon_25_global --output /tmp/confirmation.json
measure_selection --cases dense --warmup 10 --trials 16 --reps 24 \
  --variants dion3 dion3_triton_post muonium_muon_25_restart \
    muonium_normuon_25_restart muonium_muon_25_global_restart \
    muonium_normuon_25_global_restart muonium_muon_25_global \
    muonium_normuon_25_global --output /tmp/repeat.json
measure_selection --cases dense --warmup 8 --trials 10 --reps 12 \
  --variants dion3 muonium_muon_25_restart muonium_normuon_25_restart \
    muonium_muon_25_global_restart muonium_normuon_25_global_restart \
  --output /tmp/dense.json
measure_selection --cases dense --warmup 6 --trials 6 --reps 12 \
  --variants dion3 dion3_triton_post muonium_muon_25 muonium_normuon_25 \
    muonium_muon_25_global muonium_normuon_25_global --output /tmp/bf16.json
measure_selection --cases experts --warmup 6 --trials 8 --reps 12 \
  --variants muonium_pe muonium_restart muonium_muon_25_restart \
    muonium_normuon_25_restart --output /tmp/experts.json
measure_selection --cases dense --warmup 6 --trials 6 --reps 12 \
  --variants muonium_normuon_25 muonium_normuon_25_cyclic \
    muonium_normuon_25_random --output /tmp/methods.json
python -m benchmark.bench_precision_training --dion3 --steps 100 --seeds 3 \
  --output /tmp/training.json
python -m benchmark.bench_precision_training --dion3 --steps 400 --seeds 3 \
  --output /tmp/extended.json
```

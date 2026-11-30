# GPU Collective Communication Fusion Analyzer

**When does one packed NCCL AllReduce beat several calls on independent tensors?** I tested three communication strategies across 65 configurations on two NVIDIA H100s on Modal, then repeated the sweep to see which conclusions held.

![Winner agreement across two H100 sweeps, with median latency for eight 64 KiB tensors](results/overview.png)

For **4–32 tensors**, packed fusion won through **8 MiB per tensor** in both runs. Separate calls won at **16 MiB**. With two tensors, the runs disagreed at 2 and 4 MiB. The fitted cost model picked the faster strategy in **19/20** and **18/20** held-out configurations, a modest gain of **3 and 1 correct picks**, respectively, over always choosing packed fusion.

[Raw measurements](results/benchmark-topology/raw.csv) · [Latency by tensor size](results/benchmark-topology/latency.png) · [Break-even heatmap](results/benchmark-topology/break_even.png) · [Reproduce the experiment](#reproduce)

### Connection to CCLInsight

CCLInsight examines how GPU architecture, collective algorithms, and communication primitives affect performance. This experiment asks a complementary question at the PyTorch call site. On a fixed two-GPU setup, when does reducing the number of collective calls justify the extra memory copies? Comparing packed fusion with tensors that already share storage exposes how much the answer depends on the producer’s layout. [CCLInsight abstract](https://conf.researchr.org/details/icse-2026/icse-2026-research-track/64/CCLInsight-Unveiling-Insights-in-GPU-Collective-Communication-Libraries-via-Primitiv)

## Two-GPU NCCL results

Modal allocated two H100 80 GB HBM3 GPUs for both full runs. The repeat run used PyTorch 2.8.0+cu128 and NCCL 2.27.3. The container's `nvidia-smi topo -m` query failed. The [NCCL topology dump](results/benchmark-topology/nccl_topology.xml) shows both GPUs connected to the same four NVLink targets. [NCCL topology diagnostic](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-topo-dump-file)

| Eight × 64 KiB, repeat run | p50 (µs) | p95 (µs) | Effective GB/s |
|---|---:|---:|---:|
| Separate | 209.4 | 268.0 | 2.50 |
| Packed fusion | 114.1 | 146.5 | 4.60 |
| Preallocated contiguous | 37.4 | 48.8 | 14.03 |

Packing and unpacking had phase medians of 19.7 µs and 70.2 µs in the instrumented pass. Packed fusion was 1.84× faster than separate calls in the repeat run and 2.00× faster in the first run. The preallocated contiguous strategy had the lowest p50 in every configuration in both runs.

For 4, 8, 16, and 32 tensors, packed fusion won at every measured tensor size through 8 MiB in both runs. Separate calls won at 16 MiB. The measured crossover bracket is therefore **8–16 MiB per tensor** for those counts. With two tensors, the first run favored separate calls at every size. The repeat run favored packing at 2 and 4 MiB, with ratios of 1.11× and 1.03×. Absolute latencies differed between allocations, and the two-tensor result was less stable than the 4–32 tensor result.

The model picked the faster strategy on 19 of 20 held-out configurations in the first run and 18 of 20 in the repeat run. Always choosing packed fusion got 16 of 20 right in the first run and 17 of 20 in the repeat. The model's improvement was modest on this split, with accuracy increasing from 80% to 95% in the first run and from 85% to 90% in the repeat. The repeat model fit $\alpha = 23.1$ µs and $\beta = 302.9$ GB/s, with an average penalty of 1.73 µs across the held-out configurations. The fitted bandwidth describes the model's linear term.

[Repeat raw CSV](results/benchmark-topology/raw.csv) · [Latency graph](results/benchmark-topology/latency.png) · [Break-even heatmap](results/benchmark-topology/break_even.png) · [Held-out predictions](results/benchmark-topology/predictions.csv) · [First run results](results/benchmark)

## Method

Each rank starts with the same number of FP32 bytes. The 65 configurations cross 13 powers of two from 4 KiB to 16 MiB per tensor with counts of 2, 4, 8, 16, and 32. The first case uses eight 64 KiB tensors. Each configuration verifies the output elementwise on both ranks before sampling.

| Strategy | Operation |
|---|---|
| Separate | Enqueue a SUM AllReduce for each independent tensor. |
| Packed fusion | Concatenate independent tensors, issue one SUM AllReduce, and copy slices back into the original tensors. |
| Preallocated contiguous | Issue one SUM AllReduce on a persistent flat buffer. Input and output tensor views share its storage. |

Each case uses 20 warmups, 100 timed iterations per strategy, and 30 additional iterations per strategy for phase measurements. Strategies rotate in the same order on both ranks. NCCL input restoration and the rank-alignment barrier occur before timing. End-to-end timing covers host dispatch through CUDA completion and reports the slower rank per sample. Repeated use of the same allocations measures steady-state behavior. Phase timing adds synchronization at phase boundaries and reduces each phase independently across ranks. Phase medians can therefore differ from the corresponding portions of end-to-end latency.

Effective bandwidth divides per-rank logical bytes by p50 end-to-end latency, in decimal GB/s. For packed fusion this includes packing and unpacking. [NVIDIA benchmark conventions](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)

## Cost model

The model uses total logical bytes $S$ and tensor count $N$.

- Separate latency is estimated as $N\alpha + S/\beta$.
- Packed latency is estimated as $\alpha + S/\beta + T_{pack} + T_{unpack}$.

Nonnegative least squares fits communication coefficients from separate and contiguous end-to-end p50s and fits each copy phase as a function of intercept, tensor count, and total MiB. All configurations at 8 KiB, 64 KiB, 512 KiB, and 4 MiB are held out. The evaluation uses winner accuracy and the extra observed latency from selecting the predicted winner. The shared bandwidth term cancels in the decision rule. The simplified model can miss NCCL protocol changes, size-dependent effective bandwidth, and interactions among the phases.

The results quantify isolated batches on the recorded topology. All inputs are ready when timing starts. A training job can additionally overlap communication with compute and may have to wait for tensors before fusing them.

## Single-GPU transfer results

On one NVIDIA A100-SXM4-80GB, separate host-to-device copies beat explicit packing in all 65 configurations. For eight 64 KiB tensors, median latency was 59.5 µs for separate copies, 88.4 µs for packed copies, and 32.9 µs with already-contiguous buffers. The model correctly chose separate copies for all 20 held-out configurations, matching the accuracy of always choosing separate copies on that split.

[GPU metadata](results/h2d/metadata.json) · [Raw transfer CSV](results/h2d/raw.csv) · [Transfer latency](results/h2d/latency.png) · [Transfer break-even heatmap](results/h2d/break_even.png)

## Reproduce

Use Python 3.9–3.12 locally and a configured Modal account. The Modal job runs Python 3.11 with PyTorch 2.8.0 and CUDA 12.8.1 on a same-host GPU pair. The runner prefers NVIDIA A100 40 GB and allows A100 80 GB and L4 pairs if capacity is limited. The GPU models and topology for each run are recorded in the evidence. Each run needs a fresh output directory.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
FUSION_NCCL_GPUS='H100!:2' modal run scripts/run_modal.py --stage smoke --output results/repro-smoke
FUSION_NCCL_GPUS='H100!:2' modal run scripts/run_modal.py --stage benchmark --output results/repro-nccl
python scripts/analyze.py results/repro-nccl
```

Set `FUSION_NCCL_GPUS` to a comma-separated list of Modal GPU-pair specifications to select a different pair. For example, `FUSION_NCCL_GPUS="H100!:2"` requests two H100s with automatic upgrades disabled.

For the single-GPU CUDA host-to-device experiment, run the Modal launcher with `--stage h2d-smoke --output results/repro-h2d-smoke` and `--stage h2d --output results/repro-h2d`, then analyze `results/repro-h2d`. The launcher requests one A100 80 GB to match the recorded hardware. This measures pinned-host transfer granularity. Packed H2D includes CPU packing into a reusable pinned staging buffer, one transfer, and GPU unpacking. All GPU destinations are preallocated.

## Artifacts

The Modal runner verifies the evidence archive checksum and extracts `raw.csv`, `run.log`, and `metadata.json` with the GPU names, driver, software versions, settings, and the result of the topology query. NCCL runs also request `nccl_topology.xml`. The analysis validates complete sample coverage and generates `summary.csv`, `predictions.csv`, `model.json`, `latency.png`, and `break_even.png`. In the heatmap, a ratio above 1 favors packed fusion. Crossings are brackets between measured tensor sizes.

Regenerate the saved figures and tables from the recorded measurements.

```sh
python scripts/analyze.py results/benchmark-topology
python scripts/analyze.py results/benchmark
python scripts/analyze.py results/h2d
python scripts/overview.py results/benchmark results/benchmark-topology --output results/overview.png
```

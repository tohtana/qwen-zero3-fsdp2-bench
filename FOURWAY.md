# Qwen2.5-3B on four A100 40 GB GPUs with NVLink

**Disabling FSDP2 resharding after forward increased median throughput by 16.2% and peak allocated memory by 0.65 GiB per GPU.** Marking decoder layers as ZeRO-3 Leaf Modules increased median throughput by 54.5% over the ZeRO-3 baseline.

| Configuration | Global throughput (tokens/s), median (min–max) | Median step time (ms) | Peak allocated memory per GPU (GiB) |
|---|---:|---:|---:|
| DeepSpeed ZeRO-3 | 9,856 (9,791–10,250) | 831.2 | 18.19 |
| DeepSpeed ZeRO-3 + Leaf Modules | 15,230 (15,151–15,936) | 537.9 | 18.32 |
| PyTorch FSDP2 (reshard after forward) | 14,737 (14,610–14,752) | 555.9 | 13.34 |
| PyTorch FSDP2 (no reshard after forward) | 17,124 (17,042–17,158) | 478.4 | 13.99 |

These are new measurements on a single AWS node. All four configurations ran five times. The [earlier six-configuration study](README.md) and its [reference data](reference/summary.json) remain available separately.

## What changed

With `reshard_after_forward=False`, FSDP2 retains unsharded parameters after forward. Both FSDP2 configurations still shard optimizer state and gradients. In the profiled step, disabling resharding reduced backward AllGather calls from 108 to 35. Forward AllGather and backward ReduceScatter each stayed at 37 calls.

For ZeRO-3, the only change was to mark all 36 `Qwen2DecoderLayer` instances as Leaf Modules before `deepspeed.initialize()`. Both FSDP2 configurations used BF16 weights and Adam states, FP32 gradient reduction and no gradient clipping. Both ZeRO-3 configurations used FP32 master weights and Adam states, BF16 gradient reduction and clipping at 1.0. Comparisons across frameworks therefore include differences in training settings.

## Method

- Hardware and runtime matched the earlier AWS study. Four A100-SXM4-40GB GPUs were visible to the container. PyTorch 2.8.0, CUDA 12.8, NCCL 2.27.3, DeepSpeed 0.19.6 and Transformers 4.57.6.
- BF16 training on random initial weights (seed 1234) and synthetic tokens (seed 9000 + rank). Sequence length 2,048, micro-batch size 1 per GPU, one micro-batch per optimizer step, gradient checkpointing enabled, no offload.
- Each round ran ZeRO-3, the two FSDP2 configurations, then ZeRO-3 with Leaf Modules. The order of the FSDP2 pair alternated between rounds. Each trial launched four new processes.
- Each trial included 5 warmup steps and 10 timed steps. Global throughput was 8,192 tokens divided by the median step time on rank 0. The table summarizes the five trial medians. Peak allocated memory is the median of the per-trial maximum across all ranks after warmup.
- Profiling was separate from timing. In round one, each configuration recorded a GPU trace for one additional step. Kernel counts come from rank 0. Kernel times can overlap.
- All 20 trials completed. Every rank had finite losses and updated parameter samples. Relative to the first FSDP2 reshard trial, the maximum absolute loss difference across ranks and steps was 0.00339 for no-reshard trials and 0.00290 for repeat reshard trials. Long-term convergence was not tested.

## Reproduce

To regenerate the table from the saved per-rank measurements and verify the files, use Python 3.10 or later. No GPU or extra Python packages are required.

```bash
git clone https://github.com/tohtana/qwen-zero3-fsdp2-bench.git
cd qwen-zero3-fsdp2-bench
python3 scripts/fourway.py reference/fourway
python3 scripts/verify.py
```

To rerun all four configurations, use a Linux x86-64 host with Docker, NVIDIA Container Toolkit, a CUDA 12.8-compatible driver and four available NVLink-connected A100 40 GB GPUs at indices 0–3. The container downloads its dependencies and the pinned model configuration and tokenizer. No pretrained weights are required.

```bash
bash run.sh fourway
```

The script saves logs, configuration files, traces and the English table under a new `runs/fourway.*` directory. To regenerate the table, pass that directory to `python3 scripts/fourway.py`. The tags are `z` (ZeRO-3), `l` (ZeRO-3 + Leaf), `f` (FSDP2 reshard) and `fn` (FSDP2 no reshard). The trailing digit identifies the round.

[Per-rank data and traces](reference/fourway/artifacts) · [Logs](reference/fourway/logs) · [Settings](reference/fourway/settings) · [Environment](reference/fourway/environment) · [Collective counts](reference/fourway/collectives.txt) · [SHA-256 manifest](reference/fourway/SHA256SUMS)

The saved logs and traces omit host and device identifiers. The [original GKE benchmark](https://implicit-none.com/ja/deepspeed-zero-vs-fsdp2-benchmark/) reported 17,449 tokens/s for FSDP2 without resharding. The table above uses only measurements from the new AWS node.

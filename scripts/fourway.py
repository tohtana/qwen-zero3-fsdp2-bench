import json
import sys
from pathlib import Path
from statistics import median

from summarize import trial

folder = Path(sys.argv[1]) / "artifacts"
cases = {
    "z": ("DeepSpeed ZeRO-3", "zero-3"),
    "l": ("DeepSpeed ZeRO-3 + Leaf Modules", "zero-3"),
    "f": ("PyTorch FSDP2 (reshard after forward)", "fsdp2-reshard"),
    "fn": ("PyTorch FSDP2 (no reshard after forward)", "fsdp2-noreshard"),
}
records = [
    json.loads(s) for s in (folder / "comparison.jsonl").read_text().splitlines()
]
expected = {
    f"{k}{i}": strategy for k, (_, strategy) in cases.items() for i in range(1, 6)
}
if (
    len(records) != len(expected)
    or {r["tag"]: r["strategy"] for r in records} != expected
):
    raise ValueError("Expected five runs of each configuration")
if any(r["oom"] or r["steps_measured"] != 10 or r["world_size"] != 4 for r in records):
    raise ValueError("Incomplete run")

print(
    "| Configuration | Global throughput (tokens/s), median (min–max) | Median step time (ms) | Peak allocated memory per GPU (GiB) |"
)
print("|---|---:|---:|---:|")
for case, (label, _) in cases.items():
    runs = [trial(folder, f"{case}{i}") for i in range(1, 6)]
    seconds = [median(rank[0]["times"]) for rank in runs]
    tps = [8192 / t for t in seconds]
    alloc = median(max(r["alloc"] for r in ranks) for ranks in runs)
    print(
        f"| {label} | {median(tps):,.0f} ({min(tps):,.0f}–{max(tps):,.0f}) | {median(seconds) * 1000:.1f} | {alloc:.2f} |"
    )

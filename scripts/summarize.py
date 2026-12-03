import argparse
import json
import math
import re
from pathlib import Path
from statistics import median

NAMES = {
    "z": "ZeRO-3",
    "l": "ZeRO-3 + Leaf",
    "p": "ZeRO-3 常駐なし",
    "lp": "ZeRO-3 + Leaf・常駐なし",
    "f": "FSDP2 reshard",
    "fm": "FSDP2 FP32 更新 + clip",
}


def trial(folder, tag):
    rows = []
    for rank in range(4):
        path = folder / f"{tag}-{rank}.json"
        row = json.loads(path.read_text())
        times, loss = row["times"], row["loss"]
        if (
            len(times) != 10
            or len(loss) != 15
            or min(times) <= 0
            or not all(map(math.isfinite, times + loss))
        ):
            raise ValueError(f"Incomplete or invalid measurement: {path}")
        rows.append(row)
    return rows


def stock(folder):
    records = [json.loads(s) for s in (folder / "stock.jsonl").read_text().splitlines()]
    if sorted(r["strategy"] for r in records) != ["fsdp2-reshard", "zero-3"]:
        raise ValueError("Expected both original benchmarks")
    print("| 公開コード | tok/s | ms/step | GiB/GPU | NCCL 比 |")
    print("|---|---:|---:|---:|---:|")
    for r in records:
        if r["oom"] or r["steps_measured"] != 10 or r["world_size"] != 4:
            raise ValueError(f"Incomplete stock benchmark: {r['strategy']}")
        print(
            f"| {r['strategy']} | {r['tokens_per_sec_global']:,} | {r['step_ms_median']:.1f} | "
            f"{r['peak_alloc_gb']:.2f} | {r['profile']['comm_fraction']:.1%} |"
        )


def compare(folder, names):
    print("\n| 条件 | tok/s 中央値 | 最小〜最大 | ms/step | GiB/GPU |")
    print("|---|---:|---:|---:|---:|")
    speed = {}
    for name in names:
        runs = [trial(folder, f"{name}{i}") for i in range(1, 6)]
        seconds = [median(rows[0]["times"]) for rows in runs]
        tps = [8192 / t for t in seconds]
        alloc = median(max(r["alloc"] for r in rows) for rows in runs)
        speed[name] = median(tps)
        print(
            f"| {NAMES[name]} ({name}) | {speed[name]:,.0f} | {min(tps):,.0f}〜{max(tps):,.0f} | "
            f"{median(seconds) * 1000:.1f} | {alloc:.2f} |"
        )
    print(f"\nLeaf / ZeRO-3 = {speed['l'] / speed['z']:.3f}×")


def diagnostics(folder):
    print("\n| 軽量計測 | フック回数 | 経過時間 (ms) | CPU 時間 (ms) |")
    print("|---|---:|---:|---:|")
    for case in ("z", "l"):
        totals = []
        for i in (1, 2):
            for rank in range(4):
                rows = json.loads((folder / f"a{case}{i}-{rank}.light").read_text())
                if len(rows) != 10:
                    raise ValueError("Missing hook measurements")
                for r in rows:
                    totals.append([sum(col) for col in zip(*r["hooks"].values())])
        count, wall, cpu = map(median, zip(*totals))
        print(f"| {NAMES[case]} | {count:,.0f} | {wall:.1f} | {cpu:.1f} |")

    base, leaf = (trial(folder, tag) for tag in ("dz1", "dl1"))
    for rank in range(4):
        a, b = [
            (folder / f"{tag}-{rank}.master").read_text().strip()
            for tag in ("dz1", "dl1")
        ]
        if (
            not re.fullmatch(r"[a-f0-9]{64}", a)
            or a != b
            or base[rank]["loss"] != leaf[rank]["loss"]
        ):
            raise ValueError(f"Deterministic check failed at rank {rank}")
    print("\n決定的実行で全 4 rank の loss と FP32 マスター重みの SHA-256 が一致。")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path, help="reference or a runs/<mode>.* directory")
    root = parser.parse_args().run
    folder = root / "artifacts"
    mode = (root / "mode").read_text().strip()
    if mode not in ("stock", "compare", "all"):
        raise ValueError(f"Unknown mode: {mode}")
    stock(folder)
    if mode != "stock":
        compare(folder, NAMES if mode == "all" else ("z", "l", "f"))
    if mode == "all":
        diagnostics(folder)


if __name__ == "__main__":
    main()

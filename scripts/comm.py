from pathlib import Path
import json, sys, gzip, collections, statistics

for p in map(Path, sys.argv[1:]):
    events = json.load(gzip.open(p))["traceEvents"]
    phases = [
        e
        for e in events
        if e.get("cat") == "user_annotation" and e["name"].startswith("phase_")
    ]
    api = {
        e["args"]["correlation"]: e["ts"]
        for e in events
        if e.get("cat") in ("cuda_runtime", "cuda_driver")
        and "correlation" in e["args"]
    }
    grouped = collections.defaultdict(list)
    for e in events:
        if e.get("cat") != "kernel" or "nccl" not in e["name"].lower():
            continue
        a = e["args"]
        t = api.get(a["correlation"], e["ts"])
        phase = next(
            (x["name"][6:] for x in phases if x["ts"] <= t <= x["ts"] + x["dur"]),
            "other",
        )
        op = a.get("Collective name", "?")
        n = max(a.get("In msg nelems", 0), a.get("Out msg nelems", 0))
        grouped[op, phase, a.get("dtype", "?")].append((n, e["dur"]))
    print(p.name, "count, sum of full tensor elements (millions), summed kernel ms")
    for k, v in sorted(grouped.items()):
        print(
            *k,
            len(v),
            round(sum(x[0] for x in v) / 1e6, 2),
            round(sum(x[1] for x in v) / 1000, 2),
        )
    h = p.with_name(p.name.replace(".trace.gz", ".hooks"))
    if h.exists():
        probes = [json.loads(s) for s in h.read_text().splitlines()]
        print(
            "hook count, median inclusive ms",
            sum(v[0] for v in probes[0]["hooks"].values()),
            round(
                statistics.median(
                    sum(v[1] for v in row["hooks"].values()) for row in probes
                ),
                2,
            ),
        )

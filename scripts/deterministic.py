from pathlib import Path

p = Path("bench_zero_stages_probe.py")
s = p.read_text().replace(
    "    torch.manual_seed(1234)",
    "    torch.use_deterministic_algorithms(True)\n    torch.manual_seed(1234)",
)
idx = s.index("    prof_result = None")
s = (
    s[:idx]
    + """    import hashlib
    masters=engine.optimizer.fp32_partitioned_groups_flat
    digest=hashlib.sha256()
    for t in masters:
        for chunk in t.detach().flatten().split(2**24):
            digest.update(chunk.cpu().numpy())
    Path(prefix+".master").write_text(digest.hexdigest()+"\\n")
"""
    + s[idx:]
)
Path("bench_deterministic.py").write_text(s)

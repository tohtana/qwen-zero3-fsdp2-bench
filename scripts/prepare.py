import hashlib
from pathlib import Path

import torch
from deepspeed.ops.op_builder import FusedAdamBuilder
from huggingface_hub import snapshot_download

if torch.cuda.device_count() != 4:
    raise RuntimeError("Expected four visible GPUs")
for i in range(4):
    props = torch.cuda.get_device_properties(i)
    if "A100" not in props.name or not 38 < props.total_memory / 2**30 < 41:
        raise RuntimeError(f"Expected A100 40GB, found {props}")
    for j in range(i):
        if not torch.cuda.can_device_access_peer(i, j):
            raise RuntimeError(f"No peer access between GPUs {i} and {j}")

revision, *lines = Path("/work/settings/model.txt").read_text().splitlines()
files = {name: digest for digest, name in map(str.split, lines)}
snapshot = Path(
    snapshot_download("Qwen/Qwen2.5-3B", revision=revision, allow_patterns=list(files))
)
for name, digest in files.items():
    if hashlib.sha256((snapshot / name).read_bytes()).hexdigest() != digest:
        raise RuntimeError(f"Unexpected model file: {name}")

# The unmodified benchmark loads the default revision from the offline cache.
refs = snapshot.parents[1] / "refs"
refs.mkdir(exist_ok=True)
(refs / "main").write_text(revision)
FusedAdamBuilder().load()

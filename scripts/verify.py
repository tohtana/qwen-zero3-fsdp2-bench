import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def verify(base, manifest):
    lines = manifest.read_text().splitlines()
    for line in lines:
        digest, name = line.split(maxsplit=1)
        if hashlib.sha256((base / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch: {name}")
    print(f"{manifest.name}: {len(lines)} files verified")


def main():
    verify(ROOT / "reference", ROOT / "reference/SHA256SUMS")
    with tempfile.TemporaryDirectory() as tmp:
        src = shutil.copytree(ROOT / "upstream", Path(tmp) / "source")
        shutil.copy(ROOT / "scripts/hookwatch.py", src)
        for name in ("instrument", "deterministic", "light"):
            subprocess.run([sys.executable, ROOT / f"scripts/{name}.py"], cwd=src, check=True)
        verify(src, ROOT / "settings/benchmark.sha256")
        for file in src.glob("*.py"):
            compile(file.read_bytes(), file.name, "exec")
    output = subprocess.check_output(
        [sys.executable, "scripts/summarize.py", "reference"], cwd=ROOT, text=True
    )
    tables = [block for block in output.strip().split("\n\n") if block.startswith("|")]
    readme = (ROOT / "README.md").read_text()
    if len(tables) != 3 or any(block not in readme for block in tables):
        raise ValueError("README tables do not match the reference data")
    print("README tables and deterministic comparison verified")

    folder = ROOT / "reference" / "fourway"
    verify(folder, folder / "SHA256SUMS")
    table = subprocess.check_output(
        [sys.executable, "scripts/fourway.py", folder], cwd=ROOT, text=True
    )
    if table != (folder / "summary.txt").read_text() or table not in (ROOT / "FOURWAY.md").read_text():
        raise ValueError("Four-configuration table does not match the reference data")
    print("Four-configuration table verified")


if __name__ == "__main__":
    main()

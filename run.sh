#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:-stock}
case "$mode" in
  stock|compare|all|fourway) ;;
  *) echo "Usage: bash run.sh [stock|compare|all|fourway]" >&2; exit 2 ;;
esac
mkdir -p runs
out=$(mktemp -d "$PWD/runs/$mode.XXXXXXXX")
echo "Output: $out"
echo "$mode" > "$out/mode"
mkdir "$out/artifacts" "$out/logs" "$out/source" "$out/environment"
cp -R settings "$out/settings"
cp -R upstream/. "$out/source/"
cp scripts/hookwatch.py "$out/source/"
image=pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel@sha256:a7103283ea7113e10ae5d014bd2342acebda0bc53164b2f7b1dd6eb7a766bdb6
echo "$image" > "$out/environment/image.txt"
docker run --rm --shm-size=16g --gpus '"device=0,1,2,3"' \
    -e CUDA_VISIBLE_DEVICES=0,1,2,3 -e OMP_NUM_THREADS=1 -e TORCH_CUDA_ARCH_LIST=8.0 \
    -v "$PWD/scripts:/scripts:ro" -v "$out:/work" -w /work/source "$image" \
    bash /scripts/execute.sh "$mode" 2>&1 | tee "$out/logs/run.log"

#!/usr/bin/env bash
set -euo pipefail
mode=$1
for script in instrument deterministic light; do python /scripts/$script.py; done
sha256sum -c /work/settings/benchmark.sha256

DS_BUILD_OPS=0 python -m pip install --no-build-isolation -r /work/settings/requirements.txt
python -m pip list --format=json >/work/environment/packages.json
lscpu >/work/environment/cpu.txt
nvidia-smi topo -m | tee /work/environment/topology.txt
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv | tee /work/environment/gpu.txt
python /scripts/prepare.py
export HF_HUB_OFFLINE=1
python -c 'import deepspeed,torch;print(deepspeed.__file__, deepspeed.__version__,torch.__version__)'
(cd /opt/conda/lib/python3.11/site-packages; sha256sum deepspeed/runtime/zero/*.py transformers/models/qwen2/modeling_qwen2.py) > /work/environment/code.sha256

if [[ $mode != fourway ]]; then
  deepspeed --num_gpus=4 bench_zero_stages.py --stage 3 --steps 15 --profile
  torchrun --nproc_per_node=4 bench_fsdp.py --reshard-after-forward --steps 15 --profile
  mv results/*.jsonl /work/artifacts/stock.jsonl
fi
run() {
  tag=$1; shift
  case "$tag" in
    a*) target=bench_light.py;;
    d*) target=bench_deterministic.py;;
    f*) target=bench_fsdp_probe.py;;
    *) target=bench_zero_stages_probe.py;;
  esac
  echo "RUN $tag LEAF=${LEAF:-} TUNE=${TUNE:-} MATCH=${MATCH:-} NOGC=${NOGC:-}"
  timeout 300 torchrun --standalone --nproc_per_node=4 "$target" --steps 15 --tag "$tag" "$@" >/work/logs/$tag.log 2>&1 || { tail -80 /work/logs/$tag.log; return 1; }
  tail -12 /work/logs/$tag.log
}
if [[ "$mode" != stock ]]; then
  for i in 1 2 3 4 5; do
    flags=()
    if [[ $i == 1 ]]; then flags=(--profile); fi
    run z$i "${flags[@]}"
    if [[ $mode == fourway && $((i % 2)) == 0 ]]; then
      run fn$i --no-reshard-after-forward "${flags[@]}"
    fi
    run f$i "${flags[@]}"
    if [[ $mode == fourway && $((i % 2)) == 1 ]]; then
      run fn$i --no-reshard-after-forward "${flags[@]}"
    fi
    LEAF=1 run l$i "${flags[@]}"
    if [[ "$mode" == all ]]; then
      TUNE='{"stage3_param_persistence_threshold":0}' LEAF=1 run lp$i "${flags[@]}"
      TUNE='{"stage3_param_persistence_threshold":0}' run p$i "${flags[@]}"
      MATCH=1 run fm$i "${flags[@]}"
    fi
  done
  if [[ "$mode" == all ]]; then
    run az1
    LEAF=1 run al1
    run az2
    LEAF=1 run al2
    export CUBLAS_WORKSPACE_CONFIG=:4096:8
    run dz1
    TUNE='{"leaf_module":{"classes":["Qwen2DecoderLayer"]}}' run dl1
  fi
  cp results/*.jsonl /work/artifacts/comparison.jsonl
  python /scripts/comm.py /work/artifacts/*.trace.gz | tee /work/collectives.txt
fi
if [[ $mode == fourway ]]; then
  python /scripts/fourway.py /work | tee /work/summary.txt
else
  python /scripts/summarize.py /work | tee /work/summary.txt
fi

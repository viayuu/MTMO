#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
RUN="$(realpath -m "${1:-$ROOT/MVMoE-PMOCO/runs/mtmo_pmoco_n100_seed2023}")"
# An explicitly selected historical run resumes with its original, frozen protocol.
if [[ -f "$RUN/source/MTMO/calibrate.py" && ! -f "$RUN/source/MTMO/benchmark.py" ]]; then
    exec bash "$ROOT/scripts/run_legacy_mtmo.sh" "$RUN"
fi
source /public/home/shiys/miniconda3/etc/profile.d/conda.sh
conda activate easynco
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1
mkdir -p "$RUN"
exec 9>"$RUN/pipeline.lock"
flock -n 9 || { echo 'Run directory already in use' >&2; exit 1; }
GPUS="${MTMO_GPUS:-$(python -c 'import torch; print(min(2, torch.cuda.device_count()))')}"
[[ "$GPUS" =~ ^[12]$ ]] || { echo 'This run requires one or two visible GPUs' >&2; exit 1; }
if [[ ! -d "$RUN/source" ]]; then
    temp="$(mktemp -d "$RUN/.source-XXXXXX")"
    mkdir "$temp/MTMO"
    (cd "$ROOT/MVMoE-PMOCO" && cp --parents ./*.py {envs,models}/*.py "$temp/MTMO")
    (cd "$ROOT" && cp --parents Routing-MVMoE/models/*.py \
        PMOCO/MOCVRP/MOCVRProblemDef.py PMOCO/MOCVRP/POMO/{MOCVRPEnv,MOCVRPModel}.py \
        scripts/{run_full_mtmo.sh,run_protocol.py,report_mtmo.py} configs/full_n100.json "$temp")
    mv "$temp" "$RUN/source"
fi
cp "$RUN/source/configs/full_n100.json" "$RUN/protocol.json"
exec python "$RUN/source/scripts/run_protocol.py" "$ROOT" "$RUN" "$GPUS"

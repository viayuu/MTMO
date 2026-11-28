#!/usr/bin/env bash
# Run one of the four multi-task solvers on the current visible GPU.
set -euo pipefail
if [[ $# -ne 2 || ! $1 =~ ^(WE|EMNH|NHDE|POCCO)$ ]]; then
    echo "Usage: bash $0 {WE|EMNH|NHDE|POCCO} OUTPUT_DIR" >&2
    exit 2
fi
method=$1
output=$(mkdir -p -- "$2" && cd -- "$2" && pwd)
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root/MTPOMO-$method"
seed=2023
if [[ $method == EMNH ]]; then seed=1234; fi
common=(--problem Train_ALL --problem_size 100 --pomo_size 100 --train_batch_size 64 --seed "$seed" --gpu_id 0)

case "$method" in
    EMNH)
        python -u train.py "${common[@]}" --epochs 3000 --train_episodes 6400 --inner_steps 100 \
            --run_dir "$output/meta" --model_save_interval 20
        python -u train.py "${common[@]}" --mode finetune --checkpoint "$output/meta/epoch-3000.pt" \
            --run_dir "$output/finetune" --hierarchy_depth 6 --preferences 101 --finetune_steps 20
        ;;
    WE|NHDE|POCCO)
        episodes=100000
        lr=1e-4
        extra=()
        if [[ $method == NHDE ]]; then
            episodes=5000
            extra=(--solving_times 20 --neighbors 20)
        elif [[ $method == POCCO ]]; then
            lr=3e-4
            extra=(--mixed_sizes)
        fi
        python -u train.py "${common[@]}" --epochs 200 --train_episodes "$episodes" --lr "$lr" \
            --milestones 180 --gamma 0.1 --model_save_interval 1 --log_dir "$output" "${extra[@]}"
        ;;
esac

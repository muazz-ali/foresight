#!/usr/bin/env bash
# Mode 2 expert collection (h5 + json + mp4 per episode) → then policy/convert_h5.py.
# House, table, meshes, bowl mesh and light are fixed per process (asset_seed = --seed),
# so run many short processes: CHUNK seeds each, both GPUs in parallel.
#
# Usage: N_PROC=200 bash scripts/launch_mode2_collect.sh data/mode2_collect_v1
# Resume: rerun the same command; processes with summary.json are skipped.
# Env: N_PROC (200), CHUNK (25), SEED_BASE (500000), SPEEDS ("0 0.1 0.2"), GPUS ("0 1")
# Policy training data = seen cells only (GATES §3: v ≤ 20 cm/s); 30 cm/s stays unseen.
# ~56 MB/episode raw → 200×25 = 5000 episodes ≈ 280 GB: check `df -h` first.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-$HOME/anaconda3/envs/dynamicVLA_isaac/bin/python}
export PYTHONPATH="$ROOT:${PYTHONPATH:-}" PYTHONNOUSERSITE=1
OUT=$ROOT/${1:?usage: launch_mode2_collect.sh OUT_DIR}
N_PROC=${N_PROC:-200}
CHUNK=${CHUNK:-25}
# Disjoint from smoke seeds (102000–110999) and B1/claim eval seeds (< 100000).
SEED_BASE=${SEED_BASE:-500000}
SPEEDS=${SPEEDS:-"0 0.1 0.2"}
read -r -a GPU_LIST <<<"${GPUS:-0 1}"
mkdir -p "$OUT/logs"

run_gpu() {
  local slot=$1 gpu=$2 k seed
  for ((k = slot; k < N_PROC; k += ${#GPU_LIST[@]})); do
    [[ -s "$OUT/p$k/summary.json" ]] && continue
    seed=$((SEED_BASE + k * CHUNK))  # episode seeds seed..seed+CHUNK-1 never overlap
    CUDA_VISIBLE_DEVICES=$gpu timeout 3600 "$PY" "$ROOT/scripts/run_mode2.py" \
      -n "$CHUNK" --seed "$seed" --speeds $SPEEDS \
      --headless --enable_cameras --device cuda:0 \
      -c "$ROOT/sim/mode2_cfg.yaml" -o "$OUT/p$k" >"$OUT/logs/p$k.log" 2>&1
    echo "[collect] $(date +%T) gpu$gpu p$k seed=$seed exit=$?"
  done
}

for i in "${!GPU_LIST[@]}"; do
  run_gpu "$i" "${GPU_LIST[$i]}" &
done
wait
echo MODE2_COLLECT_DONE

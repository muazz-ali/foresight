#!/usr/bin/env bash
# Smoke: Phase-0 fruit × speeds + Mode-2 static objects. Debug MP4 on.
# Sequential on one GPU (two Isaac apps at once break CUDA on this box).
#
#   bash scripts/smoke_all_objects.sh
#   N=5 SPEEDS="0.0 0.10 0.15 0.20" DEVICE=cuda:0 bash scripts/smoke_all_objects.sh
#
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${FORESIGHT_PYTHON:-/home/gpuadmin/anaconda3/envs/dynamicVLA_isaac/bin/python}"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
export PYTHONNOUSERSITE=1

N="${N:-5}"
SPEEDS="${SPEEDS:-0.0 0.10 0.15 0.20}"
SEED_BASE="${SEED_BASE:-52000}"
OUT="${OUT:-$ROOT/data/smoke_all_objects_$(date +%Y%m%d_%H%M%S)}"
PHASE0_CFG="${PHASE0_CFG:-$ROOT/sim/phase0_cfg.yaml}"
MODE2_CFG="${MODE2_CFG:-$ROOT/sim/mode2_cfg.yaml}"
DEVICE="${DEVICE:-cuda:0}"

# shellcheck disable=SC2206
SPEED_ARR=($SPEEDS)
PHASE0_OBJS=(egg kiwi lemon lime onion)
MODE2_OBJS=(beer bottle cube_blue cube_red cube_green cube_yellow)

DEVICE_ARGS=(--device cuda:0)
if [[ "$DEVICE" =~ ^cuda:([0-9]+)$ ]]; then
  export CUDA_VISIBLE_DEVICES="${BASH_REMATCH[1]}"
  echo "[smoke] DEVICE=$DEVICE → CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES --device cuda:0"
else
  DEVICE_ARGS=(--device "$DEVICE")
fi

mkdir -p "$OUT/phase0" "$OUT/mode2" "$OUT/logs"
printf '%s\n' "${PHASE0_OBJS[@]}" >"$OUT/phase0_objects.txt"
printf '%s\n' "${MODE2_OBJS[@]}" >"$OUT/mode2_objects.txt"
printf '%s\n' "${SPEED_ARR[@]}" >"$OUT/speeds.txt"
{
  echo "N=$N SPEEDS=$SPEEDS SEED_BASE=$SEED_BASE DEVICE=$DEVICE"
  echo "OUT=$OUT"
  date -Is
} | tee "$OUT/run_meta.txt"

fail_count=0

run_phase0_obj_speed() {
  local obj="$1" obj_idx="$2" speed="$3" spd_idx="$4"
  local seed=$((SEED_BASE + obj_idx * 1000 + spd_idx * 100))
  local tag
  tag=$(printf "%s_s%02d" "$obj" "$(awk -v s="$speed" 'BEGIN{printf "%d", s*100+0.5}')")
  local ep_out="$OUT/phase0/${tag}"
  mkdir -p "$ep_out"
  echo "[phase0] $obj  speed=${speed}  n=$N  seed0=$seed"
  set +e
  "$PY" "$ROOT/scripts/run_phase0.py" \
    --speed "$speed" -n "$N" --robot franka --seed "$seed" \
    --object-usd "$obj" \
    --headless --enable_cameras --debug \
    "${DEVICE_ARGS[@]}" \
    -c "$PHASE0_CFG" -o "$ep_out" \
    >"$OUT/logs/phase0_${tag}.log" 2>&1
  local rc=$?
  set -e
  if grep -q '^Traceback (most recent call last):' "$OUT/logs/phase0_${tag}.log"; then
    rc=1
  fi
  echo "[phase0] $tag exit=$rc  → $ep_out"
  return "$rc"
}

run_mode2_obj() {
  local obj="$1" idx="$2"
  local seed=$((SEED_BASE + 50000 + idx * 1000))
  local ep_out="$OUT/mode2/${obj}"
  mkdir -p "$ep_out"
  echo "[mode2]  $obj  n=$N  seed0=$seed  (static)"
  set +e
  "$PY" "$ROOT/scripts/run_mode2.py" \
    -n "$N" --seed "$seed" --force-target "$obj" \
    --headless --enable_cameras --debug \
    "${DEVICE_ARGS[@]}" \
    -c "$MODE2_CFG" -o "$ep_out" \
    >"$OUT/logs/mode2_${obj}.log" 2>&1
  local rc=$?
  set -e
  if grep -q '^Traceback (most recent call last):' "$OUT/logs/mode2_${obj}.log"; then
    rc=1
  fi
  echo "[mode2]  $obj exit=$rc  → $ep_out"
  return "$rc"
}

echo "======== Phase 0 fruit × speeds ($N each) ========"
for i in "${!PHASE0_OBJS[@]}"; do
  for j in "${!SPEED_ARR[@]}"; do
    if ! run_phase0_obj_speed "${PHASE0_OBJS[$i]}" "$i" "${SPEED_ARR[$j]}" "$j"; then
      fail_count=$((fail_count + 1))
    fi
  done
done

echo "======== Mode 2 static ($N each) ========"
for i in "${!MODE2_OBJS[@]}"; do
  if ! run_mode2_obj "${MODE2_OBJS[$i]}" "$i"; then
    fail_count=$((fail_count + 1))
  fi
done

export SMOKE_OUT="$OUT" SMOKE_FAILS="$fail_count"
"$PY" - <<'PY' | tee "$OUT/summary.txt"
from pathlib import Path
import json
import os

out = Path(os.environ["SMOKE_OUT"])
rows = []
for split in ("phase0", "mode2"):
    root = out / split
    if not root.is_dir():
        continue
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        mp4s = sorted(d.rglob("*.mp4"))
        ok = fail = 0
        mp = d / "metrics.jsonl"
        if mp.is_file():
            for line in mp.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("success"):
                    ok += 1
                else:
                    fail += 1
        rows.append((split, d.name, ok, fail, len(mp4s)))
print(f"{'split':8} {'job':22} {'ok':>4} {'fail':>4} {'mp4':>4}")
for r in rows:
    print(f"{r[0]:8} {r[1]:22} {r[2]:4d} {r[3]:4d} {r[4]:4d}")
print(f"object_job_failures={os.environ.get('SMOKE_FAILS')}")
PY

echo "DONE out=$OUT  object_job_failures=$fail_count"
exit $(( fail_count > 0 ))

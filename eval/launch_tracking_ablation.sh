#!/usr/bin/env bash
# Tracking ablation: same checkpoint, same seeds/speeds, only the object tracker differs.
# Filter arm (camera numbers, no sim truth in the policy path). One eval per arm:
#   hsv_kalman      (1) HSV + CVKalman (today, baseline)        --track-mode kalman
#   hsv_cv          (2) HSV + weighted CV fit (static only)     --track-mode cv
#   learned_cv      (3) learned static tracker + CV fit         --static-tracker learned --track-mode cv
#   handoff         (4) the method: static CV fit frozen at the wrist takeover (or the static hand
#                       gate); wrist = alignment + close verdict only, never merged
#                       --track-mode handoff --wrist-track on
#   learned_handoff (5) (4) with the learned tracker on both cameras (separate templates)
# (The parallel static+wrist fusion arms dual_* / dual_cv_servo and the wrist tilt option were
#  removed 2026-12-20: DESIGN_V3 §4.2–4.3.)
# Score: python eval/summarize_tracking.py "$OUT"/*/   (written to $OUT/summary.json at the end)
#
# Usage:
#   CHECKPOINT=runs/<ckpt>/pretrained_model POINTING_HEAD=runs/<head>.pt OUT=data/eval/tracking_ablation \
#     DEVICE=cuda:0 bash eval/launch_tracking_ablation.sh
#   ARMS="hsv_kalman handoff" TRIALS=20 ... bash eval/launch_tracking_ablation.sh
#   FAST_HEAD_CKPT=data/diag/m1_fast_head/siam.pt ARMS="hsv_cv learned_cv learned_handoff" ... bash eval/launch_tracking_ablation.sh
#   (learned_cv / learned_handoff are skipped with a message when FAST_HEAD_CKPT is unset)
#
# Env: CHECKPOINT, POINTING_HEAD (or TARGET_SOURCE=spawn = oracle seed), OUT, DEVICE, TRIALS, SEED,
#      SPEEDS, ARMS, CFG (Mode 2 = distractors, needed for wrong_object), WRIST_TRACKER (blob|numpy),
#      TRACK_NOISE (json/yaml; "fast_head": {"min_score": ...} / "learned": {...} for the learned arms),
#      FAST_HEAD_CKPT (m1_fast_head siam.pt), REPOINT_AFTER (learned re-point, default 15), EXTRA (extra eval_policy.py args, e.g. "--claim-timing on"),
#      DEBUG, FORESIGHT_PYTHON, WARMUP (filter frames before the first plan, default 9),
#      RESUME=1 (--resume: keep metrics.jsonl, skip finished episodes). n = 20 is a scout; claims need n >= 80 per cell.
#  Logs are APPENDED to $OUT/logs/<arm>.log (a rerun / resume never wipes the earlier log).
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${FORESIGHT_PYTHON:-/home/gpuadmin/anaconda3/envs/dynamicVLA_isaac/bin/python}"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
export PYTHONNOUSERSITE=1

CHECKPOINT="${CHECKPOINT:?set CHECKPOINT}"
OUT="${OUT:?set OUT}"
DEVICE="${DEVICE:-cuda:0}"
TRIALS="${TRIALS:-20}"
SEED="${SEED:-9000}"
CFG="${CFG:-$ROOT/sim/mode2_cfg.yaml}"
TARGET_SOURCE="${TARGET_SOURCE:-pointing}"
WRIST_TRACKER="${WRIST_TRACKER:-blob}"
# shellcheck disable=SC2206
SPEEDS=(${SPEEDS:-0.0 0.10 0.15 0.20})
# shellcheck disable=SC2206
ARMS=(${ARMS:-hsv_kalman hsv_cv handoff})
# shellcheck disable=SC2206
EXTRA_ARGS=(${EXTRA:-})
DEBUG_FLAG=()
[[ "${DEBUG:-0}" == "1" ]] && DEBUG_FLAG=(--debug)
SEED_ARGS=(--target-source "$TARGET_SOURCE")
if [[ "$TARGET_SOURCE" == "pointing" ]]; then
  SEED_ARGS+=(--pointing-head "${POINTING_HEAD:?set POINTING_HEAD (or TARGET_SOURCE=spawn)}")
fi
# Same warm-up on every arm (fair: same object travel before the first plan). 9 = CV fit
# min_frames − 1, so the CV-fit arms (cv / handoff) start from a valid fit.
WARMUP_ARGS=(--filter-warmup-frames "${WARMUP:-9}")
NOISE_ARGS=()
if [[ -n "${TRACK_NOISE:-}" ]]; then
  NOISE_ARGS=(--track-noise "$TRACK_NOISE")
  echo "[tracking] track noise file: $TRACK_NOISE"
else
  echo "[tracking] track noise file: none (code placeholders)"
fi
RESUME_ARGS=()
[[ "${RESUME:-0}" == "1" ]] && RESUME_ARGS=(--resume)

# Same GPU rule as the other launchers: hide the other cards.
if [[ "$DEVICE" =~ ^cuda:([0-9]+)$ ]]; then
  export CUDA_VISIBLE_DEVICES="${BASH_REMATCH[1]}"
fi

mkdir -p "$OUT/logs"
FAILS=0
LEARNED_ARGS=(--fast-head-ckpt "${FAST_HEAD_CKPT:-}" --repoint-after "${REPOINT_AFTER:-15}")
RAN_ARMS=()
for arm in "${ARMS[@]}"; do
  if [[ "$arm" == learned_cv || "$arm" == learned_handoff ]] && [[ -z "${FAST_HEAD_CKPT:-}" ]]; then
    echo "[tracking] skip $arm: set FAST_HEAD_CKPT=<m1_fast_head siam.pt> to run the learned arms"
    continue
  fi
  case "$arm" in
    hsv_kalman) TRK=(--track-mode kalman) ;;
    hsv_cv) TRK=(--track-mode cv) ;;
    learned_cv) TRK=(--static-tracker learned "${LEARNED_ARGS[@]}" --track-mode cv) ;;
    handoff) TRK=(--track-mode handoff --wrist-track on --wrist-tracker "$WRIST_TRACKER") ;;
    learned_handoff) TRK=(--static-tracker learned --wrist-tracker learned "${LEARNED_ARGS[@]}"
                          --track-mode handoff --wrist-track on) ;;
    *) echo "[tracking] unknown arm $arm" >&2; exit 2 ;;
  esac
  echo "[tracking] $arm → $OUT/$arm (checkpoint=$CHECKPOINT seed=$SEED trials=$TRIALS speeds=${SPEEDS[*]})"
  echo "===== [tracking] $(date -Is) start $arm noise=${TRACK_NOISE:-none} =====" >>"$OUT/logs/$arm.log"
  "$PY" "$ROOT/scripts/eval_policy.py" \
    --checkpoint "$CHECKPOINT" \
    --headless --enable_cameras --device cuda:0 \
    -c "$CFG" \
    --speeds "${SPEEDS[@]}" \
    --trials-per-speed "$TRIALS" \
    --seed "$SEED" \
    --n-action-steps 8 \
    --cond-source filter "${SEED_ARGS[@]}" \
    "${TRK[@]}" "${WARMUP_ARGS[@]}" "${NOISE_ARGS[@]}" \
    ${RESUME_ARGS[@]+"${RESUME_ARGS[@]}"} "${EXTRA_ARGS[@]}" "${DEBUG_FLAG[@]}" \
    -o "$OUT/$arm" >>"$OUT/logs/$arm.log" 2>&1
  rc=$?
  echo "[tracking] $arm exit=$rc"
  RAN_ARMS+=("$arm")
  [[ $rc -ne 0 ]] && FAILS=$((FAILS + 1))
done

ARM_DIRS=()
for arm in ${RAN_ARMS[@]+"${RAN_ARMS[@]}"}; do
  [[ -f "$OUT/$arm/metrics.jsonl" ]] && ARM_DIRS+=("$OUT/$arm")
done
if [[ ${#ARM_DIRS[@]} -gt 0 ]]; then
  "$PY" "$ROOT/eval/summarize_tracking.py" "${ARM_DIRS[@]}" --json "$OUT/summary.json"
  "$PY" "$ROOT/eval/summarize_tracking.py" "${ARM_DIRS[@]}" --by-speed --json "$OUT/summary_by_speed.json"
fi
exit "$FAILS"

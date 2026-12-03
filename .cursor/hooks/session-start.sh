#!/usr/bin/env bash
# sessionStart: set lab env vars + inject brief context for new agent sessions.
set -uo pipefail

root="/home/gpuadmin/Desktop/foresight"
ctx="Foresight lab (design v3). Source of truth: foresight_docs/DESIGN_V3.md. Tasks: foresight_docs/TASKS.md. Contract: AGENTS.md + .cursor/rules/15-own-the-stack.mdc. Two loops: slow VLA (point + relative d_k) + fast tracker re-anchor @ 30 Hz. Gates: M1 then claim (n>=80). Tag Tasks: WORKSTREAM: sim-scene|perception|policy|control|eval|explore. Plain English."


if command -v jq >/dev/null 2>&1; then
  jq -n \
    --arg root "$root" \
    --arg design "$root/foresight_docs/DESIGN_V3.md" \
    --arg tasks "$root/foresight_docs/TASKS.md" \
    --arg agents "$root/AGENTS.md" \
    --arg isaac "/home/gpuadmin/Desktop/IsaacLab" \
    --arg ctx "$ctx" \
    '{
      env: {
        FORESIGHT_ROOT: $root,
        FORESIGHT_DESIGN: $design,
        FORESIGHT_TASKS: $tasks,
        FORESIGHT_AGENTS: $agents,
        ISAACLAB_PATH: $isaac
      },
      additional_context: $ctx
    }'
else
  printf '{"env":{"FORESIGHT_ROOT":"%s","ISAACLAB_PATH":"/home/gpuadmin/Desktop/IsaacLab"},"additional_context":"%s"}\n' "$root" "$ctx"
fi
exit 0

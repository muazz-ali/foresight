"""Guard: a config read with a code default must name a key some yaml defines.

Why: 9468ab8 dropped yaml keys; `.get(key, default)` hid it (close speed gate,
policy Δ). A default for a key no yaml sets is a silent fork of the config.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
# Receivers that hold yaml config (not episode meta / json rows / live objects).
CFG_RECV = re.compile(
    r"^(self\._p|self\.cfg|scene\.cfg|cfg|sc|scene|scene_cfg|robot|robot_cfg|robot_yaml"
    r"|ct|sm|sm_cfg|lighting|ga|ch|wc|pol|policy|sim)\b"
)
ALLOWLIST = {
    # Optional override; default = the chase-box z (grasp_xyz_ok_m[2]) by design.
    "close_z_ok_m",
    # Optional; default true is documented in sim/cfg/state_machine.yaml header.
    "close_at_object_center",
    # B1 obs-delay pre-shape tuning; only read on the old-frame path, code value is the tuned one.
    "pre_shape_slack_m", "pre_shape_max_open_m",
    # Placeholder only: the expert sets the real table Z every episode.
    "table_height",
    # Latch sample cap (memory bound, not an experiment knob).
    "max_samples",
    # Removed wrist tilt option (2026-12-20): read only so an old yaml with tilt_deg != 0 is refused.
    "tilt_deg",
}


def _yaml_keys() -> set[str]:
    keys: set[str] = set()

    def walk(node) -> None:
        if isinstance(node, dict):
            keys.update(str(k) for k in node)
            for v in node.values():
                walk(v)

    for p in [*ROOT.glob("sim/**/*.yaml"), *ROOT.glob("policy/configs/*.yaml")]:
        walk(yaml.safe_load(p.read_text()))
    return keys


def _defaulted_reads():
    for d in ("sim", "control", "interfaces"):
        for path in (ROOT / d).rglob("*.py"):
            for n in ast.walk(ast.parse(path.read_text())):
                if not (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                        and len(n.args) == 2 and isinstance(n.args[0], ast.Constant)
                        and isinstance(n.args[0].value, str)):
                    continue
                recv = ast.unparse(n.func.value)
                if (n.func.attr == "_f" and recv == "self") or (
                    n.func.attr == "get" and CFG_RECV.match(recv)
                ):
                    yield f"{path.relative_to(ROOT)}:{n.lineno}", n.args[0].value


def test_defaulted_cfg_reads_name_yaml_keys():
    keys = _yaml_keys()
    missing = [f"{loc} {k!r}" for loc, k in _defaulted_reads() if k not in keys | ALLOWLIST]
    assert not missing, "config read with a default for a key no yaml defines:\n" + "\n".join(missing)

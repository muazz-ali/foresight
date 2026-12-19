"""Frozen LeRobot feature schema for Foresight 

This file is the one place that says what the numbers mean.
Convert, train, and infer must all read the same layout from here.
If they disagree, the model reads the wrong slots and fails with no error.

What the policy sees as "state" (14 numbers):
  * 8 robot numbers: hand XYZ (3), hand rotation (4), gripper (1).
  * 5 "future object" numbers: p̂x, p̂y, p̂z, vx, vy (``interfaces.state``
    CONDITIONING_LAYOUT). p̂z = object centre height (tracker), not the expert's
    grasp latch. From the latch L: p̂ = frozen anchor, v = latched v̂; from hold H: v = 0.
  * 1 Δ_est (s): the predicted delay the pack and the label chunk were built for
    (DESIGN_V3 §3.1). Train: Δ = shift·dt; eval: the measured/expected delay.

Label/anchor contract (2026-12-19): ``foresight_docs/DESIGN_V3.md`` §4.
"""

from __future__ import annotations

from interfaces.state import CONDITIONING_DIM, CONDITIONING_LAYOUT

# Sizes. Everything else in policy/ asserts against these.
PROPRIO_DIM = 8  # ee_pos(3) + ee_quat_wxyz(4) + gripper(1)
ORACLE_DIM = 14  # perfect sim object state saved per frame (see ORACLE_NAMES)
ACTION_DIM = 8   # same layout as PROPRIO: target hand pose + gripper
DELTA_EST_DIM = 1  # Δ_est seconds, last state slot
STATE_DIM = PROPRIO_DIM + CONDITIONING_DIM + DELTA_EST_DIM  # 14
DELTA_EST_NAME = "delta_est_s"
# Per-frame latch / hold info written by convert (aux, never fed raw to the model),
# DESIGN_V3 §4.1 item 3. L = anchor latch (first frame after the closed-gripper run
# that leads to the hold starts), H = hold confirmed (first held frame):
#   hold_anchor = object position at L (NaN if never held);
#   latch_velocity = object XY velocity at L (NaN if never held);
#   frames_to_latch = L − this frame index, frames_to_hold = H − this frame index
#   (HOLD_NEVER if never held).
HOLD_ANCHOR_NAMES = ["hold_x", "hold_y", "hold_z"]
LATCH_VEL_NAMES = ["latch_vx", "latch_vy"]
HOLD_NEVER = 1_000_000.0

# Names are only labels for humans and LeRobot meta. Order must match the data.
PROPRIO_NAMES = [
    "ee_pos_x",
    "ee_pos_y",
    "ee_pos_z",
    "ee_rot_qw",
    "ee_rot_qx",
    "ee_rot_qy",
    "ee_rot_qz",
    "gripper",
]
ACTION_NAMES = list(PROPRIO_NAMES)  # action = the pose we want next, same slots
CONDITIONING_NAMES = list(CONDITIONING_LAYOUT)  # the 4 future-object numbers
# Oracle = perfect object info from the sim. Saved so training can rebuild the
# 4 numbers with any look-ahead and fresh noise. The policy never sees it directly.
ORACLE_NAMES = [
    "position_x",
    "position_y",
    "position_z",
    "velocity_x",
    "velocity_y",
    "velocity_z",
    "cov_px",
    "cov_py",
    "cov_pz",
    "cov_vx",
    "cov_vy",
    "cov_vz",
    "timestamp",
    "valid",
]

# Two cameras: a fixed front one and one on the wrist. Same size as collected.
IMG_H = 360
IMG_W = 480
DEFAULT_FPS = 30  # = 1/dt of sim/cfg/collect.yaml; Δ ticks and forecast steps use 1/fps


POINTING_NAMES = ["u_px", "v_px", "half_w_px", "half_h_px"]  # static_cam target box
# Same box in the wrist image (H5 ``point_box_wrist``); NaN when the target centre
# is outside the wrist image / behind it — then ``pointing_wrist_valid`` = 0.
POINTING_WRIST_NAMES = ["wrist_u_px", "wrist_v_px", "wrist_half_w_px", "wrist_half_h_px"]


def make_features(
    *,
    include_aux: bool = True,
    include_pointing: bool = False,
    include_pointing_wrist: bool = False,
) -> dict:
    """LeRobot feature dict. Aux = conditioning + oracle_state (for train-time aug).

    Plain words: state here is only the 8 robot numbers. The 4 object numbers
    are stored on the side ("aux") and glued on at train time by
    policy/transforms.py, so we can add noise to them.
    """
    features: dict = {
        "observation.state": {
            "dtype": "float32",
            "shape": (PROPRIO_DIM,),
            "names": PROPRIO_NAMES,
        },
        "action": {
            "dtype": "float32",
            "shape": (ACTION_DIM,),
            "names": ACTION_NAMES,
        },
        # mp4, not PNG: 1.3 vs 60 MB/episode, PSNR 42–44 dB (2026-12-19, Mode 2 smoke).
        "observation.images.static_cam": {
            "dtype": "video",
            "shape": (IMG_H, IMG_W, 3),
            "names": ["height", "width", "channel"],
        },
        "observation.images.wrist_cam": {
            "dtype": "video",
            "shape": (IMG_H, IMG_W, 3),
            "names": ["height", "width", "channel"],
        },
    }
    if include_aux:
        # Clean 4 numbers as logged by the sim (what the policy would see with no noise).
        features["observation.conditioning"] = {
            "dtype": "float32",
            "shape": (CONDITIONING_DIM,),
            "names": CONDITIONING_NAMES,
        }
        features["observation.oracle_state"] = {
            "dtype": "float32",
            "shape": (ORACLE_DIM,),
            "names": ORACLE_NAMES,
        }
        features["observation.hold_anchor"] = {
            "dtype": "float32",
            "shape": (3,),
            "names": HOLD_ANCHOR_NAMES,
        }
        features["observation.latch_velocity"] = {
            "dtype": "float32",
            "shape": (2,),
            "names": LATCH_VEL_NAMES,
        }
        features["observation.frames_to_latch"] = {
            "dtype": "float32",
            "shape": (1,),
            "names": ["frames_to_latch"],
        }
        features["observation.frames_to_hold"] = {
            "dtype": "float32",
            "shape": (1,),
            "names": ["frames_to_hold"],
        }
    if include_pointing:
        # VLA pointing label (DESIGN_V3 §3): target centre + half box in static_cam px.
        features["observation.pointing"] = {
            "dtype": "float32",
            "shape": (len(POINTING_NAMES),),
            "names": POINTING_NAMES,
        }
    if include_pointing_wrist:
        # Wrist-image target box (NaN kept as NaN when invalid) + 0/1 validity.
        features["observation.pointing_wrist"] = {
            "dtype": "float32",
            "shape": (len(POINTING_WRIST_NAMES),),
            "names": POINTING_WRIST_NAMES,
        }
        features["observation.pointing_wrist_valid"] = {
            "dtype": "float32",
            "shape": (1,),
            "names": ["pointing_wrist_valid"],
        }
    return features


def h5_pointing_flags(f) -> tuple[bool, bool]:
    """(has static ``point_box``, has wrist ``point_box_wrist`` + ``point_wrist_valid``)."""
    return "point_box" in f, ("point_box_wrist" in f and "point_wrist_valid" in f)


def pointing_frame_fields(f, j: int, *, include_pointing: bool, include_pointing_wrist: bool) -> dict:
    """Pointing columns of LeRobot frame ``j`` = H5 obs row ``j`` (§4.1 alignment).

    Static box as logged (no invalid case: the target is always in the static view).
    Wrist box keeps NaN when invalid; validity is a separate 0/1 column.
    """
    import numpy as np

    out: dict = {}
    if include_pointing:
        out["observation.pointing"] = np.asarray(f["point_box"][j], dtype=np.float32)
    if include_pointing_wrist:
        out["observation.pointing_wrist"] = np.asarray(f["point_box_wrist"][j], dtype=np.float32)
        out["observation.pointing_wrist_valid"] = np.asarray(
            [1.0 if bool(f["point_wrist_valid"][j]) else 0.0], dtype=np.float32
        )
    return out


_INSTR_CACHE: dict | None = None


def _load_instructions() -> dict:
    """Load ``policy/configs/instructions.yaml`` once (templates per fruit)."""
    global _INSTR_CACHE
    if _INSTR_CACHE is not None:
        return _INSTR_CACHE
    from pathlib import Path

    import yaml

    path = Path(__file__).resolve().parent / "configs" / "instructions.yaml"
    if not path.is_file():
        _INSTR_CACHE = {}
        return _INSTR_CACHE
    with path.open() as f:
        _INSTR_CACHE = yaml.safe_load(f) or {}
    return _INSTR_CACHE


# Longer names first so "tangerine" is not read as "orange".
# Mode-2 cubes first so "red cube" / ``cube_red`` map before fruit stems.
# beer before can so "beer" is not swallowed by a short "can" match.
_OBJECT_KEYS = (
    "cube_blue",
    "cube_red",
    "cube_green",
    "cube_yellow",
    "tangerine",
    "avocado",
    "orange",
    "apple",
    "peach",
    "lemon",
    "onion",
    "beer",
    "bottle",
    "kiwi",
    "lime",
    "egg",
    "cup",
    "can",
)
_CONTAINER_KEYS = ("basket", "bowl", "box")
_CUBE_COLORS = ("blue", "red", "green", "yellow")


def _stem(name: str | None, fallback: str) -> str:
    """Letters only, so ``apple12`` becomes ``apple``."""
    raw = (name or fallback).strip().lower()
    return "".join(ch for ch in raw if ch.isalpha()) or fallback


def _compose_cfg() -> dict:
    data = _load_instructions()
    return (data.get("compose") or {}) if isinstance(data, dict) else {}


def object_key(name: str | None) -> str:
    """Map a category or a full sentence onto a template key."""
    low = (name or "").strip().lower()
    # Compose phrases first, longest first ("block that is red" before any short match).
    phrases = sorted(
        ((ph.lower(), k) for k, lst in (_compose_cfg().get("names") or {}).items() for ph in lst),
        key=lambda x: -len(x[0]),
    )
    for ph, k in phrases:
        if f" {ph} " in f" {low.replace(',', ' ').replace('.', ' ').replace('?', ' ')} ":
            return k
    # Mode 2: ``cube_red`` folder or "Grasp the red cube …"
    for color in _CUBE_COLORS:
        token = f"cube_{color}"
        if token in low.replace(" ", "_") or f"{color} cube" in low:
            return token
        if _stem(low, "") == f"cube{color}":
            return token
    key = _stem(name, "object")
    for name_i in _OBJECT_KEYS:
        if name_i.startswith("cube_"):
            continue
        if key == name_i or key.startswith(name_i) or name_i in low:
            return name_i
    return key


def container_word(name: str | None) -> str:
    """Bowl / box / basket word used inside a task sentence."""
    data = _load_instructions()
    containers = (data.get("containers") or {}) if isinstance(data, dict) else {}
    key = _stem(name, "bowl")
    low = (name or "").lower()
    for name_i in _CONTAINER_KEYS:
        if key == name_i or name_i in low:
            key = name_i
            break
    return str(containers.get(key, containers.get("default", "bowl")))


def _format_task(obj_key: str, ctr_word: str, *, seed: int | None) -> str:
    """One random wording for this object + container. Noun stays in the sentence."""
    data = _load_instructions()
    rng = __import__("random").Random(
        None if seed is None else int(seed)
    )
    comp = _compose_cfg()
    names = (comp.get("names") or {}).get(obj_key)
    if names:
        ctrs = (comp.get("containers") or {}).get(ctr_word) or [ctr_word]
        w = {k: rng.choice(list(comp[k])) for k in ("pick", "place", "prep")}
        return str(rng.choice(list(comp["patterns"]))).format(
            obj=rng.choice(list(names)), ctr=rng.choice(list(ctrs)), prep=w["prep"],
            pick=w["pick"], place=w["place"],
            Pick=w["pick"][:1].upper() + w["pick"][1:], Place=w["place"][:1].upper() + w["place"][1:],
        )
    templates = (data.get("templates") or {}) if isinstance(data, dict) else {}
    lines = templates.get(obj_key) or templates.get("default") or []
    if not lines:
        return f"Pick the {obj_key} and place it in the {ctr_word}."
    line = str(rng.choice(list(lines)))
    return line.format(object=obj_key, container=ctr_word)


def default_language(
    object_category: str | None,
    container_category: str | None,
    *,
    seed: int | None = None,
) -> str:
    """Pick a task string that names the object (apple ≠ tangerine) and container.

    Templates live in ``policy/configs/instructions.yaml``. Same object gets
    many wordings so the model cannot memorize one sentence. No seed → a
    stable pick (eval). Train redraws wording via ``paraphrase_task``.
    """
    obj = object_key(object_category)
    if seed is None:
        seed = __import__("zlib").crc32(obj.encode()) & 0xFFFF  # str hash() changes per process
    return _format_task(obj, container_word(container_category), seed=seed)


def paraphrase_task(task: str, *, seed: int | None = None) -> str:
    """Replace a saved task sentence with another wording of the same ask.

    Train calls this each batch. The object noun and the container stay, so
    the model has to read the words and match them to the picture — not one
    frozen phrase from the demo file.
    """
    text = str(task).strip()
    if not text:
        return text
    return _format_task(object_key(text), container_word(text), seed=seed)

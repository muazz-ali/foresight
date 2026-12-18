"""Franka Hand finger timing (SPEC-DERIVED) for the expert's predictive close gate.

Plain words: fingers do not shut instantly. Each finger moves at most 50 mm/s
and the command waits 30 ms before they move.

  t_contact ≈ t_cmd + s / v_finger
  nominal: 30 + 5/50 = 130 ms  (s = 5 mm per finger from w_pre)
"""

from __future__ import annotations


# Spec + assumed latencies (replace with measurements on the real Hand).
DEFAULT_V_FINGER_M_S = 0.050  # 50 mm/s per finger
DEFAULT_T_CMD_S = 0.030
DEFAULT_SLACK_PER_FINGER_M = 0.005  # s in w_pre = w_obj + 2·s


def nominal_t_contact_s(
    *,
    travel_per_finger_m: float = DEFAULT_SLACK_PER_FINGER_M,
    v_finger_m_s: float = DEFAULT_V_FINGER_M_S,
    t_cmd_s: float = DEFAULT_T_CMD_S,
) -> float:
    """Time from close command to pad contact (no force ramp).

    Nominal: 30 ms cmd + 5 mm / 50 mm/s = **130 ms**. Use this in the
    predictive close gate (``e + Δv·t_contact``), not the full 180 ms squeeze.
    """
    v = float(v_finger_m_s)
    if v <= 0.0:
        raise ValueError(f"v_finger_m_s must be > 0, got {v}")
    return float(t_cmd_s) + float(travel_per_finger_m) / v

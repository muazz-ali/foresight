"""Isaac-free tests for the intercept-servo sm.

Run from the repo root:  pytest tests/test_state_machine.py -v

Single-step and unit checks only. Closed-loop behavior (arm lag, reach,
contact) is checked in Isaac (C30 / B1 grid), not with a surrogate arm.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from interfaces.state import oracle_from_gt
from sim.state_machine import (
    AIM_BRANCHES,
    STAGE_APPROACH,
    STAGE_CARRY,
    STAGE_CLOSE,
    STAGE_DONE,
    STAGE_HOME,
    STAGE_LIFT,
    STAGE_LOWER,
    STAGE_OPEN,
    STAGE_RESET,
    PickPlaceStateMachine,
)

_REPO = Path(__file__).resolve().parents[1]
_YAML = _REPO / "sim" / "phase0_cfg.yaml"

CARRY = np.array([0.50, 0.30, 0.12], dtype=np.float64)
DROP = np.array([0.50, 0.30, 0.06], dtype=np.float64)


def load_cfg() -> dict:
    from interfaces.config import load_yaml

    return load_yaml(_YAML)


@pytest.fixture
def cfg() -> dict:
    """Shipped yaml (house throw + physics grasp)."""
    return load_cfg()


@pytest.fixture
def sm(cfg) -> PickPlaceStateMachine:
    m = PickPlaceStateMachine(cfg, dt=float(cfg["sim"]["dt"]))
    m.set_box_poses(CARRY, drop_pos=DROP)
    return m


def _state(pos, vel, t=0.0):
    return oracle_from_gt(np.asarray(pos, dtype=np.float64), np.asarray(vel, dtype=np.float64), t)


def _riding(sm, ee, vel):
    """Hand was one tick behind on the same track → |v_hand − v_obj| = 0 (B3 gate)."""
    sm._prev_ee = np.asarray(ee, dtype=np.float64) - np.asarray(vel, dtype=np.float64) * sm.dt
    return ee


# --------------------------------------------------------------- interception


def test_object_inside_base_circle_goes_home(sm):
    """One rule: object within 10 cm of the base → stop and go home."""
    assert sm.robot_base_safe_zone_m == pytest.approx(0.10, abs=1e-9)
    sm.stage = STAGE_APPROACH
    cmd = sm.step(
        _state([0.09, 0.0, 0.03], [-0.30, 0.0, 0.0]),
        np.array([0.40, 0.0, 0.40]),
        sm._down_quat,
    )
    assert cmd.stage == STAGE_HOME
    sm.stage = STAGE_APPROACH
    sm.reach_stopped = False
    cmd = sm.step(
        _state([0.15, 0.0, 0.03], [-0.30, 0.0, 0.0]),
        np.array([0.40, 0.0, 0.40]),
        sm._down_quat,
    )
    assert cmd.stage == STAGE_APPROACH


def test_lead_collapses_to_zero_when_on_top(sm):
    """Riding the object → horizon is pure lag compensation, not 0.25 s ahead.

    This is the v1 bug: a fixed 0.25 s lead parks the hand ``0.25 * v`` in front
    of the object (20 cm at 80 cm/s) and it never closes.
    """
    obj = np.array([0.55, 0.0, 0.03])
    for speed in (0.0, 0.20, 0.40, 0.80):
        vel = np.array([speed, 0.0, 0.0])
        ee_on_top = obj.copy()
        lead = sm._intercept_lead_s(ee_on_top, obj, vel)
        assert lead == pytest.approx(0.0, abs=1e-6), f"speed {speed}"


def test_delayed_ride_aims_at_p_now_not_base_tau(sm):
    """Under Δ: ride aim = p_now = p_delayed + v·Δ; no leftover +dt lead.

    Why: base_tau = Δ+tip_lag+dt left a v·dt ≈ 10 mm park line outside the
    10 mm ride box at 30 cm/s. DiffIK FF carries v̂_obj while aim sits on now.
    """
    sm.stage = STAGE_APPROACH
    sm.z_grasp = 0.036
    sm.set_aim_xy_bounds([[0.20, 0.90], [-0.40, 0.40]])
    delta = 0.30
    vel = np.array([0.30, 0.0, 0.0])
    # Delayed obs: object was here Δ ago; true now is + v·Δ.
    p_delayed = np.array([0.50, 0.0, 0.036])
    p_now = p_delayed + vel * delta
    ee = p_now.copy()  # already riding on now
    ee[2] = sm.z_grasp
    sm._prev_ee = ee - vel * sm.dt  # matched speed for gate
    cmd = sm.step(
        _state(p_delayed, vel),
        ee,
        sm._down_quat,
        delta_meas_s=delta,
        ee_vel=vel,
    )
    assert cmd.stage in (STAGE_APPROACH, STAGE_CLOSE)
    # Inside the 2 mm box aim = p_now (= ee here); DiffIK FF carries v̂_obj.
    assert cmd.position[0] == pytest.approx(float(p_now[0]), abs=1e-6)
    assert cmd.velocity is not None
    assert cmd.velocity[0] == pytest.approx(0.30, abs=1e-9)  # DiffIK FF = v̂_obj


def test_inside_close_box_closes_and_holds_the_hand(sm):
    """Inside 2 mm the fingers close, and the hand is not yanked to a new aim."""
    sm.stage = STAGE_APPROACH
    sm.z_grasp = 0.036
    sm.set_aim_xy_bounds([[0.20, 0.90], [-0.40, 0.40]])
    vel = np.array([0.30, 0.0, 0.0])
    obj = np.array([0.55, 0.0, 0.036])
    ee = obj + np.array([0.0015, -0.0015, 0.0])
    cmd = sm.step(
        _state(obj, vel), ee, sm._down_quat,
        delta_meas_s=0.0, ee_vel=vel.copy(),  # riding: speeds match (close gate)
    )
    assert cmd.stage == STAGE_CLOSE
    assert cmd.position[0] == pytest.approx(float(ee[0]), abs=1e-6)
    assert cmd.position[1] == pytest.approx(float(ee[1]), abs=1e-6)


def test_delayed_ride_settle_is_p_now(sm):
    """Delayed ride aim = p_now: no forecast(delayed, Δ+dt), no hand-written +dt."""
    sm.stage = STAGE_APPROACH
    sm.z_grasp = 0.036
    sm.ride_k = 0.0  # isolate the settle lead
    sm.set_aim_xy_bounds([[0.20, 0.90], [-0.40, 0.40]])
    delta = 0.30
    vel = np.array([0.30, 0.0, 0.0])
    p_delayed = np.array([0.50, 0.0, 0.036])
    p_now = p_delayed + vel * delta
    # Outside 2 mm hold, inside chase box.
    ee = p_now + np.array([-0.005, 0.0, 0.0])
    ee[2] = sm.z_grasp
    sm._prev_ee = ee - vel * sm.dt
    cmd = sm.step(
        _state(p_delayed, vel),
        ee,
        sm._down_quat,
        delta_meas_s=delta,
        ee_vel=vel,
    )
    assert cmd.position[0] == pytest.approx(float(p_now[0]), abs=1e-6)


def test_zero_delay_ride_settle_is_p_now(sm):
    """Δ≈0 near_ok settle matches delayed: aim = p_now, no +dt.

    Why: with DiffIK FF a +v·dt settle parks the hand ahead of the 2 mm box.
    """
    sm.stage = STAGE_APPROACH
    sm.z_grasp = 0.036
    sm.ride_k = 0.0  # isolate the settle lead
    sm.set_aim_xy_bounds([[0.20, 0.90], [-0.40, 0.40]])
    vel = np.array([0.30, 0.0, 0.0])
    obj = np.array([0.55, 0.0, 0.036])
    # Sit in the chase box, outside the 2 mm close box (ride pull off here).
    ee = obj + np.array([-0.005, 0.0, 0.0])
    ee[2] = sm.z_grasp
    sm._prev_ee = ee - vel * sm.dt
    cmd = sm.step(
        _state(obj, vel),
        ee,
        sm._down_quat,
        delta_meas_s=0.0,
        ee_vel=vel,
    )
    assert cmd.position[0] == pytest.approx(float(obj[0]), abs=1e-6)


def test_delayed_chase_travel_from_p_now_no_double_delta(sm):
    """Far chase under Δ: travel solved from p_now; aim ≠ p + v·(Δ+dt) leftover."""
    sm.stage = STAGE_APPROACH
    sm.set_aim_xy_bounds([[0.20, 1.20], [-0.40, 0.40]])
    delta = 0.30
    vel = np.array([0.30, 0.0, 0.0])
    p_delayed = np.array([0.70, 0.0, 0.03])
    p_now = p_delayed + vel * delta
    ee = np.array([0.40, 0.0, 0.40])  # far behind
    cmd = sm.step(
        _state(p_delayed, vel),
        ee,
        sm._down_quat,
        delta_meas_s=delta,
    )
    # Aim should be ahead of p_now by travel·v, not stuck at v·dt past p_now.
    # Full double-count lead would put aim near p_delayed + v*(Δ + travel + tau).
    assert cmd.position[0] > float(p_now[0]) - 1e-6
    leftover_dt = float(p_now[0] + vel[0] * sm.dt)
    # Must not be the old park line (p_now + v·dt) when still far — travel binds.
    assert abs(float(cmd.position[0]) - leftover_dt) > 0.02


def _far_chase_cmd(sm, delta):
    """One far-chase step with the object's true *now* fixed at x = 0.79."""
    sm.reset()
    sm.stage = STAGE_APPROACH
    sm.set_aim_xy_bounds([[0.20, 1.20], [-0.40, 0.40]])
    vel = np.array([0.30, 0.0, 0.0])
    p_now = np.array([0.79, 0.0, 0.03])
    p_obs = p_now - vel * delta
    ee = np.array([0.40, 0.0, 0.40])  # far behind
    cmd = sm.step(
        _state(p_obs, vel),
        ee,
        sm._down_quat,
        delta_meas_s=delta,
    )
    return cmd, sm.aim_branch


def test_far_chase_same_formula_for_zero_and_delayed(sm):
    """Δ=0 and Δ>0 far chase both aim at p_now + v·travel.

    Why: a Δ=0-only +dt lead made Δ=0 cells run different code from Δ>0.
    """
    cmd0, br0 = _far_chase_cmd(sm, 0.0)
    cmd3, br3 = _far_chase_cmd(sm, 0.30)
    assert br0 == br3 == "far_chase"
    assert cmd0.position[:2] == pytest.approx(cmd3.position[:2], abs=1e-9)


def test_aim_branch_flag_per_tick(sm):
    """Expert reports which aim branch ran; 'none' when no chase aim is built."""
    sm.stage = STAGE_DONE
    sm.step(_state([0.55, 0.0, 0.03], [0.0, 0.0, 0.0]), np.array([0.4, 0.0, 0.4]), sm._down_quat)
    assert sm.aim_branch == "none"
    assert sm.aim_branch in AIM_BRANCHES
    _, br = _far_chase_cmd(sm, 0.10)
    assert br == "far_chase"


def test_transport_command_moves_at_most_the_speed_cap(sm):
    """Smoke 2026-12-13: carry/home jumped (hand 1.5 m/s). Commanded point walks ≤ cap·dt."""
    sm.stage = STAGE_CARRY
    ee = np.array([0.55, -0.10, 0.20])
    cap = sm.transport_speed_max_m_s * sm.dt
    prev = ee.copy()
    for _ in range(5):  # hand held still: the command alone must not jump
        cmd = sm.step(_state(ee + [0.0, 0.0, -0.03], [0.0, 0.0, 0.0]), ee, sm._down_quat)
        assert cmd.stage == STAGE_CARRY
        assert float(np.linalg.norm(cmd.position - prev)) <= cap + 1e-9
        prev = np.asarray(cmd.position, dtype=np.float64)
    assert float(np.linalg.norm(prev - ee)) == pytest.approx(5 * cap, abs=1e-9)
    # Chase stages are not rate-limited, and leaving transport clears the point.
    sm.stage = STAGE_APPROACH
    sm.step(_state([0.55, 0.0, 0.03], [0.0, 0.0, 0.0]), np.array([0.4, 0.0, 0.4]), sm._down_quat)
    assert sm._transport_cmd is None


def test_start_chases_on_the_first_step(sm):
    """Stage 0 does not sit at home. The first step is already the chase."""
    sm.reset()
    assert sm.stage == STAGE_RESET
    sm.step(_state([0.55, 0.0, 0.03], [0.0, 0.0, 0.0]), np.array([0.4, 0.0, 0.4]), sm._down_quat)
    assert sm.stage == STAGE_APPROACH
    assert sm.aim_branch != "none"


def test_lead_is_capped_at_lookahead_when_far(sm):
    """Far away → the yaml look-ahead cap binds (no +dt).

    Hand at 2.5 m/s needs >1.0 m of travel before the 400 ms cap binds.
    """
    obj = np.array([1.20, 0.50, 0.03])
    ee = np.array([0.20, 0.0, 0.55])
    assert sm.max_aim_ahead_s == pytest.approx(0.40, abs=1e-9)
    for speed in (0.20, 0.40, 0.80):
        lead = sm._intercept_lead_s(ee, obj, np.array([0.0, speed, 0.0]))
        assert lead == pytest.approx(sm.max_aim_ahead_s, abs=1e-6)


def test_approach_aims_ahead_of_a_moving_object(sm):
    """APPROACH command leads the object; Z aims at z_grasp (p̂z), not centre."""
    sm.stage = STAGE_APPROACH
    obj = np.array([0.55, 0.08, 0.03])
    vel = np.array([0.0, -0.40, 0.0])
    cmd = sm.step(_state(obj, vel), np.array([0.45, 0.0, 0.40]), sm._down_quat)
    assert cmd.position[1] < obj[1] - 0.05, "command must lead a 40 cm/s object"
    assert sm.z_grasp is not None
    assert cmd.position[2] == pytest.approx(sm.z_grasp)


def test_z_grasp_is_object_centre(sm):
    """Expert close height is object centre (height/2), never a depth latch."""
    sm.set_object_half_height(0.036, z_table=0.0)
    obj = np.array([0.55, 0.0, 0.036])
    # Even with a high hand, p̂z must stay on the fruit centre (smoke bug was ~18 cm).
    zg = sm._update_z_grasp(np.array([0.55, 0.0, 0.40]), obj)
    assert zg == pytest.approx(0.036, abs=1e-6)
    assert sm.close_at_object_center is True


def test_close_gate_requires_hand_at_object_centre(sm):
    """Fingers only shut when EE Z is near object centre — not 14 cm above."""
    sm.stage = STAGE_APPROACH
    obj = np.array([0.55, 0.0, 0.036])
    vel = np.array([0.0, 0.0, 0.0])
    # Mid-air (old bug height): must NOT enter CLOSE.
    high = np.array([obj[0], obj[1], 0.177])
    cmd_hi = sm.step(_state(obj, vel), high, sm._down_quat)
    assert cmd_hi.stage == STAGE_APPROACH
    # At centre: CLOSE.
    at = np.array([obj[0], obj[1], obj[2]])
    cmd = sm.step(_state(obj, vel), at, sm._down_quat)
    assert cmd.stage == STAGE_CLOSE


def test_z_gate_honors_yaml_not_z_slack_half(sm):
    """Close Z tol is grasp_xyz_ok_m[2] (12 mm), not claim z_slack/2 (2.5 mm).

    Why: a 30 cm/s smoke near-hit (8.8 mm above centre) never closed when the
    gate was clamped to 2.5 mm, then the object hit the pedestal.
    """
    sm.stage = STAGE_APPROACH
    obj = np.array([0.55, 0.0, 0.036])
    vel = np.zeros(3)
    zg = sm._update_z_grasp(obj.copy(), obj)
    assert sm.grasp_xyz_ok_m[2] == pytest.approx(0.012, abs=1e-9)
    # 8 mm above centre: inside yaml box + XY settled → CLOSE.
    near = _riding(sm, np.array([obj[0], obj[1], zg + 0.008]), vel)
    assert sm.step(_state(obj, vel), near, sm._down_quat).stage == STAGE_CLOSE
    # 13 mm above: outside yaml Z box → stay intercept.
    sm.stage = STAGE_APPROACH
    sm.timer_s = 0.0
    far = _riding(sm, np.array([obj[0], obj[1], zg + 0.013]), vel)
    assert sm.step(_state(obj, vel), far, sm._down_quat).stage == STAGE_APPROACH


def test_close_requires_xy_settle_2mm(sm):
    """B5: near the chase box is not enough — |dx|,|dy| must be ≤ close_xy_ok."""
    sm.stage = STAGE_APPROACH
    obj = np.array([0.55, 0.0, 0.036])
    vel = np.zeros(3)
    zg = sm._update_z_grasp(obj.copy(), obj)
    # 5 mm off in X: inside grasp_xyz_ok_m (10 mm) but outside close_xy_ok (2 mm).
    almost = _riding(sm, np.array([obj[0] + 0.005, obj[1], zg]), vel)
    assert sm.step(_state(obj, vel), almost, sm._down_quat).stage == STAGE_APPROACH
    # 1 mm off: settled → CLOSE.
    sm.stage = STAGE_APPROACH
    sm.timer_s = 0.0
    tight = _riding(sm, np.array([obj[0] + 0.001, obj[1], zg]), vel)
    assert sm.step(_state(obj, vel), tight, sm._down_quat).stage == STAGE_CLOSE


def test_inside_2mm_waits_until_speeds_match(sm):
    """Lock-v1 close: in the 2 mm box but |Δv| > 1.39 cm/s → keep riding; matched → close.

    Without this gate (9468ab8) C30 |Δv| at close went 0.99 → 1.76 cm/s (p95 1.88 > 1.39).
    """
    sm.stage = STAGE_APPROACH
    obj = np.array([0.55, 0.0, 0.036])
    vel = np.zeros(3)
    zg = sm._update_z_grasp(obj.copy(), obj)
    ee = np.array([obj[0] - 0.001, obj[1], zg])
    sm._prev_ee = ee - np.array([0.05, 0.0, 0.0]) * sm.dt  # hand still at ~5 cm/s
    assert sm.step(_state(obj, vel), ee, sm._down_quat).stage == STAGE_APPROACH
    sm._prev_ee = ee.copy()  # hand stopped with the object
    assert sm.step(_state(obj, vel), ee, sm._down_quat).stage == STAGE_CLOSE


def test_close_rides_object_xy(sm):
    """During CLOSE hold hand XY; DiffIK FF coasts with v̂_obj (no τ snap)."""
    sm.stage = STAGE_CLOSE
    sm.z_grasp = 0.036
    sm.timer_s = 0.0
    sm.set_aim_xy_bounds([[0.40, 0.90], [-0.20, 0.20]])
    obj = np.array([0.55, 0.0, 0.036])
    vel = np.array([0.50, 0.0, 0.0])
    ee = obj.copy()
    cmd = sm.step(_state(obj, vel), ee, sm._down_quat)
    assert cmd.stage == STAGE_CLOSE
    assert cmd.gripper_open == 0.0
    # Physics: coast until fingers shut; free only after finger_close_s.
    assert not cmd.attach_object and cmd.kinematic_object
    # Hold ee XY — forecast(tau) snap jerked s1003 off-center.
    assert cmd.position[0] == pytest.approx(float(ee[0]), abs=1e-6)
    assert cmd.position[2] == pytest.approx(0.036, abs=1e-6)
    # After finger travel, free to PhysX (attach).
    sm.stage = STAGE_CLOSE
    sm.timer_s = sm.finger_close_s + 1e-6
    cmd2 = sm.step(_state(obj, vel), ee, sm._down_quat)
    assert cmd2.attach_object and not cmd2.kinematic_object


def test_close_ff_is_xy_only(sm):
    """CLOSE feeds v̂_obj forward in XY only; a popping object's v_z is dropped.

    Why: the z FF fed the squeeze pop back into the hand, so close/lift labels
    depended on Δ (pop 13.5 mm at Δ0 vs 2.4 mm at Δ300).
    """
    sm.stage = STAGE_CLOSE
    sm.z_grasp = 0.036
    sm.timer_s = 0.0
    sm.set_aim_xy_bounds([[0.40, 0.90], [-0.20, 0.20]])
    obj = np.array([0.55, 0.0, 0.036])
    vel = np.array([0.30, -0.10, 0.25])  # squeeze pop: object moving up
    cmd = sm.step(_state(obj, vel), obj.copy(), sm._down_quat)
    assert cmd.stage == STAGE_CLOSE and cmd.kinematic_object
    np.testing.assert_allclose(cmd.velocity, [0.30, -0.10, 0.0], atol=1e-12)
    # Chase keeps the full v̂_obj.
    sm.reset()
    sm.stage = STAGE_APPROACH
    sm.set_aim_xy_bounds([[0.20, 1.20], [-0.40, 0.40]])
    cmd = sm.step(_state(obj, vel), np.array([0.40, 0.0, 0.40]), sm._down_quat)
    np.testing.assert_allclose(cmd.velocity, vel, atol=1e-12)


def test_p_now_uses_delta_meas(sm):
    """F2: p_now = p_delayed + v·Δ_meas, and the sm logs it."""
    sm.stage = STAGE_APPROACH
    sm.set_aim_xy_bounds([[0.20, 1.20], [-0.40, 0.40]])
    vel = np.array([0.30, 0.10, 0.0])
    p = np.array([0.60, 0.0, 0.03])
    sm.step(_state(p, vel), np.array([0.40, 0.0, 0.40]), sm._down_quat, delta_meas_s=0.137)
    np.testing.assert_allclose(sm.p_now[:2], p[:2] + vel[:2] * 0.137, atol=1e-12)


def test_intercept_aim_clips_to_table(sm):
    """Long lead must not command the hand past the table (ee-off-table)."""
    sm.stage = STAGE_APPROACH
    sm.set_aim_xy_bounds([[0.20, 0.80], [-0.25, 0.25]])
    obj = np.array([0.55, 0.0, 0.03])
    vel = np.array([0.0, 0.80, 0.0])  # 80 cm/s toward +Y
    ee = np.array([0.45, 0.0, 0.40])
    cmd = sm.step(_state(obj, vel), ee, sm._down_quat)
    assert cmd.position[1] <= 0.25 + 1e-9
    assert cmd.position[0] >= 0.20 - 1e-9
    assert cmd.position[0] <= 0.80 + 1e-9


def test_far_rim_spawn_still_chased(sm):
    """Object just past aim inset but inside escape box → keep chasing.

    Smoke lemon seed-50194 sat on the far rim past the 2 cm aim inset and the
    old escape check sent the sm home on frame 1.
    """
    sm.stage = STAGE_APPROACH
    sm.set_aim_xy_bounds([[0.12, 0.76], [-0.23, 0.23]])  # inset
    sm.set_escape_xy_bounds([[0.12, 0.80], [-0.25, 0.25]])  # full table
    obj = np.array([0.782, 0.072, 0.034])  # past aim xmax, inside escape
    vel = np.array([-0.15, -0.05, 0.0])
    ee = np.array([0.45, 0.0, 0.40])
    cmd = sm.step(_state(obj, vel), ee, sm._down_quat)
    assert cmd.stage == STAGE_APPROACH
    assert not sm._object_left_catch_box(obj)


def test_past_keepout_stops_chase(sm):
    """Object past the near-base escape edge → go home (no ee-off-table chase)."""
    sm.stage = STAGE_APPROACH
    sm.set_aim_xy_bounds([[0.12, 0.76], [-0.23, 0.23]])
    sm.set_escape_xy_bounds([[0.12, 0.80], [-0.25, 0.25]])
    obj = np.array([0.10, -0.14, 0.03])  # x < escape xmin keepout
    vel = np.array([-0.20, 0.0, 0.0])
    ee = np.array([0.45, 0.0, 0.40])
    cmd = sm.step(_state(obj, vel), ee, sm._down_quat)
    assert cmd.stage == STAGE_HOME


def test_forecast_coasts_straight(sm):
    """Forecast is constant-velocity coast — can leave the play band."""
    obj = np.array([0.65, 0.0, 0.03])
    vel = np.array([0.80, 0.0, 0.0])
    pred = sm._forecast(obj, vel, 0.25)
    np.testing.assert_allclose(pred, obj + vel * 0.25, atol=1e-9)


# ------------------------------------------------------------------- gating


def test_chase_gate_is_measured_against_the_object_not_the_aim(sm):
    """Hand on object XY at z_grasp closes, even though the aim leads."""
    sm.stage = STAGE_APPROACH
    obj = np.array([0.55, 0.0, 0.03])
    vel = np.array([0.80, 0.0, 0.0])
    zg = sm._update_z_grasp(obj.copy(), obj)
    ee = _riding(sm, np.array([obj[0], obj[1], zg]), vel)
    cmd = sm.step(_state(obj, vel), ee, sm._down_quat)
    assert cmd.stage == STAGE_CLOSE
    assert sm.grasp_err_xy is not None and sm.grasp_err_xy < 1e-6


def test_close_waits_for_a_speed_sample(sm):
    """No hand-speed sample yet (first tick) → the speed gate cannot pass: no close."""
    sm.stage = STAGE_APPROACH
    obj = np.array([0.55, 0.0, 0.03])
    vel = np.array([0.30, 0.0, 0.0])
    zg = sm._update_z_grasp(obj.copy(), obj)
    ee = np.array([obj[0], obj[1], zg])
    sm._prev_ee = None
    assert sm.step(_state(obj, vel), ee, sm._down_quat).stage == STAGE_APPROACH
    _riding(sm, ee, vel)
    assert sm.step(_state(obj, vel), ee, sm._down_quat).stage == STAGE_CLOSE


def test_grasp_xyz_ok_m_is_a_box(sm):
    """Gate uses |dx|, |dy|, |dz| — not a single XY norm alone."""
    obj = np.array([0.55, 0.0, 0.03])
    ok, _, _ = sm._grasp_gate_ok(obj.copy(), obj)
    assert ok
    just_out_x = obj + np.array([sm.grasp_xyz_ok_m[0] + 1e-4, 0.0, 0.0])
    assert not sm._grasp_gate_ok(just_out_x, obj)[0]
    just_out_z = obj + np.array([0.0, 0.0, sm.grasp_xyz_ok_m[2] + 1e-4])
    assert not sm._grasp_gate_ok(just_out_z, obj)[0]


def test_in_container_uses_the_arrival_box(sm):
    """Object counts as in the bowl when it is inside the same 30 mm box as arrival."""
    assert sm.place_xy_tol == pytest.approx(sm.arrived_m, abs=1e-9)
    assert sm._in_container(np.array([0.50 + sm.place_xy_tol - 0.005, 0.30, 0.05]))
    assert not sm._in_container(np.array([0.50 + sm.place_xy_tol + 0.005, 0.30, 0.05]))


def test_in_container_uses_box_footprint_when_size_given(sm):
    """Smoke 2026-12-13: fruit rolled 3–8 cm inside a 24×12 cm box; that is placed."""
    from sim.state_machine import BOX_WALL_M

    half = np.array([0.121, 0.061])
    sm.set_box_poses(CARRY, drop_pos=DROP, box_half_xy=half)
    c = np.asarray(CARRY, dtype=np.float64)
    inner = half - BOX_WALL_M
    assert sm._in_container(c + [0.084, 0.028, 0.0])       # kiwi seed: dx 8.4, dy 2.8 cm
    assert sm._in_container(c + [inner[0] - 1e-4, 0.0, 0.0])
    assert not sm._in_container(c + [inner[0] + 1e-3, 0.0, 0.0])
    assert not sm._in_container(c + [0.0, inner[1] + 1e-3, 0.0])
    # Ellipse: the AABB corner is outside (a round bowl's corner is table).
    assert not sm._in_container(c + [0.9 * inner[0], 0.9 * inner[1], 0.0])
    assert sm.place_xy_tol == pytest.approx(float(np.max(inner)))
    # A box (not round): the full inner rectangle; smoke 2026-12-19 onion rolled to a corner.
    sm.set_box_poses(CARRY, drop_pos=DROP, box_half_xy=half, round_footprint=False)
    assert sm._in_container(c + [0.9 * inner[0], 0.9 * inner[1], 0.0])
    assert not sm._in_container(c + [0.0, inner[1] + 1e-3, 0.0])
    assert sm.place_xy_tol >= float(np.hypot(*(0.9 * inner)))
    sm.set_box_poses(CARRY, drop_pos=DROP, box_half_xy=half)
    # No size → back to the arrival ball.
    sm.set_box_poses(CARRY, drop_pos=DROP)
    assert sm.place_xy_tol == pytest.approx(sm.arrived_m)
    assert not sm._in_container(c + [0.05, 0.0, 0.0])


def test_arrived_z_tol_is_looser_than_grasp_z(sm):
    """Carry / lower arrival (~30 mm) must not reuse the grasp close Z (~20 mm)."""
    assert sm.place_z_tol == pytest.approx(0.03, abs=1e-9)
    assert sm.place_z_tol > sm.grasp_z_tol


def test_go_home_rises_above_the_rim_before_crossing(sm):
    """After the drop, rise above the rim with XY held, then head to the start pose."""
    sm.transport_speed_max_m_s = 1e6  # goal geometry here; speed cap tested separately
    sm.stage = STAGE_HOME
    ee = np.array([0.50, 0.30, 0.06])
    obj = np.array([0.50, 0.30, 0.04])
    start = ee.copy()
    cmd = sm.step(_state(obj, np.zeros(3), 0.0), ee, sm._down_quat)
    assert np.allclose(cmd.position[:2], start[:2])
    assert cmd.position[2] == pytest.approx(sm._clear_z())
    assert not sm._home_crossing
    # Arrive at the clear pose (closed-loop arm lag is checked in Isaac, not here).
    ee = sm._rise_pose().copy()
    cmd = sm.step(_state(obj, np.zeros(3), sm.dt), ee, sm._down_quat)
    assert sm._home_crossing
    assert np.allclose(cmd.position, sm.init_pose[:3])


def test_go_home_does_not_cross_early_on_z_alone(sm):
    """A hand that only gains a little Z must keep rising — not cut diagonally home.

    Old gate used ``ee_z >= clear - arrived`` and started the home move while
    still inside the box walls (Mode-2 beer drag-out).
    """
    sm.transport_speed_max_m_s = 1e6  # goal geometry here; speed cap tested separately
    sm.stage = STAGE_HOME
    ee = np.array([0.50, 0.30, 0.06])
    obj = np.array([0.50, 0.30, 0.04])
    sm.step(_state(obj, np.zeros(3), 0.0), ee, sm._down_quat)
    clear = float(sm._clear_z())
    # Old Z-only gate would have crossed here (within arrived_m of clear).
    ee = np.array([0.50, 0.30, clear - sm.arrived_m + 0.005])
    cmd = sm.step(_state(obj, np.zeros(3), sm.dt), ee, sm._down_quat)
    assert not sm._home_crossing
    assert cmd.position[2] == pytest.approx(clear)
    assert np.allclose(cmd.position[:2], [0.50, 0.30])


def test_home_radius_is_a_ball_around_the_start(sm):
    """Episode can finish when the hand is inside 10 cm of the start pose."""
    assert sm.home_radius_m == pytest.approx(0.10, abs=1e-9)
    home = sm.init_pose[:3]
    assert sm._at_home(home + np.array([0.0, 0.0, 0.09]))
    assert not sm._at_home(home + np.array([0.0, 0.0, 0.11]))


def test_stuck_lower_keeps_trying(sm):
    """A lower that never arrives does not give up on its own. The 8 s episode clock does."""
    sm.lift_z = 0.20
    sm.stage = STAGE_LOWER
    ee = np.array([0.50, 0.30, 0.15])
    obj = ee - np.array([0.0, 0.0, 0.01])
    for i in range(int(2.0 / sm.dt)):
        stage = sm.step(_state(obj, np.zeros(3), i * sm.dt), ee, sm._down_quat).stage
        assert stage == STAGE_LOWER


def test_open_holds_the_hand_still(sm):
    sm.stage = STAGE_OPEN
    ee = np.array([0.50, 0.30, 0.09])
    obj = np.array([0.50, 0.30, 0.05])
    first = sm.step(_state(obj, np.zeros(3), 0.0), ee, sm._down_quat).position
    second = sm.step(_state(obj, np.zeros(3), sm.dt), ee + 0.003, sm._down_quat).position
    assert np.allclose(first, ee) and np.allclose(second, ee)


def test_chase_does_not_retry_on_its_own(sm):
    """A long chase stays in approach. The episode loop is the only timeout."""
    obj = np.array([1.40, 0.0, 0.03])  # unreachable
    ee = np.array([0.45, 0.0, 0.40])
    stages = []
    for i in range(int(4.0 / sm.dt)):
        cmd = sm.step(_state(obj, np.zeros(3), i * sm.dt), ee, sm._down_quat)
        stages.append(cmd.stage)
    assert sm.retries == 0
    assert set(stages) == {STAGE_APPROACH}


def test_only_clock_is_the_episode_window(sm):
    assert sm.episode_max_s == pytest.approx(8.0)
    assert not hasattr(sm, "stage_timeout_s")
    assert not hasattr(sm, "grasp_stage_timeout_s")
    assert not hasattr(sm, "max_retries")


def test_stage_schema_matches_the_constants():
    from sim.success import classify_failure
    from sim.state_machine import STAGE_SCHEMA

    assert STAGE_SCHEMA.done == STAGE_DONE
    assert STAGE_SCHEMA.lift == STAGE_LIFT
    assert sorted(STAGE_SCHEMA.names) == list(range(STAGE_RESET, STAGE_DONE + 1))
    # v1's numbering would mislabel a finished v2 episode as a failure.
    assert (
        classify_failure(
            success=True,
            max_stage=STAGE_DONE,
            object_z_min=0.03,
            object_z_max=0.20,
            object_z_end=0.06,
            schema=STAGE_SCHEMA,
        )
        == "success"
    )
    assert (
        classify_failure(
            success=False,
            max_stage=STAGE_CLOSE,
            object_z_min=0.03,
            object_z_max=0.03,
            object_z_end=0.03,
            schema=STAGE_SCHEMA,
        )
        == "too-late"
    )


def test_motion_coasts_straight():
    from sim.motion import kinematic_forecast

    pos, vel = np.array([0.69, 0.0, 0.03]), np.array([0.4, 0.0, 0.0])
    p, v = kinematic_forecast(pos, vel, 0.5, 0.04)
    np.testing.assert_allclose(p, pos + vel * 0.5, atol=1e-9)
    np.testing.assert_allclose(v, vel)


def test_slip_goes_home(sm):
    """Physics grasp: object far from the hand during lift → go home, no re-chase."""
    sm.stage = STAGE_LIFT
    sm.lift_z = 0.2
    ee = np.array([0.55, 0.0, 0.15])
    obj = np.array([0.55, 0.0, 0.03])  # 12 cm below the hand
    cmd = sm.step(_state(obj, np.zeros(3)), ee, sm._down_quat)
    assert cmd.stage == STAGE_HOME and sm.retries == 0
    # Held (object at the hand) keeps lifting.
    sm.stage = STAGE_LIFT
    cmd = sm.step(_state(ee.copy(), np.zeros(3)), ee, sm._down_quat)
    assert cmd.stage == STAGE_LIFT


def test_wrist_depth_cannot_override_gt_z(cfg):
    """Wrist depth must not replace Z gate (seed-260 stuck-arm / early-close bug)."""
    sm = PickPlaceStateMachine(cfg, dt=float(cfg["sim"]["dt"]))
    sm.set_box_poses(CARRY, drop_pos=DROP)
    obj = np.array([0.55, 0.0, 0.03])
    zg = sm._update_z_grasp(obj.copy(), obj)
    high = np.array([0.55, 0.0, zg + 0.06])  # too high vs z_grasp
    on_grasp = np.array([0.55, 0.0, zg])
    sm.stage = STAGE_APPROACH
    # Shallow wrist used to force a close here — that is no longer allowed.
    assert sm.step(_state(obj, np.zeros(3)), high, sm._down_quat, wrist_depth_m=0.05).stage == STAGE_APPROACH
    sm.stage = STAGE_APPROACH
    assert sm.step(_state(obj, np.zeros(3)), on_grasp, sm._down_quat, wrist_depth_m=0.30).stage == STAGE_CLOSE
    sm.stage = STAGE_APPROACH
    assert sm.step(_state(obj, np.zeros(3)), on_grasp, sm._down_quat, wrist_depth_m=float("nan")).stage == STAGE_CLOSE


def test_hover_over_bowl_is_not_success():
    """Stalled lower that freezes the object mid-air over the bowl must fail."""
    from sim.success import episode_success

    n = 20
    stages = np.full(n, STAGE_DONE, dtype=np.int64)
    # Lifted, finished stages, XY over bowl — but hovering at carry height.
    pos = np.tile([0.50, 0.30, 0.15], (n, 1)).astype(np.float64)
    pos[:5, 2] = 0.20  # peak lift
    cpos = np.tile([0.50, 0.30, 0.06], (n, 1)).astype(np.float64)
    ep = {"stage": stages, "object_pos": pos, "container_pos": cpos}
    assert episode_success(ep, container_xy=np.array([0.50, 0.30])) is False
    # Same run but object resting in/on the bowl.
    pos[:, 2] = 0.08
    pos[:5, 2] = 0.20
    assert episode_success(ep, container_xy=np.array([0.50, 0.30])) is True


def test_physics_grasp_helpers():
    from sim.physics_grasp import gripper_depth_m, xy_outside_box

    d = np.full((40, 60), np.inf, dtype=np.float32)
    assert np.isnan(gripper_depth_m(d)) and np.isnan(gripper_depth_m(None))
    d[35, 30] = 0.07  # bottom centre, between the fingertips
    d[20, 30] = 0.01  # image centre (table) is outside the window
    d[39, 2] = 0.01  # a fingertip in the bottom corner is outside too
    assert gripper_depth_m(d[..., None]) == pytest.approx(0.07, abs=1e-6)
    lo, hi = np.array([0.0, -0.5]), np.array([1.2, 0.5])
    assert not xy_outside_box([0.6, 0.0], lo, hi)
    assert xy_outside_box([1.3, 0.0], lo, hi) and xy_outside_box([0.6, -0.6], lo, hi)


def test_off_table_flag_labels_a_lost_object():
    from sim.success import classify_failure

    kw = dict(success=False, max_stage=STAGE_HOME, object_z_min=0.03, object_z_max=0.2,
              object_z_end=0.03, schema=None)
    assert classify_failure(**kw) == "timeout"
    assert classify_failure(**kw, off_table=True) == "off-table"


def test_off_table_during_chase_not_too_late():
    """Fall mid-intercept used to be labelled too-late; name the fall."""
    from sim.success import classify_failure

    assert (
        classify_failure(
            success=False,
            max_stage=2,
            object_z_min=-0.07,
            object_z_max=0.04,
            object_z_end=-0.07,
            off_table=True,
        )
        == "off-table"
    )


def test_abort_reason_is_safety_abort():
    from sim.success import classify_failure

    assert (
        classify_failure(
            success=False,
            max_stage=2,
            object_z_min=0.04,
            object_z_max=0.04,
            object_z_end=0.04,
            abort_reason="object-through-container",
        )
        == "safety-abort"
    )


def test_release_drag_rule_needs_the_hand_to_move():
    """Fruit rolling in the box under a still hand is not a drag; a sweep is."""
    from sim.success import release_disturbed

    stage = np.array([7, 8, 8, 8, 8, 8, 8])
    still_hand = np.tile([0.49, -0.207, 0.09], (7, 1)) + np.linspace(0, 0.001, 7)[:, None]
    rolling = np.array([[0.490 - 0.004 * i, -0.206 + 0.004 * i, 0.035] for i in range(7)])
    assert not release_disturbed(stage, rolling, still_hand)
    sweeping_hand = np.array([[0.49 - 0.015 * i, -0.207, 0.09 + 0.005 * i] for i in range(7)])
    dragged = np.array([[0.49 - 0.015 * i, -0.207, 0.035] for i in range(7)])
    assert release_disturbed(stage, dragged, sweeping_hand)


def test_slip_check_uses_hand_at_observation_time(sm):
    """B1: a held object seen Δ late trails the live hand; that is not a slip."""
    sm.stage = STAGE_CARRY
    sm.lift_z = 0.15
    vel = np.array([0.0, 0.40, 0.0])  # carrying at 40 cm/s
    delta = 0.30
    k = int(round(delta / sm.dt))
    ees = [np.array([0.5, 0.0 + 0.40 * sm.dt * i, 0.15]) for i in range(k + 5)]
    cmd = None
    for i, ee in enumerate(ees):
        # Delayed frame: object sat in the hand k ticks ago (12 cm behind now).
        obj = ees[max(i - k, 0)]
        cmd = sm.step(_state(obj, vel), ee, sm._down_quat, delta_meas_s=delta)
    assert cmd.stage == STAGE_CARRY
    # A real slip (object left behind 15 cm from where the hand was) still triggers.
    far = ees[-1 - k] + np.array([0.0, -0.15, -0.10])
    cmd = sm.step(_state(far, np.zeros(3)), ees[-1] + [0, 0.40 * sm.dt, 0], sm._down_quat, delta_meas_s=delta)
    assert cmd.stage != STAGE_CARRY


def test_slip_flag_labels_grasp_slip_not_timeout():
    """mode2 s110009: slip in lift → go home (stage 7 > placed) read as "timeout"."""
    from sim.success import classify_failure

    kw = dict(success=False, max_stage=STAGE_HOME, object_z_min=0.0235, object_z_max=0.0325,
              object_z_end=0.028, z_lift_min=0.12)
    assert classify_failure(**kw) == "timeout"
    assert classify_failure(**kw, slipped=True) == "grasp-slip"


def test_lift_done_at_lift_height_even_if_xy_is_off(sm):
    """C30 s1000: elbow at its limit near the base, hand 3.3 cm off the anchor in XY
    but above lift_z → go carry, do not stall in LIFT until the episode ends."""
    sm.stage = STAGE_LIFT
    sm.lift_z = 0.146
    sm._lift_anchor = np.array([0.265, -0.037, 0.026])
    ee = np.array([0.298, -0.041, 0.180])
    obj = ee - np.array([0.0, 0.0, 0.003])
    assert sm.step(_state(obj, np.zeros(3)), ee, sm._down_quat).stage == STAGE_CARRY
    # Still low and off → keep lifting.
    sm.stage = STAGE_LIFT
    sm._lift_anchor = np.array([0.265, -0.037, 0.026])
    low = np.array([0.298, -0.041, 0.10])
    assert sm.step(_state(low - [0, 0, 0.003], np.zeros(3)), low, sm._down_quat).stage == STAGE_LIFT

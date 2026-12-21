# Static camera height — look at 0.4 m and 0.5 m

Date: 2026-12-22  
Status: **pictures only**. Blind time was **not** measured at the new heights.

## Short answer

At **0.4 m** and **0.5 m**, the static camera still sees the table, the three cubes, the box, and the robot. Objects look bigger than at today’s **0.7 m**.

That *might* help the hand-cover problem (the “blind” stretch before close). These shots do **not** prove it. The arm was at home, not closing on the object.

## What we shot

Same house, same layout, arm at home, objects still.

| Thing | Value |
|---|---|
| Table top | `Z = 0.0 m` |
| Camera X, Y | `1.0 m`, `0.0 m` (same as now) |
| Tilt | `50°` (same as now) |
| Heights | 0.7, 0.5, 0.4, 0.3, 0.2, 0.1 m |
| Objects | green, blue, yellow cubes + box |
| Seed | 41 |
| Image size | 480 × 360 |

Today’s live camera is still **0.7 m** (`sim/cfg/collect.yaml`).

## All heights, side by side

![all heights](static_cam_heights/static_heights_strip.png)

## 0.7 m — today’s camera

Whole table, sofa, and arm. Cubes look small.

![Z = 0.7 m](static_cam_heights/static_z0.7m.png)

## 0.5 m — everything still in view

Table, three cubes, box, and robot all visible. Cubes bigger than at 0.7 m. Less sofa.

![Z = 0.5 m](static_cam_heights/static_z0.5m.png)

## 0.4 m — everything still in view

Same: table, cubes, box, robot. Cubes a bit bigger again. Table fills more of the picture.

![Z = 0.4 m](static_cam_heights/static_z0.4m.png)

## Lower than 0.4 m

**0.3 m:** cubes still clear, but the near table edge and floor take more of the frame. Arm is mostly cut off.

![Z = 0.3 m](static_cam_heights/static_z0.3m.png)

**0.2 m:** camera almost at table level. Cubes large. Floor fills the bottom.

![Z = 0.2 m](static_cam_heights/static_z0.2m.png)

**0.1 m:** looking across the table edge. Cubes sit at the top of the frame. Floor below.

![Z = 0.1 m](static_cam_heights/static_z0.1m.png)

## Blind effect — what we know, what we do not

**Known, at today’s 0.7 m camera** (`DESIGN_V3.md` §4.2):

- The hand covers the object in the static camera for the last **median 20 frames = 0.667 s** (p95 **0.715 s**) before close.
- In **72/72** checked episodes, that blind stretch was longer than the old Kalman 0.5 s validity.
- While blind, the tracker coasts. Close error grows with speed error × blind time.

**Guess from these pictures (not measured):**

- At 0.4–0.5 m the camera sits lower and looks more across the table.
- The hand might cover the object **later**, or **less**, because the view is more from the side.
- Bigger cubes in the picture can also make tracking easier *before* the hand arrives.

**Why this is only a guess:**

- These frames have the arm at **home**, not over the object.
- We did **not** count blind frames at 0.4 m or 0.5 m.
- Tilt stayed 50°. A lower camera with the same tilt is a different view, not just a zoom.

## If we try 0.4 m or 0.5 m later

Need a real close, same seeds, camera at 0.7 vs 0.5 vs 0.4:

1. How many frames the static camera loses the object before close.
2. Whether the far table edge and the box stay in frame (yaml already says: smoke-check FOV after a camera pose change).
3. Pointing and tracker on the new pictures. Old labels and calibration were made at 0.7 m.

Until that run, keep the live camera at **0.7 m**.

## Files

- This report: `foresight_docs/STATIC_CAM_HEIGHT_REPORT.md`
- Pictures: `foresight_docs/static_cam_heights/`
- Capture script: `tools/diag/static_cam_heights.py`
- Raw dump: `data/diag/static_cam_heights/`

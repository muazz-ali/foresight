# Module alternatives — Dec 15, 2026

Survey of newer options for each Foresight module: language backbone, vision encoder,
action head, fast tracker (template / self-supervised / zero-shot), pointing / re-point,
and delay handling. Read against `DESIGN_V3.md` §3; gate numbers come from there.

**Bottom line.**
- **Keep the stack for the claim.** No swap fixes a red gate today. The policy work is
  blocked on TASKS #4 → #6 → #8–13, not on model choice.
- **Two swaps worth a cheap offline test later:**
  1. A **zero-shot single-object tracker (UETrack-T or AsymTrack-T)** as the
     unseen-object fallback (TASKS #21: learned tracker fails egg→kiwi at ~104 mm).
  2. **LFM2.5-VL-450M** as the backbone, *only* if the pointing head (TASKS #5) can't
     pick the target among look-alikes from frozen SmolVLM2 features.
- **New rival to cite: WM4VLA** (arXiv 2612.17132, Dec 10 2026). It picks from a moving
  conveyor under delay, but forecasts whole images and has no explicit object velocity.
- **Correction to `LITERATURE.md`:** FutureRTC targets scenes where the robot causes the
  change, not independent motion (details in §6).

Caveats: every speed number is self-reported, and on different GPUs (2080Ti, H100,
L40S, GB10, RTX 4060). Compare only inside one row's source. Nothing here was run on
our machine.

---

## Current stack (verified in code / LeRobot source)

| Module | Now | Trains? | Measured |
|---|---|---|---|
| Vision encoder | SigLIP-base-patch16-512 (v1), 12 layers, inside SmolVLM2 | Frozen | — |
| Language backbone | SmolVLM2-500M text model, first **16 of 32** layers | Frozen | — |
| Action head | SmolVLA flow-matching expert, 16 layers, `num_steps=10` | Trains | V2 inference 68–164 ms (memory, Oct) |
| Fast tracker | Template-heatmap, ~58k params + GRU | Trains | 0.19 + 0.06 ms; seen RMSE 0.68–1.02 mm; unseen egg→kiwi ~104 mm (FAIL) |
| Fallback | HSV + Kalman | Fixed | ~2.2–2.6 mm |
| Pointing head | Label exists (`observation.pointing`); **head not built** | — | — |

---

## 1. Language / VLM backbone

Our need: read short object names and colours, and **ground the named object among
look-alikes** (the pointing box). Deep language skill is not needed. E3 showed V2 ignored
language because the 4 numbers already named the target.

| Model | Size | vs SmolVLM2-500M | Grounding | Notes |
|---|---|---|---|---|
| **LFM2.5-VL-450M** (Liquid) | 0.4B | Better on 11 of 12 vision benchmarks on its card: RealWorldQA 58.4 vs 49.9, MMBench 60.9 vs 52.3, CountBench 73.3 vs 61.8, MM-IFEval 45.0 vs 11.3. Worse on MMMU 32.7 vs 34.1. | **Native bbox JSON**, RefCOCO-M 81.3 | Needs transformers ≥ 5.1 (we have 5.2.0). License `lfm1.0` (not Apache). No GPU latency on card. |
| Qwen3.5-0.8B | 0.9B | No direct comparison. RealWorldQA 61.6, RefCOCO 77.8 (non-thinking) | Implied by RefCOCO | 24 layers, hidden size 1024, hybrid Gated-DeltaNet. Needs transformers from git main. Apache-2.0. |
| VisionPsy2-490M (QVAC) | 0.5B | Only the authors' own judged averages, no SmolVLM comparison | Claimed, no score | Qwen3.5 pruned 24 → 16 layers. Blog post Dec 3 2026. Unproven. |
| Molmo2 / MolmoPoint | ~8B | — | Best open pointing | Too big for our loop. |
| Frozen small text encoder (DEM, arXiv 2609.18374) | NeoBERT | — | None (separate vision encoder) | Frozen NeoBERT 55.6% vs fine-tuned 55.1% on 18 RoboCasa tasks. Language can stay frozen and small. |

**Verdict.** Keep SmolVLM2 for now. Swapping drops the `smolvla_base` robot-pretrained
expert and needs code changes, because LeRobot cuts `text_model.layers` by SmolVLM's
layout. If the frozen-feature pointing probe fails, test LFM2.5-VL-450M first: it is
smaller and was trained to output boxes.

## 2. Vision encoder

Our need: object identity for pointing, and container / place cues. Position comes from
the tracker, not the VLA.

HIVE-Bench (arXiv 2611.30813, Nov 2026) compares 20 encoders, frozen, under a
flow-matching DiT policy in simulation. The multi-task success rates:

| Encoder | RoboCasa MT | RoboTwin MT |
|---|---|---|
| **SigLIP (v1) — ours** | **13.67%** (rank 18.5 / 20) | 28.39% |
| SigLIP2 | 29.11% | 44.22% |
| DINOv3 | 31.22% | 30.44% |
| DINOv2 | 32.28% | — |
| C-RADIOv4 | 34.78% | 45.17% |
| VGGT-Ω | **35.39%** (top) | — |
| DepthVLM | — | **53.67%** (top) |

- Fine-tuning improved all 5 encoders tested, by +1.1 to +26.1 points.
- DEM: DINOv3 ConvNeXt-B gets 32.6% frozen vs 55.6% fine-tuned. Fine-tuning mattered
  more than which encoder was used.

**Verdict.** Our encoder ranks near the bottom of this benchmark, but in our task it
carries little: in E0/E1 the static image was used only for place. Swapping the
encoder means swapping the VLM. Revisit only if the pointing probe fails on the image
side.

## 3. Action head

| Finding | Source |
|---|---|
| A single-pass L1 transformer head initialized from the VLM ("EffVLA") gets 79.8 on LIBERO-Plus vs π0 flow 77.4. Latency per chunk on an RTX 5090: 39.2 ms vs 53.7 ms (π0, 4 flow passes). FAST tokens are ~5× slower. "Flow matching … pays off only while the head is misaligned." | arXiv 2609.13984 (Sep 2026) |
| NAT causal action tokens: first action after 19.0 ms, 5.1× sooner than FAST+. | arXiv 2611.28873 |
| MeanFlow one-step head, 107M params, 6.1 ms per cached call. | DEM, arXiv 2609.18374 |

**Verdict.** Our expert runs `num_steps=10` flow steps. Cheapest speed-up with no
architecture change: eval at fewer steps (e.g. 4) and check grasp success holds.
A one-pass L1 head is the next step if the VLA's share of Δ matters on hardware.

## 4. Fast tracker (template / self-supervised / zero-shot)

Our need: 30 Hz, per-frame `(p, v)` input, mm-level accuracy, a template from the
pointed crop, and generalization to **unseen objects** (our weak spot).

| Option | Prompt | Size / speed | Accuracy | Zero-shot? |
|---|---|---|---|---|
| **Ours** (template-heatmap) | Pointed crop | 58k params, 0.25 ms | 0.68–1.02 mm seen; ~104 mm unseen | No |
| **UETrack-T / S / B** (CVPR 2026) | Frame-1 box template | 6 / 9 / 13 M params; 221 / 183 / 163 FPS on 2080Ti | LaSOT AUC 63.4 / 66.9 / 69.2 | Yes (general training) |
| **AsymTrack-T / S / B** (AAAI 2025) | Template built once at init | 3.05–3.36 M params; 224 / 200 / 197 FPS on 2080Ti | LaSOT 60.8 / 62.8 / 64.7 | Yes |
| EfficientTAM-S / Ti (ICCV 2025) | Point or box on frame 0 → mask | 94–103 / 94–112 FPS on GB10 | Near SAM 2 (paper, not read: 403) | Yes |
| SAM 3 tracker | Text concept / box | 2.7 FPS on GB10 (466M params) | Strong | Yes, far too slow per frame |
| TAPNext++ (CVPR 2026 F) | Query **points**, causal | 5.2 ms per frame, 193 FPS (256 points, H100) | Point tracks | Yes |
| LiteTracker / CoTracker3-online | Points | ~6 ms / ~41 ms on RTX 4090 | Point tracks | Yes; CoTracker3 weights are **CC BY-NC** |
| DINO-Tracker | Points on DINOv2 features + small CNN | Per-video optimization | — | Self-supervised, offline |
| Point2Pose (ECCV 2026) | Clicked points + SAM2, **RGB-D** | 30 Hz on RTX 4090 | 6D pose | Model-free; BSD-3 |

**Verdict.**
- Keep the learned tracker for seen objects; nothing above comes near 0.25 ms.
- For TASKS #21 (unseen objects), test **UETrack-T or AsymTrack-T** as a middle tier
  between our tracker and HSV:
  - It takes a box template from frame 1, matching our pointed crop.
  - It needs no per-object training.
  - ~4.5 ms on a 2080Ti fits a 33 ms frame.
  - It outputs a 2D box, so `p` still needs depth / back-projection, and `v` still comes
    from our ≥10-frame least-squares fit.
- Check the box-centre jitter against the M1 bar (≤ 6.1 mm).

## 5. Pointing and re-point

| Option | Input → output | Speed | Accuracy | Fit |
|---|---|---|---|---|
| Pointing head on the frozen VLM (DESIGN_V3) | Instruction + image → box | Inside the VLA call | Untested | Default |
| LFM2.5-VL-450M | Instruction + image → bbox JSON | Not stated | RefCOCO-M 81.3 | Backbone swap or separate call |
| Ref-YOLO-World (WACV 2027) | Referring text → box | 38.3 FPS on L40S (140M params) | RefCOCO val 88.0, RefCOCO+ testB 67.5 | Fine-tuned on RefCOCO; stateless per frame |
| YOLOE / YOLO-World | Class names → boxes | 30.3 / 27.2 FPS on RTX 4060 | — | Class names only, no relations |
| OWLv2 / Grounding DINO | Text → boxes | 3.0 / 0.84 FPS on RTX 4060 | — | Too slow for per-frame use |

**Verdict.** Build the pointing head as planned. A **text → box detector** (Ref-YOLO-World,
or YOLOE for colour + class names like "yellow cube") is a cheap baseline for it, and a
fast way to **re-point** after a low-confidence frame without waiting for the next VLA
plan. YOLO-World collapses a whole phrase into one feature, so it may confuse
look-alike distractors. Test on Mode 2 frames.

## 6. Delay handling — prior art check (claim risk)

| Paper | What moves forward in time | Moving target? | Result |
|---|---|---|---|
| VLASH (2512.01031) | Robot state, rolled with the previous chunk | No (robot side only) | Up to 11.8× lower reaction latency |
| FutureRTC (2607.24008) | Robot state + predicted observation latent | No — "robot is the primary source of environmental change"; may struggle with independent agents | LIBERO π0.5 d=20: 88.5 vs 68.3 naive; SmolVLA 69.4 vs 56.2 |
| DEFLECT (2605.19294) | Nothing at inference; offline preference for the fresh-observation chunk | Conveyor cup (figure); sim tests are delay-only | Kinetix +4.2 over VLASH |
| **WM4VLA (2612.17132, Dec 10 2026)** | **Whole RGB frame at execution time** (world model) + robot state | **Yes** — "the target moves along the belt"; admits it "limits explicit velocity perception for independently moving objects" | Conveyor picking 31/50 vs RTC 26/50, naive 20/50 |

**What this means for us:**
- Robot roll-forward (DESIGN_V3 step 2) is VLASH's idea and is already cited.
- Our difference is on the object side:
  - an explicit `(p, v)` from a per-frame tracker;
  - moves taken relative to the forecast `p̂(τ_k)`;
  - re-anchoring every frame.
- WM4VLA is now the closest rival on moving-object picking, and it names our mechanism
  as its own gap. Add it to `LITERATURE.md` and TASKS #17.
- **Correction:** `LITERATURE.md` row 51 lists FutureRTC as covering "scene motion during
  delay". Its own text limits it to scenes where the robot causes the change.

---

## Suggested tests (in TASKS order, none before its tier)

1. **At #5 (pointing):** freeze the backbone and train the same small box head on Mode 2
   frames: SmolVLM2 layer-16 image tokens vs LFM2.5-VL-450M. Run YOLOE /
   Ref-YOLO-World zero-shot as a baseline. Metric: hit the named object vs look-alikes,
   plus ms on our GPU.
2. **At #12 / #21 (fallback, unseen objects):** run UETrack-T and AsymTrack-T on the M1
   frames, seen and unseen (egg, kiwi). Compare against the learned tracker and HSV on
   the same frames, using the M1 bars.
3. **At #11 (latency):** SmolVLA at `num_steps` 10 vs 4, measuring p50 / p95 and grasp
   success on the claim grid scout (n=20).

## Sources

- LFM2.5-VL-450M: https://huggingface.co/LiquidAI/LFM2.5-VL-450M
- Qwen3.5-0.8B: https://huggingface.co/Qwen/Qwen3.5-0.8B
- VisionPsy2: https://huggingface.co/blog/qvac/visionpsy2-blog
- SmolVLM2-500M: https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct
- LFM2 tech report: https://arxiv.org/abs/2511.23404
- MolmoPoint: https://link.springer.com/chapter/10.1007/978-3-032-37242-0_37
- HIVE-Bench: https://arxiv.org/abs/2611.30813
- DEM: https://arxiv.org/abs/2609.18374
- SimVLA 2.0: https://arxiv.org/pdf/2611.39682
- What Makes an Efficient VLA: https://arxiv.org/abs/2609.13984
- NAT: https://arxiv.org/abs/2611.28873
- UETrack: https://arxiv.org/abs/2603.01412 (code: https://github.com/kangben258/UETrack)
- AsymTrack: https://arxiv.org/abs/2503.00516 (code: https://github.com/jiawen-zhu/AsymTrack)
- EfficientTAM: https://arxiv.org/abs/2411.18933
- TrackAnything benchmark: https://github.com/mraad/TrackAnything
- SAM 3: https://proceedings.iclr.cc/paper_files/paper/2026/file/e0982cbc81401df3430ee1ff780dc7a2-Paper-Conference.pdf
- TAPNext++: https://arxiv.org/abs/2604.10582
- Point2Pose: https://github.com/TheWisp/point-to-pose
- DINO-Tracker: https://dino-tracker.github.io/assets/dino_tracker.pdf
- Ref-YOLO-World: https://arxiv.org/abs/2611.27756
- From Words to Rows (YOLOE / OWLv2 / G-DINO fps): https://arxiv.org/abs/2612.11650
- Grounding DINO 1.5: https://arxiv.org/abs/2405.10300
- VLASH: https://arxiv.org/abs/2512.01031
- FutureRTC: https://arxiv.org/abs/2607.24008
- DEFLECT: https://arxiv.org/abs/2605.19294
- WM4VLA: https://arxiv.org/abs/2612.17132

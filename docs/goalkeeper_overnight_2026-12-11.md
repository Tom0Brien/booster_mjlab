# Goalkeeper overnight summary, 2026-12-11

## Short version

- The RL goalkeeper runs in NUbots as `skill::Keep`, emitted by `purpose::Goalie`. In NUSim, with
  ground-truth ball and localisation, the committed policy (v3 `model_1400`) saves **87%** of on-target
  shots (26 saved, 4 conceded) with **no falls** in 40 shots.
- With NUbots' real perception the save rate drops, and the gap is perception, not the policy:

  | v3 `model_1400` in NUSim | Saved | Keeper drift from goal centre |
  |---|---|---|
  | Ground-truth ball and localisation (`nusim/keepershots`) | 87% | mean 0.17 m |
  | Yolo ball, ground-truth localisation (`nusim/keeperball`) | 48% | stays in goal |
  | Yolo ball and FieldLocalisationNLopt (`nusim/keepervision`) | 23% | mean 2.9 m, max 4.7 m |

- FieldLocalisationNLopt never converges from the goal in NUSim, so the keeper loses the goal and wanders.
  Yolo also reports a persistent false ball near the penalty mark.
- v4 (trained with phantom balls and long localisation dropouts) is worse than v3: model_1600 saves 77% with
  ground truth and 30% with the Yolo ball (v3: 87% / 48%). It stays more central (mean |y| at launch 0.21 m
  vs 0.29 m with the Yolo ball) but reacts less, so it seems to have learned to distrust the ball. The
  committed ONNX stays v3 model_1400.

## All NUSim benchmark results

40 shots per run, 35 on target. Save rate = saves / (saves + goals). Videos: one mp4 per shot plus
`shots.csv` and `summary.txt` in `logs/videos/nusim_<run>/`.

| Run (`logs/videos/…`) | Policy | Perception | Saved | Falls |
|---|---|---|---|---|
| `nusim_v2m800` | v2 model_800 | ground truth | 57% | 1 |
| `nusim_v3m700` | v3 model_700 | ground truth | 75% | 0 |
| `nusim_v3m1400` | **v3 model_1400 (committed)** | ground truth | **87%** | 0 |
| `nusim_v3m1900` | v3 model_1900 | ground truth | 81% | 0 |
| `nusim_v4m600` | v4 model_600 | ground truth | 78% | 0 |
| `nusim_v4m1600` | v4 model_1600 | ground truth | 77% | 0 |
| `nusim_v3m1400_ball` | v3 model_1400 | Yolo ball, GT localisation | 48% | 0 |
| `nusim_v4m600_ball` | v4 model_600 | Yolo ball, GT localisation | 44% | 0 |
| `nusim_v4m1600_ball` | v4 model_1600 | Yolo ball, GT localisation | 30% | 0 |
| `nusim_v3m1400_vision` | v3 model_1400 | full perception | 23% | 0 |
| `nusim_v4m600_vision` | v4 model_600 | full perception | 23% | 0 |

Watch first: `nusim_v3m1400/` (saves), then `nusim_v3m1400_ball/` and `nusim_v3m1400_vision/` (perception
failures). The four goals conceded by `model_1400` with ground truth were all 3.6–3.8 m/s shots.

## Training

- v3 (`logs/rsl_rl/k1_goalkeeper_symmetric/2026-12-10_23-29-27`): 88 actor inputs (walk frame, ball now
  plus 3 held past measurements, goal pose + valid flag). Stopped at model_2000.
- v4 (`2026-12-11_02-36-47`, from v3 model_2000): adds phantom-ball false positives (1%/camera frame,
  held 1–10 frames) and localisation dropouts of 0.5–12 s to the actor only. Training save rate plateaued
  at ~0.76 at curriculum level 3 (v3 reached ~0.86 with the easier obs). v4 was still training at
  05:15 (iteration ~1650 of 6000, PID 950972); stop it if the GPU is wanted, it is not improving.

## Commits

NUbots worktree `~/NUbots/NUbots-keeper`, branch `goalkeeper-rl` (on top of `tumminello/k1-walk`):

- `5b05c2e71c4` skill::Keep, KeeperShotBenchmark, NUSimBallCommand, ground-truth forwarding, `keepershots` role
- `cd8b6952e0f` purpose::Goalie emits Keep (`use_keep_policy`, `keep_attack_when_closest`, `field_player_without_teammates`)
- `5ee9cad5e50` renderer for NUSim recordings
- `da3fcfab68a` Keep reads FieldDescription cached (goal pose was always invalid); benchmark scoring fixes
- `d5faf18fb5b` Keep pauses while the get-up holds the servos, then re-blends
- `645c6dd7286` benchmark counts falls between shots
- `827f9fd6ff8` ONNX = v3 model_1400
- `334f08b8b2e` `nusim/keepervision` role; NUSimCamera reads SharedImageHeader v3
- `a65f2d3e662` `vision_ball` ground-truth mode; `nusim/keeperball` role

booster_mjlab, branch `goalkeeper-rewards-v2`: `bfde2ff` (ONNX export script), `522bb32` (terminate below
0.36 m: NUSim counts the robot fallen at 0.35 m), `f153d08`, `801161c` (v4 obs corruption), `d094731` (docs).

Nothing has been pushed.

## Open issues, roughly in priority order

0. **Next step suggestion:** fix perception before more policy work. The policy with ground truth is good;
   making the training noise harsher (v4) lowered the save rate with the real ball.
1. **Localisation from the goal.** FieldLocalisationNLopt in `keepervision` keeps failing its cost
   threshold and resetting, with or without the NUSim field dimensions (`nusim_m` preset). Worth checking
   whether this is NUSim-specific (field line rendering, camera intrinsics) or also happens on the real
   field, before changing the policy.
2. **Yolo false ball near the penalty mark** in NUSim, and the Yolo CPU detection rate is unmeasured
   (Yolo runs on CPU in the overrides because the TensorRT engine build stalled startup while training
   used the GPU). Try `device: gpu` once the engine is cached, and measure the Ball message rate.
3. **Teammate overlap:** `origin/tumminello/plan-save` touches the goalie too; reconcile before a PR.
4. **SET/READY** behaviour with Keep is untested (Keep is only emitted in PLAYING).
5. **Golden-vector test** (sim obs/actions replayed through the C++ obs builder) not done; the NUSim
   comparison of KEEPOBS against ground truth matched to ≤7 mm / 0.011 rad p95.
6. Later: share the policy core between Walk and Keep; real-robot GetUp/CUSTOM mode handling.

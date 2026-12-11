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
  at ~0.76 at curriculum level 3 (v3 reached ~0.86 with the easier obs). v4 was stopped at
  model_4000; it had not improved since about iteration 1100.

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

0. **Decision:** don't compensate for localisation in the policy. Localisation is being fixed on the SRIF
   branch. The policy with ground truth is good, and harsher training noise (v4) lowered the save rate with
   the real ball. Future runs build on v3, with no long localisation dropouts.
1. **Localisation from the goal** (being fixed on the SRIF branch). FieldLocalisationNLopt in `keepervision`
   keeps failing its cost threshold and resetting. Re-run `nusim/keepervision` once SRIF lands.
2. **Yolo false ball near the penalty mark** in NUSim, and the Yolo CPU detection rate is unmeasured
   (Yolo runs on CPU in the overrides because the TensorRT engine build stalled startup while training
   used the GPU). Try `device: gpu` once the engine is cached, and measure the Ball message rate.
3. **Teammate overlap:** `origin/tumminello/plan-save` touches the goalie too; reconcile before a PR.
4. **SET/READY** behaviour with Keep is untested (Keep is only emitted in PLAYING).
5. **Golden-vector test** (sim obs/actions replayed through the C++ obs builder) not done; the NUSim
   comparison of KEEPOBS against ground truth matched to ≤7 mm / 0.011 rad p95.
6. Later: share the policy core between Walk and Keep; real-robot GetUp/CUSTOM mode handling.

## Update (13:20): AMP clearing keeper from the walk

`Mjlab-Goalkeeper-Clear-Amp-Flat-DA-Booster-K1`, trained from the walk (not v3) with the walk's AMP
style reward (weight 0.4), run `logs/rsl_rl/k1_goalkeeper_clear_amp/2026-12-11_09-17-43`.

Level-3 shots in mjlab (`scripts/eval_goalkeeper`, 512 envs x 30 s):

| | walk side-stepping 0.4 m/s | AMP m1600 | AMP m2200 | v3 m1400 |
|---|---|---|---|---|
| save rate | - | 47% | 55% | 68% |
| action rate | 0.61 | 0.89 | 1.02 | 1.78 |
| ang vel xy (wobble) | 0.08 | 0.18 | 0.21 | 0.25 |
| foot slip | 0.07 | 0.11 | 0.12 | 0.11 |
| contact switches /s | 8.1 | 7.7 | 8.7 | 12.2 |
| clears per save | - | 1.57 | 1.77 | 0.53 |

NUSim shot benchmark (NUSim main, ground truth, 35 on target): AMP m2200 80% and 89%, 0 falls;
v3 70% and 78%. Installed in NUbots-keeper (`f6577990532`). Videos: `logs/videos/nusim_amp_m2200_{a,b}`.

AMP m3000 (level 3): save 65%, but rougher (action rate 1.12, wobble 0.23, contact 9.5 /s, falls
0.08/min), so the main run was stopped at m3000 and m2200 stays installed. Fine-tune from m2200 at
level 3 with style weight 0.5 (was 0.4) and action_rate -0.1 (the walk's weight, was -0.05):
`logs/rsl_rl/k1_goalkeeper_clear_amp/2026-12-11_14-22-17_ft2200_style05`.

Fine-tune results (level-3 shots):

| | m2200 | ft m600 | ft m1200 | ft m1499 |
|---|---|---|---|---|
| save rate | 55% | 59% | 66% | 70% |
| action rate | 1.02 | 0.98 | 0.91 | 0.99 |
| ang vel xy | 0.21 | 0.21 | 0.21 | 0.23 |
| contact switches /s | 8.7 | 8.8 | 8.6 | 8.4 |
| falls /min | 0.066 | 0.098 | 0.039 | 0.090 |

ft m1200 installed (NUbots-keeper `0e40377390b`): NUSim 88% and 80%, 0 falls,
the same as m2200 in NUSim, with more saves on hard shots, less action rate and fewer falls in mjlab.
m1499 saves more but wobbles and falls more. Videos: `logs/videos/nusim_ft05_m1200_{a,b}`.

## Stationary balls beside / behind the keeper (scenario_goalkeeper, 64 runs x 12 s)

cleared / own goal / still in the box:

| situation | ft m1200 (installed) | loose ft m500 | loose ft m1100 |
|---|---|---|---|
| ball 0.35 m beside | 33/6/25 | 27/2/35 | 33/2/29 |
| ball 0.7 m beside | 5/1/58 | 21/1/42 | 28/3/33 |
| ball behind heels | 0/6/58 | 0/6/58 | 0/6/58 |
| ball on line, keeper in front | 1/3/60 | 0/2/62 | 0/4/60 |
| ball on line near post, keeper in front | 0/2/62 | 0/1/63 | 0/5/59 |
| ball on line, keeper in goal behind it | 61/0/3 | 64/0/0 | 64/0/0 |
| ball 1 m in front | 64/0/0 | 61/1/2 | 64/0/0 |

Loose-ball fine-tune (`2026-12-11_17-56-14_ft1200_loose`, commit c61c17e: loose balls on the line and
around the keeper, ball_toward_goal -1): better beside the keeper, no change behind it or with the ball on
the line behind it. Level-3 eval in the new env, m1100 vs m1200: saves 67% vs 63%, own goals 46 vs 57,
but rougher (action rate 0.97 vs 0.84, wobble 0.25 vs 0.20, falls 0.063 vs 0.027 /min). Not installed.

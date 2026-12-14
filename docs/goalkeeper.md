# Goalkeeper fine-tuning from the NUbots K1 walk

Fine-tunes the NUbots K1 walk (`NUbots/module/skill/Walk/data/k1_walk_mjlab.onnx`: task
`Mjlab-Velocity-Flat-Amp-DA-Muon-Booster-K1`, W&B run `poi732yy`, iteration 29999) into a
goalkeeper that stays on its feet. It gets one extra observation: the ball's position relative
to the robot.

## Learned save-only keeper

`Mjlab-Goalkeeper-Save-Only-Flat-DA-Booster-K1` trains the joint-action policy with PPO.
The keeper starts near the goal centre facing the field. The actor and Look share the camera
ball track. The critic can see the simulated shot. Shots start at curriculum level 0 and
progress on contested save rate. Loose-ball placements and post-save clearance tracking are off.

| Reward | Weight before the 0.02 s step scaling |
|---|---:|
| On-target save after touching the ball | +400 |
| Goal conceded | −500 |
| Lateral alignment with the predicted crossing during an on-target shot | +2 |
| Fall, low base or illegal contact terminating the episode | −1000 |
| Squared depth error from 0.4 m in front of goal plus heading error | −1 |
| Squared joint-action change | −0.1 |
| Squared foot slip during ground contact | −0.25 |

The depth and heading cost leaves side steps free. The policy gets no bonus for a touch
alone. The actor still accepts 88 floats and outputs the same 22 joint actions.

The pilot starts from v3 m1400, a keeper trained before clearance was introduced.
It carries over the actor and critic, resets the optimizer and exploration standard
deviation, and spends the first 25 updates adapting the critic.

```sh
uv run train Mjlab-Goalkeeper-Save-Only-Flat-DA-Booster-K1 \
    --env.scene.num-envs 1024 --agent.init-checkpoint checkpoints/gk_v3m1400.pt \
    --agent.actor-warmup-iterations 25 --agent.algorithm.learning-rate 0.00005 \
    --agent.algorithm.schedule fixed --agent.max-iterations 151 --agent.save-interval 50 \
    --agent.run-name save_only_pilot --agent.logger tensorboard
```

### PPO pilot and historical comparison

The pilot completed 151 PPO updates (3,710,976 environment steps) at curriculum level 0.
All six policies faced the same level-0 shot distribution, camera corruption and robot
randomisation using seeds 19 and 37, 256 environments and 1,200 steps per seed. Each policy
accumulated 204.8 robot-minutes. Outcomes can diverge after contacts and resets. Save rate
is touched saves / (touched saves + goals), including for v1, whose original training used
a looser definition. Early ends count all non-timeout terminations.

| Policy | Saved / contested | Early ends | Joint acceleration RMS | Mean absolute across-goal / depth speed during on-target shots (m/s) |
|---|---:|---:|---:|---:|
| First-run v1 m2200 | 1560 / 2243 (69.5%) | 2 | 40.5 | 0.22 / 0.10 |
| v2 m800 | 1435 / 2222 (64.6%) | 7 | 42.6 | 0.22 / 0.13 |
| v3 m1400 (pilot starting point) | 1850 / 2297 (80.5%) | 0 | 53.6 | 0.25 / 0.14 |
| New save-only PPO m150 | 2069 / 2343 (88.3%) | 3 | 62.3 | 0.28 / 0.19 |
| Perception m200 | 1839 / 2317 (79.4%) | 12 | 55.1 | 0.28 / 0.32 |
| Frozen strafe baseline | 667 / 2083 (32.0%) | 1 | 13.7 | 0.06 / 0.03 |

A held-out stress test used the full level-3 distribution (2–6 m, up to ±60°, nominal arrival
1–3.5 m/s), seed 73, 192 environments and 1,600 steps per policy. V1 saved 232/730 with
12 early ends. V3 saved 312/714 with one early end. The new pilot saved 310/723 with seven
early ends. Among the learned candidates, v3 m1400 is the stronger starting point for a
stability-first trial. Hardware gait stability remains unverified.

To reproduce the slow-shot evaluation, run `booster_mjlab.scripts.eval_goalkeeper` with
the save-only task, `--ready-trial --num-envs 256 --steps 1200 --seed 19`, then seed 37.
For the fast-shot test omit `--ready-trial` and use `--num-envs 192 --steps 1600 --seed 73`.
V1 and v2 have 77 inputs. Append eleven zero-weight inputs with `import_onnx_policy
--extra-obs 11` to evaluate them through the 88-input interface. Their actions matched their
original checkpoints on 256 test inputs.

### Gait-focused follow-up

The second pilot also started from v3 m1400. It used the same seven reward terms,
increased the penalties for joint-action change (−0.25), foot slip (−1) and early
termination (−1600), and trained against level-2 shots. It used 101 updates with a
fixed learning rate of 0.00002 and the same 25-update critic warm-up.

Both policies faced slow shots on seeds 19 and 37 and fast shots on seeds 73 and 91.
Each row covers 204.8 simulated robot-minutes. Speed columns average absolute field
velocity during on-target shots.

| Shots | Policy | Saved / contested | Early ends | Joint acceleration RMS | Foot slip | Across-goal / depth speed (m/s) |
|---|---|---:|---:|---:|---:|---:|
| Slow | v3 m1400 | 1850 / 2297 (80.5%) | 0 | 53.6 | 0.106 | 0.25 / 0.14 |
| Slow | Gait-focused PPO m100 | 2025 / 2359 (85.8%) | 3 | 56.5 | 0.108 | 0.29 / 0.16 |
| Fast | v3 m1400 | 654 / 1478 (44.2%) | 5 | 54.6 | 0.114 | 0.29 / 0.14 |
| Fast | Gait-focused PPO m100 | 763 / 1485 (51.4%) | 2 | 54.2 | 0.111 | 0.29 / 0.14 |

All five early ends for m100 triggered the low-base condition. One slow-shot episode
also triggered the orientation limit. The gait-focused checkpoint is the leading learned
candidate for a controlled robot trial. It improved saves on both shot distributions and
reduced joint acceleration and slip on slow shots relative to the first save-only pilot.
V3 remains the comparison for standing stability on slow shots. Neither simulation
comparison measures physical robot gait stability.

## Training a policy from random weights

The scratch run uses a new actor, critic and observation normalisers. It retains the 88 camera and robot
observations and the 22 joint targets consumed by the C++ Keep role. PPO starts updating the actor on the first
iteration. It uses left/right augmentation and the existing variations in foot friction, actuator gains,
pushes, camera latency and missed detections.

The first stage adds a torso tilt cost to the save-only task, increases the weight on lateral alignment and
retains the fall, slip and action-change costs. The continuation starts at shot level 1 and rewards measured
lateral velocity toward the projected crossing during on-target flight. It uses the same policy and optimizer
that learned to stand in the first stage.

```sh
uv run train Mjlab-Goalkeeper-Scratch-Flat-DA-Booster-K1 \
    --env.scene.num-envs 1024 --agent.max-iterations 601 --agent.save-interval 100 \
    --agent.run-name scratch_intercept --agent.logger tensorboard

uv run train Mjlab-Goalkeeper-Scratch-Progress-Flat-DA-Booster-K1 \
    --env.scene.num-envs 1024 --agent.resume True --agent.load-run YOUR_SCRATCH_RUN \
    --agent.load-checkpoint model_600.pt --agent.max-iterations 501 --agent.save-interval 100 \
    --agent.run-name scratch_progress --agent.logger tensorboard
```

Each policy faced 102.4 simulated robot-minutes per held-out distribution. Early ends include falls,
low base and illegal contact. The m100 row comes from its existing evaluation on the same seeds and settings.

| Actor | Ready saves / contested | Ready early ends | Fast saves / contested | Fast early ends | NUSim saves / conceded | NUSim pitch p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Trained m100 | 1007 / 1174 | 2 | 378 / 750 | 1 | 18 / 14 | 7.68° |
| Scratch checkpoint 600 | 329 / 1055 | 33 | 150 / 730 | 34 | 15 / 16 | 11.52° |
| Scratch checkpoint 1100 | 360 / 1064 | 17 | 149 / 745 | 10 | 15 / 16 | 7.61° |

All three completed the camera benchmark without a fall. On fast shots the continuation moved sideways at
0.043 m/s on average, up from 0.036 m/s at checkpoint 600. M100 reached 0.293 m/s. Training from random
weights produced an upright policy with less slip, but it still covers too little of the goal and terminates
early more often. On 256 representative observations the two ONNX exports matched their PyTorch actors within
0.000001 maximum absolute action error.

[Held-out gait and outcome measurements](benchmarks/goalkeeper-scratch.csv)

## Stand-and-strafe baseline for the K1

The standalone test role can use `k1_goalkeeper_intercept.onnx`. This model runs the original
75-input K1 walk, with its trained weights and normalisation frozen. Start near the middle
of the goal facing the field. A small controller estimates the incoming ball's crossing
from the existing 0.3 s track and asks the walk for lateral velocity up to 0.32 m/s.
Forward and yaw commands are zero. A held track, a receding ball, or a predicted crossing
within 10 cm of the body calls for standing. Positioning before play is external to this model.

Export the model for the 88-input C++ Keep interface with:

```sh
uv run python -m booster_mjlab.scripts.export_intercept_walk \
    checkpoints/k1_walk_mjlab.onnx checkpoints/k1_goalkeeper_intercept.onnx
```

Reproduce the simulator trial with the walk imported from that same ONNX:

```sh
uv run python -m booster_mjlab.scripts.import_onnx_policy \
    checkpoints/k1_walk_mjlab.onnx checkpoints/walk_88.pt --extra-obs 13
uv run python -m booster_mjlab.scripts.eval_goalkeeper checkpoints/walk_88.pt \
    --task Mjlab-Goalkeeper-Perception-Amp-Flat-DA-Booster-K1 --ready-trial \
    --intercept-walk --num-envs 256 --steps 1200 --seed 19
```

### Simulation results, 14 December 2026

Each row covers two seeds (19 and 37), 256 robots per seed and 24 seconds per robot.
The keeper starts near goal centre and faces 2–4 m rolls with nominal arrival speeds of
0.5–1 m/s. The camera model, gait randomisation and pushes are active. Save percentage
is saves / (saves + goals). The simulator counts a save only after a touch. Different
policies can resolve different numbers of shots on the same seed. Early terminations
count all non-timeout episode ends.

| Controller | Saved / contested | Early terminations | Joint acceleration RMS | Foot slip metric |
|---|---:|---:|---:|---:|
| Walk holding position | 414 / 1436 (28.8%) | 0 | 11.9 | 0.017 |
| Intercept, 0.32 m/s | 445 / 1436 (31.0%) | 0 | 13.3 | 0.020 |
| Intercept, 0.40 m/s | 461 / 1447 (31.9%) | 0 | 14.3 | 0.022 |
| Perception m200 | 1329 / 1609 (82.6%) | 12 | 51.2 | 0.127 |

The 0.32 m/s cap prioritises gait quality. During sustained requests of at least 0.15 m/s
for 0.2 s, measured mean lateral velocity was 0.09 m/s right and 0.11 m/s left on seed 37.
The lower whole-trial motion metrics include time spent standing. On the original level-3
distribution (wider starts, faster shots and loose balls), the selected baseline had zero
early terminations over another 102.4 robot-minutes and saved 68 of 406 contested shots.
A separate sustained-gait test (`--walk-shuffle` on seed 37) reversed the lateral command
every second, including between shots. Over 102.4 robot-minutes at each speed, the walk
had one early termination at 0.32 m/s and six at 0.40 m/s. K1 gait stability still requires
a physical trial.

## Pipeline

```bash
# 1. Import the walk. --extra-obs 2 appends the ball inputs with zero weights, so the imported
#    actor reproduces the ONNX exactly (checked against onnxruntime; max error ~3e-6).
uv run python -m booster_mjlab.scripts.import_onnx_policy \
    ../NUbots/module/skill/Walk/data/k1_walk_mjlab.onnx checkpoints/walk_gk_init.pt --extra-obs 2
#    If you have the original checkpoint (model_29999.pt), widen that instead: it carries the
#    trained action std. Pass the ONNX to check the result:
#    ... import_onnx_policy model_29999.pt checkpoints/walk_gk_init.pt --extra-obs 2 \
#        --reference-onnx ../NUbots/module/skill/Walk/data/k1_walk_mjlab.onnx

# 2. Fine-tune (mirror augmentation on, as the walk was trained):
uv run train Mjlab-Goalkeeper-Flat-DA-Booster-K1 --env.scene.num-envs 4096 \
    --agent.init-checkpoint checkpoints/walk_gk_init.pt

# 3. Watch it:
uv run play Mjlab-Goalkeeper-Flat-DA-Booster-K1 --checkpoint-file logs/rsl_rl/k1_goalkeeper_symmetric/<run>/model_<it>.pt
```

The ONNX holds neither the action std (set to 0.2) nor the critic. The critic starts from
scratch. For the first `--agent.actor-warmup-iterations` (default 300) PPO updates only the
critic learns: the actor is frozen and the learning rate is held, so the walk is not damaged by
an untrained value function.

## Interface (what NUbots `skill::Keep` runs)

The keeper keeps the walk's 75-float layout and appends the ball, its recent history and the
robot's pose relative to its goal (88 inputs since v3):

| Offset | Size | Field | Notes |
|---|---|---|---|
| 0 | 3 | gyro, body frame | |
| 3 | 3 | projected gravity | |
| 6 | 22 | `q - default_pose` | head included, as in the walk |
| 28 | 22 | `dq` | |
| 50 | 22 | last action | raw network output |
| 72 | 3 | velocity command | **always zero** for the keeper |
| 75 | 2 | ball `[x, y]` in the robot heading frame, **/ 3.0 m, clipped to ±2** | held between detections |
| 77 | 6 | the held ball 5, 10, 15 ticks ago (0.1/0.2/0.3 s), each in the *current* heading frame | same scale and clip |
| 83 | 5 | robot pose in the goal frame `[x, y, sin yaw, cos yaw, valid]` | origin at the goal-line centre, +x into the field; all zero while not localised |

Actions, gains, default pose and action scale are unchanged from `Walk.yaml`; the tests check
this. The head follows the `head.policy_controlled: false` path: the policy's head outputs are
ignored and a scripted tracker points the camera at the ball (yaw ±0.785, pitch −0.3…1.0 as
HardwareIO clamps them), with `head.kp` / `head.kd` = 10 / 0.5.

Export a checkpoint for NUbots with

```sh
uv run python -m booster_mjlab.scripts.export_goalkeeper_onnx <run>/model_N.pt k1_goalkeeper.onnx
```

It writes the stock graph (`obs` `[1, 88]` → `actions` `[1, 22]`, normaliser included) and
metadata, plus `goalkeeper_obs_layout`. Copy it to `module/skill/Keep/data/` in NUbots.

### What deployment must match

* **Ball frame.** Yaw-only heading frame of the trunk, origin at the trunk. A stale detection
  is carried into the *current* frame through odometry; the history entries are the *held*
  world positions from 5/10/15 ticks ago, moved through the current odometry, as in the sim.
* **Missed detections.** Hold the last value; do not zero or extrapolate it.
* **Goal pose.** From localisation (`Field.Hfw`, NUbots +x points into our goal): `x = L/2 − x_f`,
  `y = −y_f`, `yaw = yaw_f + π`. Zero all five inputs when not localised; training drops the pose
  the same way (lost at start 15 % of episodes, 0.05 /s lost events of 0.5–4 s), and adds a
  per-episode bias (8 cm, 0.06 rad), noise and a 5–10 Hz update.
* **Command.** Leave the command at zero.

## Deployment in NUbots and NUSim

The NUbots side lives on branch `goalkeeper-rl` (from the K1 mjlab walk PR):

* `module/skill/Keep`: runs the policy at 50 Hz in CUSTOM mode like `skill::Walk`; its README
  documents the observation builders.
* `module/purpose/Goalie`: `use_keep_policy` runs `Keep` while defending, instead of strafing.
* `module/tools/KeeperShotBenchmark` + `roles/nusim/keepershots.role`: rolls shots at the keeper
  in NUSim (`./b run sim/soccer --keyframe goalie`) through NUSim's ball command, and scores them
  against ground truth.
* `tools/analysis/render_nusim_recording.py`: renders a `sim/soccer --record` file to one mp4 per
  shot.

The observations Keep builds in NUSim were checked against NUSim ground truth: ball and goal
pose within 1 cm / 0.01 rad (p95).

## Simulation model of the ball measurement

Per environment and episode (`ball_position_camera` in `tasks/goalkeeper/mdp/observations.py`):

* camera rate 15–30 Hz, sample-and-hold between frames;
* latency 2–5 policy steps (40–100 ms);
* field of view ±40° × ±30° about the `Head_2` +x axis, range 8 m; out of view ⇒ no update;
* 15 % random dropout of in-view detections;
* noise σ = 2 cm + 3 cm per metre of distance.

Set these from the real detector. The camera axis and FOV in particular are guesses.

## Scene, shots and rewards

* Goal: `Division.MID` asset (2.4 m × 1.6 m, closest to KidSize's 2.6 m), mouth on `x = 0`
  facing +x. Ball: FIFA size 4 with the repository's rolling-resistance and friction
  randomisation, elliptic friction cone.
* Shots: the ball is placed 2–6 m out at ±30–60°, held 0.3–1.5 s, then rolled at a point on the
  goal line. The launch speed is chosen so the ball *arrives* at 0.5–3.5 m/s given the
  rolling resistance. Wide shots are part of the mix and earn nothing.
* Outcomes: a **save** needs a touch: an on-target shot that ends without a goal after the
  keeper touched the ball. An untouched on-target shot that stops short or times out is
  `stopped` and earns nothing (with randomised rolling resistance, long slow shots often stop
  before the line on their own).
* Curriculum: four stages of distance, angle, speed and spread. A stage is judged every 10k
  contested shots (saves + goals, about 45 iterations at 4096 envs), at most once per 200
  iterations, and advances when the save rate saves / (saves + goals) reaches 65 %. Logged as
  `Curriculum/shot_difficulty/{level,save_rate}`.
* Rewards (weights before the 0.02 dt scaling): −500 goal conceded, +400 save, +100 first
  touch, so outcomes outweigh the shaping (~2–4 per shot): dense lateral alignment with the
  predicted crossing point during a shot, an angle-narrowing guard position between shots,
  facing the field, plus regularisers. Falling ends the episode with −1000, costing more than
  a goal; the terminations are tilt > 50°, base below 0.32 m and any non-foot ground contact.
* PPO: action std capped at 0.35, entropy coefficient 0.001. In the first run the std grew
  from 0.2 to 0.5 after the save rate stopped improving. `--agent.init-checkpoint` resets the
  std to `init_std` (a loaded std above the cap would sit at the clamp with zero gradient).
* Robot domain randomisation (pushes, friction, gains, encoder bias, inertia) is inherited
  from the walk's training env.

## Smoke-test numbers (CPU, before any fine-tuning)

* Imported walk on `Mjlab-Velocity-Flat-Booster-K1`: 0 falls in 16 envs × 10 s with pushes,
  0.28 m/s xy tracking error at a 0.8 m/s mean command.
* Imported walk in the goalkeeper scene (zero command, head on the ball, pushes, shots):
  0 falls in 16 envs × 12 s. It conceded 18 of 48 on-target shots and saved 14 just by
  standing there.

## Knobs worth revisiting

* Ball observation: position only for now. A short history (`history_length` on the `ball`
  term) or a filtered velocity would let the policy read the shot direction; the critic
  already has it.
* The robot's pose relative to the goal is critic-only. Without localisation in the actor,
  the keeper can only infer where the goal is from where the ball is.
* AMP: the walk was trained with an AMP style reward; fine-tuning uses plain PPO with
  regularisers. If the gait degrades, the AMP runner can be added back.

## Run history

* **v1** (`2026-12-10_18-45-33`, from the imported walk, stopped at 2700): iteration-based
  curriculum, saves counted without a touch. Real learning began around iteration 850. Best
  checkpoint `model_2200` (level 2: 24 % conceded, touches on 52 % of on-target shots, no early
  terminations); flat after ~2000 while the std kept growing. From level 2 on, about a third of
  the reported saves were shots that stopped short.
* **v2** (`2026-12-10_22-05-23`, from v1 `model_2200`): touch-required saves, outcome-heavy
  rewards, save-rate curriculum, std cap.
  Finished at level 3 (arrival speed up to 3.5 m/s, 6 m, ±60°) with a 67 % save rate. In NUSim
  (`KeeperShotBenchmark`, 40 shots of 2–5 m at 1.5–4 m/s, through the C++ `skill::Keep`)
  `model_800` saved 57 % (17 saved, 13 conceded, 1 fall); conceded shots were the fast ones
  (3.35 m/s mean against 2.40 m/s for saves). With no pose input it drifted: mean |y| at launch
  0.44 m, and it sometimes backed into the goal.
* **v3** (from v2 `model_800` widened by 11 inputs): ball history and the localised goal pose in
  the actor, 40 s episodes, wider spawn (walk back into goal), `guard_area` reward, the LARGE goal
  (2.65 m), head limits from HardwareIO, `base_too_low` raised from 0.32 to 0.36 m (the robot's
  fall state says fallen below 0.35 m; v2 lunged under it in NUSim and set off get-ups). The
  curriculum restarts at level 0.

  NUSim benchmark (same 40 shots, C++ `skill::Keep`):

  | Checkpoint | Saved | Conceded | Stopped | Wide/post | Falls (any time) | Keeper mean \|y\| at kick |
  |---|---|---|---|---|---|---|
  | v2 `model_800` | 17 | 13 | 4 | 6 | 1+ | 0.44 m |
  | v3 `model_700` | 24 | 8 | 4 | 4 | 2 | 0.35 m |
  | v3 `model_1400` | 26 | 4 | 5 | 5 | 0 | 0.17 m |

  `model_1400` saves 87 % of contested shots; the four goals were all 3.6–3.8 m/s, mostly into
  the corners.

  With NUbots' own perception in NUSim (`nusim/keepervision`: rendered camera → Yolo on CPU →
  BallLocalisation, FieldLocalisationNLopt) `model_1400` saves 23 %. Two separate causes:
  FieldLocalisationNLopt never localises from the goal in NUSim (cost above threshold, global
  resets), so the goal pose stays invalid and the keeper wanders up to 4.7 m from the centre; and
  Yolo keeps reporting a ball near the penalty mark while the real one is out of view.
  `nusim/keeperball` (vision ball, ground-truth localisation) separates them: 48 %, and the keeper
  stays in goal (mean |y| 0.28 m).
* **v4** (`2026-12-11_02-36-47`, from v3 `model_2000`): actor-only phantom balls (~one every 5 s,
  1–10 camera frames, 0.5–5 m ahead) and longer localisation loss (lost at the start of 25 % of
  episodes, stretches up to 12 s). `model_600`: 78 % on ground truth, 44 % with the vision ball,
  23 % with full perception, i.e. no better than v3 on the perception tests so far. The
  bottleneck there is perception, not the policy.

## Perception fine-tune from ft m1200

`Mjlab-Goalkeeper-Perception-Amp-Flat-DA-Booster-K1` gives the actor and head a shared ball track.
The simulated head follows an accepted measurement and resumes the general field scan after two
seconds without one. Placing a shot outside the camera view leaves the existing track and its
history intact. A new episode starts with the same 3 m forward prior as Keep. The critic retains
privileged ball information.

The camera samples the measured head pose at 27–30 Hz with the NUSim head camera's field of view.
Measurements arrive one policy tick later. The simulator approximates the deployed filter with a
constant-velocity alpha-beta tracker, two-frame reacquisition and 100 ms of extrapolation for the
actor. Near-foot misses, occasional large position errors and small per-episode calibration offsets
affect accepted tracks. These are simulation parameters. The NUSim comparison uses the C++ head
controller, YOLO and BallLocalisation.

The pilot used the following training command.

```bash
uv run train Mjlab-Goalkeeper-Perception-Amp-Flat-DA-Booster-K1 \
  --env.scene.num-envs 2048 --agent.resume True \
  --agent.load-run 2026-12-11_14-22-17_ft2200_style05 --agent.load-checkpoint model_1200.pt \
  --agent.run-name perception_pilot --agent.logger tensorboard \
  --agent.max-iterations 201 --agent.save-interval 50 \
  --agent.algorithm.learning-rate 0.00003 --agent.algorithm.schedule fixed
```

This task warm-starts the actor, critic and AMP discriminator with fresh optimizers. It uses
ft m1200's 0.5 style weight, −0.1 action-rate cost, action and joint acceleration costs, and
level-3 shot distribution. The exported actor still consumes 88 floats.

The 201-update pilot and ft m1200 each faced the same 80 NUSim shot placements across seeds 1
and 17. NUSim used YOLO, the image-time ball filter, the general Look controller with a 2 s
search timeout, and ground-truth field localisation. Median camera throughput was 30 fps in
each run. Both keepers saved 45 shots and stayed upright. The pilot conceded 20 and ft m1200
conceded 19. In the separate deterministic mjlab rollout (256 environments, 1,200 steps, seed
19), mean squared action change fell from 1.033 to 0.823, joint acceleration RMS from 55.7
to 46.6, and foot slip from 0.136 to 0.119.

On the 22 matched NUSim shots where both keepers needed a lateral adjustment of at least
0.35 m and exceeded 0.15 m/s toward the target before the ball came within 0.35 m of their
fore-aft position, median response time was 0.50 s for ft m1200 and 0.68 s for the pilot.
This measures response during a shot. Measuring maximum strafe speed requires a separate
locomotion trial.

### Goalkeeper search timeout

The hardware test baseline is ft m1200 with the shared Look controller and a 2.0 s
search timeout measured from the last accepted ball image. In NUSim, the same 80
shots (seeds 1 and 17) were presented to ft m1200 with YOLO ball tracking and
ground-truth field localisation. At 2.0 s it acquired 63 placements before launch,
saved 45, conceded 19 and had zero falls. At 0.75 s it acquired 67, saved 43,
conceded 23 and also had zero falls. The shorter timeout did not improve saves on
either seed. Physical K1 performance and recovery handoff remain unverified.

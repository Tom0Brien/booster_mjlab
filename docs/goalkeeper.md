# Goalkeeper fine-tuning from the NUbots K1 walk

Fine-tunes the NUbots K1 walk (`NUbots/module/skill/Walk/data/k1_walk_mjlab.onnx`: task
`Mjlab-Velocity-Flat-Amp-DA-Muon-Booster-K1`, W&B run `poi732yy`, iteration 29999) into a
goalkeeper that stays on its feet. It gets one extra observation: the ball's position relative
to the robot.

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

## Interface (what `skill::Walk` would run)

The keeper keeps the walk's 75-float layout and appends the ball:

| Offset | Size | Field | Notes |
|---|---|---|---|
| 0 | 3 | gyro, body frame | |
| 3 | 3 | projected gravity | |
| 6 | 22 | `q - default_pose` | head included, as in the walk |
| 28 | 22 | `dq` | |
| 50 | 22 | last action | raw network output |
| 72 | 3 | velocity command | **always zero** for the keeper |
| 75 | 2 | ball `[x, y]` in the robot heading frame, **/ 3.0 m, clipped to ±2** | position only; hold the last value when the ball isn't detected |

Actions, gains, default pose and action scale are unchanged from `Walk.yaml`; the tests check
this. The head follows the `head.policy_controlled: false` path: the policy's head outputs are
ignored and a scripted tracker points the camera at the ball, slew-limited to 4 rad/s, with
`head.kp` / `head.kd` = 10 / 0.5. The export is the stock booster_mjlab one: `obs` `[1, 77]` →
`actions` `[1, 22]` with the same metadata keys, so `skill::Walk` needs only `obs` widened
by the ball term.

### What deployment must match

* **Ball frame.** Yaw-only heading frame of the trunk, origin at the trunk. A stale detection
  is carried into the *current* frame through odometry; the simulation does the same.
* **Missed detections.** Hold the last value; do not zero or extrapolate it.
* **Command.** Leave the command at zero.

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

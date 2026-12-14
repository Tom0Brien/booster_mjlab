"""Booster K1 goalkeeper environment.

Starts from the flat velocity task the NUbots walk was trained on (``Mjlab-Velocity-Flat-Amp-
DA-Muon-Booster-K1``, run ``poi732yy``), keeps its 75-float actor layout with the command fixed at
zero, and appends the 2-float ball position. Adds a goal, a ball and a shot generator.
"""

from __future__ import annotations

import dataclasses
import math

from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp as vel_mdp

from booster_mjlab.environment.ball.ball_constants import (
    BALL_MASS_SCALE_RANGE,
    BALL_ROLLING_RESISTANCE,
    get_ball_cfg,
    get_ball_friction_dr_ranges,
    get_ball_radius,
)
from booster_mjlab.environment.goal.goal_constants import (
    DIVISION_SCALE,
    Division,
)
from booster_mjlab.environment.goal.goal_constants import (
    get_spec as get_goal_spec,
)
from booster_mjlab.robots.booster_k1.k1_constants import (
    K1_ACTION_SCALE,
    get_k1_robot_cfg,
)
from booster_mjlab.tasks.goalkeeper import mdp
from booster_mjlab.tasks.goalkeeper.mdp.perception import TrackedBall
from booster_mjlab.tasks.velocity.config.k1.env_cfgs import booster_k1_flat_env_cfg

# Clearing variant smoothness weights (see goalkeeper_env_cfg).
CLEAR_ACTION_RATE_WEIGHT = -0.02
CLEAR_ACTION_ACC_WEIGHT = -0.005
CLEAR_JOINT_ACC_WEIGHT = -1.5e-7

# AMP variant: trained from the walk, so smoothness is enforced from the start.
AMP_ACTION_RATE_WEIGHT = -0.05


def _add_amp_obs_group(cfg: ManagerBasedRlEnvCfg) -> None:
    """The walk's AMP features (as ``Mjlab-Velocity-Flat-Amp-*``), keeping the goalkeeper resets."""
    from booster_mjlab.tasks.velocity.config import with_amp_obs_group

    events = dict(cfg.events)
    with_amp_obs_group(cfg, include_base_lin_vel=True)
    # with_amp_obs_group swaps the resets for motion-pose resets anywhere on the field; the
    # keeper must start near its goal, so restore the goalkeeper resets.
    cfg.events.pop("reset_robot_from_motion", None)
    for name in ("reset_base", "reset_robot_joints"):
        cfg.events[name] = events[name]


# skill::Walk (Walk.yaml) tracks the look-skill head targets with these gains.
HEAD_KP = 10.0
HEAD_KD = 0.5

# Actor terms of the velocity policy, in deployment order.
_WALK_ACTOR_TERMS = (
    "base_ang_vel",
    "projected_gravity",
    "joint_pos",
    "joint_vel",
    "actions",
    "command",
)


def _robot_cfg() -> EntityCfg:
    robot = get_k1_robot_cfg()
    assert robot.articulation is not None
    actuators = tuple(
        dataclasses.replace(a, stiffness=HEAD_KP, damping=HEAD_KD)
        if tuple(a.target_names_expr) == ("Head_.*",)
        else a
        for a in robot.articulation.actuators
    )
    robot.articulation = dataclasses.replace(robot.articulation, actuators=actuators)
    return robot


##
# Goalkeeper.
##

GOAL_DIVISION = Division.LARGE
"""Inner mouth 2.65 m wide, close to RoboCup KidSize's 2.6 m (the crossbar is too high, which
does not matter for ground shots)."""
BALL_SIZE = 4


def _goal_cfg(division: Division) -> EntityCfg:
    # The goal mesh has its mouth on local y = 0 facing +y; rotate -90 deg about z so the
    # mouth faces +x with the goal line on world x = 0.
    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0), rot=(math.sqrt(0.5), 0.0, 0.0, -math.sqrt(0.5))
        ),
        spec_fn=lambda: get_goal_spec(division),
    )


def goalkeeper_env_cfg(
    play: bool = False,
    symmetric: bool = False,
    clear: bool = False,
    amp: bool = False,
) -> ManagerBasedRlEnvCfg:
    """``clear``: the clearing variant. Same actor inputs and outputs; it is also rewarded for
    getting the ball out of the danger zone (penalty area) after a save, and sees loose balls in
    the zone. Fine-tune it from a finished saving keeper (the curriculum starts at the top).

    ``amp``: add the walk's AMP observation group (legs joint pos/vel, base linear velocity,
    projected gravity) for the adversarial style reward, train from the original walk with the
    full curriculum, and use the walk-level smoothness weights."""
    cfg = booster_k1_flat_env_cfg(play=play)
    cfg.scene.entities["robot"] = _robot_cfg()

    scale = DIVISION_SCALE[GOAL_DIVISION]
    goal_half_width = (0.847056 - 0.052941) * scale  # post centre - post half-thickness
    crossbar = 1.147059 * scale - 0.052941 * scale
    ball_radius = get_ball_radius(BALL_SIZE)

    ##
    # Scene.
    ##
    cfg.scene.entities["ball"] = get_ball_cfg(size=BALL_SIZE, ball_pos=(3.0, 0.0, None))
    cfg.scene.entities["goal"] = _goal_cfg(GOAL_DIVISION)
    # Every env shares one goal at the origin; envs are separate worlds, so no overlap issues.
    cfg.scene.env_spacing = 0.0
    cfg.scene.sensors = (
        *cfg.scene.sensors,
        ContactSensorCfg(
            name="robot_ball_contact",
            primary=ContactMatch(mode="subtree", pattern="Trunk", entity="robot"),
            secondary=ContactMatch(mode="body", pattern="ball", entity="ball"),
            fields=("found",),
            reduce="none",
            num_slots=1,
        ),
    )
    # The ball uses condim 6 with rolling friction; only the elliptic cone matches the
    # rigid-body roll-out (see ball_constants).
    cfg.sim.mujoco.cone = "elliptic"
    cfg.sim.nconmax = 120
    cfg.sim.njmax = 600
    # Long enough that drifting out of goal costs something (the actor sees its goal pose).
    cfg.episode_length_s = 40.0
    cfg.viewer.distance = 5.0

    ##
    # Actions and commands.
    ##
    walk_action = cfg.actions["joint_pos"]
    cfg.actions["joint_pos"] = mdp.HeadTrackedJointPositionActionCfg(
        entity_name=walk_action.entity_name,
        actuator_names=walk_action.actuator_names,
        scale=K1_ACTION_SCALE,
        use_default_offset=True,
        head_tracker=mdp.HeadTrackerCfg(),
    )
    cfg.commands = {
        "shot": mdp.ShotCommandCfg(
            resampling_time_range=(4.5, 6.0),
            goal_half_width=goal_half_width,
            crossbar_height=crossbar,
            ball_radius=ball_radius,
            rolling_resistance=BALL_ROLLING_RESISTANCE,
            debug_vis=True,
        )
    }
    if clear:
        shot_cfg = cfg.commands["shot"]
        assert isinstance(shot_cfg, mdp.ShotCommandCfg)
        shot_cfg.track_clearance = True
        # Leave time after the shot for the clearance.
        shot_cfg.resampling_time_range = (6.5, 8.5)
        # Loose balls: a third in the danger zone in front, a third on and near the goal line, a
        # third around the keeper (beside or behind it), so it learns to play them out, not in.
        shot_cfg.ranges.loose_prob = 0.4
        shot_cfg.ranges.loose_line_prob = 0.35
        shot_cfg.ranges.loose_keeper_prob = 0.35

    ##
    # Observations.
    ##
    ball_obs_params = {
        "scale": 3.0,
        "clip": 2.0,
        "camera_hz": (15.0, 30.0),
        "latency_steps": (2, 5),  # 40-100 ms at 50 Hz
        "dropout_prob": 0.15,
        "fov_half_angles": (math.radians(40.0), math.radians(30.0)),
        "max_range": 8.0,
        "noise_std": (0.02, 0.03),
        "history_steps": (5, 10, 15),
    }
    # Detector false positives (phantom balls, ~one every 5 s, up to 0.5 s each): only the actor's
    # copy is corrupted, the critic keeps the true ball.
    actor_ball_params = {
        **ball_obs_params,
        "false_positive_prob": 0.01,
        "false_positive_box": ((0.5, 5.0), (-2.5, 2.5)),
        "false_positive_frames": (1, 10),
    }
    walk_terms = cfg.observations["actor"].terms
    actor = {name: walk_terms[name] for name in _WALK_ACTOR_TERMS}
    actor["command"] = ObservationTermCfg(func=mdp.zero_command)
    actor["ball"] = ObservationTermCfg(
        func=mdp.ball_position_camera,
        params={**actor_ball_params, "enable_corruption": not play},
    )
    # Default localisation noise and short losses only: NUbots localisation is being fixed on its side
    # (SRIF), so the policy does not try to cope with long localisation failures.
    actor["goal_pose_localised"] = ObservationTermCfg(
        func=mdp.goal_pose_localised, params={"enable_corruption": not play}
    )
    critic = {
        **{
            k: ObservationTermCfg(func=v.func, params=v.params)
            for k, v in actor.items()
        },
        "ball": ObservationTermCfg(
            func=mdp.ball_position_camera,
            params={**ball_obs_params, "enable_corruption": False},
        ),
        "goal_pose_localised": ObservationTermCfg(
            func=mdp.goal_pose_localised, params={"enable_corruption": False}
        ),
        "base_lin_vel": ObservationTermCfg(
            func=vel_mdp.builtin_sensor, params={"sensor_name": "robot/imu_lin_vel"}
        ),
        "ball_pos": ObservationTermCfg(func=mdp.ball_pos_heading),
        "ball_vel": ObservationTermCfg(func=mdp.ball_vel_heading),
        "goal_pose": ObservationTermCfg(func=mdp.robot_goal_pose),
        "shot_state": ObservationTermCfg(func=mdp.shot_state),
        "foot_contact": ObservationTermCfg(
            func=vel_mdp.foot_contact, params={"sensor_name": "feet_ground_contact"}
        ),
    }
    if clear:
        critic["clear_state"] = ObservationTermCfg(func=mdp.clear_state)
    cfg.observations = {
        "actor": ObservationGroupCfg(
            terms=actor, concatenate_terms=True, enable_corruption=not play
        ),
        "critic": ObservationGroupCfg(
            terms=critic, concatenate_terms=True, enable_corruption=False
        ),
    }

    ##
    # Events.
    ##
    events = cfg.events
    events["reset_base"] = EventTermCfg(
        func=vel_mdp.reset_root_state_uniform,
        mode="reset",
        params={
            # Wider than the guard area: the keeper has to find its way back into goal.
            "pose_range": {
                "x": (0.15, 1.8),
                "y": (-1.2, 1.2),
                "z": (0.0, 0.02),
                "yaw": (-1.0, 1.0),
            },
            "velocity_range": {
                "x": (-0.2, 0.2),
                "y": (-0.2, 0.2),
                "z": (0.0, 0.0),
                "roll": (-0.1, 0.1),
                "pitch": (-0.1, 0.1),
                "yaw": (-0.2, 0.2),
            },
        },
    )
    events["reset_robot_joints"].params["position_range"] = (-0.05, 0.05)
    # Pushes, foot friction, gain/encoder/inertia DR: as in the walk's training env.
    events["ball_friction"] = EventTermCfg(
        mode="startup",
        func=vel_mdp.dr.geom_friction,
        params={
            "asset_cfg": SceneEntityCfg("ball", geom_names=("ball_collision",)),
            "operation": "scale",
            "axes": [0, 1, 2],
            "ranges": get_ball_friction_dr_ranges(),
        },
    )
    events["ball_mass"] = EventTermCfg(
        mode="startup",
        func=vel_mdp.dr.body_mass,
        params={
            "asset_cfg": SceneEntityCfg("ball", body_names=("ball",)),
            "operation": "scale",
            "ranges": BALL_MASS_SCALE_RANGE,
        },
    )

    ##
    # Rewards.
    ##
    cfg.rewards = {
        # Outcomes. Weights are scaled by dt = 0.02: a save is worth +8, a touch +2 and a goal
        # -10, against ~2-4 per shot from the shaping terms below, so outcomes dominate.
        "goal_conceded": RewardTermCfg(func=mdp.goal_conceded, weight=-500.0),
        "shot_saved": RewardTermCfg(func=mdp.shot_saved, weight=400.0),
        "ball_touched": RewardTermCfg(func=mdp.ball_touched, weight=100.0),
        # Shaping.
        "intercept_alignment": RewardTermCfg(
            func=mdp.intercept_alignment, weight=2.0, params={"std": 0.25}
        ),
        "guard_position": RewardTermCfg(
            func=mdp.guard_position, weight=1.0, params={"std": 0.3, "depth": 0.4}
        ),
        # Broad version of the guard term: still pulls a keeper that is far out of position
        # (the narrow one is flat beyond ~0.5 m).
        "guard_area": RewardTermCfg(
            func=mdp.guard_position, weight=0.5, params={"std": 1.0, "depth": 0.4}
        ),
        "face_field": RewardTermCfg(
            func=mdp.face_field, weight=0.5, params={"std": 0.5}
        ),
        "alive": RewardTermCfg(func=vel_mdp.is_alive, weight=0.5),
        # Staying on its feet.
        # -20 after dt scaling: falling must cost more than conceding a goal.
        "terminated": RewardTermCfg(func=vel_mdp.is_terminated, weight=-1000.0),
        "flat_orientation": RewardTermCfg(
            func=vel_mdp.flat_orientation_l2, weight=-1.0
        ),
        "ang_vel_xy": RewardTermCfg(func=mdp.ang_vel_xy_l2, weight=-0.15),
        # Regularisers.
        "pose": RewardTermCfg(
            func=mdp.weighted_pose_deviation,
            weight=-0.5,
            params={
                "weights": {
                    r"Head_.*": 0.0,
                    r".*_Shoulder_Pitch": 0.1,
                    r".*_Shoulder_Roll": 1.0,
                    r".*_Elbow_.*": 1.0,
                    r".*_Hip_Pitch": 0.01,
                    r".*_Hip_Roll": 1.0,
                    r".*_Hip_Yaw": 1.0,
                    r".*_Knee_Pitch": 0.01,
                    r".*_Ankle_.*": 1.0,
                }
            },
        ),
        "dof_pos_limits": RewardTermCfg(func=vel_mdp.joint_pos_limits, weight=-1.0),
        "action_rate": RewardTermCfg(func=vel_mdp.action_rate_l2, weight=-0.01),
        "feet_slip": RewardTermCfg(
            func=mdp.feet_slip_always,
            weight=-0.25,
            params={
                "sensor_name": "feet_ground_contact",
                "asset_cfg": SceneEntityCfg(
                    "robot", site_names=("left_foot", "right_foot")
                ),
            },
        ),
        "self_collisions": RewardTermCfg(
            func=vel_mdp.self_collision_cost,
            weight=-1.0,
            params={"sensor_name": "self_collision"},
        ),
    }

    if clear:
        cfg.rewards.update(
            {
                # +4 per clearance after dt scaling, half a save: saving stays the priority.
                "ball_cleared": RewardTermCfg(func=mdp.ball_cleared, weight=200.0),
                # Same as conceding: an own goal is a goal.
                "own_goal": RewardTermCfg(func=mdp.own_goal, weight=-500.0),
                # -2 per second while a ball lies loose in the penalty area.
                "loose_ball_in_danger": RewardTermCfg(
                    func=mdp.loose_ball_in_danger, weight=-2.0
                ),
                "approach_loose_ball": RewardTermCfg(
                    func=mdp.approach_loose_ball, weight=1.0, params={"std": 1.0}
                ),
                "clear_velocity": RewardTermCfg(
                    func=mdp.clear_velocity,
                    weight=0.5,
                    params={"window_s": 1.0, "max_speed": 3.0},
                ),
                # ...and the same speed towards our goal is penalised twice as hard.
                "ball_toward_goal": RewardTermCfg(
                    func=mdp.ball_toward_goal,
                    weight=-1.0,
                    params={"window_s": 1.0, "max_speed": 3.0},
                ),
                # Clear, then come back: stay within half a metre of the penalty area.
                "outside_area": RewardTermCfg(
                    func=mdp.outside_area,
                    weight=-2.0,
                    params={"depth": 2.5, "half_width": 3.0},
                ),
            }
        )
        # Kicking motions must not cost the walk's smoothness: stronger action smoothing
        # (the walk itself was trained with action_rate -0.1).
        cfg.rewards["action_rate"].weight = CLEAR_ACTION_RATE_WEIGHT
        cfg.rewards["action_acc"] = RewardTermCfg(
            func=vel_mdp.action_acc_l2, weight=CLEAR_ACTION_ACC_WEIGHT
        )
        cfg.rewards["joint_acc"] = RewardTermCfg(
            func=vel_mdp.joint_acc_l2, weight=CLEAR_JOINT_ACC_WEIGHT
        )

    ##
    # Smoothness metrics (logged, not rewarded), to compare variants against the saving keeper.
    ##
    cfg.metrics.update(
        {
            "action_rate": MetricsTermCfg(func=vel_mdp.action_rate_l2),
            "joint_acc": MetricsTermCfg(func=vel_mdp.joint_acc_l2),
            "joint_torque": MetricsTermCfg(func=vel_mdp.joint_torques_l2),
            "ang_vel_xy": MetricsTermCfg(func=mdp.ang_vel_xy_l2),
        }
    )

    ##
    # Terminations: falling is the one thing it must not do.
    ##
    cfg.terminations = {
        "time_out": TerminationTermCfg(func=vel_mdp.time_out, time_out=True),
        "fell_over": TerminationTermCfg(
            func=vel_mdp.bad_orientation, params={"limit_angle": math.radians(50.0)}
        ),
        # Above the 0.35 m "fallen" height of the Booster fall state (and NUSim's copy of it): a lunge
        # below it triggers the get-up on the robot, so it must count as a fall here too.
        "base_too_low": TerminationTermCfg(
            func=vel_mdp.root_height_below_minimum, params={"minimum_height": 0.36}
        ),
        "illegal_contact": TerminationTermCfg(
            func=vel_mdp.illegal_contact,
            params={"sensor_name": "non_foot_ground_contact"},
        ),
    }

    ##
    # Curriculum: advance a stage once the save rate (saves / (saves + goals)) reaches
    # ``advance_save_rate``; judged every ``min_contested`` contested shots (~45 iterations
    # at 4096 envs), at most once per ``min_steps_per_level`` env steps (24 per iteration).
    ##
    it = 24
    cfg.curriculum = {
        "shot_difficulty": CurriculumTermCfg(
            func=mdp.shot_difficulty,
            params={
                "command_name": "shot",
                "advance_save_rate": 0.65,
                "min_contested": 10_000,
                "min_steps_per_level": 200 * it,
                "start_level": 3 if (clear and not amp) else 0,
                "stages": [
                    {},
                    {
                        "distance": (2.0, 5.0),
                        "angle": (-math.radians(45.0), math.radians(45.0)),
                        "arrival_speed": (0.5, 1.75),
                        "target_spread": 1.0,
                    },
                    {
                        "distance": (2.0, 6.0),
                        "angle": (-math.radians(60.0), math.radians(60.0)),
                        "arrival_speed": (0.75, 2.5),
                        "target_spread": 1.2,
                    },
                    {
                        "arrival_speed": (1.0, 3.5),
                        "hold_time": (0.3, 1.2),
                    },
                ],
            },
        ),
    }

    if amp:
        # Smoothness at the walk's own level from the start (the walk: action_rate -0.1).
        cfg.rewards["action_rate"].weight = AMP_ACTION_RATE_WEIGHT
        _add_amp_obs_group(cfg)

    if play:
        cfg.episode_length_s = int(1e9)
        cfg.terminations.pop("illegal_contact", None)
        cfg.events.pop("push_robot", None)

    return cfg


def _use_tracked_ball(cfg: ManagerBasedRlEnvCfg) -> None:
    cfg.observations["actor"].terms["ball"] = ObservationTermCfg(
        func=TrackedBall, params={"radius": get_ball_radius(BALL_SIZE)}
    )
    cfg.actions["joint_pos"].head_tracker.perceived_track = True


def goalkeeper_perception_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Keep the ft m1200 task and motion costs. Change only the actor's ball and gaze."""
    cfg = goalkeeper_env_cfg(play=play, clear=True, amp=True)
    _use_tracked_ball(cfg)
    # Match the saved ft2200_style05 configuration before the separate loose-ball experiment.
    shot = cfg.commands["shot"]
    shot.ranges.loose_prob = 0.25
    shot.ranges.loose_line_prob = 0.0
    shot.ranges.loose_keeper_prob = 0.0
    cfg.rewards.pop("ball_toward_goal")
    cfg.rewards["action_rate"].weight = -0.1
    cfg.curriculum["shot_difficulty"].params["start_level"] = 3
    return cfg


def goalkeeper_save_only_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
    """Defend from a ready stance. A touched save ends the keeper's job for that shot."""
    cfg = goalkeeper_env_cfg(play=play)
    _use_tracked_ball(cfg)
    pose = cfg.events["reset_base"].params["pose_range"]
    pose.update(x=(0.3, 0.5), y=(-0.15, 0.15), yaw=(-0.1, 0.1))
    cfg.rewards = {
        name: cfg.rewards[name]
        for name in (
            "shot_saved",
            "goal_conceded",
            "intercept_alignment",
            "terminated",
            "action_rate",
            "feet_slip",
        )
    }
    cfg.rewards["goal_line_deviation"] = RewardTermCfg(
        func=mdp.goal_line_deviation, weight=-1.0
    )
    cfg.rewards["action_rate"].weight = -0.1
    return cfg


def goalkeeper_scratch_env_cfg(play: bool = False, progress: bool = False) -> ManagerBasedRlEnvCfg:
    """Save-only keeper with a dense upright cost while a random actor learns to stand."""
    cfg = goalkeeper_save_only_env_cfg(play)
    cfg.rewards["intercept_alignment"].weight = 4.0
    cfg.rewards["flat_orientation"] = RewardTermCfg(
        func=vel_mdp.flat_orientation_l2, weight=-3.0
    )
    cfg.rewards["feet_slip"].weight = -0.6
    if progress:
        cfg.rewards["intercept_progress"] = RewardTermCfg(
            func=mdp.intercept_progress, weight=7.0
        )
        cfg.rewards["intercept_alignment"].params["std"] = 0.45
        cfg.curriculum["shot_difficulty"].params["start_level"] = 1
    return cfg

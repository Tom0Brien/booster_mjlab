from types import SimpleNamespace

import torch

from booster_mjlab.tasks.goalkeeper.mdp.actions import (
    HeadTrackedJointPositionAction,
    HeadTrackerCfg,
)
from booster_mjlab.tasks.goalkeeper.mdp.perception import TrackedBall


def _scene():
    base = torch.zeros(2, 3)
    quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(2, 1)
    data = SimpleNamespace(
        root_link_pos_w=base,
        root_link_quat_w=quat,
        body_link_pos_w=base[:, None].clone(),
        body_link_quat_w=quat[:, None],
        joint_pos=torch.zeros(2, 2),
    )
    robot = SimpleNamespace(data=data, find_bodies=lambda name: ([0], [name]))
    pos = torch.tensor([[-2.0, -1.0, 0.1], [-2.0, 1.0, 0.1]])

    class Scene(dict):
        env_origins = base

    scene = Scene(
        robot=robot, ball=SimpleNamespace(data=SimpleNamespace(root_link_pos_w=pos))
    )
    env = SimpleNamespace(
        num_envs=2, device="cpu", step_dt=0.02, scene=scene, common_step_counter=0
    )
    track = TrackedBall(SimpleNamespace(params={"radius": 0.1}), env)
    env.observation_manager = SimpleNamespace(
        get_term_cfg=lambda *args: SimpleNamespace(func=track)
    )
    return env, pos, track


def test_unseen_teleport_and_partial_reset():
    torch.manual_seed(7)
    env, pos, track = _scene()
    for tick in range(10):
        env.common_step_counter = tick
        obs = track(env, 0.1)
    expected = torch.tensor([[1.0, 0.0]]).repeat(2, 4)
    torch.testing.assert_close(obs, expected)
    pos[:, :2] = torch.tensor([2.0, 0.5])
    for tick in range(10, 40):
        env.common_step_counter = tick
        obs = track(env, 0.1)
    assert (track.exposure >= 10).all()
    assert (obs[:, 1] > 0.05).all()
    pos[:, :2] = torch.tensor([-1.0, -2.0])
    for tick in range(40, 65):
        env.common_step_counter = tick
        obs = track(env, 0.1)
    assert (track.exposure < 41).all()
    torch.testing.assert_close(obs[:, :2], obs[:, -2:])
    other = obs[1].clone()
    track.reset(torch.tensor([0]))
    obs = track(env, 0.1)
    torch.testing.assert_close(obs[0], expected[0])
    torch.testing.assert_close(obs[1], other)
    assert not track.valid_frame[0]


def test_look_searches_identically_for_different_unseen_balls():
    env, pos, track = _scene()
    look = SimpleNamespace(
        _env=env,
        _entity=env.scene["robot"],
        _tracker=HeadTrackerCfg(),
        _head_joints=[0, 1],
        _setpoint=torch.zeros(2, 2),
        _setpoint_valid=torch.zeros(2, dtype=torch.bool),
        _searching=torch.zeros(2, dtype=torch.bool),
        _waypoint=torch.zeros(2, dtype=torch.long),
        _leg_time=torch.zeros(2),
        _leg_origin=torch.zeros(2, 2),
        _waypoints=torch.tensor(
            [[-0.75, 0.08], [0.75, 0.08], [0.75, 0.62], [-0.75, 0.62]]
        ),
    )
    yaw_values = []
    for tick in range(140):
        env.common_step_counter = tick
        track(env, 0.1)
        yaw, pitch = HeadTrackedJointPositionAction._look_at_track(look)
        torch.testing.assert_close(yaw[0], yaw[1])
        torch.testing.assert_close(pitch[0], pitch[1])
        yaw_values.append(float(yaw[0]))
    assert max(yaw_values) - min(yaw_values) > 1.0
    assert look._searching.all()
    # A recent miss retains LookAtBall until the last image reaches two seconds.
    track.exposure[:] = env.common_step_counter - 99
    track.position[:, :2] = torch.tensor([2.0, 0.0])
    HeadTrackedJointPositionAction._look_at_track(look)
    assert not look._searching.any()
    env.common_step_counter += 1
    HeadTrackedJointPositionAction._look_at_track(look)
    assert look._searching.all()


def test_large_jump_needs_two_agreeing_detections():
    env, _, track = _scene()
    track(env, 0.1)
    track.exposure[:] = 0
    held = track.position.clone()
    track.valid_frame[:] = True
    track.pending[:] = torch.tensor([1.0, 1.0, 0.1])
    track._deliver(4, 0.02)
    torch.testing.assert_close(track.position, held)
    assert (track.exposure == 0).all()
    track.pending[:, 0] += 0.02
    track._deliver(6, 0.02)
    torch.testing.assert_close(track.position, track.pending)
    assert (track.exposure == 5).all()
    assert (track.velocity == 0).all()

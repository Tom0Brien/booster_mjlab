import unittest

import torch

from booster_mjlab.tasks.goalkeeper.intercept import intercept_command


def observation(x, y):
    obs = torch.zeros(1, 88)
    obs[:, 75:83:2] = torch.tensor(x) / 3.0
    obs[:, 76:83:2] = torch.tensor(y) / 3.0
    return obs


class TestInterceptCommand(unittest.TestCase):
    def test_side_and_cap(self):
        for side in (-1, 1):
            cmd = intercept_command(observation([1, 1.1, 1.2, 1.3], [side] * 4))
            torch.testing.assert_close(cmd, torch.tensor([[0, side * 0.32, 0]]))

    def test_angle_crossing_in_front(self):
        # A shot currently on the left is crossing toward the right.
        cmd = intercept_command(
            observation([1, 1.2, 1.4, 1.6], [0.20, 0.30, 0.40, 0.50])
        )
        self.assertLess(cmd[0, 1].item(), 0)

    def test_stand(self):
        for x, y in (
            ([3, 3, 3, 3], [0.7] * 4),  # stale, held world point
            ([1, 3, 3, 3], [0.7, 0, 0, 0]),  # single track switch
            ([1, 0.9, 0.8, 0.7], [0.7] * 4),  # rolling away
            ([-0.1, 0, 0.1, 0.2], [0.7] * 4),  # passed the keeper
            ([1, 1.1, 1.2, 1.3], [0.05] * 4),  # already covered
        ):
            torch.testing.assert_close(
                intercept_command(observation(x, y)), torch.zeros(1, 3)
            )

import unittest
from gymnasium.utils.env_checker import check_env
from renderer import moving, render
from traffic_env import TrafficEnv, MOVES, DIRS, NEXT, MAX_GREEN


class IntersectionTests(unittest.TestCase):
    def test_routes(self):
        for d, exits in enumerate(((2, 1, 3), (3, 0, 2), (1, 3, 0), (0, 2, 1))):
            for move, target in zip(MOVES, exits):
                env = TrafficEnv(seed=12)
                env.phase = d
                for lane in range(4):
                    env.add_vehicle(lane)
                env.times[d][0] = (0, move)
                env.step(0)
                self.assertEqual(env.passed, 1)
                self.assertEqual(env.vlog[0][1], DIRS[d])
                self.assertEqual(env.vlog[0][-2:], (move, DIRS[target]))
                x, y, _ = moving(d, move, 6)
                self.assertTrue((y < 160, y > 240, x > 240, x < 160)[target])
                self.assertEqual(render(env, "Test").shape, (400, 400, 3))

    def test_cycle(self):
        env = TrafficEnv(seed=5)
        check_env(env, skip_render_check=True)
        env.reset(seed=5)
        for d in (0, 2, 1, 3):
            self.assertEqual(env.phase, d)
            for i in range(MAX_GREEN):
                env.step(int(i < 4))
                self.assertFalse(env.yellow)
            count = env.passed
            for remaining in (2, 1, 0):
                env.step(0)
                self.assertEqual(env.yellow, remaining)
                self.assertEqual(env.passed, count)
            self.assertEqual(env.phase, NEXT[d])
            self.assertEqual(env.arrived, env.passed + sum(env.q))

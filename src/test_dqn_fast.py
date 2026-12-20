"""可选训练加速与课程环境的等价性检查。"""
from importlib.util import find_spec
import unittest

import numpy as np

from src.dqn_features import board_features
from src.dqn_search import PlacementSearch
from tetris_gymnasium.course import make_env


@unittest.skipUnless(find_spec("numba"), "需要可选的 Numba 训练依赖")
class AcceleratedTrainingTests(unittest.TestCase):
    def test_episode_transitions(self):
        from src.dqn_training_fast import TrainingEnv, encode

        rng = np.random.default_rng(422)
        for seed in range(4):
            fast, course = TrainingEnv(), make_env("B", action_mode="placements")
            self.addCleanup(fast.close)
            self.addCleanup(course.close)
            obs, info = fast.reset(seed=seed)
            ref, ref_info = course.reset(seed=seed)
            while True:
                for key in ref:
                    np.testing.assert_array_equal(obs[key], ref[key])
                for key in ref_info:
                    np.testing.assert_array_equal(info[key], ref_info[key])
                if "end_reason" in info:
                    break
                boards, lines = obs["candidate_boards"], obs["candidate_features"][:, 0]
                np.testing.assert_array_equal(encode(boards, lines), board_features(boards, lines))
                action = int(rng.choice(np.flatnonzero(obs["action_mask"])))
                obs, reward, done, cap, info = fast.step(action)
                ref, r, d, c, ref_info = course.step(action)
                self.assertEqual((reward, done, cap), (r, d, c))

    def test_obstructed_landings(self):
        from src.dqn_training_fast import FastSearch

        normal, fast = PlacementSearch(), FastSearch(5)
        rng = np.random.default_rng(7)
        for i in range(25):
            board = (rng.random((20, 12)) < np.linspace(0.01 * i, 0.7, 20)[:, None]).astype(np.uint8)
            board[board.all(axis=1), 0] = 0
            for piece in range(10):
                calls = []

                def predict(boards, lines):
                    calls.append((boards != 0, lines))
                    return np.ones(len(boards))

                self.assertEqual(normal._crowded(board, piece, predict),
                                 fast._crowded(board, piece, predict))
                if calls:
                    for expected, actual in zip(*calls):
                        np.testing.assert_array_equal(actual, expected)

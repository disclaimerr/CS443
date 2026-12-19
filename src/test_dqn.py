"""从团队根目录运行 python -B -m unittest src.test_dqn -v。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.dqn_agent import BASE_MODEL, SEARCH_MODEL, DQNAgent
from src.evaluate_dqn import output_path, playgame
from src.features import PieceBag, readinfo
from tetris_gymnasium.course import make_env


class TaskBDQNTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def reset(self):
        env = make_env("B", action_mode="placements")
        self.addCleanup(env.close)
        return env, *env.reset(seed=42)

    def test_run_selects_dqn_checkpoint(self):
        from run import main

        cases = [
            ([], SEARCH_MODEL),
            (["--algo", "DQN", "--no-search"], BASE_MODEL),
            (["--checkpoint", str(BASE_MODEL)], BASE_MODEL),
        ]
        for flags, expected in cases:
            with self.subTest(flags=flags), patch.object(DQNAgent, "load") as load, \
                    patch("src.evaluate_dqn.playgame", return_value={"score": 12}) as play, \
                    patch("builtins.print"):
                main(["--task", "B", "--seed", "7", *flags])
                load.assert_called_once_with(expected)
                play.assert_called_once_with(7, load.return_value, viewer_class=None)

    def test_run_preserves_team_policies(self):
        from run import main

        with patch("run.play_team", return_value={"score": 12}) as play, patch("builtins.print"):
            main(["--task", "A"])
            self.assertEqual(play.call_args.args[0].task, "A")
            main(["--task", "B", "--algo", "ppo", "--no-search"])
            args = play.call_args.args[0]
            self.assertEqual((args.task, args.algo, args.search), ("B", "ppo", False))
            self.assertEqual(play.call_count, 2)

    def test_bag_mapping_and_legal_actions(self):
        env, obs, info = self.reset()
        player = DQNAgent.load(SEARCH_MODEL)
        bag = PieceBag()
        remaining = set(range(10))
        for step in range(11):
            seen = bag.observe(obs, info)
            for index, piece in enumerate(player.search.pieces):
                shape = np.zeros((4, 4), np.uint8)
                n = len(piece.matrix)
                shape[:n, :n] = piece.matrix
                if np.array_equal(shape, obs["current_piece"]):
                    remaining.remove(index)
                    break
            self.assertEqual(len(remaining), 9 - step % 10)
            if not remaining:
                remaining = set(range(10))
            self.assertEqual(set(player.search.possible_pieces(seen)), remaining)
            obs["next_piece"] = object()  # B 不允许读取预览
            raw = readinfo(obs, info, "B")
            state = player.prepare_state(*raw, seen)
            self.assertTrue(np.all(state[1] <= obs["action_mask"]))
            self.assertEqual(state[1].sum(), 5)
            action = player.select_action(*state)
            self.assertEqual(action, player.select_action(*raw, seen))
            obs, _, _, _, info = env.step(action)

    def test_training_and_reload(self):
        env, obs, info = self.reset()
        player = DQNAgent(batch_size=2, target_update_interval=1)
        bag = PieceBag()
        before = player.online_net.linear.weight.detach().clone()
        state = player.prepare_state(*readinfo(obs, info, "B"), bag.observe(obs, info))
        for _ in range(2):
            action = player.select_action(*state)
            obs, reward, _, _, info = env.step(action)
            nxt = player.prepare_state(*readinfo(obs, info, "B"), bag.observe(obs, info))
            player.remember(state, action, reward / 12, nxt, False)
            np.testing.assert_array_equal(player.replay[-1].next_valid_mask, nxt[1])
            state = nxt
        self.assertTrue(np.isfinite(player.learn()))
        self.assertFalse(torch.equal(before, player.online_net.linear.weight))
        candidate = player.for_evaluation(0.3)
        with TemporaryDirectory() as folder:
            output = Path(folder) / "dqn.pt"
            candidate.save(output)
            with self.assertRaises(FileExistsError):
                candidate.save(output)
            loaded = DQNAgent.load(output)
        for p, q in zip(candidate.online_net.parameters(), loaded.online_net.parameters()):
            self.assertTrue(torch.equal(p, q))

    def test_separate_weights(self):
        src = Path(__file__).resolve().parent
        self.assertEqual(SEARCH_MODEL.parent, src / "checkpoints")
        self.assertEqual(BASE_MODEL.parent, src / "checkpoints")
        self.assertEqual(DQNAgent.load(SEARCH_MODEL).input_format["shape"], (48, 21))
        self.assertEqual(DQNAgent.load(BASE_MODEL).input_format["shape"], (48, 17))
        with self.assertRaises(ValueError):
            DQNAgent.load(src.parent / "checkpoints" / "task_b.pt")  # 团队原有的 PPO

    def test_output_paths(self):
        from argparse import ArgumentTypeError
        src = Path(__file__).resolve().parent
        self.assertEqual(output_path(src / "results" / "test.json"), src / "results" / "test.json")
        with self.assertRaises(ArgumentTypeError):
            output_path(src / ".." / "checkpoints" / "task_b.pt")

    def test_full_episode(self):
        result = playgame(42, DQNAgent.load(SEARCH_MODEL))
        self.assertEqual(result["score"] % 12, 0)
        self.assertIn(result["end_reason"], ("piece_limit", "top_out"))
        self.assertTrue(0 < result["pieces"] <= 300)


if __name__ == "__main__":
    unittest.main()

"""从团队根目录运行 python -B -m unittest src.test_dqn -v。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.dqn_agent import BASE_MODEL, SEARCH_MODEL, DQNAgent
from src.dqn_features import LIMIT, WIDTH, board_features
from src.dqn_search import PlacementSearch, _drop
from src.evaluate_dqn import load_player, output_path, playgame, summarize
from src.features import PieceBag, readinfo
from tetris_gymnasium.course import make_env
from tetris_gymnasium.desktop.core import BoardSnapshot, enumerate_placements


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
            (["--algo", "dqn"], SEARCH_MODEL),
            (["--algo", "DQN", "--no-search"], BASE_MODEL),
            (["--algo", "dqn", "--checkpoint", "custom.pt"], Path("custom.pt")),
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
            main(["--task", "B"])
            args = play.call_args.args[0]
            self.assertEqual((args.algo, args.search), ("ppo", True))
            main(["--task", "B", "--algo", "ppo", "--no-search"])
            args = play.call_args.args[0]
            self.assertEqual((args.task, args.algo, args.search), ("B", "ppo", False))
            self.assertEqual(play.call_count, 3)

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
            np.testing.assert_array_equal(state[1], obs["action_mask"])
            action = player.select_action(*state)
            self.assertEqual(obs["action_mask"][action], 1)
            self.assertEqual(action, player.select_action(*raw, seen))
            obs, _, _, _, info = env.step(action)

    def test_training_search_and_exploration(self):
        _, obs, info = self.reset()
        player = DQNAgent(epsilon=0)
        state = player.prepare_state(*readinfo(obs, info, "B"), PieceBag().observe(obs, info))
        with patch.object(player.search, "choose", wraps=player.search.choose) as search:
            action = player.select_action(*state, explore=True)
            search.assert_called_once()
            self.assertEqual(state[1][action], 1)
            player.epsilon = 1
            with patch("random.choice", side_effect=lambda candidates: candidates[-1]) as choice:
                action = player.select_action(*state, explore=True)
                np.testing.assert_array_equal(choice.call_args.args[0], np.flatnonzero(state[1]))
                self.assertEqual(state[1][action], 1)
            search.assert_called_once()

    def test_search_uses_q_for_pruning_and_bellman_for_choice(self):
        search = PlacementSearch(width=2)
        q = np.array([1000, 10, 1, 12])
        rewards = np.array([0, 2, 8, 1])
        boards = np.arange(4)
        with patch.object(search, "expected_q", return_value=np.array([3, 2])) as future:
            action = search.choose(np.array([1, 2, 3]), q, rewards, boards,
                                   np.zeros(10), 0.5, None)
        np.testing.assert_array_equal(future.call_args.args[0], [3, 1])
        self.assertEqual(action, 1)  # 2 + 0.5 × 2 > 1 + 0.5 × 3

    def test_expected_q_takes_max_before_mean(self):
        search = PlacementSearch()
        boards = np.zeros((2, 20, WIDTH), dtype=np.uint8)
        possible = [0, 1]
        sizes = [len(search.layouts[k]) for k in possible]
        self.assertNotEqual(*sizes)

        def predict(landed, lines):
            values = np.zeros((2, sum(sizes)))
            values[:, 0] = [1, 6]
            values[:, -1] = [9, 2]
            return values.ravel()

        np.testing.assert_allclose(search.expected_q(boards, possible, predict), [5, 4])
        boards[0, 1, WIDTH // 2] = 1  # I 与 O 均出生失败
        np.testing.assert_array_equal(search.expected_q(boards[:1], possible, None), [0])

    def test_vectorized_drop_matches_course_bfs(self):
        search = PlacementSearch()
        board = np.zeros((20, WIDTH), dtype=np.uint8)
        board[-2:, :] = 1
        board[-2:, 4:6] = 0
        board[-3, :2] = 1
        padded = np.pad(board * 2, ((0, 4), (4, 4)), constant_values=1)
        for piece, layouts in zip(search.pieces, search.layouts):
            x = WIDTH // 2 - len(piece.matrix) // 2 + 4
            choices = enumerate_placements(BoardSnapshot(padded, piece, x, 0, WIDTH, 20, 4))
            landed, lines = _drop(board[None], layouts)
            expected = {((c.board > 0).tobytes(), c.lines) for c in choices}
            actual = {(b.tobytes(), n) for b, n in zip(landed, lines)}
            self.assertEqual(actual, expected, msg=f"piece {piece.id}")

    def test_last_move_has_no_future(self):
        player = DQNAgent()
        features = board_features(np.zeros((3, 20, WIDTH), np.uint8), np.array([2, 1, 4]))
        inputs = player.build_input(features, None, 1 / LIMIT)
        q = player.online_net(torch.from_numpy(inputs)).detach().numpy()
        np.testing.assert_allclose(q[:, 0], [4 + 1 / WIDTH, 1 + 1 / WIDTH, 16 + 1 / WIDTH])
        with patch.object(player.search, "choose") as search:
            action = player.select_action(features, [1, 1, 0], (None, None), 1 / LIMIT)
            self.assertEqual(action, 0)
            search.assert_not_called()

    def test_training_and_reload(self):
        torch.manual_seed(1145)
        env, obs, info = self.reset()
        player = DQNAgent(batch_size=2, target_update_interval=1)
        bag = PieceBag()
        before = player.online_net.future[-1].weight.detach().clone()
        state = player.prepare_state(*readinfo(obs, info, "B"), bag.observe(obs, info))
        for _ in range(2):
            action = player.select_action(*state)
            obs, reward, _, _, info = env.step(action)
            nxt = player.prepare_state(*readinfo(obs, info, "B"), bag.observe(obs, info))
            self.assertAlmostEqual(state[0][action, 0], reward / WIDTH, places=5)
            player.remember(state, action, reward / WIDTH, nxt, False)
            np.testing.assert_array_equal(player.replay[-1].next_valid_mask, nxt[1])
            state = nxt
        self.assertTrue(np.isfinite(player.learn()))
        self.assertFalse(torch.equal(before, player.online_net.future[-1].weight))
        for p, q in zip(player.online_net.parameters(), player.target_net.parameters()):
            self.assertTrue(torch.equal(p, q))
        player.remember(state, 0, 0, None, True)
        self.assertFalse(player.replay[-1].next_valid_mask.any())
        with TemporaryDirectory() as folder:
            output = Path(folder) / "dqn.pt"
            player.save(output)
            with self.assertRaises(FileExistsError):
                player.save(output)
            loaded = DQNAgent.load(output)
        for p, q in zip(player.online_net.parameters(), loaded.online_net.parameters()):
            self.assertTrue(torch.equal(p, q))

    def test_double_dqn_target_uses_best_legal_online_action(self):
        player = DQNAgent(search_width=0, gamma=0.5, batch_size=1)
        features = board_features(np.zeros((3, 20, WIDTH), np.uint8), np.arange(3))
        state = (features, [1, 1, 0], None, 1.0)
        player.remember(state, 0, 1.0, state, False)
        prediction = torch.tensor([[0.0]], requires_grad=True)
        # 在线网络给无效动作最高分，合法动作中第 1 号优于第 0 号。
        scores = torch.tensor([[[2.0], [5.0], [99.0]]])
        with patch.object(player.online_net, "forward", side_effect=[prediction, scores]), \
                patch.object(player.target_net, "forward", return_value=torch.tensor([[4.0]])) as target:
            loss = player.learn()
        expected = player.replay[-1].next_inputs[[1]]
        np.testing.assert_array_equal(target.call_args.args[0].numpy(), expected)
        # 目标为 1 + 0.5 × 4 = 3，预测为 0 时 Smooth L1 损失为 2.5。
        self.assertAlmostEqual(loss, 2.5)

    def test_fixed_checkpoint_search_override(self):
        src = Path(__file__).resolve().parent
        self.assertEqual(SEARCH_MODEL.parent, src.parent / "checkpoints")
        self.assertEqual(BASE_MODEL.parent, src.parent / "checkpoints")
        player = DQNAgent.load(SEARCH_MODEL)
        base, path = load_player(search=False)
        self.assertEqual(path, SEARCH_MODEL)
        self.assertEqual(player.input_format, base.input_format)
        self.assertIsNone(base.search)
        self.assertEqual(player.search.width, 5)
        without, path = load_player(SEARCH_MODEL, False)
        self.assertEqual(path, SEARCH_MODEL)
        self.assertIsNone(without.search)
        for p, q in zip(player.online_net.parameters(), without.online_net.parameters()):
            self.assertTrue(torch.equal(p, q))
        self.assertEqual(load_player(BASE_MODEL, True)[0].search.width, 5)
        with self.assertRaises(ValueError):
            DQNAgent.load(src.parent / "checkpoints" / "task_b.pt")  # 团队原有的 PPO

    def test_summary_includes_top_out(self):
        # 第 300 块也可能触发出生失败，不能只按放置数判断。
        stats = summarize([{"score": 0, "pieces": LIMIT, "end_reason": "top_out"},
                           {"score": 24, "pieces": LIMIT, "end_reason": "piece_limit"}])
        self.assertEqual(stats["mean_score"], 12)
        self.assertAlmostEqual(stats["sample_std"], np.sqrt(288))
        self.assertEqual(stats["top_out_rate"], 0.5)

    def test_training_checkpoint_paths(self):
        from src.train_dqn import main

        folder = Path(__file__).resolve().parents[1] / "checkpoints"
        with TemporaryDirectory(dir=folder) as tmp, patch("src.train_dqn.train_B") as train:
            custom = Path(tmp) / "custom.pt"
            with patch("sys.argv", ["train_dqn", "--output", str(custom)]):
                main()
            self.assertEqual(train.call_args.kwargs["output"], custom)
            with patch("sys.argv", ["train_dqn"]):
                main()
            self.assertEqual(train.call_args.kwargs["output"].parent, folder)

    def test_training_options_and_best_snapshot(self):
        from src.train_dqn import main

        def episode(seed, player, **options):
            self.assertEqual((player.batch_size, player.replay.maxlen), (128, 50000))
            self.assertEqual(player.target_update_interval, 500)
            self.assertEqual(player.optimizer.param_groups[0]["lr"], 0.0003)
            if options.get("training"):
                index = (seed - 1145) // 91
                self.assertAlmostEqual(player.epsilon, 0.15 * (1 - index / 150))
                with torch.no_grad():
                    player.online_net.future[-1].bias.fill_(index)
                return dict(score=0, pieces=1, end_reason="top_out")
            return dict(score=12, pieces=300, end_reason="piece_limit")

        with TemporaryDirectory(dir=SEARCH_MODEL.parent) as tmp:
            output = Path(tmp) / "trial.pt"
            flags = ["train_dqn", "--episodes", "4", "--validate-every", "1", "--save-every", "2",
                     "--batch-size", "128", "--replay-capacity", "50000", "--target-update-interval",
                     "500", "--learning-rate", "0.0003", "--epsilon-decay", "150", "--output", str(output)]
            with patch("sys.argv", flags), patch("src.train_dqn.playgame", side_effect=episode), \
                    patch("builtins.print"):
                main()
            for path, rounds in [(output, 4), (output.with_suffix("") / "best_to_2.pt", 2)]:
                saved = torch.load(path, map_location="cpu", weights_only=True)
                self.assertEqual(saved["training"]["selected_episode"], 1)
                self.assertEqual(len(saved["training"]["history"]), rounds)
                self.assertEqual(DQNAgent.load(path).online_net.future[-1].bias.item(), 0.0)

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

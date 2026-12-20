"""Task B 的 Double DQN。复用团队 Agent 的经验回放与 Double DQN 更新。"""
from collections import deque
from copy import deepcopy
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn

from src.agent import Agent
from src.dqn_features import COLUMNS, LIMIT, WIDTH, board_features
from src.dqn_search import PlacementSearch


SRC_DIR = Path(__file__).resolve().parent
CHECKPOINTS = SRC_DIR.parent / "checkpoints"
SEARCH_MODEL = CHECKPOINTS / "task_b_dqn.pt"
BASE_MODEL = CHECKPOINTS / "task_b_dqn_base.pt"
INPUT_FORMAT = {
    "shape": (4 * WIDTH, len(COLUMNS) + 1), "candidate_features": COLUMNS,
    "transform": "sqrt_counts", "last_column": "remaining_piece_ratio",
    "preview": None, "dtype": "float32",
}


class DQNNet(nn.Module):
    """Q(s,a) = 已知的落块奖励 + 折扣后的未来回报。MLP 从随机参数学习后者。"""

    def __init__(self, hidden_size, gamma):
        super().__init__()
        self.gamma = gamma
        self.future = nn.Sequential(
            nn.Linear(len(COLUMNS), hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, inputs):
        reward = inputs[..., :1]
        future = self.future(inputs[..., 1:])
        # 剩余一块时，Q 恰好等于该步奖励。
        return reward + self.gamma * future.masked_fill(inputs[..., -1:] <= 1 / LIMIT, 0)


class DQNAgent(Agent):
    encode = staticmethod(board_features)
    search_class = PlacementSearch

    def __init__(self, *, search_width=5, hidden_size=64, learning_rate=1e-3,
                 gamma=0.98, epsilon=0.1, batch_size=64, replay_capacity=10_000,
                 target_update_interval=200, device="cpu"):
        self.search = self.search_class(search_width) if search_width else None
        self.input_format = INPUT_FORMAT
        self.hidden_size = hidden_size
        self.device = torch.device(device)
        self.gamma = gamma
        self.epsilon = epsilon
        self.batch_size = batch_size
        self.target_update_interval = target_update_interval
        self.learning_steps = 0
        self.replay = deque(maxlen=replay_capacity)
        self.online_net = DQNNet(hidden_size, gamma).to(self.device)
        self.target_net = deepcopy(self.online_net).eval().requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online_net.parameters(), lr=learning_rate)

    def prepare_state(self, candidates, mask, boards, remaining, seen):
        """回放保留全部合法动作。原始棋盘和袋记录只在当前决策时使用。"""
        features = np.zeros((len(mask), len(COLUMNS)), dtype=np.float32)
        valid = self._valid_mask(mask)
        features[valid] = self.encode(boards[valid], candidates[valid, 0])
        return features, mask, (boards, seen), remaining

    @staticmethod
    def build_input(features, context, remaining):
        """与 Agent.remember 的接口一致。回放时无需保存搜索用的 context。"""
        inputs = np.empty((len(features), len(COLUMNS) + 1), dtype=np.float32)
        inputs[:, :-1] = features
        inputs[:, -1] = remaining
        return inputs

    @torch.no_grad()
    def q_values(self, features, remaining):
        inputs = self.build_input(features, None, remaining)
        return self.online_net(torch.as_tensor(inputs, device=self.device))[:, 0].cpu().numpy()

    def select_action(self, features, mask, context, remaining, seen=None, explore=False):
        if seen is not None:
            # 同时支持团队的原始参数 readinfo(...) + seen 和训练循环的预处理状态。
            features, mask, context, remaining = self.prepare_state(
                features, mask, context, remaining, seen)
        valid = np.flatnonzero(self._valid_mask(mask))
        if explore and random.random() < self.epsilon:
            return int(random.choice(valid))

        q = self.q_values(features, remaining)
        left = round(remaining * LIMIT)
        if self.search is None or left <= 1:
            return int(valid[q[valid].argmax()])

        def next_q(landed, lines):
            return self.q_values(self.encode(landed, lines), (left - 1) / LIMIT)

        boards, history = context
        return self.search.choose(valid, q, features[:, 0], boards, history, self.gamma, next_q)

    def save(self, path, *, training=None, model_state=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as file:
            torch.save({
                "algorithm": "DoubleDQN", "task": "B", "version": 2,
                "hidden_size": self.hidden_size, "input_format": self.input_format,
                "search_width": self.search.width if self.search else 0, "gamma": self.gamma,
                "model_state_dict": self.online_net.state_dict() if model_state is None else model_state,
                "training": training,
            }, file)

    @classmethod
    def load(cls, path, *, device="cpu"):
        data = torch.load(path, map_location="cpu", weights_only=True)
        if (data.get("task") != "B" or data.get("algorithm") != "DoubleDQN"
                or data.get("version") != 2 or data.get("input_format") != INPUT_FORMAT):
            raise ValueError(f"Expected a Task B Double DQN v2 checkpoint: {path}")
        player = cls(search_width=data["search_width"], gamma=data["gamma"],
                     hidden_size=data["hidden_size"], device=device)
        player.online_net.load_state_dict(data["model_state_dict"])
        player.target_net.load_state_dict(player.online_net.state_dict())
        player.online_net.eval()
        return player

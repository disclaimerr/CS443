"""Task B Double DQN，沿用团队 Agent 的动作掩码、经验回放和学习步骤。"""
from collections import deque
from copy import copy, deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.agent import Agent
from src.dqn_features import (
    COLUMNS, PRIOR, SCALES, SEARCH_COLUMNS, SEARCH_PRIOR, SEARCH_SCALES, board_features,
)
from src.dqn_search import LOOKAHEAD, PlacementSearch


SRC_DIR = Path(__file__).resolve().parent
CHECKPOINTS = SRC_DIR / "checkpoints"
SEARCH_MODEL = CHECKPOINTS / "task_b_dqn.pt"
BASE_MODEL = CHECKPOINTS / "task_b_dqn_base.pt"


class DQNNet(nn.Module):
    """每个落点共享同一套线性估值和非线性残差，输出一个 Q 值。"""

    def __init__(self, hidden_size, prior, scales):
        super().__init__()
        size = len(scales) + 1
        self.linear = nn.Linear(size, 1)
        self.residual = nn.Sequential(
            nn.Linear(size, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )
        with torch.no_grad():
            self.linear.weight[0, :-1] = torch.tensor(prior) * torch.tensor(scales) / 4
            self.linear.weight[0, -1] = 0
            self.linear.bias.fill_(38)
            self.residual[-1].weight.zero_()
            self.residual[-1].bias.zero_()

    def forward(self, inputs):
        return self.linear(inputs) + self.residual(inputs)


class DQNAgent(Agent):
    def __init__(self, *, search_width=5, hidden_size=64, learning_rate=None,
                 gamma=0.98, epsilon=0.03, batch_size=64, replay_capacity=10_000,
                 target_update_interval=200, device="cpu"):
        # 团队 Agent 的构造器固定使用 A 的网络。这里为 B 初始化两套网络。
        self.search = PlacementSearch(search_width) if search_width else None
        columns = SEARCH_COLUMNS if self.search else COLUMNS
        scales = SEARCH_SCALES if self.search else SCALES
        prior = SEARCH_PRIOR if self.search else PRIOR
        self.input_format = {
            "shape": (48, len(columns) + 1), "candidate_features": columns,
            "scales": scales, "last_column": "remaining_piece_ratio",
            "preview": None, "dtype": "float32",
        }
        if self.search:
            self.input_format.update(search_width=search_width, lookahead=LOOKAHEAD, prior=prior)
        if learning_rate is None:
            learning_rate = 1e-4 if self.search else 5e-4
        self.hidden_size = hidden_size
        self.export_residual_scale = 1.0
        self.device = torch.device(device)
        self.gamma = gamma
        self.epsilon = epsilon
        self.batch_size = batch_size
        self.target_update_interval = target_update_interval
        self.learning_steps = 0
        self.replay = deque(maxlen=replay_capacity)
        self.online_net = DQNNet(hidden_size, prior, scales).to(self.device)
        self.target_net = deepcopy(self.online_net).eval().requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online_net.parameters(), lr=learning_rate)

    def prepare_state(self, a, b, c, d, seen):
        """将 readinfo 的四项和本袋记录转换为团队 Agent 使用的状态元组。"""
        if self.search:
            features, mask = self.search.prepare(a, b, c, d, seen)
        else:
            features = board_features(c, a[:, 0])
            features /= SCALES
            features[b == 0] = 0
            mask = b
        # B 无预览。第三项保留为空向量以兼容 Agent.remember。
        return features, mask, np.empty(0, dtype=np.float32), d

    def select_action(self, a, b, c, d, seen=None, explore=False):
        # 兼容团队 B 的五项调用。训练时直接传入已计算好的四项状态，避免重复搜索。
        if seen is not None:
            a, b, c, d = self.prepare_state(a, b, c, d, seen)
        return super().select_action(a, b, c, d, explore=explore)

    def build_input(self, features, preview, remaining):
        inputs = np.empty(self.input_format["shape"], dtype=np.float32)
        if len(preview) or features.shape != inputs[:, :-1].shape:
            raise ValueError("Expected a prepared Task B DQN state")
        inputs[:, :-1] = features
        inputs[:, -1] = remaining
        return inputs

    @torch.no_grad()
    def for_evaluation(self, scale):
        """仅缩放副本的残差输出层，验证后直接保存该副本。"""
        player = copy(self)
        player.online_net = deepcopy(self.online_net).eval()
        player.online_net.residual[-1].weight.mul_(scale)
        player.online_net.residual[-1].bias.mul_(scale)
        player.export_residual_scale *= scale
        return player

    def save(self, path, *, training=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # 不覆盖已有模型，尤其是团队的 task_b.pt 和训练断点。
        with path.open("xb") as file:
            torch.save({
                "algorithm": "DoubleDQN", "task": "B",
                "hidden_size": self.hidden_size, "input_format": self.input_format,
                "model_state_dict": self.online_net.state_dict(),
                "training": training, "export_residual_scale": self.export_residual_scale,
            }, file)

    @classmethod
    def load(cls, path, *, device="cpu"):
        data = torch.load(path, map_location="cpu", weights_only=True)
        config = data.get("input_format", {})
        if (data.get("task") != "B" or data.get("algorithm", "DoubleDQN") != "DoubleDQN"
                or config.get("shape") not in ((48, 17), (48, 21))):
            raise ValueError(f"Expected a Task B DQN checkpoint: {path}")
        player = cls(search_width=config.get("search_width", 0),
                     hidden_size=data["hidden_size"], device=device)
        if player.input_format != config:
            raise ValueError(f"Incompatible Task B DQN features: {path}")
        player.online_net.load_state_dict(data["model_state_dict"])
        player.target_net.load_state_dict(player.online_net.state_dict())
        player.export_residual_scale = data.get("export_residual_scale", 1.0)
        player.online_net.eval()
        return player

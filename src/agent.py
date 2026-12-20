# 用 Double DQN 学习俄罗斯方块的放置策略。模型为每个候选放法估算一个 Q 值。
import random
from collections import deque
from copy import deepcopy
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


# 每步固定有 40 个候选槽位，掩码 b 标出当前可以选择的位置。
# 每行输入由 4 项棋盘指标、16 个预览格子和 1 个剩余比例组成。
NUM_CANDIDATES = 40
NUM_FEATURES = 4
PREVIEW_SIZE = 16
INPUT_SIZE = NUM_FEATURES + PREVIEW_SIZE + 1

# 这份输入说明随模型保存，记录矩阵大小、列顺序和数据类型。
INPUT_FORMAT = {
    "shape": (NUM_CANDIDATES, INPUT_SIZE),
    "candidate_features": ("lines_cleared", "holes", "bumpiness", "total_height"),
    "preview": "16 row-major cells of the next 4x4 piece",
    "last_column": "remaining_piece_ratio",
    "dtype": "float32",
}


# 每条经历对应一次放置，记录放置前后的输入和掩码、已选下标、奖励和本局是否结束。
class _Transition(NamedTuple):
    inputs: np.ndarray
    valid_mask: np.ndarray
    action: int
    reward: float
    next_inputs: np.ndarray
    next_valid_mask: np.ndarray
    done: bool


class Agent:
    # 星号后的参数通过名称传入。gamma 决定后续收益的折扣，epsilon 决定开启探索时随机选的概率。
    # batch_size 是每批抽取的经历数，target_update_interval 按实际学习更新次数计。
    def __init__(
        self,
        *,
        hidden_size=64,
        learning_rate=1e-3,
        gamma=0.99,
        epsilon=0.10,
        batch_size=64,
        replay_capacity=10_000,
        target_update_interval=200,
        device="cpu",
    ):
        
        self.device = torch.device(device)
        self.hidden_size = hidden_size
        self.gamma = gamma
        self.epsilon = epsilon
        self.batch_size = batch_size
        self.target_update_interval = target_update_interval
        # 记录已完成的学习更新次数。经验池达到容量上限后，新经历会挤出最早的经历。
        self.learning_steps = 0
        self.replay = deque(maxlen=replay_capacity)

        # 40 个候选共享这套在线网络。每行的 21 个输入经过两个隐藏层后得到一个 Q 值。
        self.online_net = nn.Sequential(
            nn.Linear(INPUT_SIZE, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        ).to(self.device)

        # 复制在线网络得到独立的参考网络，并将其设为评估模式、冻结参数。
        # Adam 负责根据梯度更新在线网络的权重和偏置。
        self.target_net = deepcopy(self.online_net).eval().requires_grad_(False)
        self.optimizer = torch.optim.Adam(
            self.online_net.parameters(), lr=learning_rate
        )

    # 将 features.py 提供的 a、c、d 拼成 (40, 21) 的 float32 矩阵。
    @staticmethod
    def build_input(a, c, d):
        inputs = np.empty((NUM_CANDIDATES, INPUT_SIZE), dtype=np.float32)
        inputs[:, :NUM_FEATURES] = a
        inputs[:, NUM_FEATURES:-1] = c
        inputs[:, -1] = d
        return inputs

    # 将 b 转为布尔掩码，b[i] 等于 1 表示候选 i 可用。
    @staticmethod
    def _valid_mask(b):
        return np.asarray(b) == 1

    @torch.no_grad()
    def select_action(self, a, b, c, d, explore=False):
        # 提取当前有效候选的原始下标。
        valid_indices = np.flatnonzero(self._valid_mask(b))
        inputs = self.build_input(a, c, d)
        # 开启探索时，以 epsilon 的概率从有效候选中均匀随机选一个。
        if explore and random.random() < self.epsilon:
            return int(random.choice(valid_indices))

        inputs = torch.as_tensor(inputs, device=self.device)
        indices = torch.as_tensor(valid_indices, dtype=torch.long, device=self.device)
        # 模型输出 (40, 1)。取第 0 列得到 40 个分数，再从有效候选中找最高分。
        scores = self.online_net(inputs)[:, 0]
        best = scores[indices].argmax()
        # best 是筛选后的相对位置，用 indices 换回游戏需要的原始候选下标。
        return indices[best].item()

    # 保存一步经历供后续学习。输入矩阵和布尔掩码在这里重新生成，作为当时的数据副本。
    def remember(self, state, action, reward, next_state, done):
        a, b, c, d = state
        inputs = self.build_input(a, c, d)
        valid_mask = self._valid_mask(b)

        # 终止状态没有后续收益，用同形状的全零数组占位。
        if next_state is None:
            next_inputs = np.zeros_like(inputs)
            next_valid_mask = np.zeros_like(valid_mask)
        else:
            next_a, next_b, next_c, next_d = next_state
            next_inputs = self.build_input(next_a, next_c, next_d)
            next_valid_mask = self._valid_mask(next_b)

        self.replay.append(
            _Transition(
                inputs,
                valid_mask,
                action,
                reward,
                next_inputs,
                next_valid_mask,
                done,
            )
        )

    # 随机抽取一批经历做一次 Double DQN 更新。经历不足时返回 None。
    def learn(self):
        if len(self.replay) < self.batch_size:
            return None

        batch = random.sample(self.replay, self.batch_size)
        # 每条经历取当时实际选中的那一行，堆成 (批大小, 21) 后计算当前 Q 值。
        action_inputs = np.stack([step.inputs[step.action] for step in batch])
        action_inputs = torch.as_tensor(action_inputs, device=self.device)
        predicted_q = self.online_net(action_inputs)[:, 0]
        # 先用即时奖励作为每条经历的学习目标。
        targets = torch.tensor(
            [step.reward for step in batch],
            dtype=torch.float32,
            device=self.device,
        )

        # 在无梯度模式下为非终止状态计算折扣后的后续收益。
        with torch.no_grad():
            continuing = [
                i
                for i, step in enumerate(batch)
                if not step.done and step.next_valid_mask.any()
            ]
            if continuing:
                # 把这些经历的下一步候选和掩码堆成批次，便于一次给多条经历评分。
                next_inputs = torch.as_tensor(
                    np.stack([batch[i].next_inputs for i in continuing]),
                    device=self.device,
                )
                next_masks = torch.as_tensor(
                    np.stack([batch[i].next_valid_mask for i in continuing]),
                    device=self.device,
                )

                # Double DQN 的动作选择由在线网络完成。无效候选的分数设为负无穷，再逐行找最高分。
                next_scores = self.online_net(next_inputs)[..., 0]
                masked_scores = next_scores.masked_fill(~next_masks, -torch.inf)
                next_actions = masked_scores.argmax(dim=1)

                # 按每条经历选中的下标取候选行，用参考网络估值，并把折扣后的估值加到对应即时奖励上。
                rows = torch.arange(len(continuing), device=self.device)
                next_q = self.target_net(next_inputs[rows, next_actions])[:, 0]
                targets[continuing] += self.gamma * next_q

        # Smooth L1 衡量预测和目标的差距。先清除上次的梯度，再反向传播并更新在线网络。
        loss = F.smooth_l1_loss(predicted_q, targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()

        # 按学习更新次数定期将在线网络的参数整体复制给参考网络。
        self.learning_steps += 1
        if self.learning_steps % self.target_update_interval == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

        return loss.item()

    # 保存在线网络权重、隐藏层大小和输入格式。
    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "model_state_dict": self.online_net.state_dict(),
            "hidden_size": self.hidden_size,
            "input_format": INPUT_FORMAT,
        }

        torch.save(checkpoint, path)

    # 先把检查点读到 CPU，再按原隐藏层大小和指定设备新建 Agent。
    @classmethod
    def load(cls, path, *, device="cpu"):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)

        agent = cls(hidden_size=checkpoint["hidden_size"], device=device)
        # 恢复在线网络，并让参考网络从同一套权重开始。
        agent.online_net.load_state_dict(checkpoint["model_state_dict"])
        agent.target_net.load_state_dict(agent.online_net.state_dict())
        return agent
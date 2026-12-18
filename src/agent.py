import random
from collections import deque
from copy import deepcopy
from operator import index
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


NUM_CANDIDATES = 40
NUM_FEATURES = 4
PREVIEW_SIZE = 16
INPUT_SIZE = NUM_FEATURES + PREVIEW_SIZE + 1

INPUT_FORMAT = {
    "shape": (NUM_CANDIDATES, INPUT_SIZE),
    "candidate_features": ("lines_cleared", "holes", "bumpiness", "total_height"),
    "preview": "16 row-major cells of the next 4x4 piece",
    "last_column": "remaining_piece_ratio",
    "dtype": "float32",
}


class _Transition(NamedTuple):
    inputs: np.ndarray
    valid_mask: np.ndarray
    action: int
    reward: float
    next_inputs: np.ndarray
    next_valid_mask: np.ndarray
    done: bool


class Agent:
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
        self.learning_steps = 0
        self.replay = deque(maxlen=replay_capacity)

        self.online_net = nn.Sequential(
            nn.Linear(INPUT_SIZE, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        ).to(self.device)

        self.target_net = deepcopy(self.online_net).eval().requires_grad_(False)
        self.optimizer = torch.optim.Adam(
            self.online_net.parameters(), lr=learning_rate
        )

    @staticmethod
    def build_input(a, c, d):
        a = np.asarray(a, dtype=np.float32)
        c = np.asarray(c, dtype=np.float32)

        inputs = np.empty((NUM_CANDIDATES, INPUT_SIZE), dtype=np.float32)
        inputs[:, :NUM_FEATURES] = a
        inputs[:, NUM_FEATURES:-1] = c
        inputs[:, -1] = float(d)
        return inputs

    @staticmethod
    def _valid_mask(b):
        mask = np.asarray(b) == 1
        return mask

    @torch.no_grad()
    def select_action(self, a, b, c, d, explore=False):
        valid_indices = np.flatnonzero(self._valid_mask(b))
        inputs = self.build_input(a, c, d)
        if explore and random.random() < self.epsilon:
            return int(random.choice(valid_indices))

        inputs = torch.as_tensor(inputs, device=self.device)
        indices = torch.as_tensor(valid_indices, dtype=torch.long, device=self.device)
        scores = self.online_net(inputs)[:, 0]
        best = scores[indices].argmax()
        return int(indices[best].item())

    def remember(self, state, action, reward, next_state, done):
        a, b, c, d = state
        inputs = self.build_input(a, c, d)
        valid_mask = self._valid_mask(b)

        action = index(action)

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
                float(reward),
                next_inputs,
                next_valid_mask,
                bool(done),
            )
        )

    def learn(self):
        if len(self.replay) < self.batch_size:
            return None

        batch = random.sample(self.replay, self.batch_size)
        action_inputs = np.stack([step.inputs[step.action] for step in batch])
        action_inputs = torch.as_tensor(action_inputs, device=self.device)
        predicted_q = self.online_net(action_inputs)[:, 0]
        targets = torch.tensor(
            [step.reward for step in batch],
            dtype=torch.float32,
            device=self.device,
        )

        with torch.no_grad():
            continuing = [
                i
                for i, step in enumerate(batch)
                if not step.done and step.next_valid_mask.any()
            ]
            if continuing:
                next_inputs = torch.as_tensor(
                    np.stack([batch[i].next_inputs for i in continuing]),
                    device=self.device,
                )
                next_masks = torch.as_tensor(
                    np.stack([batch[i].next_valid_mask for i in continuing]),
                    device=self.device,
                )

                next_scores = self.online_net(next_inputs)[..., 0]
                masked_scores = next_scores.masked_fill(~next_masks, -torch.inf)
                next_actions = masked_scores.argmax(dim=1)

                rows = torch.arange(len(continuing), device=self.device)
                next_q = self.target_net(next_inputs[rows, next_actions])[:, 0]
                targets[continuing] += self.gamma * next_q

        loss = F.smooth_l1_loss(predicted_q, targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()

        self.learning_steps += 1
        if self.learning_steps % self.target_update_interval == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

        return float(loss.item())

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "model_state_dict": self.online_net.state_dict(),
            "hidden_size": int(self.hidden_size),
            "input_format": INPUT_FORMAT,
        }

        with NamedTemporaryFile(dir=path.parent, delete=False) as file:
            temporary_path = Path(file.name)

        try:
            torch.save(checkpoint, temporary_path)
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)

    @classmethod
    def load(cls, path, *, device="cpu"):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)

        agent = cls(hidden_size=checkpoint["hidden_size"], device=device)
        agent.online_net.load_state_dict(checkpoint["model_state_dict"])
        agent.target_net.load_state_dict(agent.online_net.state_dict())
        return agent
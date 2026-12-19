import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.distributions import Categorical
from pathlib import Path
from tempfile import NamedTemporaryFile

from src.features import placement_features
def gae(rewards, values, gamma=0.995, lam=0.95):

    n = len(rewards)

    advantages = np.zeros(n, dtype=np.float32)

    next_value = 0
    next_advantage = 0

    for i in range(n - 1, -1, -1):

        delta = rewards[i] + gamma * next_value - values[i]

        advantage = delta + gamma * lam * next_advantage

        advantages[i] = advantage

        next_value = values[i]
        next_advantage = advantage

    return advantages

class PPOAgent(nn.Module):

    def __init__(self):
        super().__init__()
        scale = [1] * 38
        scale[:11] = [1, 3, 10, 20, 120, 40, 6, 16, 60, 30, 10]
        scale[16:28] = [20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20, 20]

        self.register_buffer("scale", torch.tensor(scale, dtype=torch.float32))

        self.actor = nn.Sequential(
            nn.Linear(38, 64),
            nn.LeakyReLU(0.01),
            nn.Linear(64, 1)
        )

        self.critic = nn.Sequential(
            nn.Linear(38, 64),
            nn.LeakyReLU(0.01),
            nn.Linear(64, 1)
        )

    def forward(self, x, mask):

        x = x / self.scale

        logits = self.actor(x)
        logits = logits.squeeze(-1)


        logits = logits.masked_fill(mask==False, -torch.inf)

        valid = mask.unsqueeze(-1)
        features = x.masked_fill(valid==False, 0)

        total = features.sum(dim=-2)
        count = valid.sum(dim=-2)
        average = total / count.clamp_min(1)

        value = self.critic(average)
        value = value.squeeze(-1)

        return logits, value
    def make_optimizer(self, lr=0.001):

        optimizer = torch.optim.Adam([
            {"params": self.actor.parameters(), "lr": lr},
            {"params": self.critic.parameters(), "lr": lr * 2}
        ])

        return optimizer
    @torch.no_grad()
    def act(self, inputs, mask, explore):

        device = self.scale.device

        x = torch.as_tensor(inputs, dtype=torch.float32, device=device)
        mask = torch.as_tensor(mask, dtype=torch.bool, device=device)

        logits, value = self.forward(x, mask)
        if explore == False:
            action = logits.argmax()
            return action.item(), None, None
        policy = Categorical(logits=logits)
        action = policy.sample()
        log_prob = policy.log_prob(action)
        return action.item(), log_prob.item(), value.item()
    
    def select_action(self, a, b, c, d, bag, explore=False,):

        x, mask = placement_features(a, b, c, d, bag)

        action, _, _ = self.act(x, mask, explore)

        return action
    def learn(self, episodes, optimizer, epochs=8, batch_size=128):

        device = self.scale.device

        # 将多局游戏的数据分别取出来
        inputs, masks, actions, old_logp, advantages, returns = zip(*episodes)

        # 将多局游戏的数据合并
        inputs = np.concatenate(inputs)
        masks = np.concatenate(masks)
        actions = np.concatenate(actions)
        old_logp = np.concatenate(old_logp)
        advantages = np.concatenate(advantages)
        returns = np.concatenate(returns)

        # 转换成tensor
        x = torch.as_tensor(inputs, dtype=torch.float32, device=device)
        mask = torch.as_tensor(masks, dtype=torch.bool, device=device)
        actions = torch.as_tensor(actions, dtype=torch.long, device=device)
        old_logp = torch.as_tensor(old_logp, dtype=torch.float32, device=device)
        advantages = torch.as_tensor(advantages, dtype=torch.float32, device=device)
        returns = torch.as_tensor(returns, dtype=torch.float32, device=device)
        use_search = mask.ndim == 3

        if use_search:

            from src.search import tree_log_prob

            rows = torch.zeros(mask.shape, dtype=torch.long,
                               device=device)

            rows[mask] = torch.arange(len(x), device=device)
        mean = advantages.mean()
        std = advantages.std(unbiased=False)

        advantages = (advantages - mean) / (std + 1e-8)


        losses = []

        n = len(actions)
        # 8 epoches, can be changed here
        for epoch in range(epochs):
            indices = torch.randperm(n)
            indices = indices.to(device)
            for i in range(0, n, batch_size):
                index = indices[i:i + batch_size]
                               
                if use_search:

                    batch_x = x[rows[index]]

                    logits, values = self.forward(batch_x, mask[index])

                    draws = actions[index]

                    new_logp = tree_log_prob(logits, draws)

                    value = values[:, 0]

                    policy = Categorical(logits=logits[:, 0])

                else:

                    logits, value = self.forward(x[index], mask[index])

                    policy = Categorical(logits=logits)

                    new_logp = policy.log_prob(actions[index])

                diff = new_logp - old_logp[index]

                ratio = torch.exp(diff.clamp(-60, 60))

                clipped_ratio = torch.clamp(ratio, 0.8, 1.2)

                surr1 = ratio * advantages[index]
                surr2 = clipped_ratio * advantages[index]

                actor_loss = -torch.minimum(surr1, surr2).mean()
                
                critic_loss = F.mse_loss(value, returns[index])

                
                entropy = policy.entropy().mean()
                loss = actor_loss + 0.5 * critic_loss - 0.02 * entropy
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), 0.5,
                                         error_if_nonfinite=True)
                optimizer.step()
                losses.append(loss.detach())
        return torch.stack(losses).mean().item()
    def save(self, path, **metadata):

        path = Path(path)

        # 如果文件夹不存在就创建
        path.parent.mkdir(parents=True, exist_ok=True)

        # 保存模型参数和训练信息
        checkpoint = {
            "algorithm": "PPO",
            "task": "B",
            "network": "leaky_relu",
            "hidden_size": 64,
            "feature_set": "bag",
            "model_state_dict": self.state_dict(),
            "metadata": metadata
        }

        # 先保存到临时文件，防止训练中断损坏原来的模型
        with NamedTemporaryFile(dir=path.parent, delete=False) as file:
            temp = Path(file.name)

        try:
            torch.save(checkpoint, temp)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    @classmethod
    def load(cls, path):

        checkpoint = torch.load(path, map_location="cpu",
                                weights_only=True)

        player = cls()
        player.load_state_dict(checkpoint["model_state_dict"])
        player.eval()

        return player
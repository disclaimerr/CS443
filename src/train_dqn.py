"""单独训练 Task B Double DQN。运行 python -m src.train_dqn --task B。"""
import argparse
from copy import deepcopy
from pathlib import Path
import random

import numpy as np
import torch

from src.dqn_agent import CHECKPOINTS, DQNAgent
from src.evaluate_dqn import playgame, seed_number, summarize


def train_B(*, seed, episodes, search_width, learning_rate, validate_every,
            validation_seeds, output, batch_size=64, replay_capacity=10_000,
            target_update_interval=200, epsilon_decay=None, fast=False, save_every=None):
    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    agent_class, env_factory = DQNAgent, None
    if fast:
        from src.dqn_training_fast import FastAgent, TrainingEnv
        agent_class, env_factory = FastAgent, TrainingEnv
    player = agent_class(search_width=search_width, learning_rate=learning_rate,
                         batch_size=batch_size, replay_capacity=replay_capacity,
                         target_update_interval=target_update_interval)
    decay = epsilon_decay if epsilon_decay is not None else 0.75 * episodes
    config = dict(seed=seed, episodes=episodes, search_width=search_width,
                  learning_rate=learning_rate, batch_size=batch_size,
                  replay_capacity=replay_capacity, target_update_interval=target_update_interval,
                  epsilon_decay=decay, validate_every=validate_every,
                  validation_seeds=validation_seeds, fast=fast)
    print(f"Task B Double DQN | {config}", flush=True)

    best_rank = None
    history = []
    for index in range(episodes):
        episode = index + 1
        player.epsilon = max(0.01, 0.15 * (1 - index / decay))
        game_seed = seed + 91 * index
        result = playgame(game_seed, player, training=True, env_factory=env_factory)
        print(f"episode={episode} seed={game_seed} score={result['score']} "
              f"pieces={result['pieces']} end={result['end_reason']} "
              f"epsilon={player.epsilon:.4f} updates={player.learning_steps}", flush=True)

        if episode % validate_every and episode != episodes:
            continue
        # 固定验证种子，关闭探索。优先减少爆顶，其次提高平均官方得分。
        player.online_net.eval()
        stats = summarize([playgame(s, player, env_factory=env_factory) for s in validation_seeds])
        player.online_net.train()
        history.append({"episode": episode, "updates": player.learning_steps, **stats})
        rank = (-stats["top_outs"], stats["mean_score"])
        improved = best_rank is None or rank > best_rank
        if improved:
            best_rank = rank
            best = deepcopy(player.online_net.state_dict())
            metadata = dict(config, selected_episode=episode, updates=player.learning_steps,
                            validation=stats)
        if save_every and episode < episodes and episode % save_every == 0:
            # 保存截至该轮验证选出的模型，不改变正在训练的在线网络。
            player.save(output.parent / output.stem / f"best_to_{episode}.pt",
                        training=dict(metadata, episodes=episode, history=history),
                        model_state=best)
        print(f"validation mean={stats['mean_score']:.2f} "
              f"top_out={stats['top_out_rate']:.1%} improved={improved}", flush=True)

    player.online_net.load_state_dict(best)
    metadata["history"] = history
    player.save(output, training=metadata)
    print(f"Selected episode {metadata['selected_episode']} | {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["B"], default="B")
    parser.add_argument("--seed", type=seed_number, default=1145)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--replay-capacity", type=int, default=10_000)
    parser.add_argument("--target-update-interval", type=int, default=200)
    parser.add_argument("--epsilon-decay", type=int, help="探索率线性衰减周期，默认总局数的 75%%")
    parser.add_argument("--fast", action="store_true", help="可选的训练加速，需安装 Numba")
    parser.add_argument("--save-every", type=int, help="每隔指定局数另存截至该轮的最佳模型")
    parser.add_argument("--validate-every", type=int, default=20)
    parser.add_argument("--validation-seeds", nargs="+", type=seed_number,
                        default=list(range(10001, 10013)))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--search", dest="search_width", action="store_const", const=5)
    mode.add_argument("--no-search", dest="search_width", action="store_const", const=0)
    mode.add_argument("--search-width", type=int, help="默认保留 5 个落点，0 关闭搜索")
    parser.set_defaults(search_width=5)
    parser.add_argument("--output", type=Path, help="例如 checkpoints/my_b_dqn.pt")
    args = parser.parse_args()

    if args.episodes < 1 or args.validate_every < 1:
        parser.error("训练局数和验证间隔必须为正")
    if args.save_every is not None and (args.save_every < 1 or args.save_every % args.validate_every):
        parser.error("保存间隔须为验证间隔的正整数倍")
    if not 1 <= args.batch_size <= args.replay_capacity:
        parser.error("批量必须为正且不能超过经验池容量")
    if args.target_update_interval < 1 or (args.epsilon_decay is not None and args.epsilon_decay < 1):
        parser.error("目标网络更新间隔和探索率衰减周期必须为正")
    if not 0 <= args.search_width <= 48:
        parser.error("搜索宽度范围为 0 至 48")
    if not 0 < args.learning_rate < float("inf"):
        parser.error("学习率必须为有限正数")
    training_seeds = range(args.seed, args.seed + 91 * args.episodes, 91)
    if training_seeds[-1] >= 2**32:
        parser.error("训练种子超出范围")
    if (len(set(args.validation_seeds)) != len(args.validation_seeds)
            or any(s in training_seeds for s in args.validation_seeds)):
        parser.error("验证种子必须互不重复，并与训练种子分离")
    if args.output is None:
        name = "task_b_dqn_trained" if args.search_width else "task_b_dqn_base_trained"
        args.output = CHECKPOINTS / f"{name}.pt"
        suffix = 2
        while args.output.exists():
            args.output = CHECKPOINTS / f"{name}_{suffix}.pt"
            suffix += 1
    else:
        args.output = args.output.resolve()
        if not args.output.is_relative_to(CHECKPOINTS):
            parser.error("请指定项目根目录 checkpoints/ 下的模型路径")
    if args.output.suffix.lower() != ".pt" or args.output.exists():
        parser.error("为避免覆盖已有权重，请使用新的 .pt 文件路径")
    train_B(seed=args.seed, episodes=args.episodes, search_width=args.search_width,
            learning_rate=args.learning_rate, validate_every=args.validate_every,
            validation_seeds=args.validation_seeds, output=args.output,
            batch_size=args.batch_size, replay_capacity=args.replay_capacity,
            target_update_interval=args.target_update_interval,
            epsilon_decay=args.epsilon_decay, fast=args.fast, save_every=args.save_every)


if __name__ == "__main__":
    main()

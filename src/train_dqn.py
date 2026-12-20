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
            validation_seeds, output):
    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    player = DQNAgent(search_width=search_width, learning_rate=learning_rate)
    print(f"Task B Double DQN | search_width={search_width} learning_rate={learning_rate}")

    best_rank = None
    history = []
    for index in range(episodes):
        episode = index + 1
        player.epsilon = max(0.01, 0.15 * (1 - index / (0.75 * episodes)))
        game_seed = seed + 91 * index
        result = playgame(game_seed, player, training=True)
        print(f"episode={episode} seed={game_seed} score={result['score']} "
              f"pieces={result['pieces']} end={result['end_reason']} "
              f"epsilon={player.epsilon:.4f} updates={player.learning_steps}", flush=True)

        if episode % validate_every and episode != episodes:
            continue
        # 固定验证种子，关闭探索。优先减少爆顶，其次提高平均官方得分。
        player.online_net.eval()
        stats = summarize([playgame(s, player) for s in validation_seeds])
        player.online_net.train()
        history.append({"episode": episode, "updates": player.learning_steps, **stats})
        rank = (-stats["top_outs"], stats["mean_score"])
        improved = best_rank is None or rank > best_rank
        if improved:
            best_rank = rank
            best = deepcopy(player.online_net.state_dict())
            metadata = {
                "seed": seed, "episodes": episodes, "selected_episode": episode,
                "updates": player.learning_steps, "validation_seeds": validation_seeds,
                "validate_every": validate_every, "search_width": search_width,
                "learning_rate": learning_rate, "validation": stats,
            }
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
            validation_seeds=args.validation_seeds, output=args.output)


if __name__ == "__main__":
    main()

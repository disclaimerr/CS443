"""团队运行入口。Task A 沿用原策略，Task B 默认用 Double DQN，可切换到 PPO。"""
import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=str.upper, choices=("A", "B"), default="A")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--algo", "--algorithm", type=str.lower, choices=("dqn", "ppo"),
                        default="dqn", help="Task B 默认 dqn，使用 ppo 可运行团队原方案")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--search", dest="search", action="store_true", help="启用搜索（默认）")
    mode.add_argument("--no-search", "--nosearch", dest="search", action="store_false")
    mode.add_argument("--checkpoint", type=Path, help="Task B DQN 自定义权重，自带搜索配置")
    parser.set_defaults(search=True)
    args = parser.parse_args(argv)
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be in [0, 2**32)")
    if args.task == "A" and args.algo == "ppo":
        parser.error("PPO 仅支持 Task B")
    if args.checkpoint is not None and (args.task != "B" or args.algo != "dqn"):
        parser.error("--checkpoint 仅适用于 Task B DQN")
    return args


def play_dqn(args):
    """复用 DQN 的评估流程，搜索宽度和输入格式由权重决定。"""
    import torch
    from src.dqn_agent import BASE_MODEL, SEARCH_MODEL, DQNAgent
    from src.evaluate_dqn import playgame

    torch.set_num_threads(1)
    path = args.checkpoint or (SEARCH_MODEL if args.search else BASE_MODEL)
    player = DQNAgent.load(path)
    viewer = None
    if args.render:
        from src.dqn_playback import Playback
        viewer = Playback
    return playgame(args.seed, player, viewer_class=viewer)


def play_team(args):
    """保留团队的 Task A 和 Task B PPO 选点、搜索及回放逻辑。"""
    import numpy as np
    from src.agent import Agent
    from src.features import PieceBag, readinfo
    from src.ppo_agent import PPOAgent
    from src.search import search, search_b
    from tetris_gymnasium.course import make_env

    models = ROOT / "checkpoints"
    if args.task == "A":
        player = Agent.load(models / "task_a.pt")
        seen_a = []
    else:
        path = models / "task_b_expected.pt"
        if not args.search or not path.is_file():
            path = models / "task_b.pt"
        player = PPOAgent.load(path)
        bag = PieceBag()
        rng = np.random.default_rng([args.seed, 42021])

    env = make_env(args.task, action_mode="placements")
    window = None
    try:
        obs, info = env.reset(seed=args.seed)
        if args.render:
            import pygame as pg
            from tetris_gymnasium.desktop.app import App
            window = App(args.task, args.seed)
            window.env.close()
            window.env, window.obs, window.info = env, obs, info
            window.draw()

        while True:
            if args.task == "A":
                if args.search:
                    action = search(player, obs, info, seen_a)
                else:
                    action = player.select_action(*readinfo(obs, info, "A"), explore=False)
            else:
                seen = bag.observe(obs, info)
                if args.search:
                    action = search_b(player, obs, info, seen, rng)
                else:
                    action = player.select_action(*readinfo(obs, info, "B"), seen, explore=False)

            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            if window is not None:
                window.obs, window.info, window.done = obs, info, done
                window.draw()
                pg.time.wait(100)
            if done:
                return info
    finally:
        env.close()
        if window is not None:
            pg.time.wait(1000)
            pg.quit()


def main(argv=None):
    args = parse_args(argv)
    if args.task == "B" and args.algo == "dqn":
        result = play_dqn(args)
    else:
        result = play_team(args)
    print("本局官方得分：", result["score"])


if __name__ == "__main__":
    main()


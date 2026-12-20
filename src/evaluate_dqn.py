"""Task B DQN 单局流程与多种子评估。运行 python -m src.evaluate_dqn。"""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import torch

from src.dqn_agent import BASE_MODEL, SEARCH_MODEL, SRC_DIR, DQNAgent
from src.dqn_features import WIDTH
from src.dqn_search import PlacementSearch
from src.features import PieceBag, readinfo
from tetris_gymnasium.course import make_env


def playgame(seed, player, *, training=False, viewer_class=None, env_factory=None):
    """训练、评估和回放共用。每次只向真实环境提交一个合法动作。"""
    env = make_env("B", action_mode="placements") if env_factory is None else env_factory()
    bag = PieceBag()
    viewer = None

    def read_state(obs, info):
        seen = bag.observe(obs, info)
        return player.prepare_state(*readinfo(obs, info, "B"), seen)

    try:
        obs, info = env.reset(seed=seed)
        if viewer_class:
            viewer = viewer_class("B", seed, env, obs, info)
        state = read_state(obs, info)
        while True:
            action = player.select_action(*state, explore=training)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            next_state = None if done else read_state(obs, info)
            if training:
                # 搜索影响采样策略。回放只存真实转移和完整合法掩码。
                player.remember(state, action, reward / WIDTH, next_state, done)
                player.learn()
            if viewer is not None:
                viewer.show(obs, info, done)
            if done:
                if info["end_reason"] not in ("top_out", "piece_limit"):
                    raise RuntimeError(f"Incomplete episode: {info['end_reason']}")
                return {key: info[key] for key in ("score", "lines", "pieces", "end_reason")}
            state = next_state
    finally:
        env.close()
        if viewer is not None:
            viewer.close()


def summarize(results):
    scores = [row["score"] for row in results]
    top_outs = sum(row["end_reason"] == "top_out" for row in results)
    return {
        "episodes": len(scores), "mean_score": mean(scores),
        "sample_std": stdev(scores) if len(scores) > 1 else None,
        "top_outs": top_outs, "top_out_rate": top_outs / len(scores),
    }


def add_model_options(parser):
    parser.add_argument("--task", choices=["B"], default="B")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--search", dest="search", action="store_true")
    mode.add_argument("--no-search", dest="search", action="store_false")
    parser.add_argument("--checkpoint", type=Path, help="固定模型，可用搜索开关覆盖推理配置")
    parser.set_defaults(search=None)


def load_player(checkpoint=None, search=None):
    """未指定文件时沿用两套训练模式，指定后可固定网络只切换推理搜索。"""
    path = checkpoint or (BASE_MODEL if search is False else SEARCH_MODEL)
    player = DQNAgent.load(path)
    if search is False:
        player.search = None
    elif search is True and player.search is None:
        player.search = PlacementSearch()
    return player, path


def seed_number(value):
    seed = int(value)
    if not 0 <= seed < 2**32:
        raise argparse.ArgumentTypeError("seed must be in [0, 2**32)")
    return seed


def output_path(value):
    """评估报告仍保存在 src 内，模型单独存放在项目根目录的 checkpoints 下。"""
    path = Path(value).resolve()
    if not path.is_relative_to(SRC_DIR):
        raise argparse.ArgumentTypeError("请指定 src/ 下的输出路径")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_options(parser)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--seed", type=seed_number)
    group.add_argument("--seeds", nargs="+", type=seed_number, default=[1, 2, 3, 4, 5])
    parser.add_argument("--json", type=output_path, help="例如 src/results/dqn_test.json")
    args = parser.parse_args()
    seeds = args.seeds if args.seed is None else [args.seed]
    if len(seeds) != len(set(seeds)):
        parser.error("评估种子不能重复")
    if args.json and (args.json.suffix.lower() != ".json" or args.json.exists()):
        parser.error("请指定新的 .json 文件")

    torch.set_num_threads(1)
    player, path = load_player(args.checkpoint, args.search)
    width = player.search.width if player.search else 0
    print(f"Task B Double DQN | {path.name} | search_width={width}")
    results = []
    for seed in seeds:
        row = playgame(seed, player)
        results.append({"seed": seed, **row})
        print(f"seed={seed} score={row['score']} lines={row['lines']} "
              f"pieces={row['pieces']} end={row['end_reason']}", flush=True)
    stats = summarize(results)
    std = stats["sample_std"]
    deviation = f"{std:.2f}" if std is not None else "n/a"
    print(f"episodes={len(seeds)} mean={stats['mean_score']:.2f} "
          f"sample_std={deviation} top_out_rate={stats['top_out_rate']:.2%}")
    if args.json:
        report = {"task": "B", "algorithm": "DoubleDQN", "checkpoint": path.name,
                  "search_width": width, "seeds": seeds, "summary": stats, "results": results}
        args.json.parent.mkdir(parents=True, exist_ok=True)
        with args.json.open("x", encoding="utf8") as file:
            json.dump(report, file, indent=2)


if __name__ == "__main__":
    main()

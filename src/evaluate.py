#这个是用来评估模型到底怎么样的，后面那个main函数会运行固定的种子来看这个模型到底怎么样，你可以改变种子看不同的怎么样子

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from tetris_gymnasium.course import make_env
from src.features import readinfo, PieceBag
from src.agent import Agent
from src.ppo_agent import PPOAgent
from src.search import search, search_b


def b_model_path(use_search):

    path="checkpoints/task_b_expected.pt"

    if use_search:

        if Path(path).is_file():
            return path

        print("还没有搜索版模型，使用原版模型进行搜索")

    return "checkpoints/task_b.pt"


@torch.inference_mode()
def playgame(seed, player, task="A", use_search=True):

    env=make_env(task, action_mode="placements")

    gamedata, info=env.reset(seed=seed)

    if task=="A":
        seen_a=[]

    if task=="B":
        bag=PieceBag()
        rng=np.random.default_rng([seed, 42021])

    while True:

        a,b,c,d=readinfo(gamedata, info, task)

        if task=="A":

            if use_search:
                do=search(player, gamedata, info, seen_a)
            else:
                do=player.select_action(a,b,c,d,explore=False)

        if task=="B":

            seen=bag.observe(gamedata, info)

            if use_search:
                do=search_b(player, gamedata, info, seen, rng)
            else:
                do=player.select_action(a,b,c,d,seen,explore=False)

        gamedata, reward, final, uptotop, info=env.step(do)

        if final or uptotop:
            break

    env.close()

    return info


# Windows 下每个子进程启动时接收一次模型，之后只需分配种子。
def init_worker(player, task, use_search):
    global worker_player, worker_task, worker_search
    torch.set_num_threads(1)
    worker_player = player
    worker_task = task
    worker_search = use_search


def play_seed(seed):
    return playgame(seed, worker_player, worker_task, worker_search)


def evaluate_games(seeds, player, task, use_search):
    # 只测一局时直接运行，省去启动子进程的时间。
    if len(seeds) == 1:
        yield playgame(seeds[0], player, task, use_search)
        return

    workers = min(16, len(seeds))
    print(f"Evaluating {len(seeds)} games with {workers} workers...", flush=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=init_worker,
                             initargs=(player, task, use_search)) as pool:
        # map 按种子顺序返回结果，统计和输出都留给主进程。
        yield from pool.map(play_seed, seeds)


if __name__ == "__main__":

    task="A"
    use_search=True

    seeds=[i for i in range(1,200)]

    for i in range(len(sys.argv)):

        if sys.argv[i]=="--task":
            task=sys.argv[i+1]

        if sys.argv[i]=="--seed":
            seeds=[int(sys.argv[i+1])]

        if sys.argv[i]=="--search":
            use_search=True

        if sys.argv[i] in ("--nosearch", "--no-search"):
            use_search=False

    # 加载对应的模型
    if task=="A":

        model="checkpoints/task_a.pt"
        player=Agent.load(model)

    elif task=="B":

        model=b_model_path(use_search)
        player=PPOAgent.load(model)

    else:
        print("请输入正确的任务名称")
        sys.exit()

    results=[]

    print("测试模型：", model)

    games=evaluate_games(seeds, player, task, use_search)
    for i, result in enumerate(games):

        seed=seeds[i]
        result["seed"]=seed

        results.append(result)

        print(f"[{i+1}/{len(seeds)}] Seed: {seed}")
        print("官方最终得分：", result["score"])
        print("总消行数：", result["lines"])
        print("总放置块数：", result["pieces"])
        print("结束原因：", result["end_reason"], flush=True)

    print("测试局数：", len(results))

    total=0              #计算平均分

    for i in results:
        total = total + i["score"]
    average = total / len(results)
    print("平均官方得分：", average)


    topboom=0  #计算爆顶率

    for i in results:
        if i["end_reason"] == "top_out":
            topboom = topboom + 1
    topnum = topboom / len(results)

    print("爆顶率：", topnum * 100, "%")



    xigama=0  #计算标准差/
    for i in results:
        aa = i["score"] - average
        xigama = xigama + aa * aa
    xigama = (xigama / len(results)) ** 0.5
    print("官方分数（均值 ± 样本标准差）：", average, "±", xigama)



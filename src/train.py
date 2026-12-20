#这个程序是来训练ai的，你也可以在自己的文件里面训练这个ai，每次运行都会产生一个不同的ai，练1000次已经可以了，当然也可以继续练习，会变得更好

import sys
import random
import torch
import numpy as np

from copy import deepcopy
from pathlib import Path
from functools import partial
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_EXCEPTION
from multiprocessing import Array
from time import monotonic

from tetris_gymnasium.course import make_env
from src.features import readinfo, PieceBag, placement_features, buried_depth
from src.agent import Agent
from src.ppo_agent import PPOAgent, gae
from src.search import search_b
def train_A(seed=1145):
    robot = Agent()   #从agent导入模型

    env =make_env("A", action_mode="placements")

    lunhui=15000    #这个是训练次数，反正我这里写了1000次，你随意
    for i in range(lunhui):
                # 根据训练局数调整探索率
        if i<2000:
            robot.epsilon=0.10
        elif i<4000:
            robot.epsilon=0.05
        elif i<7000:
            robot.epsilon=0.03
        elif i<10000:
            robot.epsilon=0.02
        else:
            robot.epsilon=0.01


        # 根据训练局数调整学习率
        if i<2000:
            lr=0.001
        elif i<4000:
            lr=0.0005
        elif i<8000:
            lr=0.0003
        else:
            lr=0.0001
        for group in robot.optimizer.param_groups:
            group["lr"] = lr
        gamedata, info =env.reset(seed=seed+91*i)    #每一把seed随机，这个也是你随意写的

        a, b, c, d =readinfo(gamedata, info)

        while True:

            do =robot.select_action(a, b, c, d, explore=True)   #true的话就是会有随机的探索，你也可以试试false，不过我没有试过



            now=[a, b, c, d]
            gamedata, reward, final, uptotop, info =env.step(do)
            a, b, c, d =readinfo(gamedata, info)     #每一步跟新位置
            next =[a, b, c, d]

            over=final or uptotop
            robot.remember(now, do, reward, next, over)
            loss=robot.learn()
            #print("第", i + 1, "局")
            #print("官方得分：", info["score"])
            #print("已经放下的方块数：", info["pieces"])
            #print("已经记录的经验条数：", len(robot.replay))
            #print("学习更新次数：", robot.learning_steps)
            #print("本次学习误差：", loss)


            if over:
                break
        print("第", i + 1, "局")
        print("官方得分：", info["score"])
        print("已经放下的方块数：", info["pieces"])

    robot.save("checkpoints/task_a.pt")  #这个是存放模型的位置

# 每个进程只写自己那一局放了多少块，进度条由主进程统一打印
search_pieces = None

def init_worker(progress):
    global search_pieces
    search_pieces = progress
    torch.set_num_threads(1)


def search_results(pool, play, start, end, progress):
    jobs = [pool.submit(play, i) for i in range(start, end)]
    begin = monotonic()
    terminal = sys.stdout.isatty()

    while True:
        done, pending = wait(jobs, timeout=2 if terminal else 15,
                             return_when=FIRST_EXCEPTION)

        for job in done:
            if job.exception() is not None:
                job.result()  # 子进程报错时直接显示异常

        # 每局最多 300 块，提前爆顶也算完成一局
        pieces = sum(300 if job in done else progress[start+j]
                     for j, job in enumerate(jobs))
        percent = pieces * 100 // (300 * len(jobs))
        if pending:
            percent = min(percent, 99)

        filled = percent // 5
        bar = "#" * filled + "-" * (20 - filled)
        seconds = int(monotonic() - begin)
        print(f"Search [{bar}] {percent:3d}%  {len(done):2d}/{len(jobs)} episodes done  "
              f"Elapsed {seconds//60:02d}:{seconds%60:02d}",
              end="\r" if terminal and pending else "\n", flush=True)
        if not pending:
            break

    # 仍按原来的种子顺序交给 PPO
    for job in jobs:
        yield job.result()


def play_B(i, robot, seed, use_search=True):

    env=make_env("B", action_mode="placements")

    gamedata, info=env.reset(seed=seed+i)

    torch.manual_seed(1003000+i)

    rng=np.random.default_rng([seed+i, 42021])

    bag=PieceBag()

    steps=[]

    previous_depth=0

    while True:

        seen=bag.observe(gamedata, info)

        if use_search:

            do, depth, record=search_b(
                robot, gamedata, info, seen, rng, training=True
            )

        else:

            a,b,c,d=readinfo(gamedata, info, "B")

            x, mask=placement_features(a,b,c,d,seen)

            do, logp, value=robot.act(x, mask, explore=True)

            # 前3040局只惩罚埋深，之后加入洞数惩罚
            depth=buried_depth(x[do])

            if i>=3040:
                depth+=2*x[do,2]

            record=(x, mask, do, logp, value)

        # 执行动作
        gamedata, reward, final, uptotop, info=env.step(do)

        if use_search and search_pieces is not None:
            search_pieces[i] = info["pieces"]

        reward=reward/100

        # 深洞惩罚
        increase=depth-previous_depth

        if increase>0:
            reward=reward-min(0.1, 0.01*increase)

        previous_depth=depth

        # 爆顶惩罚
        if final:
            remaining=300-info["pieces"]
            reward=reward-1-0.07*remaining

        # 保存训练数据
        steps.append((*record, reward))

        if final or uptotop:
            break

    env.close()


    inputs, masks, actions, log_probs, values, rewards=zip(*steps)


    advantages=gae(rewards, values)


    returns=advantages+np.array(values, dtype=np.float32)

    episode=(
        np.concatenate(inputs) if use_search else np.stack(inputs),
        np.array(masks, dtype=bool),
        np.array(actions, dtype=np.int64),
        np.array(log_probs, dtype=np.float32),
        advantages,
        returns
    )

    return episode, info["score"], info["end_reason"]


def train_B(seed=62001, use_search=True):
    folder=Path(__file__).resolve().parent.parent / "checkpoints"

    # 基础阶段只保存续训断点，搜索阶段直接从这个断点开始。
    episodes=6080
    base=folder / f"resume_b_{seed}.pt"
    robot=train_b_stage(seed, episodes, base)

    if use_search:
        seed+=episodes
        episodes=160
        resume=folder / f"resume_b_search_{seed}.pt"
        robot=train_b_stage(seed, episodes, resume, base_checkpoint=base)

    # 两种训练方式都只在最后保存一份供运行和评估使用的模型。
    robot.save(folder / "task_b.pt", episodes=episodes, seed=seed)
    print("Model saved to checkpoints/task_b.pt", flush=True)


def train_b_stage(seed, lunhui, resume, base_checkpoint=None):
    use_search=base_checkpoint is not None
    batch=16           # 每批收集的游戏局数
    epochs=8         # 每批数据重复训练次数
    batch_size=128    # 每次梯度更新使用的数据量
    workers=16         # CPU并行进程数量
    torch.manual_seed(seed)

    robot=PPOAgent()

    # 判断是否有GPU
    if torch.cuda.is_available():
        device="cuda"
    else:
        device="cpu"

    # CPU负责玩游戏，GPU负责训练
    learner=deepcopy(robot).to(device)

    optimizer=learner.make_optimizer()

    start=0

    # 兼容旧版搜索断点，新断点统一写入 resume_b_search 文件。
    checkpoint=resume
    if use_search and not checkpoint.exists():
        checkpoint=resume.with_name(f"resume_b_expected_{seed}.pt")

    if checkpoint.exists():

        state=torch.load(checkpoint, map_location="cpu", weights_only=True)

        info=state["metadata"]

        start=info["episodes"]

        # 恢复模型参数
        robot.load_state_dict(state["model_state_dict"])
        learner.load_state_dict(robot.state_dict())

        # 恢复优化器和随机数状态
        optimizer.load_state_dict(info["optimizer"])
        torch.set_rng_state(info["rng"])

        print(f"Resumed from checkpoint after {start} episodes.")
    elif use_search:

        robot=PPOAgent.load(base_checkpoint)

        learner.load_state_dict(robot.state_dict())

    if start>=lunhui:
        print(f"Training target reached ({start} episodes).")
        return robot

    progress = None
    if use_search:
        progress = Array("i", lunhui, lock=False)
        print(f"Task B search training | {start}/{lunhui} episodes | "
              f"{workers} workers | Model updates on {device.upper()}", flush=True)
        begin = monotonic()

    with ProcessPoolExecutor(workers, initializer=init_worker,
                             initargs=(progress,)) as pool:

        scores=[]
        losses=[]
        top_count=0

        for i in range(start, lunhui, batch):

            play=partial(play_B, robot=robot, seed=seed,
                         use_search=use_search)

            end=min(i+batch, lunhui)

            if use_search:
                print(f"Collecting episodes {i+1}-{end} of {lunhui}", flush=True)
                results = search_results(pool, play, i, end, progress)
            else:
                results=pool.map(play, range(i, end))

            episodes=[]

            for episode, score, reason in results:

                episodes.append(episode)
                scores.append(score)

                if reason=="top_out":
                    top_count+=1

            if use_search:
                print(f"Batch collected. Updating model on {device.upper()} for {epochs} epochs.", flush=True)
            loss=learner.learn(episodes, optimizer, epochs, batch_size)
            losses.append(loss)

            # 将训练好的参数同步给CPU上的模型
            robot.load_state_dict(learner.state_dict())

            if use_search:
                elapsed = monotonic() - begin
                left = round(elapsed / (end - start) * (lunhui - end))
                print(f"Search training | {end}/{lunhui} episodes complete | "
                      f"Estimated time left {left//60}m {left%60:02d}s", flush=True)

            # 统计训练结果并保存断点
            if (end)%4==0 or end==lunhui:

                n=len(scores)

                print(f"Episodes completed: {end}")
                print(f"Average score over the last {n} episodes: {sum(scores)/n:.2f}")
                print(f"Top-out rate: {top_count/n:.2%}")
                print(f"Average loss: {sum(losses)/len(losses):.6f}")

                # 清空统计数据
                scores.clear()
                losses.clear()
                top_count=0

                robot.save(
                    resume,
                    episodes=end,
                    optimizer=optimizer.state_dict(),
                    rng=torch.get_rng_state()
                )
                print("Checkpoint saved.", flush=True)

    return robot


if __name__ == "__main__":

    task="A"
    seed=None
    use_search=True
    # 读取终端输入的参数
    for i in range(len(sys.argv)):

        if sys.argv[i]=="--task":
            task=sys.argv[i+1]

        if sys.argv[i]=="--seed":
            seed=int(sys.argv[i+1])
        if sys.argv[i]=="--search":
            use_search=True

        if sys.argv[i] in ("--nosearch", "--no-search"):
            use_search=False
    torch.set_num_threads(1)

    # 训练任务A
    if task=="A":

        if seed==None:
            seed=1145

        train_A(seed)

    # 训练任务B
    elif task=="B":

        if seed==None:
            seed=62001

        train_B(seed, use_search=use_search)

    else:
        print("请输入正确的任务名称")

#这个程序是来训练ai的，你也可以在自己的文件里面训练这个ai，每次运行都会产生一个不同的ai，练1000次已经可以了，当然也可以继续练习，会变得更好

import sys
import random
import torch
import numpy as np

from copy import deepcopy
from pathlib import Path
from functools import partial
from concurrent.futures import ProcessPoolExecutor

from tetris_gymnasium.course import make_env
from src.features import readinfo, PieceBag, placement_features, buried_depth
from src.agent import Agent
from src.ppo_agent import PPOAgent, gae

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

def play_B(i, robot, seed, explore=True):

    env=make_env("B", action_mode="placements")

    # 训练时设置策略采样的随机种子
    if explore:
        torch.manual_seed(1003000+i)

    gamedata, info=env.reset(seed=seed+i)

    bag=PieceBag()

    steps=[]    #记录这一局每一步的数据

    previous_depth=0    #上一步的埋深

    while True:

        a,b,c,d=readinfo(gamedata, info, "B")

        seen=bag.observe(gamedata, info)

        # 获取38维特征
        x, mask=placement_features(a,b,c,d,seen)

        # 选择动作
        do, logp, value=robot.act(x, mask, explore)

        # 执行动作
        gamedata, reward, final, uptotop, info=env.step(do)
        if explore:

            # 将老师给的奖励缩小100倍
            reward=reward/100

            # 计算这一步增加了多少埋深
            depth=buried_depth(x[do])+2*x[do,2]

            increase=depth-previous_depth

            if increase>0:
                reward=reward-min(0.1, 0.01*increase)

            previous_depth=depth

            # 如果爆顶，扣除固定惩罚和剩余方块的机会成本
            if final:
                remaining=300-info["pieces"]

                reward=reward-1-0.07*remaining

            # 保存这一步的数据
            steps.append((x, mask, do, logp, value, reward))

        if final or uptotop:
            break

    env.close()

    # 将记录的数据分别取出来
    inputs, masks, actions, log_probs, values, rewards=zip(*steps)

    # 计算优势
    advantages=gae(rewards, values)

    # 计算Critic的训练目标
    returns=advantages+np.array(values, dtype=np.float32)

    # 整理成learn函数需要的格式
    episode=(
        np.array(inputs, dtype=np.float32),
        np.array(masks, dtype=bool),
        np.array(actions, dtype=np.int64),
        np.array(log_probs, dtype=np.float32),
        advantages,
        returns
    )

    return episode, info["score"], info["end_reason"]
def train_B(seed=62001):
    lunhui=6080       # 总训练局数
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

    folder=Path(__file__).resolve().parent.parent / "checkpoints"

    resume=folder / f"resume_b_{seed}.pt"

    start=0

    # 如果存在之前的训练记录，就继续训练
    if resume.exists():

        state=torch.load(resume, map_location="cpu", weights_only=True)

        info=state["metadata"]

        start=info["episodes"]

        # 恢复模型参数
        robot.load_state_dict(state["model_state_dict"])
        learner.load_state_dict(robot.state_dict())

        # 恢复优化器和随机数状态
        optimizer.load_state_dict(info["optimizer"])
        torch.set_rng_state(info["rng"])

        print("已恢复之前的训练进度：", start, "局")

    with ProcessPoolExecutor(workers, initializer=torch.set_num_threads,
                             initargs=(1,)) as pool:

        scores=[]
        losses=[]
        top_count=0

        for i in range(start, lunhui, batch):

            play=partial(play_B, robot=robot, seed=seed)

            results=pool.map(play, range(i, i+batch))

            episodes=[]

            for episode, score, reason in results:

                episodes.append(episode)
                scores.append(score)

                if reason=="top_out":
                    top_count+=1

            # 每4局更新一次模型
            loss=learner.learn(episodes, optimizer, epochs, batch_size)
            losses.append(loss)

            # 将训练好的参数同步给CPU上的模型
            robot.load_state_dict(learner.state_dict())

            # 每80局统计一次训练结果并保存断点
            if (i+batch)%80==0 or i+batch==lunhui:

                n=len(scores)

                print("已经训练了", i+batch, "局")
                print("最近", n, "局平均得分：", sum(scores)/n)
                print("爆顶率：", f"{top_count/n:.2%}")
                print("平均损失：", sum(losses)/len(losses))

                # 清空统计数据
                scores.clear()
                losses.clear()
                top_count=0

                robot.save(
                    resume,
                    episodes=i+batch,
                    optimizer=optimizer.state_dict(),
                    rng=torch.get_rng_state()
                )

                print("断点已保存")

    robot.save("checkpoints/task_b.pt")

if __name__ == "__main__":

    task="A"
    seed=None

    # 读取终端输入的参数
    for i in range(len(sys.argv)):

        if sys.argv[i]=="--task":
            task=sys.argv[i+1]

        if sys.argv[i]=="--seed":
            seed=int(sys.argv[i+1])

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

        train_B(seed)

    else:
        print("请输入正确的任务名称")

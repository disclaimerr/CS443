#这个程序是用来启动游戏的输入run.py --task A --seed 132 --render (见老师文件)，可以启动这个游戏，让ai玩
import numpy as np

import sys
import pygame as pg

from src.agent import Agent
from src.ppo_agent import PPOAgent
from src.features import readinfo, PieceBag
from tetris_gymnasium.course import make_env
from tetris_gymnasium.desktop.app import App
from src.search import search, search_b
from src.evaluate import b_model_path
if __name__ == "__main__":
    render = False   #默认值，这一部分是来读取终端的信息的，例如   run.py --task A --seed 132 --render或者run.py --task A --seed 132，不显示图片就不加render
    seed = 42
    task = "A"
    use_search = True
    for i in range(len(sys.argv)):
        if sys.argv[i]=="--task":
            task=sys.argv[i + 1]

        if sys.argv[i]=="--seed":
            seed=int(sys.argv[i + 1])

        if sys.argv[i]=="--render":
            render=True
        if sys.argv[i]=="--search":
            use_search=True
        if sys.argv[i]=="--no-search":
            use_search=False

    if task=="A":
        a="checkpoints/task_a.pt"
        robot=Agent.load(a)
        seen_a=[]

    if task=="B":

        a=b_model_path(use_search)

        robot=PPOAgent.load(a)

        bag=PieceBag()

        rng=np.random.default_rng([seed, 42021])

    env=make_env(task, action_mode="placements")
    gamedata, info=env.reset(seed=seed)


    if render:        # 打开老师提供的窗口
        window=App(task, seed)
        window.env.close()
        window.env=env
        window.obs=gamedata
        window.info=info
        window.draw()

    running = True

    while running:

        a, b, c, d=readinfo(gamedata, info, task)
        if task=="A":
            if use_search:
                do=search(robot, gamedata, info, seen_a)
            else:
                do=robot.select_action(a,b,c,d,explore=False)

        if task=="B":
            seen=bag.observe(gamedata, info)

            if use_search:
                do=search_b(robot, gamedata, info, seen, rng)
            else:
                do=robot.select_action(a,b,c,d,seen,explore=False)

        gamedata, reward, final, uptotop, info=env.step(do)

        if render:
            window.obs=gamedata
            window.info=info
            window.done=final or uptotop
            window.draw()
            pg.time.wait(100)

        if final or uptotop:
            break
    print("本局官方得分：", info["score"])

    if render:             #最后停1s
        if running:
            pg.time.wait(1000)

        pg.quit()


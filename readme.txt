CS443 · Tetris RL
=================

Task A 和 Task B 共用根目录的 run.py，随项目提供已训练的权重，可以直接运行。
所有命令均在包含 run.py、src 和 requirements.txt 的团队项目根目录执行，示例使用 Windows PowerShell。

1. 快速运行
-----------

已配置好课程环境时，运行下面的命令即可使用 Task B 的默认方案（带搜索的 Double DQN）。
首次运行或遇到 No module named 'tetris_gymnasium' 时，请先按第 2 节配置环境。

    python -B run.py --task B --seed 42

程序结束时打印本局官方得分。本地使用随附权重和种子 42 得到 2748 分。
加上 --render 可观看对局。DQN 回放时按 P 暂停或继续，按 Esc 隐藏窗口，模型会在后台跑完本局。

    python -B run.py --task B --algo dqn --seed 42 --render

其他方案可用同一个入口运行。

    # Task B 单步 Double DQN
    python -B run.py --task B --no-search --seed 42

    # Task B PPO
    python -B run.py --task B --algo ppo --seed 42

    # Task A
    python -B run.py --task A --seed 42

省略 --task 时默认运行 Task A。各方案默认开启搜索，均可用 --no-search 关闭。
Task B 的两个 DQN 模式分别加载独立训练的权重，切换模式也会切换模型。

2. 首次配置环境
---------------

建议使用 64 位 Python 3.13。团队压缩包未包含课程包 tetris_gymnasium。
请将示例路径换成老师提供的 Tetris_RL 目录，其中应有 pyproject.toml 和 tetris_gymnasium。
已有虚拟环境时，激活后可跳过前两行。需要 CUDA 版 PyTorch 时，先参考 requirements.txt 顶部的安装说明。

    py -3.13 -m venv ..\.venv-cs443
    ..\.venv-cs443\Scripts\Activate.ps1
    python -m pip install -e "D:\课程目录\Tetris_RL"
    python -m pip install -r requirements.txt
    python -B -c "import torch, numpy, gymnasium, pygame, cv2; from tetris_gymnasium.course import make_env; from src.dqn_agent import DQNAgent; print('Environment OK')"

如果项目位于 Tetris_RL\CS443-main，且上级目录已有装好依赖的 .venv313 和课程包，
也可以在 CS443-main 下直接执行以下两行。第一行让当前 PowerShell 会话找到上级目录里的课程包。

    $env:PYTHONPATH = (Resolve-Path -LiteralPath ..).Path
    ..\.venv313\Scripts\python.exe -B run.py --task B --seed 42

采用这种方式时，其他命令中的 python 也要换成 ..\.venv313\Scripts\python.exe。

3. 模型评估
-----------

Task B DQN 使用 src.evaluate_dqn。先用验证集选择模型，再用独立测试集报告表现。
以下两条命令分别复现验证和测试。PowerShell 会将括号中的范围展开为多个种子。

    python -B -m src.evaluate_dqn --task B --seeds (10001..10012)
    python -B -m src.evaluate_dqn --task B --seeds (20001..20030)

随附搜索版 DQN 的本地结果

    数据集     种子范围       局数    平均官方得分    样本标准差    爆顶局数
    验证集     10001–10012     12       2628.00         77.60        0
    测试集     20001–20030     30       2571.60        191.59        0

得分取自环境的 info["score"]，统计包含所有对局。两组共 42 局均放满 300 块。
本地复测用的是 Python 3.13.5 和 PyTorch 2.15.0 CPU，与 requirements.txt 的版本有差异。
完整复测环境、搜索过程和网络更新步骤见 src/TASK_B_DQN.md。不同依赖版本可能影响结果。

单局评估用 --seed 42，省略种子参数时 DQN 默认评估 1 至 5。要保存逐局数据，
可在评估命令末尾加 --json src/results/dqn_test.json。每次导出请使用新的文件名。

Task A 和 Task B PPO 使用 src.evaluate。注意该模块的 --task B 运行 PPO。
省略 --seed 时，该模块会评估种子 1 至 199。

    python -B -m src.evaluate --task A --seed 42
    python -B -m src.evaluate --task B --seed 42

4. 重新训练（可选）
-------------------

Task B DQN 在训练和推理时采用相同的搜索流程。默认保留最多 5 个合法落点，
根据当前袋中已出现的方块，估计各种可能的下一块能带来的收益。Task B 没有下一块预览。
搜索版默认训练 40 局，每 10 局验证一次。优先选择爆顶次数少的模型，次数相同时选择平均分高的模型。

    python -B -m src.train_dqn --task B --episodes 40 --search-width 5 --output src/checkpoints/my_b_dqn.pt
    python -B run.py --task B --seed 42 --checkpoint src/checkpoints/my_b_dqn.pt
    python -B -m src.evaluate_dqn --task B --checkpoint src/checkpoints/my_b_dqn.pt --seeds (20001..20030)

训练单步 DQN 可用 python -B -m src.train_dqn --task B --no-search，默认训练 80 局。
DQN 的 --output 和 --json 仅接受 src 下的新文件路径。省略 --output 时自动生成新的权重文件名。
--checkpoint 仅用于 Task B DQN，自动读取权重中的搜索配置，不能与 --search 或 --no-search 同用。

Task A 和 Task B PPO 使用团队的 src.train。运行前请备份根目录的 checkpoints，训练会写入该目录。

    python -B -m src.train --task A
    python -B -m src.train --task B

5. 文件位置与团队合并
---------------------

    run.py                               统一运行入口
    checkpoints/task_a.pt                Task A 权重
    checkpoints/task_b.pt                Task B PPO 权重
    src/                                 团队代码、训练与评估模块
    src/checkpoints/task_b_dqn.pt        Task B 搜索版 DQN 权重
    src/checkpoints/task_b_dqn_base.pt   Task B 单步 DQN 权重
    src/TASK_B_DQN.md                    DQN 实现与实验说明

PPO 开启搜索时优先使用 checkpoints/task_b_expected.pt。若该文件不存在，则使用 task_b.pt 进行搜索。

使用完整项目包时，解压后即可按第 1、2 节运行。已合并新版 run.py 和 DQN 文件的团队只需更新 readme.txt。
首次手动合并到原团队目录时，按以下顺序操作。

    1. 更新团队项目根目录的 run.py 和 readme.txt，保留根目录的 checkpoints。
    2. 将 TaskB_DQN_into_src.zip 中的 10 个文件按原有层级直接合并到现有 src 目录。
       保留团队原有文件。确认 src/dqn_agent.py 和 src/checkpoints/task_b_dqn.pt 存在，避免多套一层 src。
    3. 在团队根目录运行测试，再按第 1 节运行一局 Task B。

    python -B -m unittest src.test_dqn -v

6. AI 使用说明
--------------

For Task A, Wang Changjin used AI to help understand the project documentation, obtain suggestions for improving the search algorithm, and revise parts of the code.

For Task B, Li Binghe used AI to help accomplish searching.


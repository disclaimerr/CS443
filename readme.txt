CS443 · Tetris RL
=================

1. 运行一局
-----------

所有命令都在 CS443-main 下执行。Task B 默认加载训练时使用搜索的 Double DQN。
run.py 每次运行一局，最后打印课程环境的官方分数。已附上模型，可直接推理。

    python -B run.py --task B --seed 42
    python -B run.py --task B --seed 42 --render

如果项目位于 Tetris_RL\CS443-main，且上级有课程包和已装好依赖的 .venv313，
可以直接运行下面的 PowerShell 命令。其余命令也可以用同一解释器。

    ..\.venv313\Scripts\python.exe -B run.py --task B --seed 42

省略 --task 时默认运行 Task A。Task A 和 Task B PPO 沿用团队原方案。

    python -B run.py --task A --seed 42
    python -B run.py --task B --algo ppo --seed 42
    python -B run.py --task B --algo dqn --no-search --seed 42

省略 --render 时不会打开窗口。DQN 回放时按 P 暂停或继续，按 Esc 隐藏窗口并在后台跑完本局。

2. 首次配置环境
---------------

建议使用 64 位 Python 3.13。独立解压项目时，需要另外安装老师提供的课程包。
请将示例路径换成含有 pyproject.toml 和 tetris_gymnasium 的课程目录。
已有虚拟环境时可跳过前两行。使用 CUDA 版 PyTorch 时请参考 requirements.txt 顶部的说明。

    py -3.13 -m venv ..\.venv-cs443
    ..\.venv-cs443\Scripts\Activate.ps1
    python -m pip install -e "D:\课程目录\Tetris_RL"
    python -m pip install -r requirements.txt
    python -B -m unittest src.test_dqn -v

3. Task B 的训练和搜索
----------------------

DQN 从随机初始化学习落块后的未来回报。训练时，探索动作从所有合法落点中随机选择。
开启搜索后，利用阶段先按网络 Q 值保留前 5 个合法落点，再分别考虑本袋尚未出现的每种方块。
每种方块取最佳应对的 Q 值，按种类等概率平均。真实环境只执行当前一步。

重新训练为可选操作。两组默认都训练 200 局，每 20 局在同一批 12 个种子上验证。
模型统一保存在项目根目录的 checkpoints 下。--output 只接受该目录下的新文件，省略时自动生成文件名。

    python -B -m src.train_dqn --task B --search-width 5 --output checkpoints/my_search.pt
    python -B -m src.train_dqn --task B --no-search --output checkpoints/my_base.pt
    python -B run.py --task B --seed 42 --checkpoint checkpoints/my_search.pt

4. 评估和对照
-------------

默认加载 checkpoints/task_b_dqn.pt，同时开启推理搜索。
单独传入 --no-search 会加载独立训练的 checkpoints/task_b_dqn_base.pt。
要固定网络、单独开关推理搜索，必须同时传入 --checkpoint。以下命令使用相同的测试种子。

    python -B -m src.evaluate_dqn --task B --seeds (20001..20030)
    python -B -m src.evaluate_dqn --task B --checkpoint checkpoints/task_b_dqn.pt --no-search --seeds (20001..20030)
    python -B -m src.evaluate_dqn --task B --no-search --seeds (20001..20030)
    python -B -m src.evaluate_dqn --task B --checkpoint checkpoints/task_b_dqn_base.pt --search --seeds (20001..20030)

原有两个模型各训练 200 局。在本地 30 局测试中，默认方案的官方得分为 2133.20 ± 428.22，爆顶 3/30。
固定这份模型、只关闭推理搜索后，得分为 947.60 ± 372.05，爆顶 29/30。
单步训练后开启推理搜索得到 2162.00 ± 204.77，爆顶 0/30。

验证集使用 --seeds (10001..10012)。单局使用 --seed 42。
评估会报告全部对局的官方分均值、样本标准差和爆顶率。四组逐局记录位于 src/results。
要导出新结果，可追加 --json src/results/my_test.json。请使用新的文件名。
本版 DQN 使用格式版本 2，旧版 DQN 权重与本版不兼容。

另有六组各训练 1000 局的模型，保存在 checkpoints/validation_1000 下，默认模型保持不变。
开启推理搜索后，base_control 在 60 局本地测试中均分 2456.00，爆顶 0/60。
search_control 在训练中也使用搜索，均分 2639.40，爆顶 11/60。


    python -B run.py --task B --seed 42 --checkpoint checkpoints/validation_1000/base_control.pt --search
    python -B run.py --task B --seed 42 --checkpoint checkpoints/validation_1000/search_control.pt --search

5. 团队其他方案
---------------

Task A 使用 checkpoints/task_a.pt，Task B PPO 使用 checkpoints/task_b.pt。
PPO 开启搜索时如果存在 checkpoints/task_b_expected.pt，会优先加载该文件。
下列 src.evaluate 和 src.train 命令中的 B 对应 PPO。训练前请备份根目录的 checkpoints。

    python -B -m src.evaluate --task A --seed 42
    python -B -m src.evaluate --task B --seed 42
    python -B -m src.train --task A
    python -B -m src.train --task B

6. AI 使用说明
--------------

In TaskA, Wang Changjin used AI to help him read the files and revise some codes in the src/search.py
For Task B, Li Binghe used AI to help accomplish searching.



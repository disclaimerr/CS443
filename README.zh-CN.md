# CS443 · Tetris RL

[English](README.md) · 简体中文 · [文件索引](#文件索引)

**Task B 默认使用 PPO。** 项目附带三份权重，以下命令均在项目根目录的 PowerShell 中执行。

## 环境配置

使用 64 位 Python 3.13。将 `D:\course\Tetris_RL` 换成含 `pyproject.toml` 和 `tetris_gymnasium/` 的课程目录。

```powershell
py -3.13 -m venv ..\.venv-cs443
..\.venv-cs443\Scripts\Activate.ps1
python -m pip install -e "D:\course\Tetris_RL"
python -m pip install -r requirements.txt
```

如需 CUDA，请在执行最后一行前，按 [requirements.txt](requirements.txt) 顶部的命令安装对应版本的 PyTorch。

## 运行与评估

用 `python run.py --task B --seed 42 --render` 观看 PPO 回放。

| 模型与权重 | 运行一局 | 评估 199 局（种子 1–199） |
| --- | --- | --- |
| [A · Double DQN](checkpoints/task_a.pt) | `python run.py --task A` | `python -m src.evaluate --task A` |
| [B · PPO](checkpoints/task_b.pt) | `python run.py --task B` | `python -m src.evaluate --task B` |
| [B · Double DQN](checkpoints/task_b_dqn.pt) | `python run.py --task B --algo dqn` | `python -m src.evaluate_dqn --task B --seeds (1..199)` |

- `run.py` 默认使用 `--task A --seed 42`。加 `--render` 可打开窗口。只有 `run.py` 接受 `--algo`（别名 `--algorithm`），用于选择 B 的 `ppo` 或 `dqn`。
- **搜索**默认开启（`--search`），加 `--no-search` 关闭，权重不变。`run.py`、`src.evaluate` 和 `src.train` 也支持 `--nosearch`。
- 单局评估用 `--seed 42`。`src.evaluate_dqn` 默认测种子 1–5，`--seed` 和 `--seeds` 互斥，可用 `--json src/results/test.json` 导出新文件。
- 仅 B 的 Double DQN 支持在运行和评估时加 `--checkpoint checkpoints/my_dqn.pt`。未指定搜索开关时，沿用该权重的设置。

## 训练

**训练前请备份 `checkpoints/`。** A 的 Double DQN 和 B 的 PPO 会覆盖同名权重。`--seed` 默认为 1145（DQN）或 62001（PPO）。

| 模型 | 训练命令 | 默认训练与输出 |
| --- | --- | --- |
| A · Double DQN | `python -m src.train --task A` | 15,000 局，不使用搜索，写入 `task_a.pt` |
| B · PPO | `python -m src.train --task B` | 基础训练 6,080 局，再搜索训练 160 局，最后保存 `task_b.pt` |
| B · Double DQN | `python -m src.train_dqn --task B` | 200 局，每 20 局验证，最佳权重另存为新文件 |

- **PPO** 两个阶段分别保存 `resume_b_*.pt` 断点，使用相同种子可续训。加 `--no-search` 时只训练基础阶段的 6,080 局。两种模式都将最终权重保存到 `checkpoints/task_b.pt`，运行和评估时直接读取该文件。
- **B 的 Double DQN** 默认搜索宽度为 5，`--no-search` 关闭搜索。`--output` 只接受 `checkpoints/` 下的新 `.pt` 文件。加 `--fast` 可用 Numba 加速训练，`requirements.txt` 已包含该依赖。更多参数见 `python -m src.train_dqn --help`。

`search_control` 实验在下方命令的基础上加了 `--fast`。训练 1,000 局后，第 300 局的验证结果最好，随附的 `task_b_dqn.pt` 保存了这份权重。

```powershell
python -m src.train_dqn --task B --episodes 1000 --epsilon-decay 150 --search-width 5 --save-every 200 --output checkpoints/my_dqn.pt
```

## Task B 成绩（开启搜索）

| 随附模型 | 测试种子 | 平均官方得分 | 爆顶率 |
| --- | --- | ---: | ---: |
| PPO | 1–199 | 2723.40 | 4/199（2.01%） |
| Double DQN | 20001–20030、30001–30030 | 2639.40 | 11/60（18.33%） |

均分包含爆顶对局。DQN 数据来自组内实验报告，两组测试种子不同。

## 单元测试

运行 `python -m unittest src.test_dqn src.test_dqn_fast -v` 可检查 B 的 Double DQN。未安装 Numba 时自动跳过加速测试。

## 文件索引

### 项目文件

| 文件 | 功能 |
| --- | --- |
| [`README.md`](README.md) | 英文版配置说明、命令、成绩和文件索引。 |
| [`README.zh-CN.md`](README.zh-CN.md) | 本指南的中文版本。 |
| [`.gitignore`](.gitignore) | 让 Git 忽略 Python 字节码和缓存目录。 |
| [`requirements.txt`](requirements.txt) | 列出 Python 依赖版本与 CUDA 版 PyTorch 安装命令。 |
| [`run.py`](run.py) | 加载所选模型，运行一局并输出官方得分，支持 `--render` 回放。 |
| [`src/__init__.py`](src/__init__.py) | 未安装课程包时，尝试从项目上级目录加载。 |

### Task A、Task B PPO 与共用代码

| 文件 | 功能 |
| --- | --- |
| [`src/train.py`](src/train.py) | 训练 A 的 Double DQN，或执行 B 的两阶段 PPO 训练，支持 PPO 并行采样和断点续训。 |
| [`src/evaluate.py`](src/evaluate.py) | 用最多 16 个进程评估 Task A 的 Double DQN 或 Task B 的 PPO。 |
| [`src/agent.py`](src/agent.py) | 实现 A 的 Double DQN，并为两种 DQN 提供经验回放和参数更新。 |
| [`src/ppo_agent.py`](src/ppo_agent.py) | 实现 Actor、Critic、广义优势估计（GAE）和 PPO 参数更新。 |
| [`src/features.py`](src/features.py) | 读取观测、记录当前袋中已出现的方块，为每个 PPO 候选落点构造 38 维特征。 |
| [`src/search.py`](src/search.py) | A 利用可见的下一块搜索。B 的 PPO 采样落点，并对可能的下一块求期望收益。 |
| [`src/lookahead.py`](src/lookahead.py) | 为 PPO 搜索模拟合法落点和消行，检查方块能否生成。 |

### Task B Double DQN

| 文件 | 功能 |
| --- | --- |
| [`src/train_dqn.py`](src/train_dqn.py) | 训练和验证模型。优先选择爆顶次数最少的权重，次数相同时选均分最高的。 |
| [`src/evaluate_dqn.py`](src/evaluate_dqn.py) | 提供训练、评估与回放共用的单局流程，汇总结果并导出 JSON。 |
| [`src/dqn_agent.py`](src/dqn_agent.py) | 结合即时奖励与折扣后的未来回报为落点评分，负责权重读写。 |
| [`src/dqn_features.py`](src/dqn_features.py) | 为真实和模拟落点提取 16 维特征，包括空洞、井深和高度。 |
| [`src/dqn_search.py`](src/dqn_search.py) | 按 Q 值筛选落点，再对每种可能的下一块取最佳应对并求平均。 |
| [`src/dqn_playback.py`](src/dqn_playback.py) | 显示回放。按 `P` 暂停或继续，按 `Esc` 隐藏窗口。 |
| [`src/dqn_training_fast.py`](src/dqn_training_fast.py) | 在 `--fast` 模式下通过 Numba 和落点缓存加速训练及验证。 |
| [`src/test_dqn.py`](src/test_dqn.py) | 测试模型选择、动作合法性、搜索、学习过程和权重加载。 |
| [`src/test_dqn_fast.py`](src/test_dqn_fast.py) | 对照常规实现，检查加速版的环境步进、特征和搜索结果。 |

### 随附权重

| 文件 | 功能 |
| --- | --- |
| [`checkpoints/task_a.pt`](checkpoints/task_a.pt) | Task A 运行和评估使用的 Double DQN 权重。 |
| [`checkpoints/task_b.pt`](checkpoints/task_b.pt) | Task B 的 PPO 完成 160 局搜索训练后的权重，开关搜索共用此文件。 |
| [`checkpoints/task_b_dqn.pt`](checkpoints/task_b_dqn.pt) | Task B 的 Double DQN 权重，取自 `search_control` 实验第 300 局。 |

## AI 使用说明

- Task A 中，Wang Changjin 使用codex辅助阅读项目文件，并给出一些建议并修改 `src/search.py` 的部分代码。
- Task B 中
PPO 部分的各种features的计算, train的多线程, PPO agents,search的框架 借助AI辅助完成,但并未完全复制AI
    lookahead 代码负责加速计算下一个可能的块的可能位置和结果, 给的代码中已有接口,但是速度过慢,这个完全由ai生成.
- Task B 的 Double DQN 使用 Codex 辅助实现和测试落点搜索，并核对训练结果和 README 中的运行命令。

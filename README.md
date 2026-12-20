# CS443 · Tetris RL

English · [简体中文](README.zh-CN.md) · [File guide](#file-guide)

The project includes three trained models. **Task B uses PPO by default.** Run all commands in PowerShell from the project root.

## Setup

Use 64-bit Python 3.13. Replace `D:\course\Tetris_RL` with the course folder containing `pyproject.toml` and `tetris_gymnasium/`.

```powershell
py -3.13 -m venv ..\.venv-cs443
..\.venv-cs443\Scripts\Activate.ps1
python -m pip install -e "D:\course\Tetris_RL"
python -m pip install -r requirements.txt
```

For CUDA, install the PyTorch build listed at the top of [requirements.txt](requirements.txt) before the last command.

## Play and evaluate

To watch Task B PPO play, run `python run.py --task B --seed 42 --render`.

| Model | Play one game | Evaluate 199 games (seeds 1–199) |
| --- | --- | --- |
| [A · Double DQN](checkpoints/task_a.pt) | `python run.py --task A` | `python -m src.evaluate --task A` |
| [B · PPO](checkpoints/task_b.pt) | `python run.py --task B` | `python -m src.evaluate --task B` |
| [B · Double DQN](checkpoints/task_b_dqn.pt) | `python run.py --task B --algo dqn` | `python -m src.evaluate_dqn --task B --seeds (1..199)` |

- `run.py` defaults to `--task A --seed 42`. Add `--render` to open the game window. Only `run.py` accepts `--algo` or `--algorithm` to select `ppo` or `dqn` for Task B.
- **Search is on by default** for all three models. Switching between `--search` and `--no-search` keeps the same weights. `run.py`, `src.evaluate` and `src.train` also accept `--nosearch`.
- Use `--seed 42` to evaluate one game. `src.evaluate_dqn` defaults to seeds 1–5. Choose either `--seed` or `--seeds` and optionally export a new file with `--json src/results/test.json`.
- Only Task B Double DQN accepts `--checkpoint checkpoints/my_dqn.pt` for play and evaluation. The saved search setting applies unless you override it.

## Train

**Back up `checkpoints/` first.** Task A Double DQN and Task B PPO can overwrite the supplied weights. The default training seed is 1145 for Double DQN and 62001 for PPO. Use `--seed` to change it.

| Model | Command | Default training and output |
| --- | --- | --- |
| A · Double DQN | `python -m src.train --task A` | 15,000 games without search. Saves `task_a.pt`. |
| B · PPO | `python -m src.train --task B` | Trains for 6,080 games without search and 160 more with search, then saves `task_b.pt`. |
| B · Double DQN | `python -m src.train_dqn --task B` | 200 games, validation every 20 games. Saves the best model to a new file. |

- **PPO** keeps separate `resume_b_*.pt` checkpoints for each stage. Reuse the same seed to resume. With `--no-search`, training ends after 6,080 games. Both modes save the final weights to `checkpoints/task_b.pt`, which play and evaluation load directly.
- **Task B Double DQN** searches the top 5 placements by default. Use `--no-search` to disable search. `--output` requires a new `.pt` file under `checkpoints/`. Add `--fast` to accelerate training with Numba, included in `requirements.txt`. See `python -m src.train_dqn --help` for all options.

The original `search_control` run added `--fast` to the command below. After 1,000 games, the best validation result came from episode 300. Those weights are in `task_b_dqn.pt`.

```powershell
python -m src.train_dqn --task B --episodes 1000 --epsilon-decay 150 --search-width 5 --save-every 200 --output checkpoints/my_dqn.pt
```

## Task B results with search

| Model | Test seeds | Mean official score | Top-out rate |
| --- | --- | ---: | ---: |
| PPO | 1–199 | 2723.40 | 4/199 (2.01%) |
| Double DQN | 20001–20030, 30001–30030 | 2639.40 | 11/60 (18.33%) |

Both means include games that ended early. The Double DQN results come from the team's experiment report. The two evaluations used different seeds.

## Tests

Run `python -m unittest src.test_dqn src.test_dqn_fast -v` to check Task B Double DQN. Without Numba, the test runner skips the acceleration tests.

## File guide

### Project files

| File | Purpose |
| --- | --- |
| [`README.md`](README.md) | English guide to setup, commands, results and project files. |
| [`README.zh-CN.md`](README.zh-CN.md) | Chinese version of this guide. |
| [`.gitignore`](.gitignore) | Keeps Python bytecode and cache directories out of Git. |
| [`requirements.txt`](requirements.txt) | Pins Python dependencies and lists the CUDA installation command. |
| [`run.py`](run.py) | Loads a model, plays one game and prints the official score. Use `--render` to watch. |
| [`src/__init__.py`](src/__init__.py) | Finds the course package in the parent directory if it is not installed. |

### Task A, Task B PPO and shared code

| File | Purpose |
| --- | --- |
| [`src/train.py`](src/train.py) | Trains Task A Double DQN or runs the two PPO stages with parallel games and resumable checkpoints. |
| [`src/evaluate.py`](src/evaluate.py) | Evaluates Task A Double DQN or Task B PPO over multiple seeds using up to 16 processes. |
| [`src/agent.py`](src/agent.py) | Implements Task A Double DQN. Both DQN agents share its replay buffer logic and learning update. |
| [`src/ppo_agent.py`](src/ppo_agent.py) | Implements the actor, critic, generalized advantage estimation (GAE) and PPO updates. |
| [`src/features.py`](src/features.py) | Reads observations, tracks pieces seen in the bag and builds 38 features per PPO placement. |
| [`src/search.py`](src/search.py) | Searches with the visible next piece in Task A. Task B PPO samples placements and averages returns over possible next pieces. |
| [`src/lookahead.py`](src/lookahead.py) | Simulates legal drops and line clears for PPO search and checks whether a piece can spawn. |

### Task B Double DQN

| File | Purpose |
| --- | --- |
| [`src/train_dqn.py`](src/train_dqn.py) | Trains and validates Double DQN. Selects the model with the fewest top-outs, then the highest mean score. |
| [`src/evaluate_dqn.py`](src/evaluate_dqn.py) | Runs the game loop shared by training, evaluation and playback. Summarizes results and exports JSON. |
| [`src/dqn_agent.py`](src/dqn_agent.py) | Scores placements using immediate reward and discounted future return. Saves and loads weights. |
| [`src/dqn_features.py`](src/dqn_features.py) | Encodes 16 features for each real or simulated placement, including holes, wells and height. |
| [`src/dqn_search.py`](src/dqn_search.py) | Ranks placements by Q-value, then averages the best reply values across possible next pieces. |
| [`src/dqn_playback.py`](src/dqn_playback.py) | Displays the replay. Press `P` to pause or resume and `Esc` to hide the window. |
| [`src/dqn_training_fast.py`](src/dqn_training_fast.py) | Uses Numba and cached placements to speed up training and validation with `--fast`. |
| [`src/test_dqn.py`](src/test_dqn.py) | Tests model selection, legal actions, search, learning and checkpoint loading. |
| [`src/test_dqn_fast.py`](src/test_dqn_fast.py) | Checks accelerated game steps, features and search against the standard implementations. |

### Included weights

| File | Purpose |
| --- | --- |
| [`checkpoints/task_a.pt`](checkpoints/task_a.pt) | Task A Double DQN used for play and evaluation. |
| [`checkpoints/task_b.pt`](checkpoints/task_b.pt) | Task B PPO weights after 160 games of search training. Used with search on or off. |
| [`checkpoints/task_b_dqn.pt`](checkpoints/task_b_dqn.pt) | Task B Double DQN from the `search_control` experiment, selected at episode 300. |

## Use of AI

- For Task A, Wang Changjin used Codex to help read the project files and give some advice and revise parts of `src/search.py`.
- For Task B, AI helped us structure the PPO agent and its search algorithm, calculate placement features, and implement parallel data collection during training. We incorporated parts of the generated code into our own implementation.
- AI generated the entire `src/lookahead.py` module for Task B. The course interface was too slow for repeated simulations. This module speeds up the search by computing legal placements and the resulting boards in batches for each possible next piece.
- For Task B Double DQN, we used Codex to help implement and test the placement search and to verify the training results and README commands.

五个 Python 文件和 `checkpoints` 文件夹，放进老师提供的 `Tetris_RL` 文件夹，与 `tetris_gymnasium`、`requirements.txt` 放在同一层。
Tetris_RL/
├── tetris_gymnasium/      
├── requirements.txt    
├── Setup_Windows.bat      
├── features.py
├── agent.py
├── train.py
├── evaluate.py
├── run.py
├── README_TaskA.md
└── checkpoints/
    └── task_a.pt  这个是模型，不想用你们自己跑一边train就好了，里面参数你们自己调整 .\.venv\Scripts\python.exe train.py

本版本已在 Windows、64 位 Python 3.13.14 上运行过。新安装可以使用 64 位 Python 3.13，下载入口为 [Python 官方 Windows 下载页面](https://www.python.org/downloads/windows/)。


创建虚拟环境并安装老师的依赖 （如果已经运行过老师的 `Setup_Windows.bat`，并且手动游戏能够打开，可以跳过本小节，继续安装 PyTorch。）
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt  

安装 PyTorch
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -c "import torch, numpy, gymnasium, pygame, cv2; from tetris_gymnasium.course import make_env; from agent import Agent; print('Environment OK'); print('torch:', torch.__version__)"
能看到 `Environment OK` 和 PyTorch 版本，并且没有报错，就可以继续运行。




不显示画面，运行一局
.\.venv\Scripts\python.exe run.py --task A --seed 132
显示模型玩游戏
.\.venv\Scripts\python.exe run.py --task A --seed 132 --render

 评估模型
.\.venv\Scripts\python.exe evaluate.py
当前固定使用 `[1, 2, 3, 4, 5]` 这五个 seed，输出每局得分、消行数、放置块数、结束原因，以及平均分、标准差和爆顶率。


For Task A, Wang Changjin used AI to help understand the project documentation, obtain suggestions for improving the search algorithm, and revise parts of the code.

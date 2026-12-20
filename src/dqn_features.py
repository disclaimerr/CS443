"""Task B 真实候选和搜索候选共用的落地后棋盘特征。"""
import numpy as np

from src.features import count_changes
from tetris_gymnasium.course import TASK_PROFILES


WIDTH = TASK_PROFILES["B"]["width"]
LIMIT = TASK_PROFILES["B"]["max_pieces"]
COLUMNS = (
    "reward", "holes", "bumpiness", "total_height", "peak", "hole_rows",
    "covering_blocks", "row_transitions", "column_transitions", "well_sum",
    "one_gap_rows", "flat_pair", "shallow_notch", "ridge", "unit_steps", "flat_triple",
)


def board_features(boards, lines):
    """首列为课程环境的即时奖励除以棋盘宽度，其余计数统一开平方。"""
    boards = boards.astype(bool, copy=False)
    _, height, width = boards.shape
    heights = np.where(boards.any(axis=1), height - boards.argmax(axis=1), 0)
    total = heights.sum(axis=1)
    peak = heights.max(axis=1)
    delta = np.diff(heights, axis=1)

    # 同一格覆盖多个洞时，只把它计入一次。
    holes = np.maximum.accumulate(boards, axis=1) & ~boards
    above = np.maximum.accumulate(holes[:, ::-1], axis=1)[:, ::-1]
    covers = (above & boards).sum(axis=(1, 2))
    hole_rows = holes.any(axis=2).sum(axis=1)

    # 团队的转换计数包含边界。DQN 以空棋盘为零点。
    horizontal, vertical = count_changes(boards)
    horizontal -= 2 * height
    vertical -= width
    walls = np.pad(heights, ((0, 0), (1, 1)), constant_values=height)
    depth = np.maximum(0, np.minimum(walls[:, :-2], walls[:, 2:]) - heights)
    wells = (depth * (depth + 1) // 2).sum(axis=1)

    # 平台、凹槽和台阶反映后续特殊形状是否容易落下。
    left, right = delta[:, :-1], delta[:, 1:]
    flat_pair = (delta == 0).any(axis=1)
    notch = ((left == -1) & (right == 1)).any(axis=1)
    ridge = ((left > 0) & (left == -right)).any(axis=1)
    steps = (delta == 1).any(axis=1).astype(int) + (delta == -1).any(axis=1)
    triple = ((left == 0) & (right == 0)).any(axis=1)
    gaps = (boards.sum(axis=2) == width - 1).sum(axis=1)
    values = np.column_stack((
        lines ** 2 + 1 / WIDTH, holes.sum(axis=(1, 2)), np.abs(delta).sum(axis=1), total, peak,
        hole_rows, covers, horizontal, vertical, wells, gaps,
        flat_pair, notch, ridge, steps, triple,
    )).astype(np.float32)
    np.sqrt(values[:, 1:], out=values[:, 1:])
    return values

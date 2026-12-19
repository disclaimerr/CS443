"""Task B 的候选棋盘特征。顺序和缩放系数与两份 DQN 权重保持一致。"""
import numpy as np

from src.features import count_changes


COLUMNS = (
    "lines_cleared", "holes", "bumpiness", "total_height", "peak", "hole_rows",
    "covering_blocks", "row_transitions", "column_transitions", "well_sum",
    "multi_line_bonus", "flat_pair", "shallow_notch", "ridge", "unit_steps", "flat_triple",
)
SCALES = (2, 10, 20, 120, 15, 6, 20, 20, 12, 10, 4, 3, 3, 3, 3, 3)
PRIOR = (-2, -3, -.2, 0, -.5, -3, -.8, -1, -1, -.45, 4, 2, 5, 2, 2, 1.5)

SEARCH_COLUMNS = COLUMNS + ("high_stack", "edge_occupied", "edge_height", "spawn_failure")
SEARCH_SCALES = SCALES + (6, 1, 12, 1)
SEARCH_PRIOR = (
    -5.9, -4.5, -.3, 0, -.8, -4, -.5, -.95, -1.1, -.24, 3.2, 2, 3.8, 2.5,
    2.7, 1.8, -2.5, 0, 0, -200,
)


def board_features(boards, lines, *, search=False):
    """从消行后的棋盘还原几何特征，真实落点和假想落点共用。"""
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
    values = (
        lines, holes.sum(axis=(1, 2)), np.abs(delta).sum(axis=1), total, peak,
        hole_rows, covers, horizontal, vertical, wells, lines * (lines - 1),
        flat_pair, notch, ridge, steps, triple,
    )
    if search:
        edge = heights[:, -1]
        values += (np.maximum(peak - 9, 0), edge > 0, edge, np.zeros_like(edge))
    return np.column_stack(values).astype(np.float32)

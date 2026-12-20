"""可选的 Task B 训练加速。正式评估和 run.py 始终使用课程原始接口。"""
from functools import lru_cache

import numpy as np
from numba import njit

from src.dqn_agent import DQNAgent
from src.dqn_features import COLUMNS, WIDTH
from src.dqn_search import PlacementSearch, _drop
from tetris_gymnasium.course import CourseTetrisEnv, TASK_PROFILES
from tetris_gymnasium.desktop.core import BoardSnapshot, enumerate_placements


@lru_cache(maxsize=10)
def _empty_paths(shape):
    """顶部畅通时，平移和旋转的 BFS 动作序列只与当前形状有关。"""
    from tetris_gymnasium.desktop.core import make_pieces
    profile = TASK_PROFILES["B"]
    piece = next(p for p in make_pieces(profile["piece_set"])
                 if (p.matrix != 0).tobytes() == shape)
    height = profile["height"]
    empty = np.pad(np.zeros((height, WIDTH), np.uint8), ((0, 4), (4, 4)), constant_values=1)
    x = WIDTH // 2 - len(piece.matrix) // 2 + 4
    paths = enumerate_placements(BoardSnapshot(empty, piece, x, 0, WIDTH, height, 4))
    layouts = []
    for placement in paths:
        y, x = np.nonzero(placement.board)
        layouts.append(np.column_stack((y - y.min(), x)))
    return paths, np.stack(layouts)


class TrainingEnv(CourseTetrisEnv):
    """只加速候选生成。reset、step、消行、计分及结束条件全部沿用课程环境。"""
    def __init__(self):
        super().__init__(**TASK_PROFILES["B"], action_mode="placements")

    def _refresh(self):
        if self._done or self.session.over:
            return super()._refresh()
        snapshot = self.session.snapshot()
        pad = snapshot.padding
        board = snapshot.board[:self.height, pad:-pad] != 0
        if board[:4].any():
            return super()._refresh()
        # 课程 step 只使用 _choices 中的动作序列。观测须基于本步真实棋盘重新计算。
        paths, layouts = _empty_paths((snapshot.piece.matrix != 0).tobytes())
        boards, lines = _drop(board[None], layouts)
        heights = np.where(boards.any(axis=1), self.height - boards.argmax(axis=1), 0)
        total = heights.sum(axis=1)
        n = len(paths)
        self._choices = paths
        self._mask[:n], self._mask[n:] = 1, 0
        self._boards[:n], self._boards[n:] = boards, 0
        self._features[:n, 0] = lines
        self._features[:n, 1] = total - boards.sum(axis=(1, 2))
        self._features[:n, 2] = np.abs(np.diff(heights, axis=1)).sum(axis=1)
        self._features[:n, 3] = total
        self._features[n:] = 0


@njit(cache=True)
def _counts(boards, values):
    """一次扫描计算 dqn_features.board_features 中的几何计数。"""
    count, height, width = boards.shape
    heights = np.empty(width + 2, np.int64)
    heights[0] = heights[-1] = height
    for i in range(count):
        heights[1:-1] = 0
        # 当前列在最近一个洞上方、尚未计入覆盖数的方格数。
        pending = np.zeros(width, np.int64)
        holes = rows = covers = horizontal = vertical = gaps = 0
        for y in range(height):
            left = True
            filled = 0
            has_hole = False
            for x in range(width):
                cell = boards[i, y, x] != 0
                horizontal += left != cell
                left = cell
                above = y > 0 and boards[i, y - 1, x] != 0
                vertical += above != cell
                if cell:
                    filled += 1
                    pending[x] += 1
                    if heights[x + 1] == 0:
                        heights[x + 1] = height - y
                elif heights[x + 1]:
                    holes += 1
                    has_hole = True
                    covers += pending[x]
                    pending[x] = 0
            horizontal += not left
            rows += has_hole
            gaps += filled == width - 1
        bump = wells = peak = total = 0
        pair = notch = ridge = up = down = triple = False
        for x in range(1, width + 1):
            vertical += boards[i, -1, x - 1] == 0
            h = heights[x]
            total += h
            peak = max(peak, h)
            depth = max(0, min(heights[x - 1], heights[x + 1]) - h)
            wells += depth * (depth + 1) // 2
            if x < width:
                d = heights[x + 1] - h
                bump += abs(d)
                pair |= d == 0
                up |= d == 1
                down |= d == -1
                if x > 1:
                    p = h - heights[x - 1]
                    notch |= p == -1 and d == 1
                    ridge |= p > 0 and p == -d
                    triple |= p == 0 and d == 0
        values[i, 1] = holes
        values[i, 2] = bump
        values[i, 3] = total
        values[i, 4] = peak
        values[i, 5] = rows
        values[i, 6] = covers
        values[i, 7] = horizontal - 2 * height
        values[i, 8] = vertical - width
        values[i, 9] = wells
        values[i, 10] = gaps
        values[i, 11] = pair
        values[i, 12] = notch
        values[i, 13] = ridge
        values[i, 14] = int(up) + int(down)
        values[i, 15] = triple


def encode(boards, lines):
    values = np.empty((len(boards), len(COLUMNS)), np.float32)
    values[:, 0] = lines ** 2 + 1 / WIDTH
    _counts(boards, values)
    np.sqrt(values[:, 1:], out=values[:, 1:])
    return values


@njit(cache=True)
def _blocked(board, cells, y, x):
    for j in range(len(cells)):
        r, c = y + cells[j, 0], x + cells[j, 1]
        if c < 0 or c >= board.shape[1] or r >= board.shape[0] or board[r, c]:
            return True
    return False


@njit(cache=True)
def _reachable(board, rotations, spawn):
    """只对假想下一块做顶部 BFS，按课程的左、右、正转、反转顺序去重。"""
    h, w = board.shape
    boards = np.empty((4 * w, h, w), np.uint8)
    lines = np.zeros(4 * w, np.int64)
    if _blocked(board, rotations[0], 0, spawn):
        return boards[:0], lines[:0]
    queue = [(spawn, 0)]
    visited = {(spawn, 0)}
    landed = set()
    n = 0
    for x, rotation in queue:
        cells = rotations[rotation]
        y = 0
        while not _blocked(board, cells, y + 1, x):
            y += 1
        # 每格的行优先编号小于 256。按坐标顺序编码落点以合并对称旋转。
        key = 0
        for j in range(len(cells)):
            key = key * 256 + (y + cells[j, 0]) * w + x + cells[j, 1]
        if key not in landed:
            landed.add(key)
            boards[n] = board
            for j in range(len(cells)):
                boards[n, y + cells[j, 0], x + cells[j, 1]] = 1
            for row in range(h - 1, -1, -1):
                if boards[n, row].all():
                    lines[n] += 1
                elif lines[n]:
                    boards[n, row + lines[n]] = boards[n, row]
            boards[n, :lines[n]] = 0
            n += 1
        for dx, dr in ((-1, 0), (1, 0), (0, 1), (0, -1)):
            nx, nr = x + dx, (rotation + dr) % 4
            if (nx, nr) not in visited and not _blocked(board, rotations[nr], 0, nx):
                visited.add((nx, nr))
                queue.append((nx, nr))
    return boards[:n], lines[:n]


class FastSearch(PlacementSearch):
    def __init__(self, width):
        super().__init__(width)
        self.rotations = [np.stack([np.argwhere(np.rot90(p.matrix, k)) for k in range(4)])
                          for p in self.pieces]

    def _crowded(self, board, piece_id, predict):
        spawn = WIDTH // 2 - len(self.pieces[piece_id].matrix) // 2
        boards, lines = _reachable(board, self.rotations[piece_id], spawn)
        return predict(boards, lines).max() if len(lines) else 0.0


class FastAgent(DQNAgent):
    encode = staticmethod(encode)
    search_class = FastSearch

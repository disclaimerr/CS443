"""Task B 两步搜索。只从公开的候选棋盘和团队 PieceBag 推演。"""
import numpy as np

from src.dqn_features import SEARCH_COLUMNS, SEARCH_PRIOR, SEARCH_SCALES, board_features
from src.features import shapes
from tetris_gymnasium.course import TASK_PROFILES
from tetris_gymnasium.desktop.core import BoardSnapshot, enumerate_placements, make_pieces


LOOKAHEAD = 0.92
LINE_COLUMNS = [SEARCH_COLUMNS.index(name) for name in ("lines_cleared", "multi_line_bonus")]


def _landings(matrix, width):
    """出生区畅通时可达的所有不同朝向、横坐标，坐标相对实体左上角。"""
    layouts = []
    seen = set()
    for rotation in range(4):
        y, x = np.nonzero(np.rot90(matrix, rotation))
        y, x = y - y.min(), x - x.min()
        key = tuple(zip(y, x))
        if key in seen:
            continue
        seen.add(key)
        for offset in range(width - x.max()):
            # 统一成 5 个坐标，四格块重复一个格子不影响占用或碰撞。
            layouts.append(np.resize(np.stack((y, x + offset), axis=1), (5, 2)))
    return np.asarray(layouts)


def _drop(boards, layouts):
    """同时硬降多个假设方块。调用方已检查最上面四行为空。"""
    count, height, width = boards.shape
    roof = np.where(boards.any(axis=1), boards.argmax(axis=1), height)
    dy, x = layouts[:, :, 0], layouts[:, :, 1]
    y = (roof[:, x] - dy).min(axis=2) - 1
    landed = np.repeat(boards, len(layouts), axis=0)
    rows = y[:, :, None] + dy
    indices = np.arange(len(landed)).reshape(count, len(layouts), 1)
    landed[indices, rows, x] = 1
    full = landed.all(axis=2)
    lines = full.sum(axis=1)
    if lines.any():
        # 未消除的行保持顺序，向下紧靠底部。
        changed = lines > 0
        kept = landed[changed][~full[changed]]
        landed[changed] = 0
        indices, dest = np.nonzero(np.arange(height) >= lines[changed, None])
        landed[np.flatnonzero(changed)[indices], dest] = kept
    return landed, lines


class PlacementSearch:
    def __init__(self, width=5):
        profile = TASK_PROFILES["B"]
        if not 1 <= width <= profile["width"] * 4:
            raise ValueError("Task B search width must be in [1, 48]")
        self.width = width
        self.prior = np.asarray(SEARCH_PRIOR, dtype=np.float32)
        self.pieces = make_pieces(profile["piece_set"])
        self.layouts = [_landings(p.matrix, profile["width"]) for p in self.pieces]

        # PieceBag 从 I、J、L 开始，课程环境从 I、O、T 开始。用形状对齐两种编号。
        bag_indices = []
        for piece in self.pieces:
            matrix = np.zeros((4, 4), dtype=np.uint8)
            n = len(piece.matrix)
            matrix[:n, :n] = piece.matrix != 0
            shape = tuple("".join(map(str, row)) for row in matrix)
            bag_indices.append(shapes.index(shape))
        self.bag_indices = np.array(bag_indices)

    def possible_pieces(self, seen):
        remaining = np.flatnonzero(seen[self.bag_indices] == 0)
        # 第十块已出现，下一块属于新的完整袋。
        return remaining if remaining.size else np.arange(len(self.pieces))

    def _crowded(self, board, piece_id):
        """高堆积时顶部横移或旋转可能被挡住，改用课程 BFS 严格检查可达性。"""
        piece = self.pieces[piece_id]
        height, width = board.shape
        n = len(piece.matrix)
        x = width // 2 - n // 2
        if (board[:n, x:x + n] & piece.matrix).any():
            failed = np.zeros(len(SEARCH_COLUMNS), dtype=np.float32)
            failed[-1] = 1
            return failed
        # 引擎的 1 表示墙体，已落定的方格用 2 表示。
        padded = np.pad(board * 2, ((0, 4), (4, 4)), constant_values=1)
        choices = enumerate_placements(BoardSnapshot(padded, piece, x + 4, 0, width, height, 4))
        features = board_features(np.stack([p.board for p in choices]),
                                  np.array([p.lines for p in choices]), search=True)
        return features[(features @ self.prior).argmax()]

    def expected_features(self, boards, possible):
        """每一种可能的下一块独立选最佳落点，然后对各块等概率求期望。"""
        expected = np.empty((len(boards), len(SEARCH_COLUMNS)), dtype=np.float32)
        crowded = boards[:, :4].any(axis=(1, 2))
        for i in np.flatnonzero(crowded):
            expected[i] = np.mean([self._crowded(boards[i], k) for k in possible], axis=0)
        if not crowded.all():
            groups = [self.layouts[k] for k in possible]
            layouts = np.concatenate(groups)
            landed, lines = _drop(boards[~crowded], layouts)
            values = board_features(landed, lines, search=True).reshape(-1, len(layouts), len(SEARCH_COLUMNS))
            scores = values @ self.prior
            best = []
            start = 0
            for group in groups:
                end = start + len(group)
                indices = start + scores[:, start:end].argmax(axis=1)
                best.append(values[np.arange(len(values)), indices])
                start = end
            expected[~crowded] = np.mean(best, axis=0)
        return expected

    def prepare(self, a, b, c, d, seen):
        """a 为基础特征，b 为合法掩码，c 为候选棋盘，d 为剩余块数比例。"""
        valid = np.flatnonzero(b)
        lines = a[valid, 0]
        raw = board_features(c[valid], lines, search=True)
        if round(d * TASK_PROFILES["B"]["max_pieces"]) == 1:
            keep = np.flatnonzero(lines == lines.max())
        else:
            keep = np.argsort(-(raw @ self.prior), kind="stable")[:self.width]
            future = self.expected_features(c[valid[keep]], self.possible_pieces(seen))
            # 本步消行完整保留一次，其余特征以第二步的期望棋盘为主。
            future[:, LINE_COLUMNS] += raw[keep][:, LINE_COLUMNS]
            raw[keep] = (1 - LOOKAHEAD) * raw[keep] + LOOKAHEAD * future

        # 保留原始动作编号，Agent 的探索与 Double DQN 更新都使用剪枝后的掩码。
        features = np.zeros((len(b), len(SEARCH_COLUMNS)), dtype=np.float32)
        mask = np.zeros_like(b)
        features[valid[keep]] = raw[keep] / SEARCH_SCALES
        mask[valid[keep]] = 1
        return features, mask


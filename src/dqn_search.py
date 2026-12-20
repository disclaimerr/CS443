"""Task B 两步搜索。只从公开的候选棋盘和团队 PieceBag 推演。"""
import numpy as np

from src.features import shapes
from tetris_gymnasium.course import TASK_PROFILES
from tetris_gymnasium.desktop.core import BoardSnapshot, enumerate_placements, make_pieces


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

    def _crowded(self, board, piece_id, predict):
        """顶部有遮挡时，用课程 BFS 检查可达性。出生失败的分支没有后续回报。"""
        piece = self.pieces[piece_id]
        height, width = board.shape
        n = len(piece.matrix)
        x = width // 2 - n // 2
        if np.any(board[:n, x:x + n] & (piece.matrix != 0)):
            return 0.0
        padded = np.pad(board * 2, ((0, 4), (4, 4)), constant_values=1)
        choices = enumerate_placements(BoardSnapshot(padded, piece, x + 4, 0, width, height, 4))
        boards = np.stack([p.board for p in choices])
        lines = np.array([p.lines for p in choices])
        return predict(boards, lines).max()

    def expected_q(self, boards, possible, predict):
        """先对每种下一块取最大合法 Q，再按袋内剩余种类等概率求期望。"""
        expected = np.empty(len(boards), dtype=np.float32)
        crowded = boards[:, :4].any(axis=(1, 2))
        for i in np.flatnonzero(crowded):
            expected[i] = np.mean([self._crowded(boards[i], k, predict) for k in possible])
        if not crowded.all():
            groups = [self.layouts[k] for k in possible]
            layouts = np.concatenate(groups)
            landed, lines = _drop(boards[~crowded], layouts)
            scores = predict(landed, lines).reshape(-1, len(layouts))
            # 同一种方块的所有朝向和落点在相邻列中，各种方块的落点数可以不同。
            starts = np.cumsum([0] + [len(group) for group in groups[:-1]])
            best = np.maximum.reduceat(scores, starts, axis=1)
            expected[~crowded] = best.mean(axis=1)
        return expected

    def choose(self, valid, q, rewards, boards, seen, gamma, predict):
        """用在线网络筛选根动作，再用一步 Bellman 展开重新排序。"""
        roots = valid[np.argsort(-q[valid], kind="stable")[:self.width]]
        if len(roots) == 1:
            return int(roots[0])
        future = self.expected_q(boards[roots], self.possible_pieces(seen), predict)
        values = rewards[roots] + gamma * future
        return int(roots[values.argmax()])


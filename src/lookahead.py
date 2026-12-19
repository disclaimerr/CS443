"""Task B 的落点模拟，只使用传入的棋盘和假设出现的方块。"""

from functools import cache, lru_cache

import numpy as np

from src.features import shapes


HEIGHT, WIDTH = 20, 12
CAPACITY = WIDTH * 4


@cache
def _positions(piece_id):
    """预先算好各个朝向和横坐标对应的格子，以及一步能到达的位置。"""
    # shapes 为了识别方块补到了 4×4，旋转前需要恢复原来的大小。
    size = {0: 4, 3: 2}.get(piece_id, 3)  # I 是 4×4，O 是 2×2
    matrix = np.array([list(row) for row in shapes[piece_id]])[:size, :size]
    rotations = [np.nonzero(np.rot90(matrix, r) == "1") for r in range(4)]
    if np.array_equal(matrix, np.rot90(matrix)):
        rotations = rotations[:1]

    # 第 0 项是出生位置。遍历时把新发现的位置加入队尾。
    start = (WIDTH // 2 - size // 2, 0)
    states = [start]
    indices = {start: 0}
    neighbors = []
    rows, columns, groups = [], [], []
    for x, rotation in states:
        dy, dx = rotations[rotation]
        occupied_cols = dx + x
        rows.append(dy)
        columns.append(occupied_cols)
        # 同一落点可能由不同旋转得到，例如 I 块转两次后只上下错开一格。
        groups.append((tuple(dy - dy.min()), tuple(occupied_cols)))

        moves = []
        # 和课程环境保持相同的搜索顺序，保证候选编号一致。
        candidates = ((x - 1, rotation), (x + 1, rotation),
                      (x, rotation + 1), (x, rotation - 1))
        for nx, nr in candidates:
            nr %= len(rotations)
            cols = rotations[nr][1] + nx
            if cols.min() < 0 or cols.max() >= WIDTH:
                continue
            if (nx, nr) not in indices:
                indices[nx, nr] = len(states)
                states.append((nx, nr))
            moves.append(indices[nx, nr])
        neighbors.append(moves)

    return np.array(rows), np.array(columns), neighbors, groups


def spawn_blocked(boards, piece_id):
    """下一块刚出生就和棋盘重叠的分支会爆顶。"""
    rows, cols, _, _ = _positions(piece_id)
    return np.asarray(boards)[:, rows[0], cols[0]].any(axis=1)


@lru_cache(maxsize=256)
def _reachable(piece_id, blocked):
    """只在顶部移动和旋转。顶部的障碍相同时，可以复用已有的搜索结果。"""
    _, _, neighbors, groups = _positions(piece_id)
    if blocked[0]:
        return np.empty(0, dtype=np.intp)

    queue = [0]
    visited = {0}
    seen_landings = set()
    choices = []
    for pos in queue:
        # 重复的落点只保留一次，但仍要从这个位置继续搜索。
        if groups[pos] not in seen_landings:
            seen_landings.add(groups[pos])
            choices.append(pos)
        for other in neighbors[pos]:
            if other not in visited and not blocked[other]:
                queue.append(other)
                visited.add(other)
    return np.array(choices, dtype=np.intp)


def _drop_distances(boards, rows, cols):
    """方块所有格子中最先碰到障碍的那一格决定落点。负数表示起点被挡住。"""
    # 补一行地板，保证空列也能找到第一个障碍。
    padded = np.ones((len(boards), HEIGHT + 1, WIDTH), dtype=np.uint8)
    padded[:, :HEIGHT] = boards
    if not boards[:, :4].any():
        # 顶部是空的，所有位置都能共用每列的第一个障碍。
        first = padded.argmax(axis=1)
        return (first[:, cols] - rows).min(axis=2) - 1

    # 快满时，方块上方可能已有积木。只检查每一格自身及其下方。
    distances = np.stack([padded[:, r:].argmax(axis=1) for r in range(4)], axis=1)
    return distances[:, rows, cols].min(axis=2) - 1


def next_boards(boards, piece_id):
    """对一批 0/1 棋盘试放同一种方块，返回四维特征、合法动作掩码和消行后的棋盘。"""
    boards = np.asarray(boards, dtype=np.uint8)
    n = len(boards)
    features = np.zeros((n, CAPACITY, 4), dtype=np.float32)
    mask = np.zeros((n, CAPACITY), dtype=bool)
    after = np.zeros((n, CAPACITY, HEIGHT, WIDTH), dtype=np.uint8)

    rows, cols, _, _ = _positions(piece_id)
    drop = _drop_distances(boards, rows, cols)
    choices = [_reachable(piece_id, blocked.tobytes()) for blocked in drop < 0]
    for i, valid in enumerate(choices):
        mask[i, :len(valid)] = True
    if not mask.any():
        return features, mask, after

    # 每个合法落点复制一份原棋盘。source 和 action 记录对应的棋盘和动作编号。
    source, action = np.nonzero(mask)
    pos = np.concatenate(choices)
    landed = boards[source]
    y = rows[pos] + drop[source, pos, None]
    landed[np.arange(len(pos))[:, None], y, cols[pos]] = 1

    # 只处理有消行的落点，把保留的行下移，顶部补空行。
    full = landed.all(axis=2)
    lines = full.sum(axis=1)
    for i in np.flatnonzero(lines):
        landed[i, lines[i]:] = landed[i, ~full[i]]
        landed[i, :lines[i]] = 0

    # 每列从第一个方块到底部的格子数就是列高。总高度减去实心格数得到洞数。
    heights = np.maximum.accumulate(landed, axis=1).sum(axis=1, dtype=np.int16)
    total = heights.sum(axis=1)
    # 每张原棋盘只数一次，再加上本次方块的格数，减去消掉的整行。
    occupied = np.count_nonzero(boards, axis=(1, 2))
    piece_size = rows.shape[1]
    holes = total - (occupied[source] + piece_size - lines * WIDTH)
    bumpiness = np.abs(np.diff(heights, axis=1)).sum(axis=1)
    features[source, action] = np.column_stack((lines, holes, bumpiness, total))
    after[source, action] = landed
    return features, mask, after

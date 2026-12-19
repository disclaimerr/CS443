
import numpy as np
import torch

from src.features import readinfo, placement_features
from src.lookahead import next_boards, spawn_blocked
from tetris_gymnasium.desktop.core import GameSession, enumerate_placements


game=GameSession(0)  # 创建一个专门用于模拟的游戏
sim=game.env
shapes=[]


for aa in sim.tetrominoes:
    shape = np.zeros((4, 4))
    x, y=aa.matrix.shape
    for i in range(x):
        for j in range(y):
            if aa.matrix[i][j]!=0:
                a=1
            else:
                a=0
            shape[i][j]=a                    #老师提供的七种方块统一转换成4×4的矩阵，存进一个列表。
    shapes.append(shape)


def get_id(shape):
    # 判断方块是什么形状

    for i in range(7):
        a=0
        for j in range(4):
            for k in range(4):
                if shape[j][k]==shapes[i][j][k]:        #这里在判断形状，然后反正就是说如果两个数组是完全一样的，那就说明是中国形状
                    a=a+1

        if a==16:
            return i


def get_q(player, a, c, d):
    # 让神经网络给各种放法打分
    aa=player.build_input(a, c, d)
    x=torch.tensor(aa)  #NumPy 数组转换成 PyTorch 能够处理的 Tensor
    result=player.online_net(x) #让神经网络评分
    q=np.zeros(40)
    for i in range(len(q)):
        aaa=result[i][0]
        aaa=aaa.item()
        q[i]=aaa

    return q


def third_pieces(current, preview, n, seen):   #老是的代码属于7袋随机，也就是说必须出完一套完整的组合才会进入下一步
    # 判断第三个方块可能是什么

    # 每7个方块重新开始一袋
    if n % 7==0:
        seen.clear()
    # 记录已经出现的方块
    if current not in seen:
        seen.append(current)
    used=seen+[preview]

    # 当前是这一袋的最后一个方块
    # 下一块已经属于新的一袋
    if n % 7==6:
        used=[preview]

    possible=[]

    for i in range(7):
        if i not in used:
            possible.append(i)

    # 如果一袋已经用完
    # 那么第三块可以是任意一种
    if len(possible)==0:
        possible=list(range(7))

    return possible




def penalty(board, features):    #惩罚函数,这里包含了4中惩罚，第一种空洞惩罚，如果棋盘上有空洞，你就要扣分。第二种，棋盘很崎岖，你就要扣分。第三座，如果最右边一行有方块，跟是要狠狠扣分了，最后一种就是不能有列高度的峰。

    height = [0] * 10

    # 计算每一列的高度
    for x in range(10):
        for y in range(20):
            if board[y][x] != 0:
                height[x] = 20 - y
                break

    # 空洞惩罚
    cost = 150 * int(features[1])

    # 前九列尽量平整
    for x in range(8):
        cost += 10 * abs(height[x] - height[x+1])

    # 最右边一列尽量留给长条
    if height[9] > 0:
        cost += 250

    # 防止堆得太高
    if max(height) > 8:
        cost += 10 * (max(height) - 8) ** 2

    return cost




def future_score(player, board, preview, possible, n, use_well):
    # 模拟下一块，计算未来收益

    # 给棋盘加上老师环境要求的边界
    sim.board=np.pad(board * 2,((0, 4), (4, 4)),constant_values=1)
    # 把下一块放进模拟环境
    sim.active_tetromino=sim.tetrominoes[preview]
    sim.reset_tetromino_position()

    if sim.collision(sim.active_tetromino, sim.x, sim.y):   #选择不能爆顶
        return -99999



    # 调用老师的函数得到下一块所有可能的放法
    moves=enumerate_placements(game.snapshot())



    # 重新建立一个40行4列的数组
    a=np.zeros((40, 4))

    for i in range(len(moves)):
        a[i]=moves[i].features

    # 如果下一块是最后一个方块
    if n==198:
        lines=0

        for i in range(len(moves)):
            if a[i][0]>lines:
                lines=a[i][0] #        #游戏快结束时，就是怎么高怎么来了

        return 10 * lines ** 2 + 1

    costs=np.zeros(40)

    if use_well:
        for j in range(len(moves)):
            costs[j]=penalty(moves[j].board, a[j])   #这里就是在经计算每一种动作的的惩罚

    # 更新剩余方块比例
    d=(199-n)/200

    total=0

    # 分别假设第三块是不同的形状
    for i in possible:
        c = []

        for x in range(4):
            for y in range(4):
                c.append(shapes[i][x][y])

        c=np.array(c)                            #把c展成1维

        q=get_q(player, a, c, d)    #圣经网络评分
        q=q - costs

        aa=q[0]

        for j in range(len(moves)):
            if q[j]>aa:
                aa=q[j]



        # 累加最高评分
        total=total + aa
        average=total/len(possible)

    return average

def search(player, gamedata, info, seen):
    # 最终选择一个最好的动作
    a, b, c, d=readinfo(gamedata, info)
    n=info["pieces"]
    current=get_id(gamedata["current_piece"])
    preview=get_id(gamedata["next_piece"])
    possible=third_pieces(current, preview, n, seen)

    # 让神经网络对当前方块进行评分

    q=get_q(player, a, c, d) 
    use_well=True

    if n>=195:
        use_well = False   #游戏快结束的话就不开天眼了

    if gamedata["board"][:10].any():
# 棋盘高度超过10格，关闭留井策略
        use_well = False


            # 给神经网络的评分加上惩罚
    if use_well:
        for i in range(40):
            if b[i]==1:
                board=gamedata["candidate_boards"][i]
                q[i]=q[i] - penalty(board, a[i])

    choices=[]

    # 按照分数从大到小排序
    order = []


    for i in range(40):
        order.append(i)

# 排序
    for i in range(39):
        for j in range(39-i):
            if q[order[j]] < q[order[j+1]]:

                temp=order[j]
                order[j]=order[j+1]
                order[j+1]=temp

    # 选择评分最高的5个合法动作
    for i in order:
        if b[i]==1:
            choices.append(int(i))
        if len(choices)==5:
            break

    best_score = -9999999
    best_action = 0

    # 分别计算这5个动作的收益
    for i in choices:

        # 当前方块的奖励
        score=10 * int(a[i, 0]) ** 2 + 1

        # 如果还有下一块
        if n < 199:
            board=gamedata["candidate_boards"][i]
            future=future_score(player, board, preview, possible, n, use_well)
            score=score + player.gamma * future

        # 记录目前最好的动作
        if score>best_score:
            best_score=score
            best_action=i

    return best_action


def possible_b(seen):
    # 一袋用完，下一块就可以是任意一种
    if seen.all():
        return np.arange(10)
    return np.flatnonzero(seen == 0)

def mark_b(seen, piece):
    # 只修改模拟用的记录，不能影响真实的 PieceBag
    bag = np.zeros_like(seen) if seen.all() else seen.copy()
    bag[piece] = 1
    return bag

def reward_b(row, old_depth):
    # 和 train.py 里一样，埋深加两倍洞数等于 covers + holes
    depth = row[5] + row[2]
    cost = min(0.1, 0.01 * max(0, depth - old_depth))
    reward = (12 * row[1] + 1) / 100 - cost
    return reward, depth


def tree_log_prob(logits, draws):

    scores = logits
    total = 0

    for i in range(draws.size(-1)):

        action = draws[..., i]

        valid = action >= 0

        index = action.clamp_min(0).unsqueeze(-1)

        scores = scores.masked_fill(~valid.unsqueeze(-1), 0)

        logp = torch.log_softmax(scores, dim=-1)

        chosen = logp.gather(-1, index).squeeze(-1)

        total = total + chosen.masked_fill(~valid, 0)

        # 已经抽过的动作不能再抽
        scores = scores.scatter(-1, index, -torch.inf)

    return total.sum(dim=-1)


@torch.no_grad()
def search_b(player, gamedata, info, seen, rng, training=False):

    gamma = 0.995
    left = 300 - info["pieces"]

    if training:
        inputs = []
        masks = np.zeros((41, 48), dtype=bool)
        draws = np.full((41, 4), -1, dtype=np.int64)
        all_logits = torch.full((41, 48), -torch.inf)

    def predict(a, b, c, d, bag):
        x, mask = placement_features(a, b, c, d, bag)
        logits, value = player(torch.from_numpy(x), torch.from_numpy(mask))
        return x, logits, value.item()

    def sample(x, logits, n):

        valid = torch.isfinite(logits)
        ids = np.flatnonzero(valid.numpy())

        p = logits[valid].double().softmax(0).numpy()

        chosen = rng.choice(ids, min(n, len(ids)),
                            replace=False, p=p)

        if training:

            i = len(inputs)

            inputs.append(x[ids])

            masks[i, ids] = True

            draws[i, :len(chosen)] = chosen

            all_logits[i, :len(logits)] = logits

        return chosen

    def simulate(boards, piece, bag, remaining):
        # 同一种假想方块一次试完所有棋盘。每个棋盘仍有 48 个动作位置。
        a, mask, after = next_boards(boards, piece)
        x, _ = placement_features(
            a.reshape(-1, 4), mask.ravel(), after.reshape(-1, 20, 12),
            remaining / 300, bag
        )
        x = x.reshape(*mask.shape, 38)
        return x, mask, after

    def future(boards, piece, bag, remaining, depths, third):
        # 第二块出生时就可能爆顶。放满 300 块时也先判断爆顶。
        blocked = spawn_blocked(boards, piece)
        scores = np.where(blocked, -1 - 0.07 * remaining, 0.0)
        if remaining == 0 or blocked.all():
            return scores

        x2, mask2, after = simulate(boards, piece, bag, remaining)

        # 只给有效落点算 Actor，保留原来逐个棋盘的采样顺序。
        parents = []
        rewards = []
        leaves = []
        for k in np.flatnonzero(~blocked):
            scores[k] = -np.inf
            n = int(mask2[k].sum())
            inputs = torch.from_numpy(x2[k, :n]) / player.scale
            logits = player.actor(inputs).squeeze(-1)
            for j in sample(x2[k], logits, 2):
                r2, _ = reward_b(x2[k, j], depths[k])
                parents.append(k)
                rewards.append(r2)
                leaves.append(after[k, j])

        # 第三块只用来计算第二步之后的 Critic 估值。
        left_after = remaining - 1
        blocked = spawn_blocked(leaves, third)
        tail = np.where(blocked, -1 - 0.07 * left_after, 0.0)
        if left_after > 0 and not blocked.all():
            next_bag = mark_b(bag, third)
            x3, mask3, _ = simulate(leaves, third, next_bag, left_after)
            # 和 PPOAgent.forward 一样，用有效动作的平均特征估值。
            for i in np.flatnonzero(~blocked):
                n = int(mask3[i].sum())
                inputs = torch.from_numpy(x3[i, :n]) / player.scale
                tail[i] = gamma * player.critic(inputs.mean(dim=0)).item()

        for k, r2, value in zip(parents, rewards, tail):
            scores[k] = max(scores[k], gamma * (r2 + value))
        return scores

    # 当前真实棋盘的洞深，用于算第一步增加了多少
    board = gamedata["board"]
    above = board.cumsum(axis=0)
    holes = (above > 0) & (board == 0)
    old_depth = float((above[holes] + 1).sum())

    a, b, c, d = readinfo(gamedata, info, "B")
    x, logits, value = predict(a, b, c, d, seen)
    roots = sample(x, logits, 4)
    # 第一步的奖励和下一块的形状无关，只算一次。
    first = [reward_b(x[i], old_depth) for i in roots]
    rewards, depths = zip(*first)
    boards = c[roots]
    pieces = possible_b(seen)
    scores = np.zeros(len(roots))
    for piece in pieces:
        bag = mark_b(seen, piece)
        # 同一种第二块下，四个候选共用一个假想第三块
        third = rng.choice(possible_b(bag))
        scores += rewards + future(boards, piece, bag, left - 1, depths, third)
    # 每种第二块先选更好的放法，再在所有可能的第二块之间求平均
    scores /= len(pieces)
    action = int(roots[scores.argmax()])

    if not training:
        return action

    logp = tree_log_prob(all_logits, torch.from_numpy(draws))

    depth = float(x[action, 5] + x[action, 2])

    record = (
        np.concatenate(inputs),
        masks,
        draws,
        logp.item(),
        value
    )

    return action, depth, record

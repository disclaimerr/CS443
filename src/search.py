
import numpy as np
import torch

from src.features import readinfo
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

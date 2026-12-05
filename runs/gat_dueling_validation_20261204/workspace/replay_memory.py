import random
from collections import namedtuple
import math
import json
import os
from operator import itemgetter
import torch
import math
import json
import torch.nn.functional as F
import numpy as np

'''Open file Setting.json which contains learning parameters. '''
#main_dir = os.path.dirname(os.path.realpath(__file__))
#main_dir = main_dir + '/'
with open('Setting.json') as f:
    setting = json.load(f)


'''创建tuple类用于容纳过往的训练经验
Tuple class created to contain elements for experiences'''

Experience = namedtuple(
    'Experience',
    ('state', 'action', 'next_state', 'reward', 'graph_state', 'next_graph_state',
     'next_action_mask'),
    defaults=(None, None, None)
)

# No one-hot features or dense N x N arrays are duplicated in replay.
# Edges are undirected, stored once; queues remain specific to each decision.
GraphSnapshot = namedtuple('GraphSnapshot', ('queues', 'edge_index', 'edge_delay'))


def freeze_graph(snapshot):
    if snapshot is None:
        return None
    return GraphSnapshot(*(value.detach().cpu().clone() for value in snapshot))


def batch_graph_snapshots(snapshots, device):
    if isinstance(snapshots, dict):
        return {key: value.to(device) for key, value in snapshots.items()}
    if isinstance(snapshots, GraphSnapshot):
        snapshots = [snapshots]
    if not snapshots or any(snapshot is None for snapshot in snapshots):
        raise ValueError('Dynamic GAT requires a historical graph snapshot for every sample')
    nodes = snapshots[0].queues.shape[0]
    queues = torch.stack([snapshot.queues for snapshot in snapshots]).to(device)
    adjacency = torch.zeros(len(snapshots), nodes, nodes, dtype=torch.bool, device=device)
    delay = torch.zeros(len(snapshots), nodes, nodes, 1, device=device)
    for index, snapshot in enumerate(snapshots):
        if snapshot.queues.shape != (nodes, 2):
            raise ValueError('Inconsistent graph sizes in replay batch')
        edges = snapshot.edge_index.to(device=device, dtype=torch.long)
        if edges.numel():
            left, right = edges
            values = snapshot.edge_delay.to(device)
            adjacency[index, left, right] = adjacency[index, right, left] = True
            delay[index, left, right, 0] = values
            delay[index, right, left, 0] = values
    return {'queues': queues, 'adjacency': adjacency, 'edge_delay': delay}


'''经验重放文件定义了一个经验池用于存储经验
文件包含以下功能：
push：讲经验存入经验池
sample:返回数据包将要前往的下一个节点
take_recent：返回最近的经验
__len__：返回经验池的大小
can_provide_sample：返回布尔值确定是否能够提供经验
update_priorities:更新经验的优先级
    The ReplayMemory file defines a memory bank which contains experiences.
    File contains functions:
        push: push experiences into the memory bank
        sample: returns which next node to send packet to
        take_recent: return most recent experiences
        take_priority: return experiences based on their priority probability
        __len__: return the length of experiences in the memory bank
        can_provide_sample: return a Boolean if able to provide experiences
        update_priorities: update priority probability for experiences
'''


class ReplayMemory(object):

    def __init__(self, capacity):
        self.capacity = capacity
        self.memory = []
        self.position = 0
        self.prob_weight = np.empty(0)
        self.temp_priorities_max = 1
        self.start_provide = 0
        self.epsil = 1 ** -2

    '''
    把*args转换为一条经验并存入self..memory，如果self.memory已经满了就替换掉其中最老的经验
    Turn *args into an Experience and put into self.memory.
    If self.memory is full then replace the element that has been 
    in self.memory the longest.'''

    def push(self, *args):
        experience = Experience(*args)
        experience = experience._replace(graph_state=freeze_graph(experience.graph_state),
                                         next_graph_state=freeze_graph(experience.next_graph_state))
        if experience.next_action_mask is not None:
            experience = experience._replace(
                next_action_mask=experience.next_action_mask.detach().cpu().clone())
        if len(self.memory) < self.capacity:
            self.memory.append(experience)

            # update priority probs
            if self.__len__() >= self.capacity / 4:
                self.prob_weight = np.append(
                    self.prob_weight, max(self.prob_weight, default=1.0))
            else:
                self.prob_weight = np.append(
                    self.prob_weight, self.temp_priorities_max)
        else:
            self.memory[self.position] = experience
            self.prob_weight[self.position] = max(self.prob_weight)
        self.position = (self.position + 1) % self.capacity

    '''
    从self.memory中按照一定规模（batch_size）随机采样一批经验
    Take a random sample of size batch_size from self.memory'''

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    '''
    从self.memory中按照一定规模（batch_size）采样一批最新的经验
    Given size batch_size, take the batch_size most recent Experiences. '''

    def take_recent(self, batch_size):
        ordered = self.memory if len(self.memory) < self.capacity else self.memory[self.position:] + self.memory[:self.position]
        return ordered[-batch_size:]

    '''
    取一个大小为batch_size的样本，其中样本与我们的模型越不同，越有可能被选中
    Take a sample of size batch_size with samples which are more 
    different from our model are more likely to be selected. '''

    def take_priority(self, batch_size):

        ind = random.choices(range(len(self.prob_weight)),
                             k=batch_size, weights=self.prob_weight)

        return [self.memory[index] for index in ind], ind

    '''返回经验池的大小 '''

    def __len__(self):
        return len(self.memory)

    '''return a boolean if able to provide experiences for learning'''

    def can_provide_sample(self, batch_size):
        # print("size: ", len(self.memory), " and ", batch_size)
        self.temp_priorities_max = max(self.prob_weight, default=1.0)
        return self.__len__() >= max(batch_size, math.ceil(self.capacity / 4))

    '''帮助函数，用于升级经验优先级'''

    def update_priorities(self, indices, cur_q, target_q):
        delta = abs(target_q-cur_q)
        self.prob_weight[indices] = delta.detach().cpu().numpy().reshape(-1) + 1e-6

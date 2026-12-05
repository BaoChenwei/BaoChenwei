import os

# 解决OpenMP库冲突问题（必须在导入torch/numpy之前设置）
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['OMP_NUM_THREADS'] = '1'  # 限制OpenMP线程数，避免冲突

from DQN import DQN
from GAT_DQN import GAT_DQN
from replay_memory import ReplayMemory, batch_graph_snapshots
import torch
import torch.nn as nn
import torch.optim as optim
import json 

'''Open file Setting.json which contains learning parameters. '''
main_dir = os.path.dirname(os.path.realpath(__file__))
main_dir = main_dir + '/'
with open(main_dir + 'Setting.json') as f:
    setting = json.load(f)


    ''' 
    该类包含特定目标节点深度Q学习的策略和目标神经网络。
    node_number：这是与每个网络关联的ID，因为每个神经网络都与某个目标节点关联
    network_size：这是我们网络中节点的数量，为我们提供了隐藏层的部分大小
    num_extra：我们将在网络中提供的额外参数的数量（network_size+num_extra=隐藏层大小）
    capacity：我们的神经网络可以采样的最大内存
    
    This class contains the policy and target neural network for a certain destination node deep Q-learning.
    node_number: this is the ID associated with each network, since each neural network is associated with some destination node 
    network_size: this is the number of nodes in our network, gives us part of the size of our hidden layer
    num_extra: the number of extra parameters we will be supplying in our network (network_size + num_extra = hidden layer size)
    capacity: the maximum memories that our neural network can sample from 

    '''
class NeuralNetwork(object):

    def __init__(self, node_number, network_size, num_extra, capacity=setting['DQN']['memory_bank_size'], adjacency_matrix=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        learning_rate = setting['DQN']['optimizer_learning_rate']
        self.ID = node_number
        self.use_gat = setting['DQN']['use_gat']
        self.use_graph_history = bool(self.use_gat and setting['DQN'].get('gat_dynamic_graph', 1))
        self.adjacency_matrix = adjacency_matrix  # 存储邻接矩阵，用于GAT
        
        # 根据配置选择使用 DQN 或 GAT
        if self.use_gat:
            use_queue = bool(setting['DQN'].get('gat_use_queue', 1))
            direct_state = bool(self.use_graph_history and setting['DQN'].get('gat_direct_state', 1))
            self_loops = bool(self.use_graph_history and setting['DQN'].get('gat_self_loops', 0))
            self.policy_net = GAT_DQN(network_size, num_extra, use_queue_features=use_queue, dynamic_graph=self.use_graph_history, direct_state=direct_state, self_loops=self_loops).to(self.device)
            self.target_net = GAT_DQN(network_size, num_extra, use_queue_features=use_queue, dynamic_graph=self.use_graph_history, direct_state=direct_state, self_loops=self_loops).to(self.device)
        else:
            self.policy_net = DQN(network_size, num_extra).to(self.device)
            self.target_net = DQN(network_size, num_extra).to(self.device)
        
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        self.replay_memory = ReplayMemory(capacity)
        self.optimizer = optim.SGD(
            params=self.policy_net.parameters(), lr=learning_rate)
    
    def forward(self, x, graph_state=None):
        """
        前向传播，根据是否使用GAT选择不同的前向传播方式
        """
        if self.use_gat:
            if self.use_graph_history:
                graph = batch_graph_snapshots(graph_state, self.device)
                return self.policy_net(x, graph['adjacency'], graph['queues'], graph['edge_delay'])
            return self.policy_net(x, self.adjacency_matrix)
        else:
            return self.policy_net(x)
    
    def target_forward(self, x, graph_state=None):
        """
        Target网络的前向传播
        """
        if self.use_gat:
            if self.use_graph_history:
                graph = batch_graph_snapshots(graph_state, self.device)
                return self.target_net(x, graph['adjacency'], graph['queues'], graph['edge_delay'])
            return self.target_net(x, self.adjacency_matrix)
        else:
            return self.target_net(x)

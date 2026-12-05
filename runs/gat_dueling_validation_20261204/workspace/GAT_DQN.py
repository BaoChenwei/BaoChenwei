import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['OMP_NUM_THREADS'] = '1'

import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphAttentionLayer(nn.Module):
    """链路时延参与打分的图注意力层，不添加自环。"""

    def __init__(self, in_features, out_features, dropout=0.1, alpha=0.2):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.dropout = dropout
        self.alpha = alpha
        self.edge_attention = nn.Parameter(torch.zeros(1))
        self.W = nn.Parameter(torch.empty(in_features, out_features))
        nn.init.xavier_uniform_(self.W, gain=1.414)
        self.a = nn.Parameter(torch.empty(2 * out_features, 1))
        nn.init.xavier_uniform_(self.a, gain=1.414)
        self.leakyrelu = nn.LeakyReLU(alpha)
        self.dropout_layer = nn.Dropout(dropout)

    def forward(self, h, adj, edge_delay):
        """支持[B,N,F]节点特征与每条经验自己的邻接/时延矩阵。"""
        Wh = torch.matmul(h, self.W)
        nodes = h.size(-2)
        adjacency = torch.as_tensor(adj, device=h.device)
        if adjacency.shape[-2:] != (nodes, nodes):
            raise ValueError('Adjacency shape must match the graph observation')
        if edge_delay.shape[-3:] != (nodes, nodes, 1):
            raise ValueError('Link delay must have shape [..., N, N, 1]')
        mask = (adjacency > 0).clone()
        diagonal = torch.arange(nodes, device=h.device)
        mask[..., diagonal, diagonal] = False
        score = self._prepare_attentional_mechanism_input(Wh)
        score = self.leakyrelu(score + self.edge_attention * edge_delay.squeeze(-1))
        attention = F.softmax(torch.where(mask, score, torch.full_like(score, -9e15)), dim=-1)
        # 全零邻接行不能对非邻居产生均匀聚合。
        attention = attention.masked_fill(~mask, 0)
        return torch.matmul(self.dropout_layer(attention), Wh)

    def _prepare_attentional_mechanism_input(self, Wh):
        left = torch.matmul(Wh, self.a[:self.out_features]).squeeze(-1)
        right = torch.matmul(Wh, self.a[self.out_features:]).squeeze(-1)
        return left.unsqueeze(-1) + right.unsqueeze(-2)


class GAT_DQN(nn.Module):
    """正式GAT-DDQN的Q网络：一跳观测、单层多头GAT、无自环、无额外分支。

    节点输入为全局节点ID的one-hot与归一化发送/接收队列；
    环境只采集当前节点与一跳邻居，范围外位置用零填充。
    默认线性Q输出；use_dueling=True仅将输出替换为价值/优势双头。
    """

    def __init__(self, num_states, num_extra_params, num_heads=2, dropout=0.1, use_dueling=False):
        super().__init__()
        self.num_states = num_states
        self.num_extra_params = num_extra_params
        self.num_heads = num_heads
        self.use_dueling = use_dueling
        hidden_dim = 2 * num_states
        if hidden_dim % num_heads:
            raise ValueError('The hidden dimension must be divisible by num_heads')
        self.gat_layers = nn.ModuleList([
            GraphAttentionLayer(num_states + 2, hidden_dim // num_heads, dropout)
            for _ in range(num_heads)
        ])
        if use_dueling:
            self.value_head = nn.Linear(hidden_dim, 1)
            self.advantage_head = nn.Linear(hidden_dim, num_states)
        else:
            self.output_layer = nn.Linear(hidden_dim, num_states)
        self.tanh = nn.Tanh()

    def forward(self, x, adj_matrix, node_queues, edge_delay):
        batch_size = x.size(0)
        device = x.device
        nodes = self.num_states
        adjacency = torch.as_tensor(adj_matrix, dtype=x.dtype, device=device)
        if adjacency.shape[-2:] != (nodes, nodes):
            raise ValueError('GAT-DDQN requires the recorded adjacency for each state')
        if node_queues.shape != (batch_size, nodes, 2):
            raise ValueError('GAT-DDQN expects [B, N, 2] queue features')
        if edge_delay.shape != (batch_size, nodes, nodes, 1):
            raise ValueError('GAT-DDQN expects [B, N, N, 1] link-delay features')
        current_nodes = torch.argmax(x[:, :nodes], dim=1)
        identity = torch.eye(nodes, device=device, dtype=x.dtype).unsqueeze(0).expand(batch_size, -1, -1)
        features = torch.cat([identity, node_queues], dim=-1)
        first_layer = torch.cat([
            head(features, adjacency, edge_delay) for head in self.gat_layers
        ], dim=-1)
        center_features = first_layer[torch.arange(batch_size, device=device), current_nodes]
        features = self.tanh(center_features)
        if self.use_dueling:
            value = self.value_head(features)
            advantage = self.advantage_head(features)
            return value + advantage - advantage.mean(dim=-1, keepdim=True)
        return self.output_layer(features)

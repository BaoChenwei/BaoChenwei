import os

# 解决OpenMP库冲突问题（必须在导入torch/numpy之前设置）
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['OMP_NUM_THREADS'] = '1'  # 限制OpenMP线程数，避免冲突

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

"""
Graph Attention Network (GAT) for Deep Q-Learning
实现图注意力网络，用于更好地处理网络拓扑结构
"""

class GraphAttentionLayer(nn.Module):
    """
    图注意力层
    Graph Attention Layer
    """
    def __init__(self, in_features, out_features, dropout=0.1, alpha=0.2, use_edge_features=False):
        super(GraphAttentionLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.dropout = dropout
        self.alpha = alpha
        self.edge_attention = nn.Parameter(torch.zeros(1)) if use_edge_features else None
        
        # 线性变换层
        self.W = nn.Parameter(torch.empty(size=(in_features, out_features)))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)
        
        # 注意力机制参数
        self.a = nn.Parameter(torch.empty(size=(2*out_features, 1)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)
        
        self.leakyrelu = nn.LeakyReLU(self.alpha)
        self.dropout_layer = nn.Dropout(dropout)
        
    def forward(self, h, adj, edge_delay=None):
        """
        h: 节点特征矩阵 [num_nodes, in_features]
        adj: 邻接矩阵 [num_nodes, num_nodes] (可以是稀疏的)
        """
        # 线性变换
        Wh = torch.matmul(h, self.W)  # [..., num_nodes, out_features]
        
        # 计算注意力系数
        num_nodes = h.size(-2)
        
        # 确保邻接矩阵的维度正确
        if adj is not None:
            # 如果邻接矩阵是numpy数组，转换为tensor
            if isinstance(adj, np.ndarray):
                adj = torch.from_numpy(adj).float().to(h.device)
            else:
                adj = adj.to(h.device)
            
            # 确保邻接矩阵的形状匹配
            if adj.dim() == 1:
                # 如果是一维数组，重塑为矩阵
                adj_size = int(np.sqrt(adj.size(0)))
                if adj_size * adj_size == adj.size(0):
                    adj = adj.view(adj_size, adj_size)
                else:
                    # 如果无法重塑，创建单位矩阵
                    adj = torch.eye(num_nodes, device=h.device)
            
            # 确保维度匹配
            if adj.shape[-2:] != (num_nodes, num_nodes):
                # 如果维度不匹配，调整邻接矩阵大小
                if adj.size(0) >= num_nodes and adj.size(1) >= num_nodes:
                    adj = adj[:num_nodes, :num_nodes]
                else:
                    # 如果太小，创建单位矩阵
                    adj = torch.eye(num_nodes, device=h.device)
        else:
            # 如果没有提供邻接矩阵，创建单位矩阵（所有节点都连接）
            adj = torch.eye(num_nodes, device=h.device)
        
        # 为每对节点计算注意力分数
        # 使用广播机制计算所有节点对的注意力
        e = self._prepare_attentional_mechanism_input(Wh)
        if self.edge_attention is not None:
            if edge_delay is None:
                raise ValueError('Edge-aware attention requires link-delay features')
            e = e + self.edge_attention * edge_delay.squeeze(-1)
        e = self.leakyrelu(e)
        
        # 应用邻接矩阵掩码（只关注有连接的节点）
        zero_vec = -9e15 * torch.ones_like(e)
        attention = torch.where(adj > 0, e, zero_vec)
        attention = F.softmax(attention, dim=-1)
        # An isolated node must not aggregate uniformly from non-neighbors.
        attention = attention.masked_fill(~(adj > 0), 0)
        attention = self.dropout_layer(attention)
        
        # 应用注意力权重聚合邻居特征
        h_prime = torch.matmul(attention, Wh)
        
        return h_prime
    
    def _prepare_attentional_mechanism_input(self, Wh):
        """
        准备注意力机制的输入
        为每对节点 (i, j) 准备 [Wh_i || Wh_j] 的拼接
        """
        # a^T[Wh_i || Wh_j] = a_left^T Wh_i + a_right^T Wh_j.
        # Equivalent to concatenation, without materializing [..., N, N, 2F].
        left = torch.matmul(Wh, self.a[:self.out_features]).squeeze(-1)
        right = torch.matmul(Wh, self.a[self.out_features:]).squeeze(-1)
        return left.unsqueeze(-1) + right.unsqueeze(-2)


class GAT_DQN(nn.Module):
    """
    Graph Attention Network for Deep Q-Learning
    使用图注意力网络替代标准全连接网络，更好地利用网络拓扑结构
    """
    def __init__(self, num_states, num_extra_params, num_heads=2, dropout=0.1, use_queue_features=True, dynamic_graph=False, direct_state=False, self_loops=False):
        super(GAT_DQN, self).__init__()
        self.num_states = num_states
        self.num_extra_params = num_extra_params
        self.num_heads = num_heads
        self.use_queue_features = use_queue_features
        self.dynamic_graph = dynamic_graph
        self.direct_state = direct_state
        self.self_loops = self_loops
        if direct_state and not dynamic_graph:
            raise ValueError('The direct-state branch requires dynamic graph snapshots')
        
        # 输入特征维度：节点one-hot编码 + 额外参数（如队列大小）
        input_dim = num_states + (2 if dynamic_graph else num_extra_params)
        
        # 第一层 GAT：多头注意力
        hidden_dim = 2 * num_states
        self.gat_layers = nn.ModuleList()
        
        # 第一层：多头注意力
        for _ in range(num_heads):
            self.gat_layers.append(
                GraphAttentionLayer(input_dim, hidden_dim // num_heads, dropout, use_edge_features=dynamic_graph)
            )
        
        # 第二层 GAT：单头注意力
        self.gat_layer2 = GraphAttentionLayer(
            hidden_dim, hidden_dim, dropout, use_edge_features=dynamic_graph
        )
        
        # 输出层：将图特征映射到Q值
        self.output_layer = nn.Linear(hidden_dim, num_states)
        # Keep current-node information outside the two-hop aggregation path.
        # Queue scales match the graph input, rather than unbounded raw lengths.
        self.state_branch = (nn.Sequential(
            nn.Linear(num_states + 2, hidden_dim), nn.Tanh(),
            nn.Linear(hidden_dim, num_states)) if direct_state else None)
        if self.state_branch is not None:
            # Start as the graph-only model; learn the extra residual from data.
            nn.init.zeros_(self.state_branch[-1].weight)
            nn.init.zeros_(self.state_branch[-1].bias)
        self.tanh = nn.Tanh()
        
    def forward(self, x, adj_matrix=None, node_queues=None, edge_delay=None):
        """
        x: 输入特征 [batch_size, num_states + num_extra_params]
           - 对于每个样本，x[i] 包含当前节点的one-hot编码和额外参数
        adj_matrix: 邻接矩阵 [num_states, num_states] (numpy array 或 torch tensor)
        """
        batch_size = x.size(0)
        device = x.device
        
        # 转换邻接矩阵为torch tensor
        if adj_matrix is not None:
            if isinstance(adj_matrix, np.ndarray):
                adj_matrix = torch.from_numpy(adj_matrix).float().to(device)
            else:
                adj_matrix = adj_matrix.float().to(device)
            
            # 确保邻接矩阵的维度正确
            if adj_matrix.dim() == 1:
                # 如果是一维数组，重塑为矩阵
                adj_size = int(np.sqrt(adj_matrix.size(0)))
                if adj_size * adj_size == adj_matrix.size(0):
                    adj_matrix = adj_matrix.view(adj_size, adj_size)
                else:
                    # 如果无法重塑，创建单位矩阵
                    adj_matrix = torch.eye(self.num_states, device=device)
            
            # 确保维度匹配
            if adj_matrix.shape[-2:] != (self.num_states, self.num_states):
                # 如果维度不匹配，调整大小
                if adj_matrix.size(0) >= self.num_states and adj_matrix.size(1) >= self.num_states:
                    adj_matrix = adj_matrix[:self.num_states, :self.num_states]
                else:
                    # 如果太小，创建单位矩阵
                    adj_matrix = torch.eye(self.num_states, device=device)
        else:
            # 如果没有提供邻接矩阵，创建一个单位矩阵（所有节点都连接）
            adj_matrix = torch.eye(self.num_states, device=device)
        
        # 提取当前节点索引
        current_node_idx = torch.argmax(x[:, :self.num_states], dim=1)
        if self.self_loops:
            # Computational identity messages only; never mutate replay topology
            # or the real next-hop action mask. Outside zero-padding stays absent.
            if adj_matrix.dim() == 2:
                adj_matrix = adj_matrix.unsqueeze(0).expand(batch_size, -1, -1)
            observed = (adj_matrix > 0).any(dim=-1) | (adj_matrix > 0).any(dim=-2)
            observed = observed.scatter(1, current_node_idx[:, None], True)
            adj_matrix = torch.maximum(adj_matrix, torch.diag_embed(observed.to(adj_matrix.dtype)))
            if edge_delay is not None:
                edge_delay = edge_delay.clone()
                diagonal = torch.arange(self.num_states, device=device)
                edge_delay[:, diagonal, diagonal, 0] = 0  # zero-cost identity message
        
        # 每个样本保留独立的图特征，避免混合不同时间的队列观测。
        # 基础特征：所有节点的one-hot编码
        node_features_base = torch.eye(self.num_states, device=device)
        node_features_base = node_features_base.unsqueeze(0).expand(batch_size, -1, -1)
        
        # [batch_size, num_states, input_dim]
        if self.dynamic_graph:
            if node_queues is None or node_queues.shape != (batch_size, self.num_states, 2):
                raise ValueError('Dynamic GAT expects per-sample [B, N, 2] queue features')
            if edge_delay is None or edge_delay.shape != (batch_size, self.num_states, self.num_states, 1):
                raise ValueError('Dynamic GAT expects per-sample [B, N, N, 1] delay features')
            extra_features = node_queues if self.use_queue_features else torch.zeros_like(node_queues)
            node_features = torch.cat([node_features_base, extra_features], dim=-1)
        elif x.size(1) > self.num_states:
            # 如果有额外参数，用零填充
            extra_dim = x.size(1) - self.num_states
            extra_features = torch.zeros(batch_size, self.num_states, extra_dim, device=device)
            if self.use_queue_features:
                # Each replay sample has its own current-node queue observation.
                # Never merge different times/packets into one shared graph.
                indices = current_node_idx[:, None, None].expand(-1, 1, extra_dim)
                extra_features = extra_features.scatter(1, indices, x[:, None, self.num_states:])
            node_features = torch.cat([node_features_base, extra_features], dim=-1)
        else:
            node_features = node_features_base  # [num_states, num_states]
        
        # 通过GAT层（对所有节点一次性处理）
        # 第一层：多头注意力
        gat_outputs = []
        for gat_layer in self.gat_layers:
            gat_outputs.append(gat_layer(node_features, adj_matrix, edge_delay))
        
        # 拼接多头输出
        if len(gat_outputs) > 1:
            h = torch.cat(gat_outputs, dim=-1)
        else:
            h = gat_outputs[0]
        
        # 第二层GAT
        h = self.gat_layer2(h, adj_matrix, edge_delay)
        h = self.tanh(h)
        
        # 每个样本中每个节点的 Q 值：[batch_size, num_states, num_states]
        q_values_all = self.output_layer(h)
        
        # 为每个batch样本选择对应节点的Q值
        # 从每个样本自己的图中选取当前节点，返回 [batch_size, num_states]。
        q_values_batch = q_values_all[torch.arange(batch_size, device=device), current_node_idx]
        if self.state_branch is not None:
            local_queues = extra_features[torch.arange(batch_size, device=device), current_node_idx]
            local_state = torch.cat([x[:, :self.num_states], local_queues], dim=-1)
            q_values_batch = q_values_batch + self.state_branch(local_state)
        
        return q_values_batch


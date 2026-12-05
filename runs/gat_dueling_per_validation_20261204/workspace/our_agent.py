import os

# 解决OpenMP库冲突问题（必须在导入torch/numpy之前设置）
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['OMP_NUM_THREADS'] = '1'  # 限制OpenMP线程数，避免冲突

from collections import namedtuple
from replay_memory import Experience, batch_graph_snapshots
import numpy as np
import random
import networkx as nx
import DQN
import torch
import math
import json
import time
import torch.nn.functional as F

'''Open file Setting.json which contains learning parameters. '''
#main_dir = os.path.dirname(os.path.realpath(__file__))
#main_dir = main_dir + '/'
with open('Setting.json') as f:
    setting = json.load(f)




'''
    此文件定义了一个智能体及其超参数
    文件包含一下功能：
    generate_q_table：初始化Q表
    act:返回数据包将要被发送的下一个节点
    learn: 收到相关的奖励后升级相应的Q表
    
    The agent file defines a learning agent and its hyperparameters
    File contains functions:
        generate_q_table: initialize Q-table
        act: returns which next node to send packet to
        learn: update Q-table after receiving corresponding rewards

'''


class QAgent(object):
    """

        Initialize an instance of the agent class
        learning rate: The amount of information that we wish to update our equation with, should be within (0,1]
        epsilon: probability that packets move randomly, instead of referencing routing policy
        discount: Degree to which we wish to maximize future rewards, value between (0,1)
        decay_rate: epsilon multiplier per training episode
        self.q: stores q-values
        *_memory: different methods of sampling from our memory bank

    """

    def __init__(self, dynetwork):
        self.config = {
            "nodes": dynetwork.num_nodes,
            "epsilon": setting['AGENT']['epsilon'],
            "initial_epsilon": setting['AGENT']['epsilon'],
            "epsilon_min": setting['AGENT'].get('epsilon_min', 0.05),
            "decay_rate": setting['AGENT']['decay_epsilon_rate'],
            "batch_size": setting['DQN']['memory_batch_size'],
            "gamma": setting['AGENT']['gamma_for_next_q_val'],

            "update_less": setting['DQN']['optimize_per_episode'],
            "sample_memory": setting['AGENT']['use_random_sample_memory'],
            "recent_memory": setting['AGENT']['use_most_recent_memory'],
            "priority_memory": setting['AGENT']['use_priority_memory'],
            "use_ddqn": setting['DQN']['use_ddqn'],

            "update_models": torch.zeros([1, dynetwork.num_nodes], dtype=torch.bool),
            "entered": 0,
        }
        self.adjacency = dynetwork.adjacency_matrix
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        if not (0 <= self.config['epsilon_min'] <= self.config['initial_epsilon'] <= 1):
            raise ValueError('Require 0 <= epsilon_min <= epsilon <= 1')
        if not (0 < self.config['decay_rate'] <= 1):
            raise ValueError('Episode epsilon decay rate must be in (0, 1]')

    def begin_training_episode(self, episode_index):
        """Set epsilon for a zero-based episode; calls within it do not decay it.

        Formula uses the initial value, so repeated calls for the same episode
        are idempotent. Evaluation never invokes this training-only schedule.
        """
        if not isinstance(episode_index, int) or episode_index < 0:
            raise ValueError('episode_index must be a nonnegative integer')
        self.config['epsilon'] = max(
            self.config['epsilon_min'],
            self.config['initial_epsilon'] * self.config['decay_rate'] ** episode_index)
        return self.config['epsilon']

    """

    act is a function that gives a packet the next best action (if possible)
        learning rate: The amount of information that we wish to update our equation with, should be within (0,1]
        epsilon: probability that packets move randomly, instead of referencing routing policy
        discount: Degree to which we wish to maximize future rewards, value between (0,1)
        decay_rate: epsilon multiplier per training episode
        self.q: stores q-values
        *_memory: different methods of sampling from our memory bank

    """

    def act(self, neural_network, state, neighbor, measure_time=False, graph_state=None):
        """
        Returns the next step for a packet to take
        
        参数:
            neural_network: 神经网络
            state: 当前状态
            neighbor: 邻居节点列表
            measure_time: 是否测量决策时间（用于测试阶段记录推理时间）
        
        返回:
            next_step: 下一个节点
            如果measure_time=True，返回 (next_step, decision_time_ms)
        """
        if not bool(neighbor):
            return (None, 0.0) if measure_time else None
        
        if random.uniform(0, 1) < self.config['epsilon']:
            ''' We will either random walk or reference Q-table with probability epsilon '''
            if not bool(neighbor):
                # checks if the packet's current node has any available neighbors
                return (None, 0.0) if measure_time else None
            else:
                next_step = random.choice(neighbor)  # Explore action space
                return (next_step, 0.0) if measure_time else next_step
        else:
            if not bool(neighbor):
                return (None, 0.0) if measure_time else None
            else:
                ''' obtains the next best neighbor to move the packet from its current node by referencing our neural network '''
                decision_start = time.time() if measure_time else None
                with torch.no_grad():
                    # 确保状态张量在正确的设备上
                    state = state.to(neural_network.device)
                    # 使用 NeuralNetwork 的 forward 方法，自动处理 GAT 的情况
                    qvals = neural_network.forward(state.float(), graph_state=graph_state)
                    next_step_idx = qvals[:, neighbor].argmax().item()
                    next_step = neighbor[next_step_idx]
                
                if measure_time:
                    decision_time_ms = (time.time() - decision_start) * 1000  # 转换为毫秒
                    return (next_step, decision_time_ms)
                else:
                    return next_step

    '''
        Updates replay memory with current experience
        and takes sample of previous experience
    '''

    def learn(self, nn, current_event, action, reward, next_state, graph_state=None, next_graph_state=None):
        ''' skip if no valid action or no reward is provided '''
        if (action == None) or (reward == None):
            pass
        else:
            if current_event is not None:
                if nn.use_graph_history and (graph_state is None or next_graph_state is None):
                    raise ValueError('Dynamic GAT transitions require current and next graph snapshots')
                # updateWhole supplies this step's topology; freeze its next-hop row in replay.
                next_action_mask = (None if nn.use_graph_history else
                                    torch.as_tensor(self.adjacency[action], dtype=torch.bool))
                nn.replay_memory.push(
                    current_event, action, next_state, reward, graph_state, next_graph_state,
                    next_action_mask)

            ''' check if our memory bank has sufficient memories to sample from '''
            if (self.config["update_models"][:, nn.ID]) & (nn.replay_memory.can_provide_sample(self.config['batch_size'])):

                '''check which type of memories to pull'''
                if self.config['sample_memory']:
                    experiences = nn.replay_memory.sample(
                        self.config['batch_size'])

                elif self.config['recent_memory']:
                    experiences = nn.replay_memory.take_recent(
                        self.config['batch_size'])

                elif self.config['priority_memory']:
                    experiences, experiences_idx = nn.replay_memory.take_priority(
                        self.config['batch_size'])

                states, actions, next_states, rewards = self.extract_tensors(
                    experiences, nn.device)
                graphs = next_graphs = next_masks = None
                if nn.use_graph_history:
                    graphs = batch_graph_snapshots([e.graph_state for e in experiences], nn.device)
                    next_graphs = batch_graph_snapshots([e.next_graph_state for e in experiences], nn.device)
                else:
                    if any(e.next_action_mask is None for e in experiences):
                        raise ValueError('Non-GAT replay requires historical next-action masks')
                    next_masks = torch.stack([e.next_action_mask for e in experiences]).to(nn.device)
                '''extract values from experiences'''
                current_q_values = self.get_current_QVal(
                    nn, states, actions, graphs)

                # 根据配置选择使用 DQN 或 DDQN
                if self.config['use_ddqn']:
                    # DDQN: 使用 policy_net 选择动作，target_net 评估 Q 值
                    next_q_values = self.get_next_QVal_DDQN(
                        nn, next_states, actions, nn.ID, next_graphs, next_masks)
                else:
                    # DQN: 使用 target_net 选择动作并评估 Q 值
                    next_q_values = self.get_next_QVal(
                        nn, next_states, actions, nn.ID, next_graphs, next_masks)

                target_q_values = (
                    next_q_values * self.config['gamma']) + rewards

                '''update priority memory's probability'''
                if self.config['priority_memory']:
                    nn.replay_memory.update_priorities(
                        experiences_idx, current_q_values, torch.transpose(target_q_values, 0, 1))

                '''backpropagation to update neural network'''
                loss = F.mse_loss(current_q_values,
                                  torch.transpose(target_q_values, 0, 1))
                nn.optimizer.zero_grad()
                loss.backward()
                nn.optimizer.step()

    ''' helper function to extract values from our stored experiences'''

    def extract_tensors(self, experiences, device):
        states = torch.cat(tuple(exps[0] for exps in experiences)).to(device)
        actions = torch.cat(
            tuple(torch.tensor([exps[1]], device=device) for exps in experiences))
        next_states = torch.cat(tuple(exps[2] for exps in experiences)).to(device)
        rewards = torch.cat(
            tuple(torch.tensor([exps[3]], device=device) for exps in experiences))
        return (states, actions, next_states, rewards)

    ''' helper function to obtain the Q-val of current state'''

    def get_current_QVal(self, neural_network, states, actions, graph_states=None):
        """
        获取当前状态的Q值
        支持 DQN 和 GAT
        """
        # 确保输入张量在正确的设备上
        states = states.to(neural_network.device)
        actions = actions.to(neural_network.device)
        if neural_network.use_gat:
            qvals = neural_network.forward(states.float(), graph_state=graph_states)
        else:
            qvals = neural_network.policy_net(states.float())
        return qvals.gather(dim=1, index=actions.unsqueeze(-1))

    ''' helper function to obtain the Q-val of the next state'''

    def _bootstrap_values(self, neural_network, next_states, actions, destination,
                          next_graph_states=None, double=False, next_action_masks=None):
        next_states = next_states.to(neural_network.device)
        actions = actions.to(neural_network.device, dtype=torch.long)
        if neural_network.use_graph_history:
            graph = batch_graph_snapshots(next_graph_states, neural_network.device)
            masks = graph['adjacency'][torch.arange(len(actions), device=actions.device), actions]
        else:
            graph = None
            if next_action_masks is None:
                raise ValueError('Non-GAT bootstrap requires historical next-action masks')
            masks = torch.as_tensor(next_action_masks, device=actions.device, dtype=torch.bool)
            if masks.shape != (len(actions), self.config['nodes']):
                raise ValueError('Next-action masks must have shape [batch, nodes]')
        with torch.no_grad():
            target = neural_network.target_forward(next_states.float(), graph_state=graph)
            if double:
                policy = neural_network.forward(next_states.float(), graph_state=graph)
                selected = policy.masked_fill(~masks, -torch.inf).argmax(dim=1)
                values = target.gather(1, selected[:, None]).squeeze(1)
            else:
                values = target.masked_fill(~masks, -torch.inf).max(dim=1).values
            nonterminal = (actions != destination) & masks.any(dim=1)
            values = torch.where(nonterminal, values, torch.zeros_like(values))
        return values.view(1, -1)

    def get_next_QVal(self, neural_network, next_states, actions, destination,
                      next_graph_states=None, next_action_masks=None):
        return self._bootstrap_values(neural_network, next_states, actions, destination,
                                      next_graph_states, double=False, next_action_masks=next_action_masks)

    def get_next_QVal_DDQN(self, neural_network, next_states, actions, destination,
                           next_graph_states=None, next_action_masks=None):
        return self._bootstrap_values(neural_network, next_states, actions, destination,
                                      next_graph_states, double=True, next_action_masks=next_action_masks)

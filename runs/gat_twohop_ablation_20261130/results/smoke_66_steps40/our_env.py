import json
import os

# 解决OpenMP库冲突问题（必须在导入torch/numpy之前设置）
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['OMP_NUM_THREADS'] = '1'  # 限制OpenMP线程数，避免冲突

import torch.nn.functional as F
import torch
import matplotlib.pyplot as plt
import copy
import dynetwork
try:
    import gymnasium as gym
except ImportError:
    import gym
# from gym.utils import closer
import numpy as np
import networkx as nx
import math
from our_agent import QAgent
import Packet
import random
import UpdateEdges as UE
from neural_network import NeuralNetwork
from replay_memory import GraphSnapshot
import matplotlib
import satellite_graphy

matplotlib.use('Agg')

'''Open file Setting.json which contains learning and network parameters. '''
main_dir = os.path.dirname(os.path.realpath(__file__))
main_dir = main_dir + '/'
with open(main_dir + 'Setting.json') as f:
  setting = json.load(f)



""" 这个类给出了gym环境，包含智能体做动作和获得奖励所需的全部元素
    This class contains our gym environment which contains all of the 
    necessary components for agents to take actions and receive rewards. 
    file contains functions: 
    
    功能：
    change_network: 边删除/重建，边权重修改
    purgatory: 当之前的数据包在发送时生成一个额外的队列
    step: 采取一个动作后获得的奖励，用于更新Q表
    is_capacity: 检查下一个节点的缓存容量是否已满
    send_packet: 尝试将数据包转发至下一节点
    reset: 在新的训练轮次开始前重置环境
    resetForTest: 重置每次测试的环境（测试不同的网络负载）
    get_state: 获取数据包的位置信息
    update_queues: 更新每个节点的数据包维持队列
    update_time: 更新数据包发送时延
    calc_avg_delivery: 帮助函数，计算数据包发送时间
    router: 用于在一个时间步内路由所有数据包
    updateWhole: 帮助函数，更新网络环境和数据包状态
    
    change_network: edge deletion/re-establish, edge weight change
    purgatory: queue to generate additional queues as previous packets are delivered
    step: obtain rewards for updating Q-table after an action
    is_capacity: check if next node is full and unable to receive packets
    send_packet: attempt to send packet to next node
    reset: reset environment after each episode
    resetForTest: reset environment for each trial (test for different networkloads)
    get_state: obtain packet's position info
    update_queues: update each nodes packet holding queue
    update_time: update packet delivery time
    calc_avg_delivery: helper function to calculate delivery time
    router: used to route all packets in ONE time stamp
    updateWhole: helper funciton update network environment and packets status
"""


class dynetworkEnv(gym.Env):

    '''
    初始化网络
    Initialization of the network'''

    def __init__(self, satellite_time):
        self.nnodes = setting['NETWORK']['number nodes']
        self.nedges = setting['NETWORK']['edge degree']
        self.max_queue = setting['NETWORK']['holding capacity']
        self.max_transmit = setting['NETWORK']['sending capacity']
        self.npackets = setting['NETWORK']['initial num packets']
        self.max_initializations = setting['NETWORK']['max_additional_packets']
        self.max_edge_weight = setting['NETWORK']['max_edge_weight']
        self.min_edge_removal = setting['NETWORK']['min_edge_removal']
        self.max_edge_removal = setting['NETWORK']['max_edge_removal']
        self.edge_change_type = setting['NETWORK']['edge_change_type']
        self.network_type = setting['NETWORK']['network_type']
        self.initial_dynetwork = None
        self.dynetwork = None
        self.packet = -1
        self.curr_queue = []
        self.remaining = []
        self.nodes_traversed = 0
        self.print_edge_weights = True

        """ 
        创建一个动态网络类型的对象
        below we create a dynetwork type object """
        self.input_q_size = setting['DQN']['take_queue_size_as_input']
        # -1 is retained only for the full-graph ablation baseline.
        self.gat_observation_hops = setting['DQN'].get('gat_observation_hops', 2)
        if self.gat_observation_hops not in (-1, 2):
            raise ValueError('gat_observation_hops must be 2 (local) or -1 (full-graph baseline)')
        # 先初始化DQN（此时还没有邻接矩阵，稍后会更新）
        self.dqn = self.init_dqns()


        if self.network_type == 'barabasi-albert':
            # network = nx.barabasi_albert_graph(self.nnodes, self.nedges)
            satellite_net = satellite_graphy.Network_input(satellite_time)
            network = satellite_net.graphy_generate()
        else:
            network = nx.gnm_random_graph(self.nnodes, self.nedges)
        receiving_queue_dict, sending_queue_dict = {}, {}


        for i in range(self.nnodes):
            temp_receiving_queue = {'receiving_queue': []}
            temp_sending_queue = {'sending_queue': []}
            receiving_queue_dict.update({i: temp_receiving_queue})
            sending_queue_dict.update({i: temp_sending_queue})
        del temp_receiving_queue, temp_sending_queue
        '''属性添加 Attribute added'''

        """节点属性 node attributes """
        nx.set_node_attributes(network, copy.deepcopy(
            self.max_transmit), 'max_send_capacity')
        nx.set_node_attributes(network, copy.deepcopy(
            self.max_queue), 'max_receive_capacity')
        nx.set_node_attributes(network, copy.deepcopy(
            self.max_queue), 'congestion_measure')
        nx.set_node_attributes(network, receiving_queue_dict)
        nx.set_node_attributes(network, sending_queue_dict)

        """边属性 edge attributes """
        nx.set_edge_attributes(network, 0, 'num_traversed')
        nx.set_edge_attributes(network, 0, 'edge_delay')
        nx.set_edge_attributes(network, 0, 'sine_state')

        """拥塞属性添加 CongestM Attribute added """
        nx.set_node_attributes(network, 0, 'max_queue_len')
        nx.set_node_attributes(network, 0, 'avg_q_len_array')
        nx.set_node_attributes(network, 0, 'growth')

        """边的最大权重 max_weight for edges """
        for s_edge, e_edge in network.edges:
            network[s_edge][e_edge]['edge_delay'] = random.randint(
                0, self.max_edge_weight)
            network[s_edge][e_edge]['sine_state'] = random.uniform(0, math.pi)
            network[s_edge][e_edge]['initial_weight'] = network[s_edge][e_edge]['edge_delay']

        """保留网络的初始状态 make a copy so that we can preserve the initial state of the network """
        self.initial_dynetwork = dynetwork.DynamicNetwork(
            copy.deepcopy(network), self.max_initializations)
        """将初始网络保存为一个.gexf文件  here, we save the initial network as a .gexf file  """
        script_dir = os.path.dirname(__file__)
        results_dir = os.path.join(script_dir, 'q-learning/')
        if not os.path.isdir(results_dir):
            os.makedirs(results_dir)
        nx.write_gexf(network, results_dir + "graph.gexf")
        self.dynetwork = copy.deepcopy(self.initial_dynetwork)
        
        """使用dynetwork类的randomGeneratePackets方法，将数据包填充网络 use dynetwork class method randomGeneratePackets to populate the network with packets """
        self.dynetwork.randomGeneratePackets(copy.deepcopy(self.npackets))
        self._positions = nx.spring_layout(self.dynetwork._network)
        
        # 如果使用GAT，更新所有网络的邻接矩阵
        if setting['DQN']['use_gat']:
            self.update_adjacency_for_gat()

    ''' 
    在一个时间步内处理所有数据包路由的函数
    将will_learn设为True表示正在训练，Q表正在更新
    否则设为false表示正在测试
    Function to handle routing all the packets in one time step. 
    Set will_learn to True if we are training and wish to update the Q-table; 
    else if we are testing set will_learn = False. '''
    def router(self, agent, will_learn=True):
        """
        路由器尝试以网络允许最大值路由尽可能多的数据包
        router attempts to route as many packets as the network will allow """
        node_queue_lengths = [0]
        num_nodes_at_capacity = 0
        num_nonEmpty_nodes = 0
        for nodeIdx in self.dynetwork._network.nodes:
            """ 
            self.nodes_traversed跟踪我们循环的节点数，保证每个数据包在每轮训练都有相同的ε
            the self.nodes_traversed tracks the number of nodes we have looped over, 
            guaranteeing that each packet will have the same epsilon at each time step"""
            self.nodes_traversed += 1
            if self.nodes_traversed == self.nnodes:
                agent.config['update_epsilon'] = True
                self.nodes_traversed = 0
            node = self.dynetwork._network.nodes[nodeIdx]
            self._routing_node = nodeIdx
            """ 
            为当前节点的队列提供指针
            provides pointer for queue of current node """
            self.curr_queue = node['sending_queue']
            sending_capacity = node['max_send_capacity']
            queue_size = len(self.curr_queue)

            """ 拥塞度量1：最大队列长度Congestion Measure #1: maximum queue lengths """
            if(queue_size > self.dynetwork._max_queue_length):
                self.dynetwork._max_queue_length = queue_size

            """ 拥塞度量2：平均队列长度Congestion Measure #2: avg queue len pt1 """
            if(queue_size > 0):
                node_queue_lengths.append(queue_size)
                num_nonEmpty_nodes += 1
                """ 拥塞度量3：平均容量百分比 Congestion Measure #3: avg percent at capacity """
                if(queue_size > sending_capacity):
                    """ 增加有容量的节点数increment number of nodes that are at capacity """
                    num_nodes_at_capacity += 1

            """存储当前没有目标路径的数据包 stores packets which currently have no destination path """
            self.remaining = []
            sendctr = 0
            for i in range(queue_size):
                """ when node cannot send anymore packets break and move to next node """
                if sendctr == sending_capacity:
                    self.dynetwork._rejections += (1 *
                                                   (len(node['sending_queue'])))
                    break
                self.packet = self.curr_queue[0]
                pkt_state = self.get_state(self.packet)

                nlist = sorted(
                    list(self.dynetwork._network.neighbors(pkt_state[0])))
                # 获取目标神经网络所在的设备
                target_device = self.dqn[pkt_state[1]].device
                cur_state = F.one_hot(torch.tensor(
                    [pkt_state[0]], device=target_device), self.nnodes)


                """ 
                是否将节点的队列容量添加到网络中
                whether or not we input nodes' queue_size to the network """
                if (self.input_q_size):
                    cur_size = torch.tensor(
                        [len(self.curr_queue)], device=target_device).unsqueeze(0)
                    cur_state = torch.cat((cur_state, cur_size), dim=1)
                    # print(cur_state)  # 调试用，已注释

                graph_state = (self.capture_graph_state(center_node=pkt_state[0])
                               if self.dqn[pkt_state[1]].use_graph_history else None)
                graph_args = {'graph_state': graph_state} if graph_state is not None else {}

                # 在测试阶段（will_learn=False）时测量决策时间（推理时间）
                if not will_learn:
                    result = agent.act(self.dqn[pkt_state[1]], cur_state, nlist, measure_time=True, **graph_args)
                    if isinstance(result, tuple):
                        action, decision_time = result
                        # 累积决策时间（用于计算平均值）
                        if not hasattr(self, '_decision_times'):
                            self._decision_times = []
                        self._decision_times.append(decision_time)
                    else:
                        action = result
                else:
                    action = agent.act(self.dqn[pkt_state[1]], cur_state, nlist, measure_time=False, **graph_args)
                
                reward, self.remaining, self.curr_queue, action = self.step(
                    action, pkt_state[0])
                
                # 累积奖励（用于计算每个episode的平均奖励）
                if not hasattr(self, '_episode_rewards'):
                    self._episode_rewards = []
                if reward is not None:
                    self._episode_rewards.append(reward)

                if reward != None:
                    sendctr += 1
                if will_learn:
                    if action != None:
                        next_state = F.one_hot(
                            torch.tensor([action], device=target_device), self.nnodes)
                        """ whether or not we input nodes' queue_size to the network """
                        if (self.input_q_size):
                            next_size = len(
                                self.dynetwork._network.nodes[action]['sending_queue'])
                            next_size_tensor = torch.tensor(
                                [next_size], device=target_device).unsqueeze(0)
                            next_state = torch.cat(
                                (next_state, next_size_tensor), dim=1).float()

                        """ self.dqn[pkt_State[1]] is the neural network of the packet's destination node """
                        agent.learn(self.dqn[pkt_state[1]],
                                    cur_state, action, reward, next_state,
                                    graph_state=graph_state,
                                    next_graph_state=self.capture_graph_state(center_node=action) if graph_state is not None and reward is not None else None)

            node['sending_queue'] = self.remaining + node['sending_queue']
            self._routing_node = None

        """ Congestion Measure #2: avg queue len pt2 """
        if len(node_queue_lengths) > 1:
            self.dynetwork._avg_q_len_arr.append(
                np.average(node_queue_lengths[1:]))  
        """ Congestion Measure #3: percent node at capacity """
        self.dynetwork._num_capacity_node.append(num_nodes_at_capacity)

        self.dynetwork._num_working_node.append(num_nonEmpty_nodes)

        """ Congestion Mesure #4: percent empty nodes """
        self.dynetwork._num_empty_node.append(
            self.dynetwork.num_nodes - num_nonEmpty_nodes)

    '''helper function to update learning enviornment in each time stamp'''
    def updateWhole(self, agent, learn=True):
        for model in self.dqn:
            model.policy_net.train(learn)
        self.change_network()
        if hasattr(agent, 'adjacency'):
            agent.adjacency = self.dynetwork.adjacency_matrix
        self.purgatory()
        self.update_queues()
        self.update_time()
        ''' this will iterate through every packet, throughout all nodes and make them hop over to the next node '''
        self.router(agent, learn)

    '''Use to update edges in network'''
    def change_network(self):

        UE.Delete(self.dynetwork, self.min_edge_removal, self.max_edge_removal)
        UE.Restore(self.dynetwork)
        if self.edge_change_type == 'none':
            pass
        elif self.edge_change_type == 'sinusoidal':
            UE.Sinusoidal(self.dynetwork)
        else:
            UE.Random_Walk(self.dynetwork)
        
        self.dynetwork.refresh_adjacency()
        # 如果使用GAT，更新邻接矩阵（网络结构可能已改变）
        if setting['DQN']['use_gat']:
            self.update_adjacency_for_gat(refresh=False)

    def purgatory(self):
        temp_purgatory = copy.deepcopy(self.dynetwork._purgatory)
        self.dynetwork._purgatory = []
        for (index, weight) in temp_purgatory:
            self.dynetwork.GeneratePacket(index, weight)

    ''' Takes packets which are now ready to be sent and puts them in the sending queue of the node '''
    def update_queues(self):
        for nodeIdx in self.dynetwork._network.nodes:
            node = self.dynetwork._network.nodes[nodeIdx]
            node['growth'] = len(node['receiving_queue'])
            receiving_queue = copy.deepcopy(node['receiving_queue'])
            for elt in receiving_queue:
                ''' increment packet delivery time stamp '''
                pkt = elt[0]
                if elt[1] == 0:
                    node['sending_queue'].append(pkt)
                    node['receiving_queue'].remove(elt)
                else:
                    idx = node['receiving_queue'].index(elt)
                    node['receiving_queue'][idx] = (pkt, elt[1] - 1)

    ''' Update time spent in queues for each packets '''
    def update_time(self):
        for nodeIdx in self.dynetwork._network.nodes:
            for elt in self.dynetwork._network.nodes[nodeIdx]['receiving_queue']:
                ''' increment packet delivery time stamp '''
                pkt = elt[0]
                curr_time = self.dynetwork._packets.packetList[pkt].get_time()
                self.dynetwork._packets.packetList[pkt].set_time(curr_time + 1)
            for c_pkt in self.dynetwork._network.nodes[nodeIdx]['sending_queue']:
                curr_time = self.dynetwork._packets.packetList[c_pkt].get_time(
                )
                self.dynetwork._packets.packetList[c_pkt].set_time(
                    curr_time + 1)

    ''' given an neighboring node (action), will check if node has a available space in that queue. if it does not, the packet stays at current queue. else, packet is sent to action node's queue. '''
    def step(self, action, curNode=None):
        reward = None
        ''' checks if action is None, in which case current node has no neighbors and also checks to see if target node has space in queue '''
        if (action == None) or (self.is_capacity(self.dynetwork, action)):
            self.curr_queue.remove(self.packet)
            self.remaining.append(self.packet)
            self.dynetwork._rejections += 1
        else:
            reward = self.send_packet(action)
        return reward, self.remaining, self.curr_queue, action

    """ checks to see if there is space in target_nodes queue """
    def is_capacity(self, dynetwork, target_node):
        total_queue_len = len(dynetwork._network.nodes[target_node]['sending_queue']) + \
            len(dynetwork._network.nodes[target_node]['receiving_queue'])
        return total_queue_len >= dynetwork._network.nodes[target_node]['max_receive_capacity']

    ''' Given next_step, send packet to next_step. Check if the node is full/other considerations beforehand. '''
    def send_packet(self, next_step):
        reward = 0
        pkt = self.dynetwork._packets.packetList[self.packet]
        curr_node = pkt.get_curPos()
        dest_node = pkt.get_endPos()
        weight = self.dynetwork._network[curr_node][next_step]['edge_delay']
        pkt.set_curPos(next_step)
        self.dynetwork._packets.packetList[self.packet].set_time(
            pkt.get_time() + weight)
        if pkt.get_curPos() == dest_node:
            """ if packet has reached destination, a new packet is created with the same 'ID' (packet index) but a new destination, which is then redistributed to another node """
            self.dynetwork._delivery_times.append(
                self.dynetwork._packets.packetList[self.packet].get_time())
            self.dynetwork._deliveries += 1
            self.dynetwork.GeneratePacket(self.packet, random.randint(0, 5))
            self.curr_queue.remove(self.packet)
            reward = 20*self.nnodes
        else:
            self.curr_queue.remove(self.packet)
            # Check the current topology explicitly. Queue lookups do not raise
            # NetworkXNoPath, so catching that exception did not detect disconnection.
            if not nx.has_path(self.dynetwork._network, next_step, dest_node):
                reward = -50
            else:
                """ we reward the packet for being sent to a node according to our current reward function """
                q = len(self.dynetwork._network.nodes[next_step]['sending_queue']) + len(self.dynetwork._network.nodes[next_step]['receiving_queue'])
                q_eq = 0.8*self.max_queue
                w = 5
                growth = self.dynetwork._network.nodes[next_step]['growth']
                reward = (-(q-q_eq+w*growth))
            self.dynetwork._network.nodes[next_step]['receiving_queue'].append(
                (self.packet, weight))

        return reward

    """ this function resets the environment """
    def reset(self, curLoad=None):
        self.dynetwork = copy.deepcopy(self.initial_dynetwork)
        if curLoad != None:
            self.npackets = curLoad
        self.dynetwork.randomGeneratePackets(self.npackets)
        # 重置episode奖励列表
        if hasattr(self, '_episode_rewards'):
            self._episode_rewards = []
        self.update_adjacency_for_gat()
        print('Environment reset')

    def episode_reward_stats(self):
        rewards = getattr(self, '_episode_rewards', [])
        total = float(sum(rewards))
        count = len(rewards)
        return {'total_reward': total, 'avg_reward': total / count if count else 0.0,
                'reward_count': count}

    ''' return packet's position and destinition'''
    def get_state(self, pktIdx):
        pkt = self.dynetwork._packets.packetList[self.packet]
        return (pkt.get_curPos(), pkt.get_endPos())

    '''helper function to calculate delivery times'''
    def calc_avg_delivery(self):
        ''' sum of avg deliveries / num packets delivered  '''
        avg = sum(self.dynetwork._delivery_times) / \
            len(self.dynetwork._delivery_times)
        print("avg deliv time:", avg)
        return avg

    '''Initialize all neural networks with one neural network initialized for each node in the network.'''
    def init_dqns(self):
        temp_dqns = []
        # 初始化时还没有邻接矩阵，稍后会在创建dynetwork后更新
        adjacency_matrix = None
        for i in range(self.nnodes):
            temp_dqn = NeuralNetwork(i, self.nnodes, self.input_q_size, adjacency_matrix=adjacency_matrix)
            temp_dqns.append(temp_dqn)
        return temp_dqns
    
    def update_adjacency_for_gat(self, refresh=True):
        """
        更新所有GAT网络的邻接矩阵
        在网络结构变化时调用
        """
        if setting['DQN']['use_gat']:
            if refresh:
                self.dynetwork.refresh_adjacency()
            adjacency_matrix = self.dynetwork.adjacency_matrix
            for nn in self.dqn:
                nn.adjacency_matrix = adjacency_matrix

    '''Update the target neural network to match the policy neural network'''
    def update_target_weights(self):
        for nn in self.dqn:
            nn.target_net.load_state_dict(nn.policy_net.state_dict())

    def capture_graph_state(self, graph=None, center_node=None):
        """Decision-specific ego graph; unobserved rows are constant zero padding.

        Only observed nodes' queues and induced edges' delays are read. The next
        state's neighborhood must be recentered on the selected next-hop node.
        Keeping global ID slots preserves the existing fixed action space and
        replay batching; zero padding is not an observation of outside queues.
        """
        live = graph is None
        graph = self.dynetwork._network if live else graph
        hops = getattr(self, 'gat_observation_hops', 2)
        if hops == -1:
            observed = set(graph.nodes)
        else:
            if center_node is None:
                raise ValueError('Two-hop observations require an explicit current node')
            observed = set(nx.single_source_shortest_path_length(graph, center_node, cutoff=hops))
        queues = torch.zeros(self.nnodes, 2, dtype=torch.float32)
        for node in sorted(observed):
            attributes = graph.nodes[node]
            capacity = max(1, attributes['max_receive_capacity'])
            queues[node, 0] = len(attributes['sending_queue']) / capacity
            queues[node, 1] = len(attributes['receiving_queue']) / capacity
        # Rejected packets are temporarily held outside sending_queue by router().
        routing_node = getattr(self, '_routing_node', None)
        if live and routing_node in observed:
            queues[routing_node, 0] += len(self.remaining) / max(1, graph.nodes[routing_node]['max_receive_capacity'])
        edges = sorted((min(u, v), max(u, v)) for u, v in graph.subgraph(observed).edges())
        edge_index = torch.tensor(edges, dtype=torch.int32).reshape(-1, 2).T.contiguous()
        delays = torch.tensor([graph[u][v]['edge_delay'] / max(1, self.max_edge_weight)
                               for u, v in edges], dtype=torch.float32)
        return GraphSnapshot(queues, edge_index, delays)

    def helper_calc_reward(self):
        # 获取神经网络所在的设备
        device = self.dqn[1].device
        # 确保state tensor在正确的设备上
        state = F.one_hot(torch.tensor([0], device=device), self.nnodes)

        if(self.input_q_size):
            # print("Take_Queue_Size_As_Additional_Input")  # 调试用，已注释
            size = torch.tensor([5], device=device).unsqueeze(0)
            state = torch.cat((state, size), dim=1)

        # 使用 NeuralNetwork 的 forward 方法，自动处理 GAT 的情况
        model = self.dqn[1]
        graph_state = None
        if model.use_graph_history:
            graph_state = self.capture_graph_state(self.initial_dynetwork._network, center_node=0)
            graph_state.queues.zero_()
            if self.input_q_size:
                graph_state.queues[0, 0] = 5 / max(1, self.max_queue)
        was_training = model.policy_net.training
        try:
            model.policy_net.eval()
            with torch.no_grad():
                past_reward = model.forward(state.float(), graph_state=graph_state).detach()
        finally:
            model.policy_net.train(was_training)

        return past_reward

    ''' Save an image of the current state of the network '''
    def render(self, i=0):
        import warnings
        import tempfile
        # 创建figure并设置布局，避免tight_layout警告
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111)
        
        node_labels = {}
        for node in self.dynetwork._network.nodes:
            node_labels[node] = len(self.dynetwork._network.nodes[node]['sending_queue']) + len(
                self.dynetwork._network.nodes[node]['receiving_queue'])
        nx.draw(self.dynetwork._network, pos=self._positions,
                labels=node_labels, font_weight='bold', ax=ax)
        if self.print_edge_weights:
            edge_labels = nx.get_edge_attributes(
                self.dynetwork._network, 'edge_delay')
            nx.draw_networkx_edge_labels(
                self.dynetwork._network, pos=self._positions, edge_labels=edge_labels, ax=ax)
        script_dir = os.path.dirname(os.path.abspath(__file__))
        results_dir = os.path.join(script_dir, 'network_images/')
        ax.axis('off')
        
        # 使用subplots_adjust手动调整布局，避免tight_layout警告
        fig.subplots_adjust(bottom=0.15, left=0.05, right=0.95, top=0.95)
        fig.text(0.1, 0.05, "total injections: " +
                 str(self.max_initializations + self.dynetwork._initializations))
        
        # 先完成临时图片，再替换旧图，避免写入失败时损坏已有图片。
        output_path = os.path.join(results_dir, f'dynet{i}.png')
        temporary_path = None
        try:
            os.makedirs(results_dir, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=results_dir, suffix='.png', delete=False) as temporary:
                temporary_path = temporary.name
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', category=UserWarning, message='.*tight_layout.*')
                fig.savefig(temporary_path, bbox_inches='tight', dpi=100)
            os.replace(temporary_path, output_path)
        except OSError as exc:
            # 拓扑快照保存失败不应中断训练；只提示一次，后续时间步仍会尝试保存。
            if not getattr(self, '_render_save_warning_shown', False):
                warnings.warn(f'无法保存拓扑图片 {output_path}: {exc}。训练将继续。', RuntimeWarning)
                self._render_save_warning_shown = True
        finally:
            if temporary_path is not None:
                try:
                    os.remove(temporary_path)
                except OSError:
                    pass
            plt.close(fig)

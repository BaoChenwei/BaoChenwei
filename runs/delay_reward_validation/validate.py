"""Verify additive delay cost without altering legacy reward branches."""
import copy
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
os.chdir(ROOT);sys.path.insert(0,str(ROOT))
os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'
os.environ['OMP_NUM_THREADS']='1'
import networkx as nx
from Packet import Packet,Packets
from our_env import dynetworkEnv
import our_env as env_module


def make_env(edges=((0,1,3),(1,3,4)),weight=5.,recycle=False):
    env=dynetworkEnv.__new__(dynetworkEnv)
    graph=nx.Graph();graph.add_nodes_from(range(66))
    for u,v,delay in edges:graph.add_edge(u,v,edge_delay=delay)
    for node in graph:
        graph.nodes[node].update(sending_queue=[],receiving_queue=[],max_receive_capacity=75,growth=0)
    graph.nodes[0]['sending_queue']=[0]
    packet=Packet(0,3,0,0,0)
    network=SimpleNamespace(_network=graph,_packets=Packets({0:packet}),_deliveries=0,
                            _delivery_times=[],_rejections=0)
    def generate(index,wait):
        if recycle:network._packets.packetList[index]=Packet(2,3,2,index,0)
    network.GeneratePacket=generate
    env.dynetwork=network;env.max_queue=75;env.nnodes=66
    env.delay_penalty_weight=weight;env.packet=0;env.remaining=[]
    env.curr_queue=graph.nodes[0]['sending_queue']
    return env,packet


class DelayRewardTests(unittest.TestCase):
    def test_only_gat_variants_enable_delay_penalty_at_environment_creation(self):
        cases=[('GAT-DDQN',1,1,0,5.),('DQN',0,0,0,0.),
               ('DDQN',0,1,0,0.),('Dueling-DDQN',0,1,1,0.),
               ('GAT-Dueling-DDQN',1,1,1,5.)]
        for name,gat,double,dueling,expected in cases:
            with self.subTest(algorithm=name), \
                 patch.dict(env_module.setting['DQN'],use_gat=gat,use_ddqn=double,use_dueling=dueling), \
                 patch.dict(env_module.setting['AGENT'],delay_penalty_weight=5.), \
                 patch.dict(env_module.setting['NETWORK'],network_type='random'), \
                 patch.object(dynetworkEnv,'init_dqns',return_value=[]), \
                 patch.object(env_module.nx,'write_gexf'), \
                 patch.object(env_module.nx,'spring_layout',return_value={}), \
                 patch.object(env_module.dynetwork.DynamicNetwork,'randomGeneratePackets'):
                real=dynetworkEnv(1)
                self.assertEqual(real.delay_penalty_weight,expected)
                env,pkt=make_env(weight=real.delay_penalty_weight)
                pkt.set_time(4)
                self.assertEqual(env.send_packet(1),60-expected*7)

    def test_normal_forward_keeps_base_and_subtracts_wait_plus_link_delta(self):
        env,pkt=make_env()
        node=env.dynetwork._network.nodes[1]
        node.update(sending_queue=[9,10],receiving_queue=[(11,1)],growth=2)
        pkt.set_time(4)
        base=.8*75-3-5*2
        self.assertEqual(env.send_packet(1),base-5*(4+3))
        self.assertEqual(pkt.get_time(),7)
        self.assertEqual(pkt._reward_time_checkpoint,7)

    def test_arrival_keeps_20N_and_settles_before_packet_id_reuse(self):
        env,pkt=make_env(edges=((0,3,4),),recycle=True)
        pkt.set_time(3)
        self.assertEqual(env.send_packet(3),20*66)
        self.assertEqual(env.dynetwork._delivery_times,[7])
        new=env.dynetwork._packets.packetList[0]
        self.assertIsNot(pkt,new)
        self.assertEqual(new.get_time(),0)
        self.assertEqual(new._reward_time_checkpoint,0)

    def test_unreachable_keeps_minus_50(self):
        env,pkt=make_env(edges=((0,1,3),))
        pkt.set_time(2)
        self.assertEqual(env.send_packet(1),-50)
        self.assertEqual(pkt._reward_time_checkpoint,5)

    def test_unreachable_interval_is_not_charged_by_later_normal_forwarding(self):
        env,pkt=make_env(edges=((0,1,3),))
        pkt.set_time(2)
        self.assertEqual(env.send_packet(1),-50)
        graph=env.dynetwork._network
        graph.add_edge(1,2,edge_delay=4);graph.add_edge(2,3,edge_delay=1)
        graph.nodes[1]['receiving_queue']=[]
        env.curr_queue=[0]
        pkt.set_time(pkt.get_time()+2)
        self.assertEqual(env.send_packet(2),60-5*(2+4))

    def test_rejected_attempt_retains_none_and_defers_pending_time(self):
        env,pkt=make_env()
        env.dynetwork._network.nodes[1]['sending_queue']=list(range(75))
        pkt.set_time(4)
        reward,*_=env.step(1)
        self.assertIsNone(reward)
        self.assertEqual(pkt.get_curPos(),0)
        self.assertEqual(pkt._reward_time_checkpoint,0)
        self.assertEqual(env.dynetwork._rejections,1)
        env.dynetwork._network.nodes[1]['sending_queue']=[]
        env.curr_queue=env.remaining;env.remaining=[]
        pkt.set_time(6)
        reward,*_=env.step(1)
        self.assertEqual(reward,.8*75-5*(6+3))

    def test_only_normal_hop_is_charged_and_arrival_is_exempt(self):
        env,pkt=make_env()
        pkt.set_time(4)
        first=env.send_packet(1)
        env.dynetwork._network.nodes[1]['receiving_queue']=[]
        env.curr_queue=[0]
        pkt.set_time(pkt.get_time()+2)
        second=env.send_packet(3)
        total_base=.8*75+20*66
        self.assertEqual(first+second,total_base-5*7)
        self.assertEqual(second,20*66)
        self.assertEqual(pkt.get_time(),13)

    def test_zero_coefficient_reproduces_legacy_branch_rewards(self):
        normal,pkt=make_env(weight=0.);pkt.set_time(4)
        self.assertEqual(normal.send_packet(1),60)
        arrival,pkt=make_env(edges=((0,3,4),),weight=0.)
        self.assertEqual(arrival.send_packet(3),1320)
        broken,pkt=make_env(edges=((0,1,3),),weight=0.)
        self.assertEqual(broken.send_packet(1),-50)

    def test_packet_clock_settlement_is_once_only(self):
        pkt=Packet(0,1,0,0,0)
        pkt.set_time(5)
        self.assertEqual(pkt.settle_reward_time_delta(),5)
        self.assertEqual(pkt.settle_reward_time_delta(),0)
        pkt.set_time(8)
        self.assertEqual(pkt.settle_reward_time_delta(),3)


if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(DelayRewardTests))
    out=Path(__file__).resolve().parent
    (out/'summary.json').write_text(json.dumps(dict(tests_run=result.testsRun,passed=result.wasSuccessful(),
        coefficient=5.,penalty_scope='GAT variants only, ordinary reachable forwarding; non-GAT, arrival and unreachable branches exempt',
        time_definition='existing packet._time increment since last reward-bearing forwarding',
        rejection='None preserved; pending time charged only if next valid forwarding is ordinary reachable'),indent=2),encoding='utf-8')
    if not result.wasSuccessful():sys.exit(1)

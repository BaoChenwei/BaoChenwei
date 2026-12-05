"""Production single-layer adoption checks and isolated routing smoke."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'
os.environ['OMP_NUM_THREADS']='1'
os.chdir(ROOT);sys.path.insert(0,str(ROOT))
import torch
torch.set_num_threads(1)
torch.cuda.is_available=lambda:False
from GAT_DQN import GAT_DQN
import neural_network
from our_agent import QAgent


def load_file(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


archive=load_file('_two_layer_reference',HERE/'GAT_DQN.two_layer.py')
with patch.dict(sys.modules,{'GAT_DQN':archive}):
    reference=load_file('_ablation_reference',ROOT/'runs/gat_three_way_ablation/ablation_model.py')


def fixture(n=8):
    x=torch.zeros(2,n+1,dtype=torch.double);x[0,0]=1;x[1,4]=1
    a=torch.zeros(2,n,n,dtype=torch.double)
    for b,edges in enumerate([[(0,1),(0,2),(0,3)],[(4,1),(4,2),(1,2)]]):
        for u,v in edges:a[b,u,v]=a[b,v,u]=1
    return x,a,torch.rand(2,n,2,dtype=torch.double)*.2,torch.rand(2,n,n,1,dtype=torch.double)


class SingleLayerChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.previous=copy.deepcopy(neural_network.setting)

    def tearDown(self):
        neural_network.setting=self.previous

    def test_ablation_output_and_gradient_equivalence(self):
        model=GAT_DQN(8,1).double().eval()
        ref=reference.AblationGAT(8,1,'one_no_self').double().eval()
        ref.load_state_dict(model.state_dict(),strict=True)
        data=fixture()
        actual=model(*data);expected=ref(*data)
        torch.testing.assert_close(actual,expected,atol=1e-12,rtol=1e-10)
        actual.square().sum().backward();expected.square().sum().backward()
        for (_,p),(_,q) in zip(model.named_parameters(),ref.named_parameters()):
            torch.testing.assert_close(p.grad,q.grad,atol=1e-11,rtol=1e-9)

    def test_no_self_loops_no_second_layer_no_outside_queue_read(self):
        model=GAT_DQN(8,1).double().eval()
        self.assertFalse(hasattr(model,'gat_layer2'))
        x,a,q,d=fixture();base=model(x,a,q,d)
        looped=a.clone();looped.diagonal(dim1=-2,dim2=-1).fill_(1)
        torch.testing.assert_close(model(x,looped,q,d),base,atol=0,rtol=0)
        outside=q.clone();outside[:,7,:]+=100
        torch.testing.assert_close(model(x,a,outside,d),base,atol=0,rtol=0)

    def test_neighbor_queue_changes_star_output(self):
        model=GAT_DQN(8,1).double().eval()
        x,a,q,d=fixture();changed=q.clone();changed[0,1,:]+=.2
        self.assertGreater((model(x,a,changed,d)[0]-model(x,a,q,d)[0]).abs().max().item(),1e-8)

    def test_production_wrapper_and_replay_training(self):
        neural_network.setting['DQN'].update(use_gat=1,use_ddqn=1,use_dueling=0)
        wrapper=neural_network.NeuralNetwork(2,3,1,capacity=8)
        self.assertIsInstance(wrapper.policy_net,GAT_DQN)
        self.assertIsInstance(wrapper.target_net,GAT_DQN)
        self.assertFalse(wrapper.target_net.training)
        for p,q in zip(wrapper.policy_net.parameters(),wrapper.target_net.parameters()):
            torch.testing.assert_close(p,q)
        from replay_memory import GraphSnapshot
        graph=GraphSnapshot(torch.ones(3,2)*.2,torch.tensor([[0,1],[1,2]],dtype=torch.int32),torch.tensor([.2,.3]))
        agent=QAgent.__new__(QAgent)
        agent.config=dict(update_models=torch.ones(1,3,dtype=torch.bool),batch_size=2,
            sample_memory=1,recent_memory=0,priority_memory=0,use_ddqn=1,gamma=.6)
        state=torch.tensor([[1.,0,0,.2]]);next_state=torch.tensor([[0.,1,0,.1]])
        before=copy.deepcopy(wrapper.policy_net.state_dict())
        for reward in (2.,3.):agent.learn(wrapper,state,1,reward,next_state,graph,graph)
        self.assertFalse(torch.equal(before['output_layer.weight'],wrapper.policy_net.output_layer.weight))
        self.assertTrue(all(torch.isfinite(p).all() for p in wrapper.policy_net.parameters()))
        for key,p in wrapper.target_net.state_dict().items():torch.testing.assert_close(p,before[key])

    def test_all_single_layer_ablation_checkpoints_strict_load_and_match(self):
        results=[]
        model=GAT_DQN(66,1).double().eval()
        ref=reference.AblationGAT(66,1,'one_no_self').double().eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()),18020)
        data=fixture(66)
        for seed in (11,29,47):
            checkpoint=torch.load(ROOT/f'runs/gat_three_way_ablation/one_no_self_seed{seed}/checkpoint.pt',map_location='cpu',weights_only=True)
            largest=0.
            for kind in ('policies','targets'):
                for weights in checkpoint[kind]:
                    model.load_state_dict(weights,strict=True);ref.load_state_dict(weights,strict=True)
                    with torch.no_grad():
                        actual=model(*data);expected=ref(*data)
                    torch.testing.assert_close(actual,expected,atol=1e-9,rtol=1e-9)
                    largest=max(largest,(actual-expected).abs().max().item())
            results.append(dict(seed=seed,strict_loaded_networks=132,max_absolute_output_difference=largest))
        (HERE/'checkpoint_equivalence.json').write_text(json.dumps(results,indent=2),encoding='utf-8')

    def test_old_two_layer_weights_are_not_silently_accepted(self):
        legacy=archive.GAT_DQN(8,1)
        with self.assertRaises(RuntimeError):GAT_DQN(8,1).load_state_dict(legacy.state_dict(),strict=True)


def smoke():
    folder=HERE/'workspace';folder.mkdir(exist_ok=True)
    for source in ROOT.glob('*.py'):shutil.copy2(source,folder/source.name)
    cfg=json.loads((ROOT/'Setting.json').read_text(encoding='utf-8'))
    cfg['NETWORK'].update({'number nodes':8,'network_type':'random','edge degree':28,
        'initial num packets':12,'max_additional_packets':4,'min_edge_removal':0,'max_edge_removal':0,'max_edge_weight':2})
    cfg['DQN'].update(memory_batch_size=2,memory_bank_size=8,use_gat=1,use_ddqn=1,use_dueling=0)
    cfg['Simulation'].update(training_episodes=2,max_allowed_time_step_per_episode=40,
        test_network_load_min=8,test_network_load_max=16,test_network_load_step_size=8,
        test_trials_per_load=1,plot_routing_network=0,learning_plot=0)
    (folder/'Setting.json').write_text(json.dumps(cfg),encoding='utf-8')
    code='''
import json
import torch
torch.cuda.is_available=lambda:False
import compare_algorithms as c
r=c.run_algorithm(dict(next(a for a in c.algorithms if a['name']=='GAT-DDQN'),seed=42))
assert len(r['train']['total_reward'])==2
assert len(r['test']['maxNumPkts'])==2
from neural_network import NeuralNetwork
n=NeuralNetwork(0,8,1)
assert not hasattr(n.policy_net,'gat_layer2')
open('smoke_summary.json','w').write(json.dumps(dict(algorithm=r['name'],training_episodes=2,test_loads=r['network_load'].tolist(),single_layer=True)))
'''
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONIOENCODING='utf-8')
    run=subprocess.run([sys.executable,'-c',code],cwd=folder,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf-8')
    (HERE/'smoke.log').write_text(run.stdout,encoding='utf-8')
    if run.returncode:raise RuntimeError(run.stdout[-4000:])
    shutil.copy2(folder/'smoke_summary.json',HERE/'smoke_summary.json')
    print('PASS: isolated production GAT-DDQN training and load testing')


if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(SingleLayerChecks))
    if not result.wasSuccessful():sys.exit(1)
    smoke()
    (HERE/'summary.json').write_text(json.dumps(dict(tests_passed=result.testsRun,smoke_passed=True,production_parameters_per_destination=18020),indent=2),encoding='utf-8')

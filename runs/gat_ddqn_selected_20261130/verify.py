"""Check the selected network and the two production entry points in copies."""
import argparse
import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

os.environ.update(KMP_DUPLICATE_LIB_OK='TRUE', OMP_NUM_THREADS='1', PYTHONIOENCODING='utf-8', CUDA_VISIBLE_DEVICES='')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CHECK = HERE/'verification'
FILES = ['GAT_DQN.py','neural_network.py','our_env.py','our_agent.py','replay_memory.py',
         'DQN.py','Packet.py','dynetwork.py','satellite_graphy.py','UpdateEdges.py',
         'routing_metrics.py','compare_algorithms.py','compare_from_csv.py','DeepQSimulation.py','device_utils.py']


def save(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def units(sandbox):
    sys.path.insert(0, str(sandbox)); os.chdir(sandbox)
    import torch
    import numpy as np
    import networkx as nx
    torch.cuda.is_available = lambda: False
    torch.set_num_threads(1)
    import our_env, our_agent, neural_network, replay_memory
    from GAT_DQN import GAT_DQN
    passed = []
    def check(name, condition):
        assert bool(condition), name
        passed.append(name)
    fixture = torch.load(HERE/'selected_output_reference.pt', map_location='cpu', weights_only=True)
    for seed, expected in fixture['expected'].items():
        model = GAT_DQN(12, 1).eval()
        model.load_state_dict(torch.load(HERE/f'GAT-DDQN_seed{seed}/policy_weights.pt', map_location='cpu', weights_only=True)[0])
        with torch.no_grad():
            actual = model(fixture['x'], fixture['adjacency'], fixture['queues'], fixture['edge_delay'])
        check(f'seed {seed}: retained checkpoint Q values unchanged', torch.equal(actual, expected))
        check(f'seed {seed}: no direct-state branch parameters', not any('state_branch' in key for key in model.state_dict()))
    # Outside state must not be read, even when the simulator has more nodes.
    graph = nx.path_graph(6)
    class Forbidden:
        def __len__(self): raise AssertionError('Read outside one-hop state')
    for node in graph:
        graph.nodes[node].update(sending_queue=[1] if node<2 else Forbidden(), receiving_queue=[] if node<2 else Forbidden(), max_receive_capacity=10)
    graph[0][1]['edge_delay'] = 2
    from types import SimpleNamespace
    env = object.__new__(our_env.dynetworkEnv)
    env.nnodes=6; env.max_edge_weight=5; env.dynetwork=SimpleNamespace(_network=graph)
    env._routing_node=0; env.remaining=[7]
    current=env.capture_graph_state(center_node=0)
    check('one-hop queues and deferred packets included; outside rows zero', current.queues[0,0]==.2 and current.queues[1,0]==.1 and torch.count_nonzero(current.queues[2:])==0)
    check('only one-hop induced edges and link delays captured', set(current.edge_index.flatten().tolist())=={0,1} and current.edge_delay[0]==.4)
    graph.nodes[2].update(sending_queue=[2],receiving_queue=[]);graph[1][2]['edge_delay']=3
    following=env.capture_graph_state(center_node=1)
    check('next observation recenters at the chosen action',following.queues[2,0]==.1 and torch.count_nonzero(following.queues[3:])==0)
    memory=replay_memory.ReplayMemory(4)
    state=torch.tensor([[1.,0,0,0,0,0,1.]])
    memory.push(state,1,state,1.,current,following)
    current.queues.zero_();following.edge_delay.zero_()
    check('replay freezes current and next graph independently',memory.memory[0].graph_state.queues[1,0]==.1 and memory.memory[0].next_graph_state.edge_delay.sum()>0)
    model=GAT_DQN(6,1,dropout=0).eval()
    isolated={'queues':torch.ones(1,6,2),'adjacency':torch.zeros(1,6,6),'edge_delay':torch.zeros(1,6,6,1)}
    with torch.no_grad():
        q0=model(state,isolated['adjacency'],isolated['queues'],isolated['edge_delay'])
        isolated['queues']*=9
        q1=model(state,isolated['adjacency'],isolated['queues'],isolated['edge_delay'])
    check('no implicit self-loop or isolated-node feature aggregation',torch.equal(q0,q1) and torch.isfinite(q0).all())
    class Stub:
        use_graph_history=True
        device='cpu'
        def forward(self,state,graph_state=None): return torch.tensor([[100.,3.,9.,7.,5.,4.]]).expand(len(state),-1)
        def target_forward(self,state,graph_state=None): return torch.tensor([[1000.,30.,20.,40.,50.,60.]]).expand(len(state),-1)
    agent=object.__new__(our_agent.QAgent);agent.adjacency=np.ones((6,6))
    check('bootstrap ignores live topology and excludes self action',agent.get_next_QVal_DDQN(Stub(),state,torch.tensor([0]),5,[memory.memory[0].graph_state]).item()==30.)
    check('terminal bootstrap remains zero',agent.get_next_QVal_DDQN(Stub(),state,torch.tensor([0]),0,[memory.memory[0].graph_state]).item()==0.)
    base=json.loads((sandbox/'Setting.json').read_text())
    base['NETWORK'].update({'number nodes':12,'holding capacity':10,'sending capacity':2,'initial num packets':96,'max_additional_packets':1,'max_edge_weight':5,'min_edge_removal':0,'max_edge_removal':2})
    ring=nx.watts_strogatz_graph(12,4,0)
    class Input:
        def __init__(self,*args): pass
        def graphy_generate(self):return ring.copy()
    our_env.satellite_graphy.Network_input=Input
    trained=[]
    for name,gat,double in [('DQN',0,0),('DDQN',0,1),('GAT-DDQN',1,1)]:
        config=copy.deepcopy(base);config['DQN'].update(use_gat=gat,use_ddqn=double)
        for module in [our_env,our_agent,neural_network,replay_memory]:
            module.setting.clear();module.setting.update(config)
        torch.manual_seed(71);np.random.seed(71)
        import random
        random.seed(71)
        with contextlib.redirect_stdout(io.StringIO()):
            env=our_env.dynetworkEnv(1);agent=our_agent.QAgent(env.dynetwork)
            initial=[[p.detach().clone() for p in m.policy_net.parameters()] for m in env.dqn]
            for episode in range(3):
                env.reset(96);env.dynetwork._max_initializations=0
                agent.config['update_models'][:]=False
                for step in range(40):
                    env.updateWhole(agent)
                    agent.config['update_models'][:]=True
                    for dest,m in enumerate(env.dqn):agent.learn(m,None,0,0,dest)
                    agent.config['update_models'][:]=False
                    if (step+1)%10==0:env.update_target_weights()
            updated=[any(not torch.equal(p,old) for p,old in zip(m.policy_net.parameters(),prior)) for m,prior in zip(env.dqn,initial)]
            check(f'{name}: all destination models trained',all(updated))
            check(f'{name}: finite trained weights',all(torch.isfinite(p).all() for m in env.dqn for p in m.policy_net.parameters()))
            before=[[p.detach().clone() for p in m.policy_net.parameters()] for m in env.dqn]
            env.reset(96);env.dynetwork._max_initializations=0;agent.config['epsilon']=0.
            for step in range(10):env.updateWhole(agent,learn=False)
        check(f'{name}: evaluation disables dropout and freezes weights',all(not m.policy_net.training and not m.target_net.training for m in env.dqn) and all(torch.equal(p,old) for m,prior in zip(env.dqn,before) for p,old in zip(m.policy_net.parameters(),prior)))
        trained.append({'algorithm':name,'updated_destinations':sum(updated)})
    save(CHECK/'unit_checks.json',{'passed':len(passed),'checks':passed,'training':trained})
    print(f'{len(passed)} checks passed, including three-method training/evaluation.')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--unit',type=Path);args=parser.parse_args()
    if args.unit:units(args.unit.resolve());return
    CHECK.mkdir(exist_ok=False)
    root_bytes=(ROOT/'Setting.json').read_bytes()
    config=json.loads(root_bytes)
    config['NETWORK'].update({'initial num packets':48,'max_additional_packets':8})
    config['DQN'].update(memory_bank_size=32,memory_batch_size=4)
    config['Simulation'].update(training_episodes=1,max_allowed_time_step_per_episode=40,test_network_load_min=48,test_network_load_max=48,test_network_load_step_size=48,test_trials_per_load=1,plot_routing_network=0,learning_plot=0,test_diff_network_load_plot=0)
    def prepare(folder):
        folder.mkdir();(folder/'AER_data').mkdir();(folder/'q-learning').mkdir()
        for name in FILES:shutil.copy2(ROOT/name,folder/name)
        shutil.copy2(ROOT/'AER_data/result1.csv',folder/'AER_data/result1.csv')
        save(folder/'Setting.json',config)
    def run(folder,argv,log):
        with (folder/log).open('w',encoding='utf-8') as output:
            subprocess.run([sys.executable,'-u',*argv],cwd=folder,stdout=output,stderr=subprocess.STDOUT,check=True)
    source=CHECK/'source';prepare(source)
    run(source,[str(Path(__file__).resolve()),'--unit',str(source)],'unit_checks.log')
    prefix="import torch,runpy;torch.cuda.is_available=lambda:False;torch.set_num_threads(1);"
    run(source,['-c',prefix+"runpy.run_path('compare_algorithms.py',run_name='__main__')",'--episodes','1','--steps','40','--trials','1','--no-render','--seed','11'],'comparison.log')
    for key,name in [('dqn','DQN'),('ddqn','DDQN'),('gat','GAT-DDQN')]:
        assert list(source.glob(f'{name}_test_*.csv')),name
        folder=CHECK/f'standalone_{key}';prepare(folder)
        code=prefix+"ns=runpy.run_path('DeepQSimulation.py',run_name='__main__');"
        code+=f"assert ns['env'].dqn[0].use_gat=={key=='gat'};assert bool(ns['agent'].config['use_ddqn'])=={key!='dqn'};assert ns['alg_name']=={name!r}"
        run(folder,['-c',code,'--algorithm',key],'standalone.log')
        save(folder/'entry_checks.json',{'algorithm':name,'actual_network_and_ddqn_flags_match':True})
    csv_files=[str(sorted(source.glob(f'{name}_test_*.csv'))[0]) for name in ['DQN','DDQN','GAT-DDQN']]
    run(source,['compare_from_csv.py',*csv_files,'--output','csv_figures','--timestamp','selected_smoke'],'csv_plot.log')
    assert len(list((source/'csv_figures').glob('*.png')))>=2
    assert (ROOT/'Setting.json').read_bytes()==root_bytes
    save(CHECK/'completion.json',{'passed':True,'production_comparison':True,'standalone_algorithms':['DQN','DDQN','GAT-DDQN'],'csv_plots':True,'root_configuration_unchanged':True,'source_sha256':{name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in FILES}})
    print('Selected GAT-DDQN, both entry points and CSV plots passed.')


if __name__=='__main__':main()

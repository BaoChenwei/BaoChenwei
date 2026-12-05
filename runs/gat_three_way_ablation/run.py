"""Paired 66-node, three-seed GAT structure screening; isolated source snapshot.

python runs/gat_three_way_ablation/run.py
The root setting, production model and original results are never modified.
"""
import argparse
import contextlib
import copy
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['PYTHONIOENCODING'] = 'utf-8'
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VARIANTS = ('two_no_self', 'two_self_residual', 'one_no_self')


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def write_rows(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def runtime(folder):
    import torch
    torch.set_num_threads(1)
    torch.cuda.is_available = lambda: False
    os.chdir(folder)
    sys.path.insert(0, str(folder))
    import our_env, our_agent, neural_network, replay_memory, dynetwork
    from ablation_model import AblationGAT
    return torch, our_env, our_agent, neural_network, replay_memory, dynetwork, AblationGAT


def check_models(folder):
    torch, envmod, amod, nnmod, replay, dynamic, Model = runtime(folder)
    from GAT_DQN import GAT_DQN
    torch.manual_seed(73)
    n = 8
    x = torch.zeros(2, n+1, dtype=torch.double); x[0, 0] = 1; x[1, 4] = 1
    a = torch.zeros(2, n, n, dtype=torch.double)
    for b, edges in enumerate([[(0,1),(0,2),(0,3)],[(4,2),(4,3),(2,3)]]):
        for u,v in edges: a[b,u,v] = a[b,v,u] = 1
    q = torch.rand(2,n,2,dtype=torch.double)
    d = torch.rand(2,n,n,1,dtype=torch.double)
    report = {}
    for variant in VARIANTS:
        model = Model(n,1,variant).double().eval()
        dense = Model(n,1,variant,compact=False).double().eval()
        dense.load_state_dict(model.state_dict())
        left = model(x,a,q,d); right = dense(x,a,q,d)
        torch.testing.assert_close(left,right,atol=1e-12,rtol=1e-10)
        left.square().sum().backward(); right.square().sum().backward()
        for p,t in zip(model.parameters(),dense.parameters()):
            torch.testing.assert_close(p.grad,t.grad,atol=1e-11,rtol=1e-9)
        altered = q.clone(); altered[0,1] += .4
        delta = (model(x,a,altered,d)[0]-left[0]).abs().max().item()
        if variant == 'two_no_self':
            original=GAT_DQN(n,1).double().eval();original.load_state_dict(model.state_dict())
            torch.testing.assert_close(left,original(x,a,q,d),atol=1e-12,rtol=1e-10)
            assert delta < 1e-12
        else:
            assert delta > 1e-8
        report[variant] = dict(star_neighbor_queue_delta=delta,
            compact_dense_output_and_gradient_equivalence=True,
            parameters=sum(p.numel() for p in model.parameters()))
    dump(HERE/'structure_checks.json',report)
    print('PASS: structure sensitivity, baseline equivalence, compact/dense outputs and gradients',flush=True)


def worker(folder, variant, seed, episodes, steps, trials):
    torch, envmod, amod, nnmod, replay, dynamic, Model = runtime(folder)
    cfg = json.loads((folder/'Setting.json').read_text(encoding='utf-8'))
    cfg['DQN'].update(use_gat=1,use_ddqn=1,use_dueling=0)
    for module in (envmod,amod,nnmod,replay): module.setting = copy.deepcopy(cfg)
    nnmod.GAT_DQN = lambda n,e: Model(n,e,variant=variant)
    # Independent streams: policy exploration cannot consume environmental RNG.
    amod.random = random.Random(seed+200000)
    envmod.random = random.Random(seed+300000)
    dynamic.random = random.Random(seed+400000)
    random.seed(seed); torch.manual_seed(seed)
    import numpy as np
    np.random.seed(seed)
    started = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        env = envmod.dynetworkEnv(1)
        agent = amod.QAgent(env.dynetwork)
    parameter_count = sum(p.numel() for p in env.dqn[0].policy_net.parameters())
    initial_parameters=[copy.deepcopy(m.policy_net.state_dict()) for m in env.dqn]
    original_change = env.change_network
    scenario = {'seed':0,'step':0}
    def fixed_change():
        # Same topology/deletion/restoration randomness at each paired time step.
        state=random.getstate()
        random.seed(scenario['seed']+scenario['step']*1009)
        try: original_change()
        finally: random.setstate(state)
        scenario['step']+=1
    env.change_network=fixed_change
    import networkx as nx
    scenario_hashes=[]
    def reset(load, scenario_seed):
        dynamic.random=random.Random(scenario_seed)
        envmod.random=random.Random(scenario_seed+1)
        with contextlib.redirect_stdout(io.StringIO()): env.reset(load)
        scenario.update(seed=scenario_seed+2,step=0)
        packets=[(p.get_startPos(),p.get_endPos()) for p in env.dynetwork._packets.packetList.values()]
        scenario_hashes.append(hashlib.sha256(json.dumps(packets).encode()).hexdigest())
        env._decision_times=[]
    def advance(learn):
        env.updateWhole(agent,learn=learn)
        if learn:
            agent.config['update_models'][:]=True
            for dest,model in enumerate(env.dqn): agent.learn(model,None,0,0,dest)
            agent.config['update_models'][:]=False
    def metrics(load, trial, time_steps):
        from routing_metrics import make_test_record
        r=make_test_record(env,variant,load,trial,time_steps)
        r.update(variant=variant,seed=seed,
            Avg_Queue_Length=float(np.mean(env.dynetwork._avg_q_len_arr)),
            Max_Queue_Length=env.dynetwork._max_queue_length,
            Rejections_Per_Packet=env.dynetwork._rejections/r['Generated_Packets'],
            Node_Congestion_Percent=100*sum(env.dynetwork._num_capacity_node)/max(1,sum(env.dynetwork._num_working_node)),
            Mean_Decision_ms=float(np.mean(env._decision_times)) if env._decision_times else 0.)
        return r
    target_interval=cfg['Simulation']['num_time_step_to_update_target_network']
    training=[]
    for episode in range(episodes):
        reset(3000, seed*100000+episode)
        agent.begin_training_episode(episode)
        for step in range(steps):
            advance(True)
            # Count across episodes so a 40-step episode can honor the common
            # 100-step target interval rather than never updating the target.
            if (episode*steps+step+1)%target_interval==0: env.update_target_weights()
        r=metrics(3000,1,steps);r.update(episode=episode+1,epsilon=agent.config['epsilon'],**env.episode_reward_stats())
        training.append(r);write_rows(folder/'training.csv',training)
        dump(folder/'status.json',dict(state='training',variant=variant,seed=seed,episode=episode+1,elapsed_seconds=time.time()-started))
        print(f'{variant} seed={seed} episode={episode+1}/{episodes} elapsed={time.time()-started:.1f}s',flush=True)
    changed=sum(any(not torch.equal(p,initial_parameters[i][key]) for key,p in m.policy_net.state_dict().items()) for i,m in enumerate(env.dqn))
    assert changed>0,'No model weights updated'
    agent.config['epsilon']=0.0001
    testing=[]
    for load in (500,1000,1500,2000,2500,3000):
        for trial in range(trials):
            reset(load,seed*100000+50000+load*10+trial)
            for step in range(steps): advance(False)
            testing.append(metrics(load,trial+1,steps));write_rows(folder/'testing.csv',testing)
        print(f'{variant} seed={seed} tested load={load}',flush=True)
    torch.save({'variant':variant,'seed':seed,'policies':[m.policy_net.state_dict() for m in env.dqn],
                'targets':[m.target_net.state_dict() for m in env.dqn],
                'optimizers':[m.optimizer.state_dict() for m in env.dqn]},folder/'checkpoint.pt')
    dump(folder/'summary.json',dict(variant=variant,seed=seed,parameters_per_destination=parameter_count,
         changed_destination_models=changed,scenario_initial_packet_hashes=scenario_hashes,elapsed_seconds=time.time()-started))
    dump(folder/'status.json',dict(state='complete',elapsed_seconds=time.time()-started))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--episodes',type=int,default=15);p.add_argument('--steps',type=int,default=40)
    p.add_argument('--seeds',type=int,nargs='+',default=[11,29,47]);p.add_argument('--trials',type=int,default=3)
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--worker',choices=VARIANTS);p.add_argument('--folder',type=Path);p.add_argument('--seed',type=int)
    p.add_argument('--check',action='store_true')
    args=p.parse_args()
    if args.worker: return worker(args.folder.resolve(),args.worker,args.seed,args.episodes,args.steps,args.trials)
    snapshot=HERE/'source_snapshot';snapshot.mkdir(exist_ok=True)
    # Freeze the completed ablation's reference implementation. In particular,
    # do not replace its two-layer baseline when production adopts one layer.
    if not (snapshot/'Setting.json').exists():
        for source in ROOT.glob('*.py'): shutil.copy2(source,snapshot/source.name)
        shutil.copy2(ROOT/'Setting.json',snapshot/'Setting.json')
        (snapshot/'AER_data').mkdir(exist_ok=True)
        shutil.copy2(ROOT/'AER_data/result1.csv',snapshot/'AER_data/result1.csv')
    if args.check: return check_models(snapshot)
    # Run validation in a child so experiment imports remain isolated.
    subprocess.run([sys.executable,str(__file__),'--check'],check=True)
    manifest=dict(variants=list(VARIANTS),episodes=args.episodes,steps=args.steps,seeds=args.seeds,trials=args.trials,
       topology='AER_data/result1.csv',nodes=66,loads=[500,1000,1500,2000,2500,3000],train_load=3000,
       target_updates='every 100 cumulative training steps, across episode boundaries',device='CPU, one torch thread per worker',
       observation='one-hop induced ego graph; compact computation with verified output/gradient equivalence',
       uncertainty='seed variation stored in tables; no error bands at user request',
       comparison_limit='self-loops and residual changed jointly; cannot attribute their independent effects',
       timing='original packet time accumulator retained; not calibrated physical latency',
       pairing='same initial packet scenarios and topology random streams; refill timing and source availability are policy-dependent',
       source_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in snapshot.glob('*.py')})
    dump(HERE/'manifest.json',manifest)
    tasks=[]
    for seed in args.seeds:
        for variant in VARIANTS:
            folder=HERE/f'{variant}_seed{seed}';folder.mkdir(exist_ok=True)
            for source in snapshot.glob('*.py'): shutil.copy2(source,folder/source.name)
            shutil.copy2(snapshot/'Setting.json',folder/'Setting.json')
            (folder/'AER_data').mkdir(exist_ok=True)
            shutil.copy2(snapshot/'AER_data/result1.csv',folder/'AER_data/result1.csv')
            tasks.append((variant,seed,folder))
    def execute(task):
        variant,seed,folder=task
        with (folder/'worker.log').open('w',encoding='utf-8') as log:
            result=subprocess.run([sys.executable,str(__file__),'--worker',variant,'--seed',str(seed),
                '--folder',str(folder),'--episodes',str(args.episodes),'--steps',str(args.steps),'--trials',str(args.trials)],
                stdout=log,stderr=subprocess.STDOUT)
        if result.returncode: raise RuntimeError(f'{variant} seed {seed} failed; see {folder}/worker.log')
        print(f'Completed {variant} seed={seed}',flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(execute,tasks))
    print('All workers completed',flush=True)


if __name__=='__main__': main()

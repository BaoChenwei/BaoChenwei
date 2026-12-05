"""Reproducible paired, small-scale validation; never edits root Setting.json.

python runs/gat_onehop_self_direct_15ep_20261130/validate.py
python .../validate.py --episodes 20 --steps 80 --seeds 11 29 47
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['PYTHONIOENCODING'] = 'utf-8'
ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
VARIANTS = ['dqn', 'ddqn', 'gat_onehop', 'gat_onehop_self', 'gat_twohop', 'gat_twohop_self', 'gat_twohop_direct', 'gat_onehop_self_direct']


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def write_csv(path, rows):
    with Path(path).open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_runtime(folder, variant):
    import torch
    torch.cuda.is_available = lambda: False  # CPU only for this validation process.
    torch.set_num_threads(1)
    sys.path.insert(0, str(folder / 'source_snapshot'))
    import our_env, our_agent, neural_network, replay_memory
    config = json.loads((folder / 'source_snapshot' / 'Setting.json').read_text())
    config['DQN'].update(use_gat=int(variant.startswith('gat')),
                         use_ddqn=int(variant != 'dqn'),
                         gat_dynamic_graph=int(variant.startswith('gat')),
                         gat_direct_state=int(variant.endswith('_direct')),
                         gat_observation_hops=1 if 'onehop' in variant else 2,
                         gat_self_loops=int('_self' in variant))
    for module in [our_env, our_agent, neural_network, replay_memory]:
        module.setting.clear()
        module.setting.update(config)
    return torch, our_env, our_agent, neural_network, replay_memory, config


def make_tape(rng, load, steps):
    import numpy as np
    import networkx as nx
    edges = sorted(nx.watts_strogatz_graph(12, 4, 0).edges())
    counts = [0] * 12
    pairs = []
    for _ in range(load):
        source = int(rng.choice([n for n in range(12) if counts[n] < 10]))
        target = int(rng.choice([n for n in range(12) if n != source]))
        counts[source] += 1
        pairs.append((source, target))
    active = np.ones((steps, len(edges)), dtype=np.uint8)
    for step in range(steps):
        active[step, rng.choice(len(edges), size=int(rng.integers(0, 3)), replace=False)] = 0
    delays = rng.integers(1, 6, size=active.shape).astype(np.int16)
    return dict(pairs=np.array(pairs), edges=np.array(edges), active=active, delays=delays)


def functional_checks(folder):
    import numpy as np
    import networkx as nx
    torch, env_mod, agent_mod, nn_mod, replay, _ = load_runtime(folder, 'gat_twohop_direct')
    from GAT_DQN import GAT_DQN
    passed = []
    def check(name, condition):
        if not bool(condition):
            raise AssertionError(name)
        passed.append(name)
    torch.manual_seed(123)
    N = 4
    snapshot = replay.GraphSnapshot(torch.rand(N, 2), torch.tensor([[0, 0, 1, 2], [1, 3, 2, 3]], dtype=torch.int32), torch.tensor([.2, .8, .4, .6]))
    x = torch.tensor([[1., 0, 0, 0, 2.]])
    memory = replay.ReplayMemory(4)
    memory.push(x, 1, x, 1., snapshot, snapshot)
    frozen = memory.memory[0].graph_state
    snapshot.queues.add_(10); snapshot.edge_delay.zero_(); snapshot.edge_index.zero_()
    check('replay freezes queues, topology and delay', frozen.queues.max() < 1 and frozen.edge_delay.sum() > 0 and frozen.edge_index.max() == 3)
    for i in range(1, 7):
        memory.push(x, i, x, float(i))
    check('ring buffer evicts oldest and recent sampling is chronological', [e.action for e in memory.take_recent(4)] == [3, 4, 5, 6])
    check('legacy four-field push and random sampling', len(memory.sample(2)) == 2 and memory.can_provide_sample(4))
    batch, ids = memory.take_priority(1)
    memory.update_priorities(ids, torch.tensor([[1.]]), torch.tensor([[2.]]))
    check('priority replay supports batch size one', len(batch) == 1 and memory.prob_weight[ids[0]] > 0)
    check('empty memory readiness', not replay.ReplayMemory(1).can_provide_sample(1))
    g = replay.batch_graph_snapshots(frozen, 'cpu')
    net = GAT_DQN(N, 1, dropout=0, dynamic_graph=True, direct_state=False).eval()
    q0 = net(x, g['adjacency'], g['queues'], g['edge_delay'])
    neighbor = g['queues'].clone(); neighbor[0, 1] += .8
    check('neighbor queues change Q without changing current-node observation', not torch.allclose(q0, net(x, g['adjacency'], neighbor, g['edge_delay']), atol=1e-8))
    q0.sum().backward()
    grads = [layer.edge_attention.grad for layer in [*net.gat_layers, net.gat_layer2]]
    check('delay attention coefficients receive finite nonzero gradients', all(v is not None and torch.isfinite(v).all() and v.abs().sum() > 0 for v in grads))
    with torch.no_grad():
        for layer in [*net.gat_layers, net.gat_layer2]:
            layer.edge_attention.fill_(.7)
    changed = g['edge_delay'].clone(); changed[:, 0, 1] = 1.; changed[:, 1, 0] = 1.
    check('nonuniform delay changes attention/Q', not torch.allclose(net(x, g['adjacency'], g['queues'], g['edge_delay']), net(x, g['adjacency'], g['queues'], changed), atol=1e-8))
    net2 = GAT_DQN(N, 1, dropout=0, dynamic_graph=True, direct_state=True)
    net2.load_state_dict(net.state_dict(), strict=False)
    with torch.no_grad():
        net2.state_branch[-1].weight.fill_(.2)
    empty = torch.zeros_like(g['adjacency'])
    local = g['queues'].clone(); local[:, 0] += .4
    check('direct branch retains local queue information even with no graph edges', not torch.allclose(net2(x, empty, local, g['edge_delay']), net2(x, empty, g['queues'], g['edge_delay'])))
    qbatch = net(torch.cat([x, x]), g['adjacency'].expand(2, -1, -1), torch.cat([g['queues'], neighbor]), g['edge_delay'].expand(2, -1, -1, -1))
    check('batch samples keep independent graph features', torch.allclose(qbatch[0], net(x, g['adjacency'], g['queues'], g['edge_delay'])[0], atol=1e-6) and torch.allclose(qbatch[1], net(x, g['adjacency'], neighbor, g['edge_delay'])[0], atol=1e-6))
    class Stub:
        use_graph_history = True
        device = 'cpu'
        def forward(self, state, graph_state=None):
            return torch.tensor([[1., 3., 9., 7.]]).expand(len(state), -1)
        def target_forward(self, state, graph_state=None):
            return torch.tensor([[10., 30., 20., 40.]]).expand(len(state), -1)
    agent = object.__new__(agent_mod.QAgent)
    agent.adjacency = np.zeros((4, 4))  # live topology is deliberately unrelated.
    hist = replay.GraphSnapshot(torch.zeros(4, 2), torch.tensor([[0, 0], [1, 2]]), torch.ones(2))
    check('DDQN uses historical next-action mask and policy selection/target evaluation', agent.get_next_QVal_DDQN(Stub(), x, torch.tensor([0]), 3, [hist]).item() == 20)
    check('DQN target max uses historical mask', agent.get_next_QVal(Stub(), x, torch.tensor([0]), 3, [hist]).item() == 30)
    check('terminal bootstrap is zero', agent.get_next_QVal_DDQN(Stub(), x, torch.tensor([0]), 0, [hist]).item() == 0)
    check('isolated next-node bootstrap is finite zero', agent.get_next_QVal_DDQN(Stub(), x, torch.tensor([3]), 0, [hist]).item() == 0)
    live_graph = nx.Graph(); live_graph.add_nodes_from(range(4)); live_graph.add_edge(0, 1, edge_delay=3)
    for n in live_graph:
        live_graph.nodes[n].update(sending_queue=[1] if n == 1 else [], receiving_queue=[], max_receive_capacity=10)
    env = object.__new__(env_mod.dynetworkEnv)
    from types import SimpleNamespace
    env.dynetwork = SimpleNamespace(_network=live_graph)
    env.nnodes = 4; env.max_edge_weight = 5
    env._routing_node = 0; env.remaining = [8, 9]
    s0 = env.capture_graph_state(center_node=0)
    live_graph.nodes[1]['sending_queue'].append(2)
    live_graph[0][1]['edge_delay'] = 5
    s1 = env.capture_graph_state(center_node=0)
    check('decision snapshots include temporarily deferred packets and independent neighbor queues/delays', s0.queues[0, 0] == .2 and s1.queues[1, 0] > s0.queues[1, 0] and s1.edge_delay[0] > s0.edge_delay[0])
    # A path guarantees that a two-hop ball excludes real nodes and edges.
    path = nx.path_graph(8)
    for node in path:
        path.nodes[node].update(sending_queue=list(range(node+1)), receiving_queue=[99], max_receive_capacity=20)
    nx.set_edge_attributes(path, 2, 'edge_delay')
    env.nnodes = 8; env.gat_observation_hops = 2; env._routing_node = None
    env.dynetwork._network = path
    local = env.capture_graph_state(center_node=0)
    check('two-hop capture excludes queues outside radius and crossing edges', torch.count_nonzero(local.queues[3:]) == 0 and set(local.edge_index.flatten().tolist()) == {0,1,2})
    following = env.capture_graph_state(center_node=1)
    check('next graph is recentered on next hop, including its newly visible nodes', following.queues[3,0] > 0 and torch.count_nonzero(following.queues[4:]) == 0)
    # Outside queue objects deliberately cannot be read: reading them would raise.
    class Forbidden:
        def __len__(self): raise AssertionError('Read outside-neighborhood state')
    for node in range(3,8):
        path.nodes[node]['sending_queue'] = Forbidden()
        path.nodes[node]['receiving_queue'] = Forbidden()
    for u,v in [(2,3),(3,4),(4,5),(5,6),(6,7)]:
        del path[u][v]['edge_delay']
    guarded = env.capture_graph_state(center_node=0)
    check('outside queues and link delays are never read', torch.equal(guarded.queues,local.queues) and torch.equal(guarded.edge_delay,local.edge_delay))
    # Compare full vs local inputs with exactly identical network weights.
    nx.set_edge_attributes(path, 2, 'edge_delay')
    for node in range(3,8):
        path.nodes[node].update(sending_queue=[8,9],receiving_queue=[99])
    env.gat_observation_hops = -1
    full = env.capture_graph_state(center_node=0)
    graph_model = GAT_DQN(8,1,dropout=.1,dynamic_graph=True,direct_state=True)
    graph_model.state_branch[-1].weight.data.fill_(.1)
    state8 = torch.zeros(1,9); state8[0,0]=1; state8[0,8]=1
    def evaluate(model, snapshot):
        data=replay.batch_graph_snapshots(snapshot,'cpu')
        return model(state8,data['adjacency'],data['queues'],data['edge_delay'])
    graph_model.eval()
    check('two graph layers have matching full/two-hop outputs in evaluation', torch.allclose(evaluate(graph_model,full),evaluate(graph_model,local),atol=1e-6))
    graph_model.train()
    torch.manual_seed(789); qfull=evaluate(graph_model,full)
    torch.manual_seed(789); qlocal=evaluate(graph_model,local)
    check('full/two-hop agree with matched training dropout masks', torch.allclose(qfull,qlocal,atol=1e-6))
    qfull.sum().backward()
    full_grad={key:p.grad.clone() for key,p in graph_model.named_parameters() if p.grad is not None}
    graph_model.zero_grad(); qlocal.sum().backward()
    check('full/two-hop gradients agree for current-node Q values', all(torch.allclose(full_grad[key],p.grad,atol=1e-6) for key,p in graph_model.named_parameters() if p.grad is not None))
    replay_bank=replay.ReplayMemory(4)
    replay_bank.push(state8,1,state8,2.,local,following)
    local.queues.zero_(); following.edge_delay.zero_()
    stored=replay_bank.memory[0]
    check('local current/next observations remain independent immutable history', stored.graph_state.queues[2,0]>0 and stored.next_graph_state.queues[3,0]>0 and stored.next_graph_state.edge_delay.sum()>0)
    check('current node direct branch remains a fully connected network', isinstance(graph_model.state_branch,torch.nn.Sequential) and sum(isinstance(layer,torch.nn.Linear) for layer in graph_model.state_branch)==2)
    # Genuine terminal / disconnected states remain compatible with local masks.
    env.gat_observation_hops=2
    singleton=nx.empty_graph(8)
    for node in singleton:
        singleton.nodes[node].update(sending_queue=[1],receiving_queue=[],max_receive_capacity=20)
    env.dynetwork._network=singleton
    isolated=env.capture_graph_state(center_node=0)
    check('isolated local snapshots batch correctly with finite Q values', isolated.edge_index.numel()==0 and torch.isfinite(evaluate(graph_model,isolated)).all())
    try:
        env.capture_graph_state()
        raise AssertionError('Missing center should fail')
    except ValueError:
        passed.append('two-hop snapshots reject an unspecified center')
    env.gat_observation_hops=1
    env.dynetwork._network=path
    one=env.capture_graph_state(center_node=0)
    check('one-hop includes current and neighboring queues, no second-hop state', one.queues[0].sum()>0 and one.queues[1].sum()>0 and torch.count_nonzero(one.queues[2:])==0 and set(one.edge_index.flatten().tolist())=={0,1})
    env.gat_observation_hops=2
    two=env.capture_graph_state(center_node=0)
    check('one-hop and two-hop have genuinely different observations', two.queues[2].sum()>0 and two.edge_index.shape[1]>one.edge_index.shape[1])
    env.gat_observation_hops=1
    next_one=env.capture_graph_state(center_node=1)
    check('one-hop next snapshot recenters on action node', next_one.queues[2].sum()>0 and torch.count_nonzero(next_one.queues[3:])==0)
    for node in range(2,8):
        path.nodes[node]['sending_queue']=Forbidden()
        path.nodes[node]['receiving_queue']=Forbidden()
    for u,v in [(1,2),(2,3),(3,4),(4,5),(5,6),(6,7)]:
        del path[u][v]['edge_delay']
    one_guarded=env.capture_graph_state(center_node=0)
    check('one-hop never reads second-hop queues or crossing-edge delays', torch.equal(one.queues,one_guarded.queues) and torch.equal(one.edge_delay,one_guarded.edge_delay))
    torch.manual_seed(991)
    no_self=GAT_DQN(8,1,dropout=0,dynamic_graph=True,direct_state=False).eval()
    with_self=GAT_DQN(8,1,dropout=0,dynamic_graph=True,direct_state=False,self_loops=True).eval()
    with_self.load_state_dict(no_self.state_dict())
    one_batch=replay.batch_graph_snapshots(one,'cpu')
    original_adj=one_batch['adjacency'].clone(); original_delays=one_batch['edge_delay'].clone()
    neighbor_changed=one_batch['queues'].clone();neighbor_changed[0,1]+=1.
    self_changed=one_batch['queues'].clone();self_changed[0,0]+=1.
    def predict(model, queues, delays=one_batch['edge_delay']):
        return model(state8,one_batch['adjacency'],queues,delays)
    check('on a two-node edge, two layers without self loops erase neighbor queue influence',torch.allclose(predict(no_self,neighbor_changed),predict(no_self,one_batch['queues']),atol=1e-7))
    check('self-loop one-hop GAT output responds to neighbor queues',not torch.allclose(predict(with_self,neighbor_changed),predict(with_self,one_batch['queues']),atol=1e-7))
    check('self-loop one-hop GAT output responds to current queues',not torch.allclose(predict(with_self,self_changed),predict(with_self,one_batch['queues']),atol=1e-7))
    for layer in [*with_self.gat_layers,with_self.gat_layer2]:
        layer.edge_attention.data.fill_(.7)
    changed_delay=one_batch['edge_delay'].clone(); changed_delay[:,0,1,0]=1.;changed_delay[:,1,0,0]=1.
    check('self-loop one-hop GAT uses actual link delays in attention',not torch.allclose(predict(with_self,one_batch['queues'],changed_delay),predict(with_self,one_batch['queues']),atol=1e-7))
    check('attention self loops do not mutate historical edges or delays',torch.equal(one_batch['adjacency'],original_adj) and torch.equal(one_batch['edge_delay'],original_delays) and not one_batch['adjacency'].diagonal(dim1=-2,dim2=-1).any())
    check('one-hop variants have no extra direct branch and equal parameter counts',with_self.state_branch is None and no_self.state_branch is None and sum(p.numel() for p in with_self.parameters())==sum(p.numel() for p in no_self.parameters()))
    self_graph={}
    def record_adjacency(module, inputs):
        self_graph['adjacency']=inputs[1].detach().clone()
        self_graph['delays']=inputs[2].detach().clone()
    handle=with_self.gat_layers[0].register_forward_pre_hook(record_adjacency)
    predict(with_self,one_batch['queues']);handle.remove()
    check('self loops are added only to visible nodes; identity-message delay is zero',self_graph['adjacency'][0,0,0]==1 and self_graph['adjacency'][0,1,1]==1 and not self_graph['adjacency'][0,2:,2:].any() and self_graph['delays'][0,0,0,0]==0)
    bank=replay.ReplayMemory(4);bank.push(state8,1,state8,3.,one,next_one)
    one.queues.zero_();next_one.edge_delay.zero_()
    check('one-hop replay freezes both centered observations',bank.memory[0].graph_state.queues[1].sum()>0 and bank.memory[0].next_graph_state.edge_delay.sum()>0)
    combined=GAT_DQN(8,1,dropout=0,dynamic_graph=True,direct_state=True,self_loops=True).eval()
    combined.load_state_dict(with_self.state_dict(),strict=False)
    check('self loops and FC branch can be enabled together; zero-initialized residual matches graph-only Q',combined.self_loops and combined.state_branch is not None and torch.allclose(predict(combined,one_batch['queues']),predict(with_self,one_batch['queues']),atol=1e-7))
    with torch.no_grad():
        combined.state_branch[-1].weight.fill_(.1)
    check('combined model adds the FC residual to graph Q',torch.allclose(predict(combined,one_batch['queues']),predict(with_self,one_batch['queues'])+combined.state_branch(torch.cat([state8[:,:8],one_batch['queues'][:,0]],dim=-1)),atol=1e-6))
    check('combined model receives neighbor queues and current queues',not torch.allclose(predict(combined,neighbor_changed),predict(combined,one_batch['queues']),atol=1e-7) and not torch.allclose(predict(combined,self_changed),predict(combined,one_batch['queues']),atol=1e-7))
    nn_mod.setting['DQN'].update(gat_direct_state=1,gat_self_loops=1,gat_observation_hops=1)
    factory=nn_mod.NeuralNetwork(0,8,1,capacity=4)
    check('policy and target factory both enable direct branch and self loops',factory.policy_net.self_loops and factory.target_net.self_loops and factory.policy_net.state_branch is not None and factory.target_net.state_branch is not None)
    save_json(folder / 'functional_checks.json', dict(passed=len(passed), checks=passed))
    print(f'Functional checks: {len(passed)} passed', flush=True)


def worker(folder, variant, seed, episodes, steps):
    import numpy as np
    import random
    import networkx as nx
    import contextlib
    import io
    torch, env_mod, agent_mod, _, _, config = load_runtime(folder, variant)
    import Packet
    from GAT_DQN import GAT_DQN
    from routing_metrics import make_test_record
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    base = nx.watts_strogatz_graph(12, 4, 0)
    class Input:
        def __init__(self, *args): pass
        def graphy_generate(self): return base.copy()
    env_mod.satellite_graphy.Network_input = Input
    worker_dir = folder / f'{variant}_seed{seed}'
    worker_dir.mkdir()
    save_json(worker_dir / 'Setting.runtime.json', config)
    original_write = nx.write_gexf
    nx.write_gexf = lambda graph, path: original_write(graph, worker_dir / 'initial_graph.gexf')
    class ScenarioEnv(env_mod.dynetworkEnv):
        def capture_graph_state(self, graph=None, center_node=None):
            snapshot=super().capture_graph_state(graph,center_node=center_node)
            source=self.dynetwork._network if graph is None else graph
            observed=set(source) if self.gat_observation_hops==-1 else set(nx.single_source_shortest_path_length(source,center_node,cutoff=self.gat_observation_hops))
            self.snapshot_sizes=getattr(self,'snapshot_sizes',[])
            self.snapshot_sizes.append((len(observed),snapshot.edge_index.shape[1]))
            return snapshot
        def reset_tape(self, tape):
            with contextlib.redirect_stdout(io.StringIO()):
                super().reset(len(tape['pairs']))
            self.tape = tape; self.tick = 0
            self.dynetwork._max_initializations = 0
            self.max_initializations = 0
            self.nodes_traversed = 0
            self._routing_node = None
            self._decision_times = []
            graph = self.dynetwork._network
            for n in graph:
                graph.nodes[n]['sending_queue'] = []
                graph.nodes[n]['receiving_queue'] = []
            packets = {}
            for idx, (source, target) in enumerate(tape['pairs']):
                source, target = int(source), int(target)
                packets[idx] = Packet.Packet(source, target, source, idx, 0)
                graph.nodes[source]['sending_queue'].append(idx)
            self.dynetwork._packets = Packet.Packets(packets)
            self.trace = []
        def change_network(self):
            graph = self.dynetwork._network
            graph.remove_edges_from(list(graph.edges()))
            for (u, v), active, delay in zip(self.tape['edges'], self.tape['active'][self.tick], self.tape['delays'][self.tick]):
                if active:
                    graph.add_edge(int(u), int(v), edge_delay=int(delay), num_traversed=0, sine_state=0, initial_weight=int(delay))
            self.dynetwork.refresh_adjacency()
            self.update_adjacency_for_gat(refresh=False)
            self.trace.append(hashlib.sha256(self.dynetwork.adjacency_matrix.tobytes() + self.tape['delays'][self.tick].tobytes()).hexdigest())
            self.tick += 1
    env = ScenarioEnv(1)
    # Identical common graph-layer parameters across GAT variants; extra receive
    # queue projection starts at zero; residual output and edge coefficients zero.
    if variant.startswith('gat'):
        for model in env.dqn:
            torch.manual_seed(seed * 100 + model.ID)
            canonical = GAT_DQN(12, 1).state_dict()
            state = model.policy_net.state_dict()
            for key, value in canonical.items():
                if state[key].shape == value.shape:
                    state[key] = value.clone()
                elif key.endswith('.W') and state[key].shape[0] == value.shape[0] + 1:
                    state[key].zero_(); state[key][:-1] = value
            model.policy_net.load_state_dict(state)
            model.target_net.load_state_dict(state)
    torch.manual_seed(seed + 2000)
    agent = agent_mod.QAgent(env.dynetwork)
    initial = [[p.detach().clone() for p in model.policy_net.parameters()] for model in env.dqn]
    train_rows = []
    for episode in range(episodes):
        tape_path = folder / 'scenarios' / f'train_seed{seed}_episode{episode+1}.npz'
        env.reset_tape(np.load(tape_path))
        agent.config['update_models'][:] = False
        random.seed(seed * 1000 + episode)
        for t in range(steps):
            env.updateWhole(agent, learn=True)
            agent.config['update_models'][:] = True
            for destination, model in enumerate(env.dqn):
                agent.learn(model, None, 0, 0, destination)
            agent.config['update_models'][:] = False
            if (t + 1) % 10 == 0:
                env.update_target_weights()
        train_rows.append(dict(Variant=variant, Seed=seed, Episode=episode+1,
                               **env.episode_reward_stats(), Delivered=env.dynetwork._deliveries,
                               Epsilon=agent.config['epsilon']))
        print(f'{variant} seed={seed} episode={episode+1}/{episodes} delivered={env.dynetwork._deliveries}', flush=True)
    changed = [any(not torch.equal(p, old) for p, old in zip(model.policy_net.parameters(), old_params)) for model, old_params in zip(env.dqn, initial)]
    if not all(changed):
        raise AssertionError(f'Some destination networks did not train: {changed}')
    before_test = [[p.detach().clone() for p in model.policy_net.parameters()] for model in env.dqn]
    agent.config.update(epsilon=0., decay_rate=1.)
    test_rows = []
    for load in [24, 60, 96]:
        for trial in range(1, 4):
            tape_path = folder / 'scenarios' / f'test_load{load}_trial{trial}.npz'
            env.reset_tape(np.load(tape_path))
            random.seed(90000 + load * 10 + trial)
            for t in range(steps):
                env.updateWhole(agent, learn=False)
            record = make_test_record(env, variant, load, trial, steps)
            record.update(Seed=seed,
                          Congestion_Percent=100 * sum(env.dynetwork._num_capacity_node) / max(1, sum(env.dynetwork._num_working_node)),
                          Avg_Queue_Length=float(np.mean(env.dynetwork._avg_q_len_arr)) if env.dynetwork._avg_q_len_arr else 0.,
                          Rejections_Per_Packet=env.dynetwork._rejections / load,
                          Scenario_SHA256=sha(tape_path),
                          Actual_Topology_Delay_SHA256=hashlib.sha256(''.join(env.trace).encode()).hexdigest())
            test_rows.append(record)
    assert all(not model.policy_net.training and not model.target_net.training for model in env.dqn)
    assert all(torch.equal(p, old) for model, old_params in zip(env.dqn, before_test) for p, old in zip(model.policy_net.parameters(), old_params))
    edge_coefficients = [[float(layer.edge_attention.detach()) for layer in [*model.policy_net.gat_layers, model.policy_net.gat_layer2]] for model in env.dqn] if variant.startswith('gat') else []
    save_json(worker_dir / 'training_checks.json', dict(all_destination_networks_updated=all(changed), evaluation_weights_unchanged=True,
                                                     evaluation_dropout_disabled=True, edge_attention_coefficients=edge_coefficients,
                                                     parameter_count=sum(p.numel() for p in env.dqn[0].policy_net.parameters()),
                                                     observation_hops=env.gat_observation_hops if variant.startswith('gat') else None,
                                                     attention_self_loops=config['DQN']['gat_self_loops'],
                                                     direct_state_branch=config['DQN']['gat_direct_state'],
                                                     mean_observed_nodes=float(np.mean(env.snapshot_sizes,axis=0)[0]) if hasattr(env,'snapshot_sizes') else None,
                                                     mean_observed_edges=float(np.mean(env.snapshot_sizes,axis=0)[1]) if hasattr(env,'snapshot_sizes') else None))
    write_csv(worker_dir / 'train.csv', train_rows)
    write_csv(worker_dir / 'test.csv', test_rows)
    torch.save([m.policy_net.state_dict() for m in env.dqn], worker_dir / 'policy_weights.pt')


def aggregate(folder):
    import numpy as np
    import pandas as pd
    import torch
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif']=['SimHei','Microsoft YaHei','DejaVu Sans']
    plt.rcParams['axes.unicode_minus']=False
    manifest=json.loads((folder/'manifest.json').read_text())
    tests=pd.concat([pd.read_csv(p) for p in folder.glob('*_seed*/test.csv')],ignore_index=True)
    train=pd.concat([pd.read_csv(p) for p in folder.glob('*_seed*/train.csv')],ignore_index=True)
    assert len(tests)==len(VARIANTS)*len(manifest['seeds'])*9
    assert len(train)==len(VARIANTS)*len(manifest['seeds'])*manifest['episodes']
    assert tests.groupby(['Network_Load','Trial'])['Scenario_SHA256'].nunique().max()==1
    assert tests.groupby(['Network_Load','Trial'])['Actual_Topology_Delay_SHA256'].nunique().max()==1
    tests.to_csv(folder/'all_test_trials.csv',index=False,encoding='utf-8-sig')
    train.to_csv(folder/'all_training_episodes.csv',index=False,encoding='utf-8-sig')
    metrics=['Avg_Delivery_Time','Congestion_Percent','Avg_Queue_Length','Rejections_Per_Packet','Throughput_Packets_Per_Step','Delivery_Rate']
    per_seed=tests.groupby(['Algorithm','Seed','Network_Load'])[metrics].mean().reset_index()
    per_seed.to_csv(folder/'per_seed_load_means.csv',index=False,encoding='utf-8-sig')
    summary=per_seed.groupby(['Algorithm','Network_Load'])[metrics].agg(['mean','std'])
    summary.to_csv(folder/'summary_by_load.csv',encoding='utf-8-sig')
    comparisons=[('gat_onehop_self_direct','gat_onehop_self'),('gat_onehop_self_direct','gat_twohop_direct'),
                 ('gat_onehop_self_direct','ddqn'),('gat_onehop_self_direct','dqn'),
                 ('gat_onehop_self_direct','gat_onehop'),('gat_onehop_self_direct','gat_twohop_self'),
                 ('gat_onehop','gat_twohop'),('gat_onehop_self','gat_onehop'),
                 ('gat_twohop_self','gat_twohop'),('gat_onehop_self','gat_twohop_self'),
                 ('gat_onehop_self','gat_twohop_direct'),('gat_onehop','gat_twohop_direct'),
                 ('gat_onehop_self','ddqn'),('gat_onehop_self','dqn'),
                 ('gat_onehop','ddqn'),('gat_onehop','dqn'),('gat_twohop_direct','gat_twohop')]
    paired=[]
    for enhanced,baseline in comparisons:
        left=per_seed[per_seed.Algorithm==enhanced].set_index(['Seed','Network_Load'])
        right=per_seed[per_seed.Algorithm==baseline].set_index(['Seed','Network_Load'])
        for load in manifest['test_loads']:
            for metric in metrics:
                diff=(left[metric]-right[metric]).xs(load,level='Network_Load')
                paired.append(dict(Enhanced=enhanced,Baseline=baseline,Network_Load=load,Metric=metric,
                                   Mean_Paired_Difference=float(diff.mean()),SD_Across_Seeds=float(diff.std(ddof=1)),
                                   Enhanced_Mean=float(left[metric].xs(load,level='Network_Load').mean()),
                                   Baseline_Mean=float(right[metric].xs(load,level='Network_Load').mean()),
                                   Better_Seed_Count=int((diff>0).sum() if metric in metrics[-2:] else (diff<0).sum()),Seeds=len(diff)))
    write_csv(folder/'paired_differences.csv',paired)
    labels=dict(dqn='DQN',ddqn='DDQN',gat_onehop='一跳 GAT，无分支',gat_onehop_self='一跳 GAT，自环，无分支',gat_twohop='两跳 GAT，无分支',gat_twohop_self='两跳 GAT，自环，无分支',gat_twohop_direct='两跳 GAT＋全连接分支',gat_onehop_self_direct='一跳 GAT，自环＋全连接分支')
    colors=['blue','green','orange','red','gray','purple','brown','black']
    ylabels=['端到端时延（时间步）','节点拥塞率（%）','平均队列长度（包）','拒绝次数 / 初始包数','吞吐量（包 / 时间步）','交付率']
    def plot_series(ax,variant,x,mean,sd,color):
        self_loop='_self' in variant
        ax.plot(x,mean,marker='s' if self_loop else 'o',markersize=8 if self_loop else 5,
                markerfacecolor='none' if self_loop else color,linestyle='--' if self_loop else '-',color=color,label=labels[variant])
        ax.fill_between(x,mean-sd,mean+sd,color=color,alpha=.10)
    for metric,ylabel in zip(metrics,ylabels):
        fig,ax=plt.subplots(figsize=(12,7))
        for variant,color in zip(VARIANTS,colors):
            frame=per_seed[per_seed.Algorithm==variant].groupby('Network_Load')[metric].agg(['mean','std'])
            plot_series(ax,variant,frame.index.to_numpy(),frame['mean'].to_numpy(),frame['std'].fillna(0).to_numpy(),color)
        ax.set(xlabel='初始数据包数量',ylabel=ylabel,title=f'一跳邻域消融：{ylabel}')
        ax.grid(alpha=.3);ax.legend(fontsize=9);fig.tight_layout()
        fig.savefig(folder/f'comparison_{metric}.png',dpi=300);plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,7))
    for variant,color in zip(VARIANTS,colors):
        frame=train[train.Variant==variant].groupby('Episode')['total_reward'].agg(['mean','std'])
        plot_series(ax,variant,frame.index.to_numpy(),frame['mean'].to_numpy(),frame['std'].fillna(0).to_numpy(),color)
    ax.set(xlabel='Episode',ylabel='回合累计环境奖励',title='一跳邻域消融：训练奖励')
    ax.grid(alpha=.3);ax.legend(fontsize=9);fig.tight_layout()
    fig.savefig(folder/'comparison_train_reward.png',dpi=300);plt.close(fig)
    audit=[]
    for path in sorted(folder.glob('*_seed*/training_checks.json')):
        checks=json.loads(path.read_text())
        weights=torch.load(path.parent/'policy_weights.pt',map_location='cpu',weights_only=True)
        assert all(torch.isfinite(v).all() for state in weights for v in state.values())
        assert checks['all_destination_networks_updated'] and checks['evaluation_weights_unchanged'] and checks['evaluation_dropout_disabled']
        if checks['direct_state_branch']:
            assert all(state['state_branch.2.weight'].abs().sum()>0 for state in weights)
        else:
            assert all(not any(key.startswith('state_branch.') for key in state) for state in weights)
        audit.append(dict(Variant_Seed=path.parent.name,Parameter_Count=checks['parameter_count'],Observation_Hops=checks['observation_hops'],Self_Loops=checks['attention_self_loops'],Direct_State_Branch=checks['direct_state_branch'],Mean_Observed_Nodes=checks['mean_observed_nodes'],Mean_Observed_Edges=checks['mean_observed_edges']))
    write_csv(folder/'observation_summary.csv',audit)
    lines=['# 一跳＋自环＋全连接分支：15轮训练消融','',f"12节点，训练种子{manifest['seeds']}，每组{manifest['episodes']}轮×{manifest['steps']}步；测试负载{manifest['test_loads']}，每档3个相同固定场景。固定时长，无追加注入，无提前结束，测试epsilon=0、Dropout关闭。",
           '', '一跳观测包括当前节点及其一跳邻居的发送/接收队列，以及该诱导子图内部的实际链路时延。时延是边特征，没有额外构造节点处理时延。下一状态在动作节点重新采集同半径快照，回放分别冻结当前与下一快照。',
           '', '主对照为一跳＋自环＋全连接分支 vs 一跳＋自环无分支，隔离全连接分支的影响。另含前次7组参考。所有组都扩展至相同15轮预算，不能拿本次15轮结果与前次8轮结果直接归因于分支。自环仅在GAT内部加入，身份消息时延为0，不写回历史拓扑，不允许数据包自转发。DQN/DDQN仍使用原局部输入，不能将信息范围差异归因为纯算法结构差异。',
           '', '8组方法从头训练，共同GAT参数初始化一致；有分支的两种模型分支初始化相同，自环不增加可学习参数。奖励、时延计数、优化器、回放方式、训练预算及固定外部场景一致，没有按测试结果调参或挑选权重。',
           '', '均值先在每个训练种子内平均3个测试试验，再跨种子汇总；图片阴影为训练种子间样本标准差。延迟只统计已交付包，需要与交付率、吞吐量结合；拒绝次数/包包含重复尝试与发送容量限制，可大于1。',
           '', '## 96包负载：均值', '', '|方法|端到端时延|拥塞率%|平均队列|拒绝次数/包|吞吐量(包/步)|交付率|','|---|---|---|---|---|---|---|']
    for variant in VARIANTS:
        values=per_seed[(per_seed.Algorithm==variant)&(per_seed.Network_Load==96)][metrics].mean()
        lines.append('|'+labels[variant]+'|'+'|'.join(f'{values[metric]:.4f}' for metric in metrics)+'|')
    for enhanced,baseline in comparisons[:6]:
        lines += ['',f'## {labels[enhanced]} 相对 {labels[baseline]}','','|负载|指标|对照均值|本组均值|本组－对照|改善种子数|','|---|---|---|---|---|---|']
        for row in paired:
            if row['Enhanced']==enhanced and row['Baseline']==baseline:
                lines.append(f"|{row['Network_Load']}|{row['Metric']}|{row['Baseline_Mean']:.4f}|{row['Enhanced_Mean']:.4f}|{row['Mean_Paired_Difference']:+.4f}|{row['Better_Seed_Count']}/{row['Seeds']}|")
    lines += ['', '## 解释边界', '', '一跳观测与GAT层数是不同概念；本次所有GAT仍是两层。仅有一条边的子图若没有自环，两次传播会使邻居队列信号无法到达当前节点的最终表示；自环可使当前与邻居信息在每层共同聚合。功能检查包含这种反例及队列/链路时延敏感性验证。真实诱导子图可能有邻居间连接，因此不应将该反例等同于所有测试场景。',
              '', '固定40步、有限初始包数，完全交付的吞吐量会达到负载/40的窗口上限。时延仅统计已交付包，不能用低时延掩盖低交付率。',
              '', '这是小规模初步验证，不能推广为66/144星性能结论。观测由模拟器采集，未计通信成本或信息滞后；仍保留N行零填充，没有紧凑子图计算加速。项目默认两跳＋全连接分支不因本次实验而改变。',
              '', '复跑：`python validate.py --output 新目录名`；增加预算：`--episodes 20 --steps 80 --seeds 11 29 47 71 97`。输出目录必须不存在，根目录Setting.json不被修改。']
    (folder/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print(summary.to_string(),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes', type=int, default=15)
    parser.add_argument('--steps', type=int, default=40)
    parser.add_argument('--seeds', type=int, nargs='+', default=[11, 29, 47])
    parser.add_argument('--output', default='results')
    parser.add_argument('--worker', choices=VARIANTS)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--workers', type=int, default=3,help='Independent CPU worker processes')
    args = parser.parse_args()
    if min(args.episodes,args.steps,args.workers)<1:
        parser.error('episodes, steps, workers must be positive')
    folder = (HERE / args.output).resolve()
    if args.check:
        functional_checks(folder); return
    if args.worker:
        worker(folder, args.worker, args.seed, args.episodes, args.steps); return
    import numpy as np
    folder.mkdir(exist_ok=False)
    snapshot = folder / 'source_snapshot'; snapshot.mkdir()
    (snapshot/'q-learning').mkdir()
    root_hash = sha(ROOT / 'Setting.json')
    files = ['our_env.py', 'our_agent.py', 'neural_network.py', 'replay_memory.py', 'GAT_DQN.py', 'DQN.py', 'Packet.py', 'dynetwork.py', 'satellite_graphy.py', 'UpdateEdges.py', 'routing_metrics.py']
    for name in files:
        shutil.copy2(ROOT / name, snapshot / name)
    shutil.copy2(ROOT / 'Setting.json', folder / 'Setting.original.json')
    config = json.loads((ROOT / 'Setting.json').read_text())
    config['NETWORK'].update({'number nodes': 12, 'edge degree': 4, 'holding capacity': 10, 'sending capacity': 2, 'initial num packets': 96, 'max_additional_packets': 1, 'max_edge_weight': 5, 'min_edge_removal': 0, 'max_edge_removal': 2})
    config['DQN'].update(memory_bank_size=128, memory_batch_size=16, gat_dynamic_graph=1, gat_direct_state=1,gat_observation_hops=2)
    config['Simulation'].update(training_episodes=args.episodes, max_allowed_time_step_per_episode=args.steps, plot_routing_network=0)
    save_json(snapshot / 'Setting.json', config)
    scenarios = folder / 'scenarios'; scenarios.mkdir()
    for seed in args.seeds:
        rng = np.random.default_rng(seed * 100 + 1)
        for episode in range(args.episodes):
            np.savez_compressed(scenarios / f'train_seed{seed}_episode{episode+1}.npz', **make_tape(rng, 96, args.steps))
    rng = np.random.default_rng(827621)
    for load in [24, 60, 96]:
        for trial in range(1, 4):
            np.savez_compressed(scenarios / f'test_load{load}_trial{trial}.npz', **make_tape(rng, load, args.steps))
    save_json(folder / 'manifest.json', dict(episodes=args.episodes, steps=args.steps, seeds=args.seeds, variants=VARIANTS,
                                           device='cpu',worker_processes=args.workers,torch_threads_per_process=1,nodes=12, training_load=96, test_loads=[24,60,96], test_trials=3,
                                           early_stopping=False, reinjection=False, target_update_steps=10,
                                           original_setting_sha256=root_hash,
                                           source_sha256={name:sha(snapshot/name) for name in files},
                                           scenarios_sha256={p.name:sha(p) for p in scenarios.glob('*.npz')}))
    def run(extra, log):
        with (folder / log).open('w', encoding='utf-8') as handle:
            subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()), '--output', str(folder), '--episodes', str(args.episodes), '--steps', str(args.steps), *extra], cwd=snapshot, stdout=handle, stderr=subprocess.STDOUT, check=True)
    start = time.time()
    run(['--check'], 'functional_checks.log')
    from concurrent.futures import ThreadPoolExecutor,as_completed
    # Each subprocess owns its model, RNG, configuration and output directory.
    def run_job(variant,seed):
        print(f'Running {variant} seed {seed}',flush=True)
        run(['--worker',variant,'--seed',str(seed)],f'{variant}_seed{seed}.log')
        return variant,seed
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        jobs=[executor.submit(run_job,variant,seed) for seed in args.seeds for variant in VARIANTS]
        for completed in as_completed(jobs):
            variant,seed=completed.result()
            print(f'Completed {variant} seed {seed}',flush=True)
    aggregate(folder)
    assert sha(ROOT / 'Setting.json') == root_hash
    save_json(folder / 'completion.json', dict(elapsed_seconds=time.time()-start, root_settings_unchanged=True, complete=True))
    print(f'Complete: {folder}', flush=True)


if __name__ == '__main__':
    main()

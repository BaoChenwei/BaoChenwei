"""Reproducible paired, small-scale validation; never edits root Setting.json.

python runs/gat_dynamic_graph_validation_20261130/validate.py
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
VARIANTS = ['dqn', 'ddqn', 'gat_legacy', 'gat_dynamic', 'gat_dynamic_direct']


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
                         gat_dynamic_graph=int(variant in VARIANTS[3:]),
                         gat_direct_state=int(variant == 'gat_dynamic_direct'))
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
    torch, env_mod, agent_mod, nn_mod, replay, _ = load_runtime(folder, 'gat_dynamic_direct')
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
    s0 = env.capture_graph_state()
    live_graph.nodes[1]['sending_queue'].append(2)
    live_graph[0][1]['edge_delay'] = 5
    s1 = env.capture_graph_state()
    check('decision snapshots include temporarily deferred packets and independent neighbor queues/delays', s0.queues[0, 0] == .2 and s1.queues[1, 0] > s0.queues[1, 0] and s1.edge_delay[0] > s0.edge_delay[0])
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
    edge_coefficients = [[float(layer.edge_attention.detach()) for layer in [*model.policy_net.gat_layers, model.policy_net.gat_layer2]] for model in env.dqn] if variant in VARIANTS[3:] else []
    save_json(worker_dir / 'training_checks.json', dict(all_destination_networks_updated=all(changed), evaluation_weights_unchanged=True,
                                                     evaluation_dropout_disabled=True, edge_attention_coefficients=edge_coefficients,
                                                     parameter_count=sum(p.numel() for p in env.dqn[0].policy_net.parameters())))
    write_csv(worker_dir / 'train.csv', train_rows)
    write_csv(worker_dir / 'test.csv', test_rows)
    torch.save([m.policy_net.state_dict() for m in env.dqn], worker_dir / 'policy_weights.pt')


def aggregate(folder):
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    frames = [pd.read_csv(path) for path in folder.glob('*_seed*/test.csv')]
    tests = pd.concat(frames, ignore_index=True)
    train = pd.concat([pd.read_csv(path) for path in folder.glob('*_seed*/train.csv')], ignore_index=True)
    tests.to_csv(folder / 'all_test_trials.csv', index=False, encoding='utf-8-sig')
    train.to_csv(folder / 'all_training_episodes.csv', index=False, encoding='utf-8-sig')
    assert tests.groupby(['Network_Load', 'Trial'])['Scenario_SHA256'].nunique().max() == 1
    assert tests.groupby(['Network_Load', 'Trial'])['Actual_Topology_Delay_SHA256'].nunique().max() == 1
    metrics = ['Avg_Delivery_Time', 'Congestion_Percent', 'Avg_Queue_Length', 'Rejections_Per_Packet', 'Throughput_Packets_Per_Step', 'Delivery_Rate']
    # Average trials inside seed first; uncertainty is across training seeds.
    per_seed = tests.groupby(['Algorithm', 'Seed', 'Network_Load'])[metrics].mean().reset_index()
    per_seed.to_csv(folder / 'per_seed_load_means.csv', index=False, encoding='utf-8-sig')
    summary = per_seed.groupby(['Algorithm', 'Network_Load'])[metrics].agg(['mean', 'std'])
    summary.to_csv(folder / 'summary_by_load.csv', encoding='utf-8-sig')
    paired = []
    for baseline in ['gat_legacy', 'gat_dynamic', 'ddqn', 'dqn']:
        left = per_seed[per_seed.Algorithm == 'gat_dynamic_direct'].set_index(['Seed', 'Network_Load'])
        right = per_seed[per_seed.Algorithm == baseline].set_index(['Seed', 'Network_Load'])
        for load in [24, 60, 96]:
            for metric in metrics:
                diff = (left[metric] - right[metric]).xs(load, level='Network_Load')
                paired.append(dict(Enhanced='gat_dynamic_direct', Baseline=baseline, Network_Load=load, Metric=metric,
                                   Mean_Paired_Difference=float(diff.mean()), SD_Across_Seeds=float(diff.std(ddof=1)),
                                   Enhanced_Mean=float(left[metric].xs(load, level='Network_Load').mean()),
                                   Baseline_Mean=float(right[metric].xs(load, level='Network_Load').mean()),
                                   Better_Seed_Count=int((diff > 0).sum() if metric in metrics[-2:] else (diff < 0).sum()), Seeds=len(diff)))
    write_csv(folder / 'paired_differences.csv', paired)
    labels = dict(dqn='DQN', ddqn='DDQN', gat_legacy='GAT 原实现', gat_dynamic='GAT 动态图与回放', gat_dynamic_direct='GAT 动态图与直接分支')
    ylabels = ['端到端时延（时间步）', '节点拥塞率（%）', '平均队列长度（包）', '拒绝次数 / 初始包数', '吞吐量（包 / 时间步）', '交付率']
    colors = ['blue', 'green', 'gray', 'orange', 'red']
    for metric, ylabel in zip(metrics, ylabels):
        fig, ax = plt.subplots(figsize=(12, 7))
        for variant, color in zip(VARIANTS, colors):
            if variant not in tests.Algorithm.unique(): continue
            frame = per_seed[per_seed.Algorithm == variant].groupby('Network_Load')[metric].agg(['mean', 'std'])
            x = frame.index.to_numpy(); mean = frame['mean'].to_numpy(); sd = frame['std'].fillna(0).to_numpy()
            ax.plot(x, mean, marker='o', color=color, label=labels[variant])
            ax.fill_between(x, mean-sd, mean+sd, color=color, alpha=.12)
        ax.set(xlabel='初始数据包数量', ylabel=ylabel, title=f'小规模对比：{ylabel}')
        ax.grid(alpha=.3); ax.legend(); fig.tight_layout()
        fig.savefig(folder / f'comparison_{metric}.png', dpi=300); plt.close(fig)
    fig, ax = plt.subplots(figsize=(12, 7))
    for variant, color in zip(VARIANTS, colors):
        frame = train[train.Variant == variant].groupby('Episode')['total_reward'].agg(['mean', 'std'])
        ax.plot(frame.index, frame['mean'], marker='o', color=color, label=labels[variant])
        ax.fill_between(frame.index, frame['mean']-frame['std'], frame['mean']+frame['std'], color=color, alpha=.12)
    ax.set(xlabel='Episode', ylabel='回合累计环境奖励', title='小规模对比：回合累计奖励')
    ax.grid(alpha=.3); ax.legend(); fig.tight_layout(); fig.savefig(folder / 'comparison_train_reward.png', dpi=300); plt.close(fig)
    lines = ['# 动态图 GAT 小规模验证', '', '固定 12 节点四邻居环图，训练种子 11、29、47；每轮40步、8轮；3档负载24/60/96，每档3个固定测试场景、40步，测试 epsilon=0、Dropout关闭。实际预算见 manifest.json。',
             '', '三组 GAT：旧实现（当前节点原始发送队列，实时拓扑回放）；动态队列+边时延+历史图回放；再加当前状态直接分支。另含 DQN/DDQN 参考。GAT 的共同参数初始化相同，新增接收队列投影/时延系数/直接分支输出从零开始。',
             '', '训练与测试的拓扑、链路时延、初始包源宿预先生成并保存。测试场景对所有算法、训练种子相同；CSV 已核验实际应用的拓扑/时延哈希一致。固定时长，无提前结束，无追加注入。奖励、包计时及指标公式保持原模拟器实现。',
             '', '阴影为各训练种子内先平均3次测试后，再在训练种子之间计算的样本标准差。延迟只统计已交付包，必须同时看交付率/吞吐量。拥塞率沿用发送队列超过发送容量的口径；拒绝次数/包可大于1，包含重复尝试与发送容量限制。', '', '## 完整增强 GAT 相对旧 GAT 的均值', '', '|负载|指标|旧 GAT|完整增强 GAT|增强－旧值|改善种子数|', '|---|---|---|---|---|---|']
    for row in paired:
        if row['Baseline'] == 'gat_legacy':
            lines.append(f"|{row['Network_Load']}|{row['Metric']}|{row['Baseline_Mean']:.4f}|{row['Enhanced_Mean']:.4f}|{row['Mean_Paired_Difference']:+.4f}|{row['Better_Seed_Count']}/{row['Seeds']}|")
    lines += ['', '## 结果判断', '', '完整增强模型没有同时改善全部指标。以96包负载为例，结合 paired_differences.csv 检查：时延和吞吐量的改善并不意味着拥塞、队列、拒绝次数同步下降。动态模型与增加直接分支后的模型应同时比较，以判断直接状态路径的增量；其效果仍可能随训练种子和预算改变。',
              '', '这是流程和初步效果验证，不足以证明66/144星场景的优势，也不能将所有变化单独归因于队列。动态组与旧组同时改变队列输入、边注意力、历史回放；直接分支的增量可以通过两组动态模型比较。没有按测试结果选择权重或调参。', '', '复跑命令：`python validate.py --output 新的目录名`；增加预算：`--episodes 20 --steps 80 --seeds 11 29 47 71 97`。结果目录不可已存在，根目录 Setting.json 不被修改。']
    (folder / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    print(summary.to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes', type=int, default=8)
    parser.add_argument('--steps', type=int, default=40)
    parser.add_argument('--seeds', type=int, nargs='+', default=[11, 29, 47])
    parser.add_argument('--output', default='results')
    parser.add_argument('--worker', choices=VARIANTS)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    folder = (HERE / args.output).resolve()
    if args.check:
        functional_checks(folder); return
    if args.worker:
        worker(folder, args.worker, args.seed, args.episodes, args.steps); return
    import numpy as np
    folder.mkdir(exist_ok=False)
    snapshot = folder / 'source_snapshot'; snapshot.mkdir()
    root_hash = sha(ROOT / 'Setting.json')
    files = ['our_env.py', 'our_agent.py', 'neural_network.py', 'replay_memory.py', 'GAT_DQN.py', 'DQN.py', 'Packet.py', 'dynetwork.py', 'satellite_graphy.py', 'UpdateEdges.py', 'routing_metrics.py']
    for name in files:
        shutil.copy2(ROOT / name, snapshot / name)
    shutil.copy2(ROOT / 'Setting.json', folder / 'Setting.original.json')
    config = json.loads((ROOT / 'Setting.json').read_text())
    config['NETWORK'].update({'number nodes': 12, 'edge degree': 4, 'holding capacity': 10, 'sending capacity': 2, 'initial num packets': 96, 'max_additional_packets': 1, 'max_edge_weight': 5, 'min_edge_removal': 0, 'max_edge_removal': 2})
    config['DQN'].update(memory_bank_size=128, memory_batch_size=16, gat_dynamic_graph=1, gat_direct_state=1)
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
                                           device='cpu', nodes=12, training_load=96, test_loads=[24,60,96], test_trials=3,
                                           early_stopping=False, reinjection=False, target_update_steps=10,
                                           original_setting_sha256=root_hash,
                                           source_sha256={name:sha(snapshot/name) for name in files},
                                           scenarios_sha256={p.name:sha(p) for p in scenarios.glob('*.npz')}))
    def run(extra, log):
        with (folder / log).open('w', encoding='utf-8') as handle:
            subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()), '--output', str(folder), '--episodes', str(args.episodes), '--steps', str(args.steps), *extra], cwd=snapshot, stdout=handle, stderr=subprocess.STDOUT, check=True)
    start = time.time()
    run(['--check'], 'functional_checks.log')
    for seed in args.seeds:
        for variant in VARIANTS:
            print(f'Running {variant} seed {seed}', flush=True)
            run(['--worker', variant, '--seed', str(seed)], f'{variant}_seed{seed}.log')
    aggregate(folder)
    assert sha(ROOT / 'Setting.json') == root_hash
    save_json(folder / 'completion.json', dict(elapsed_seconds=time.time()-start, root_settings_unchanged=True, complete=True))
    print(f'Complete: {folder}', flush=True)


if __name__ == '__main__':
    main()

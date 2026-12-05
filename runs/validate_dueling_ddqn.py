"""Validate Dueling semantics and run a tiny simulation in an isolated copy."""
from pathlib import Path
import copy
import json
import os
import shutil
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['OMP_NUM_THREADS'] = '1'
import torch
from DQN import DQN
from Dueling_DQN import DuelingDQN
import neural_network
from our_agent import QAgent


class DuelingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.original = copy.deepcopy(neural_network.setting)

    def tearDown(self):
        neural_network.setting = self.original

    def test_aggregation_batch_independence_and_advantage_shift(self):
        model = DuelingDQN(6, 1)
        x = torch.randn(4, 7)
        features = model.tanh(model.layer2(model.tanh(model.layer1(x))))
        q = model(x)
        self.assertEqual(q.shape, (4, 6))
        torch.testing.assert_close(q.mean(-1, keepdim=True), model.value_head(features))
        torch.testing.assert_close(q[:1], model(x[:1]))
        with torch.no_grad():
            model.advantage_head.bias.add_(10)
        torch.testing.assert_close(model(x), q)

    def test_both_heads_and_backbone_train(self):
        model = DuelingDQN(6, 1)
        model(torch.randn(4, 7))[:, 2].square().sum().backward()
        for layer in (model.layer1, model.layer2, model.value_head, model.advantage_head):
            self.assertTrue(torch.isfinite(layer.weight.grad).all())
            self.assertGreater(layer.weight.grad.abs().sum().item(), 0)

    def test_wrapper_defaults_and_target_sync(self):
        cfg = neural_network.setting['DQN']
        cfg.update(use_gat=0, use_ddqn=1)
        cfg.pop('use_dueling', None)
        normal = neural_network.NeuralNetwork(0, 6, 1)
        self.assertIsInstance(normal.policy_net, DQN)
        cfg['use_dueling'] = 1
        duel = neural_network.NeuralNetwork(0, 6, 1)
        self.assertIsInstance(duel.policy_net, DuelingDQN)
        self.assertIsInstance(duel.target_net, DuelingDQN)
        self.assertFalse(duel.target_net.training)
        self.assertEqual(normal.optimizer.param_groups[0]['lr'], duel.optimizer.param_groups[0]['lr'])
        for p, t in zip(duel.policy_net.parameters(), duel.target_net.parameters()):
            torch.testing.assert_close(p, t)
            self.assertNotEqual(p.data_ptr(), t.data_ptr())

    def test_invalid_combination_rejected(self):
        cfg = neural_network.setting['DQN']
        cfg.update(use_gat=1, use_ddqn=1, use_dueling=1)
        with self.assertRaises(ValueError):
            neural_network.NeuralNetwork(0, 6, 1)
        cfg.update(use_gat=0, use_ddqn=0)
        with self.assertRaises(ValueError):
            neural_network.NeuralNetwork(0, 6, 1)

    def test_masked_double_target_and_terminal(self):
        # Online selects action 2 among legal {1,2}; target prefers action 1.
        # Illegal action 0 has the largest online value and must be ignored.
        class Stub:
            device = torch.device('cpu')
            use_graph_history = False
            def forward(self, x, graph_state=None):
                return torch.tensor([[99., 1., 3.]]).expand(len(x), -1)
            def target_forward(self, x, graph_state=None):
                return torch.tensor([[0., 20., 5.]]).expand(len(x), -1)
        agent = QAgent.__new__(QAgent)
        agent.adjacency = [[0, 1, 1], [0, 1, 1], [0, 0, 0]]
        result = agent.get_next_QVal_DDQN(Stub(), torch.zeros(3, 3), torch.tensor([0, 1, 2]), 1)
        torch.testing.assert_close(result, torch.tensor([[5., 0., 0.]]))

    def test_real_replay_update_changes_dueling_weights(self):
        neural_network.setting['DQN'].update(use_gat=0, use_ddqn=1, use_dueling=1)
        network = neural_network.NeuralNetwork(2, 3, 1, capacity=8)
        agent = QAgent.__new__(QAgent)
        agent.adjacency = [[0, 1, 1], [1, 0, 1], [1, 1, 0]]
        agent.config = dict(update_models=torch.ones(1, 3, dtype=torch.bool), batch_size=2,
                            sample_memory=1, recent_memory=0, priority_memory=0, use_ddqn=1, gamma=0.6)
        state = torch.tensor([[1., 0., 0., 0.2]])
        next_state = torch.tensor([[0., 1., 0., 0.1]])
        before = copy.deepcopy(network.policy_net.state_dict())
        agent.learn(network, state, 1, 2., next_state)
        agent.learn(network, state, 1, 3., next_state)
        for head in ('value_head.weight', 'advantage_head.weight'):
            self.assertFalse(torch.equal(before[head], network.policy_net.state_dict()[head]))
        for key, p in network.target_net.state_dict().items():
            torch.testing.assert_close(p, before[key])


def isolated_smoke():
    out = ROOT / 'runs/dueling_ddqn_validation'
    workspace = out / 'workspace'
    workspace.mkdir(parents=True, exist_ok=True)
    for source in ROOT.glob('*.py'):
        shutil.copy2(source, workspace / source.name)
    cfg = json.loads((ROOT / 'Setting.json').read_text(encoding='utf-8'))
    cfg['NETWORK'].update({'number nodes': 8, 'network_type': 'random', 'edge degree': 18,
                           'initial num packets': 12, 'max_additional_packets': 4,
                           'min_edge_removal': 0, 'max_edge_removal': 1})
    cfg['DQN'].update(memory_batch_size=2, memory_bank_size=8, use_dueling=0, use_gat=0, use_ddqn=1)
    cfg['Simulation'].update(training_episodes=2, max_allowed_time_step_per_episode=8,
                             test_network_load_min=8, test_network_load_max=16,
                             test_network_load_step_size=8, test_trials_per_load=1,
                             plot_routing_network=0, learning_plot=0)
    (workspace / 'Setting.json').write_text(json.dumps(cfg), encoding='utf-8')
    code = '''
import copy,json,csv
import compare_algorithms as c
results=[]
# Dueling followed by plain DDQN also checks that the flag is reset.
for name in ('Dueling-DDQN','DDQN'):
    alg=dict(next(a for a in c.algorithms if a['name']==name), seed=42)
    r=c.run_algorithm(alg)
    assert len(r['train']['total_reward'])==2
    assert len(r['test']['maxNumPkts'])==2
    assert c.setting['DQN']['use_dueling']==int(name=='Dueling-DDQN')
    from pathlib import Path
    training=list(csv.DictReader(open(sorted(Path('.').glob(name+'_20*.csv'))[-1],encoding='utf-8')))
    expected=[round(max(c.setting['AGENT'].get('epsilon_min',0.05), c.setting['AGENT']['epsilon']*c.setting['AGENT']['decay_epsilon_rate']**i),6) for i in range(2)]
    assert [float(row['Epsilon']) for row in training]==expected
    results.append(dict(name=name,train_episodes=2,test_loads=r['network_load'].tolist()))
open('smoke_summary.json','w').write(json.dumps(results,indent=2))
'''
    run = subprocess.run([sys.executable, '-c', code], cwd=workspace,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding='utf-8')
    (out / 'smoke.log').write_text(run.stdout, encoding='utf-8')
    if run.returncode:
        print(run.stdout[-5000:])
        raise RuntimeError('Isolated smoke failed; see runs/dueling_ddqn_validation/smoke.log')
    shutil.copy2(workspace / 'smoke_summary.json', out / 'smoke_summary.json')
    print('PASS: isolated Dueling-DDQN and DDQN training/test CSV smoke; root configuration untouched.')


if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(DuelingTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        sys.exit(1)
    isolated_smoke()

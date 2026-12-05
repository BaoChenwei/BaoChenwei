"""Check episode exploration semantics without launching a production run."""
import ast
import copy
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
import torch
import our_agent


class Graph:
    num_nodes = 3
    adjacency_matrix = [[0, 1, 1], [1, 0, 1], [1, 1, 0]]


class Policy:
    device = torch.device('cpu')

    def forward(self, x, graph_state=None):
        return torch.tensor([[0., 1., 2.]])


class EpisodeEpsilonTests(unittest.TestCase):
    def setUp(self):
        self.previous = copy.deepcopy(our_agent.setting)
        our_agent.setting['AGENT'].update(epsilon=0.7, decay_epsilon_rate=0.97, epsilon_min=0.05)
        self.agent = our_agent.QAgent(Graph())

    def tearDown(self):
        our_agent.setting = self.previous

    def test_first_episode_and_scheduled_values(self):
        for episode in (1, 2, 20, 50, 80, 100):
            self.assertAlmostEqual(self.agent.begin_training_episode(episode - 1),
                                   max(0.05, 0.7 * 0.97 ** (episode - 1)))

    def test_no_decay_inside_episode_even_when_old_flag_is_set(self):
        self.agent.begin_training_episode(19)
        before = self.agent.config['epsilon']
        # Cover greedy/random decisions, empty neighbors, and legacy callers.
        self.agent.config['update_epsilon'] = True
        for draw in (0., 1.):
            with patch.object(our_agent.random, 'uniform', return_value=draw):
                for _ in range(200):
                    self.agent.act(Policy(), torch.zeros(1, 4), [1, 2])
                    self.agent.act(Policy(), torch.zeros(1, 4), [])
        self.assertEqual(self.agent.config['epsilon'], before)

    def test_floor_and_repeated_episode_calls(self):
        self.agent.begin_training_episode(10)
        once = self.agent.config['epsilon']
        self.assertEqual(self.agent.begin_training_episode(10), once)
        self.assertEqual(self.agent.begin_training_episode(10000), 0.05)

    def test_evaluation_below_training_floor_is_preserved(self):
        self.agent.begin_training_episode(99)
        self.agent.config['epsilon'] = 0.0001
        with patch.object(our_agent.random, 'uniform', return_value=1.):
            for _ in range(100):
                self.agent.act(Policy(), torch.zeros(1, 4), [1, 2], measure_time=True)
        self.assertEqual(self.agent.config['epsilon'], 0.0001)

    def test_training_entry_points_call_schedule_once_per_episode(self):
        for filename in ('compare_algorithms.py', 'DeepQSimulation.py'):
            tree = ast.parse((ROOT / filename).read_text(encoding='utf-8'))
            loops = [node for node in ast.walk(tree) if isinstance(node, ast.For)
                     and isinstance(node.target, ast.Name) and node.target.id == 'i_episode']
            self.assertEqual(len(loops), 1)
            call = loops[0].body[0].value
            self.assertIsInstance(call, ast.Call)
            self.assertEqual(call.func.attr, 'begin_training_episode')
            self.assertEqual(call.args[0].id, 'i_episode')

    def test_invalid_schedule_parameters(self):
        for params in (dict(epsilon_min=0.8), dict(decay_epsilon_rate=0.), dict(decay_epsilon_rate=1.1)):
            with patch.dict(our_agent.setting['AGENT'], params):
                with self.assertRaises(ValueError):
                    our_agent.QAgent(Graph())
        for index in (-1, 1.5):
            with self.assertRaises(ValueError):
                self.agent.begin_training_episode(index)


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(EpisodeEpsilonTests))
    if not result.wasSuccessful():
        sys.exit(1)
    output = ROOT / 'runs/epsilon_schedule_validation'
    output.mkdir(parents=True, exist_ok=True)
    report = {'tests_passed': result.testsRun, 'initial': 0.7, 'episode_multiplier': 0.97,
              'training_floor': 0.05,
              'epsilon_used_by_episode': {i: max(0.05, 0.7*0.97**(i-1)) for i in range(1, 101)}}
    (output / 'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print({i: round(report['epsilon_used_by_episode'][i], 4) for i in (1, 20, 50, 80, 100)})

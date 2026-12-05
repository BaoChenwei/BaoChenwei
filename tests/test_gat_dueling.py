"""Check that the hybrid changes only the GAT output heads."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from GAT_DQN import GAT_DQN
from neural_network import NeuralNetwork, setting
from our_agent import QAgent
from replay_memory import GraphSnapshot


class GATDuelingTest(unittest.TestCase):
    def test_shared_encoder_value_shift_and_advantage_centering(self):
        base = GAT_DQN(4, 1).eval()
        hybrid = GAT_DQN(4, 1, use_dueling=True).eval()
        hybrid.gat_layers.load_state_dict(base.gat_layers.state_dict())
        features = {}
        base.output_layer.register_forward_pre_hook(lambda module, args: features.update(base=args[0].detach()))
        hybrid.value_head.register_forward_pre_hook(lambda module, args: features.update(hybrid=args[0].detach()))
        x = torch.eye(4)[:3]
        adjacency = (torch.ones(3, 4, 4) - torch.eye(4)).bool()
        queues = torch.rand(3, 4, 2)
        delays = torch.rand(3, 4, 4, 1)
        args = (x, adjacency, queues, delays)
        base(*args)
        q = hybrid(*args)
        torch.testing.assert_close(features['base'], features['hybrid'])
        self.assertEqual(q.shape, (3, 4))
        torch.testing.assert_close(q.mean(-1, keepdim=True), hybrid.value_head(features['hybrid']))
        with torch.no_grad():
            hybrid.advantage_head.bias.add_(2.)
        torch.testing.assert_close(hybrid(*args), q)
        with torch.no_grad():
            hybrid.value_head.bias.add_(3.)
        torch.testing.assert_close(hybrid(*args), q + 3.)
        for i in range(3):
            single = hybrid(x[i:i+1], adjacency[i:i+1], queues[i:i+1], delays[i:i+1])
            torch.testing.assert_close(single, hybrid(*args)[i:i+1])

    def test_parameter_budget(self):
        base, hybrid = GAT_DQN(66, 1), GAT_DQN(66, 1, use_dueling=True)
        self.assertEqual(sum(p.numel() for p in base.parameters()), 18020)
        self.assertEqual(sum(p.numel() for p in hybrid.parameters()), 18153)
        self.assertFalse(any(key.startswith('output_layer.') for key in hybrid.state_dict()))

    def test_hybrid_learns_from_historical_graph_without_changing_target(self):
        with patch.dict(setting['DQN'], use_gat=1, use_ddqn=1, use_dueling=1), \
                patch('torch.cuda.is_available', return_value=False):
            model = NeuralNetwork(3, 4, 1, capacity=4)
        self.assertTrue(model.use_graph_history)
        self.assertTrue(model.policy_net.use_dueling)
        self.assertTrue(model.target_net.use_dueling)
        self.assertFalse(model.target_net.training)
        agent = QAgent(SimpleNamespace(num_nodes=4, adjacency_matrix=np.zeros((4, 4))))
        agent.config.update(batch_size=2, use_ddqn=True, sample_memory=True,
                            recent_memory=False, priority_memory=False)
        agent.config['update_models'][:, 3] = True
        graph = GraphSnapshot(torch.rand(4, 2), torch.tensor([[0, 1], [1, 2]]), torch.ones(2))
        state, next_state = torch.eye(4)[0:1], torch.eye(4)[1:2]
        state, next_state = torch.cat([state, torch.zeros(1, 1)], 1), torch.cat([next_state, torch.zeros(1, 1)], 1)
        before = {key: value.clone() for key, value in model.policy_net.state_dict().items()}
        target_before = {key: value.clone() for key, value in model.target_net.state_dict().items()}
        for _ in range(2):
            agent.learn(model, state, 1, 100., next_state, graph, graph)
        graph.queues.zero_()
        graph.edge_index.fill_(3)
        self.assertEqual(model.replay_memory.memory[0].next_graph_state.edge_index.tolist(), [[0, 1], [1, 2]])
        for head in ('value_head.weight', 'advantage_head.weight'):
            self.assertFalse(torch.equal(before[head], model.policy_net.state_dict()[head]))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.policy_net.parameters() if p.grad is not None))
        for key, value in model.target_net.state_dict().items():
            torch.testing.assert_close(value, target_before[key])


if __name__ == '__main__':
    unittest.main()

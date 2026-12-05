"""Regression checks for topology changes between collection and replay."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from our_agent import QAgent
from replay_memory import GraphSnapshot, ReplayMemory


class HistoricalActionMasksTest(unittest.TestCase):
    def agent(self):
        adjacency = np.zeros((4, 4), dtype=bool)
        adjacency[1, [0, 2]] = True
        agent = QAgent(SimpleNamespace(num_nodes=4, adjacency_matrix=adjacency))
        agent.config.update(batch_size=2, gamma=0.6)
        return agent

    def network(self, graph=False):
        policy = torch.nn.Linear(4, 4)
        target = torch.nn.Linear(4, 4)
        with torch.no_grad():
            policy.weight.zero_()
            policy.bias.copy_(torch.tensor([1., 0., 10., 100.]))
            target.weight.zero_()
            target.bias.copy_(torch.tensor([2., 0., 5., 50.]))
        return SimpleNamespace(
            ID=3, device=torch.device('cpu'), use_gat=graph, use_graph_history=graph,
            policy_net=policy, replay_memory=ReplayMemory(4),
            optimizer=torch.optim.SGD(policy.parameters(), lr=0.01),
            forward=lambda state, graph_state=None: policy(state),
            target_forward=lambda state, graph_state=None: target(state),
        )

    def test_learning_uses_frozen_masks_with_every_sampler(self):
        for double in (False, True):
            for sampler in ('sample_memory', 'recent_memory', 'priority_memory'):
                with self.subTest(double=double, sampler=sampler):
                    agent, model = self.agent(), self.network()
                    agent.config['use_ddqn'] = double
                    for key in ('sample_memory', 'recent_memory', 'priority_memory'):
                        agent.config[key] = key == sampler
                    state = torch.eye(4)[0:1]
                    next_state = torch.eye(4)[1:2]
                    for _ in range(2):
                        agent.learn(model, state, 1, 2., next_state)
                    # Remove a historical edge and add one with an inflated Q value.
                    agent.adjacency[1] = [True, False, False, True]
                    agent.adjacency = agent.adjacency.copy()
                    for experience in model.replay_memory.memory:
                        self.assertEqual(experience.next_action_mask.tolist(), [True, False, True, False])
                        self.assertEqual(experience.next_action_mask.device.type, 'cpu')
                        self.assertIsNone(experience.next_graph_state)
                    agent.config['update_models'][:, model.ID] = True
                    with patch('our_agent.F.mse_loss', wraps=F.mse_loss) as loss:
                        agent.learn(model, None, 0, 0, model.ID)
                    # reward 2 + gamma .6 * historical legal target Q 5, not Q 50.
                    torch.testing.assert_close(loss.call_args.args[1], torch.full((2, 1), 5.))

    def test_each_sample_has_its_own_mask_and_terminal_values_are_zero(self):
        agent, model = self.agent(), self.network()
        masks = torch.tensor([[1, 0, 1, 0], [1, 0, 0, 1], [0, 0, 0, 0]], dtype=torch.bool)
        for method in (agent.get_next_QVal, agent.get_next_QVal_DDQN):
            values = method(model, torch.eye(4)[:3], torch.tensor([1, 2, 1]), 2,
                            next_action_masks=masks)
            torch.testing.assert_close(values, torch.tensor([[5., 0., 0.]]))

    def test_missing_historical_mask_does_not_fall_back_to_live_topology(self):
        agent = self.agent()
        for method in (agent.get_next_QVal, agent.get_next_QVal_DDQN):
            with self.assertRaisesRegex(ValueError, 'historical next-action masks'):
                method(self.network(), torch.eye(4)[1:2], torch.tensor([1]), 3)

    def test_gat_keeps_using_its_recorded_graph(self):
        agent, model = self.agent(), self.network(graph=True)
        graph = GraphSnapshot(torch.zeros(4, 2), torch.tensor([[0, 1], [1, 2]]), torch.zeros(2))
        agent.adjacency[:] = False
        for method in (agent.get_next_QVal, agent.get_next_QVal_DDQN):
            values = method(model, torch.eye(4)[1:2], torch.tensor([1]), 3,
                            next_graph_states=graph)
            torch.testing.assert_close(values, torch.tensor([[5.]]))


if __name__ == '__main__':
    unittest.main()

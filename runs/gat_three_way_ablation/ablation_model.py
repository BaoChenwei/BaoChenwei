"""Isolated ablation models; no changes to the project's production GAT."""
import torch
import torch.nn.functional as F
from GAT_DQN import GAT_DQN, GraphAttentionLayer

VARIANTS = ('two_no_self', 'two_self_residual', 'one_no_self')


class LoopAttention(GraphAttentionLayer):
    def forward(self, h, adj, edge_delay, active=None):
        wh = h @ self.W
        mask = adj.bool().clone()
        ids = torch.arange(h.size(-2), device=h.device)
        mask[..., ids, ids] = active if self.self_loops else False
        score = self.leakyrelu(self._prepare_attentional_mechanism_input(wh) +
                              self.edge_attention * edge_delay.squeeze(-1))
        weights = F.softmax(score.masked_fill(~mask, -9e15), -1).masked_fill(~mask, 0)
        return self.dropout_layer(weights) @ wh


class AblationGAT(GAT_DQN):
    def __init__(self, nodes, extra, variant='two_no_self', compact=True, dropout=0.1):
        super().__init__(nodes, extra, dropout=dropout)
        self.variant, self.compact = variant, compact
        if variant not in VARIANTS:
            raise ValueError(variant)
        for layer in [*self.gat_layers, self.gat_layer2]:
            layer.__class__ = LoopAttention
            layer.self_loops = variant == 'two_self_residual'
        if variant == 'one_no_self':
            del self.gat_layer2

    def forward(self, x, adjacency, queues, delays):
        batch, n = x.size(0), self.num_states
        adjacency = adjacency.to(x.device).bool()
        if adjacency.ndim == 2:
            adjacency = adjacency.unsqueeze(0).expand(batch, -1, -1)
        center = x[:, :n].argmax(-1)
        active = adjacency.any(-1)
        active[torch.arange(batch, device=x.device), center] = True
        if self.compact:
            # Remove zero-padded outside rows only; keep global ID features,
            # all observed queues/edges, parameters, outputs and gradients.
            observed = [row.nonzero().flatten() for row in active]
            width = max(len(row) for row in observed)
            indexes = center[:, None].expand(-1, width).clone()
            valid = torch.zeros(batch, width, dtype=torch.bool, device=x.device)
            for b, ids in enumerate(observed):
                indexes[b, :len(ids)] = ids
                valid[b, :len(ids)] = True
            bidx = torch.arange(batch, device=x.device)[:, None, None]
            adjacency = adjacency[bidx, indexes[:, :, None], indexes[:, None, :]]
            adjacency &= valid[:, :, None] & valid[:, None, :]
            delays = delays[bidx, indexes[:, :, None], indexes[:, None, :]]
            queues = queues.gather(1, indexes[..., None].expand(-1, -1, 2))
            identity = F.one_hot(indexes, n).to(x.dtype)
            local_center = (indexes == center[:, None]).to(torch.int).argmax(-1)
            active = valid
        else:
            identity = torch.eye(n, device=x.device, dtype=x.dtype)[None].expand(batch, -1, -1)
            local_center = center
        features = torch.cat([identity, queues], -1)
        first = torch.cat([head(features, adjacency, delays, active) for head in self.gat_layers], -1)
        if self.variant == 'one_no_self':
            hidden = first
        else:
            hidden = self.gat_layer2(first, adjacency, delays, active)
            if self.variant == 'two_self_residual':
                hidden = hidden + first
        selected = hidden[torch.arange(batch, device=x.device), local_center]
        return self.output_layer(self.tanh(selected))

"""Organ-instance GAT for volumetric consistency (Lens 4)."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


def build_organ_graph(predictions, bottleneck_maps, images, config,
                      training_cooccurrence=None):
    """
    Build organ-instance graph for a single patient.

    Returns:
        nodes, intra_edge_index, intra_edge_feats,
        inter_edge_index, inter_edge_feats, node_metadata
    """
    graph_stride = config.get('graph_stride', 3)
    min_organ_area = config.get('min_organ_area', 10)

    slice_indices = list(range(0, len(predictions), graph_stride))

    nodes = []
    node_metadata = []
    node_id_map = {}

    for s_idx in slice_indices:
        if s_idx >= len(predictions):
            continue
        pred = predictions[s_idx]
        seg = pred['segmentation']
        probs = pred.get('probs', None)
        epistemic = pred.get('epistemic', np.zeros_like(seg, dtype=np.float32))
        aleatoric = pred.get('aleatoric', np.zeros_like(seg, dtype=np.float32))
        image = images[s_idx] if s_idx < len(images) else np.zeros_like(seg, dtype=np.float32)

        if isinstance(epistemic, np.ndarray) and epistemic.ndim == 3:
            epistemic = epistemic[0]
        if isinstance(aleatoric, np.ndarray) and aleatoric.ndim == 3:
            aleatoric = aleatoric[0]

        slice_position = s_idx / max(len(predictions) - 1, 1)

        for organ_id in range(1, 8):
            mask = seg == organ_id
            area = mask.sum()
            if area < min_organ_area:
                continue

            node_id = len(nodes)
            node_id_map[(s_idx, organ_id)] = node_id

            ys, xs = np.where(mask)
            centroid_x = xs.mean() / 256.0
            centroid_y = ys.mean() / 256.0
            norm_area = area / (256 * 256)

            try:
                from skimage.measure import perimeter as measure_perimeter
                perim = measure_perimeter(mask.astype(np.uint8))
                compactness = (4 * np.pi * area) / (perim ** 2 + 1e-6)
            except Exception:
                compactness = 0.0

            mean_intensity = float(image[mask].mean()) if image.shape == seg.shape else 0.0
            mean_epistemic = float(epistemic[mask].mean()) if epistemic.shape == seg.shape else 0.0
            mean_aleatoric = float(aleatoric[mask].mean()) if aleatoric.shape == seg.shape else 0.0

            if isinstance(probs, np.ndarray) and probs.ndim == 3:
                organ_prob = float(probs[organ_id][mask].mean())
            else:
                organ_prob = 1.0

            organ_onehot = np.zeros(7, dtype=np.float32)
            organ_onehot[organ_id - 1] = 1.0

            feature = np.concatenate([
                organ_onehot,
                [organ_prob],
                [mean_epistemic],
                [mean_aleatoric],
                [norm_area],
                [centroid_x, centroid_y],
                [compactness],
                [mean_intensity],
                [slice_position],
            ]).astype(np.float32)

            if bottleneck_maps is not None and s_idx < len(bottleneck_maps) and bottleneck_maps[s_idx] is not None:
                bmap = bottleneck_maps[s_idx]
                if isinstance(bmap, np.ndarray) and bmap.ndim == 3:
                    bh, bw = bmap.shape[1], bmap.shape[2]
                    from skimage.transform import resize
                    mask_resized = resize(mask.astype(float), (bh, bw), order=0) > 0.5
                    if mask_resized.sum() > 0:
                        organ_embed = bmap[:, mask_resized].mean(axis=1)
                    else:
                        organ_embed = bmap.mean(axis=(1, 2))
                    feature = np.concatenate([feature, organ_embed.astype(np.float32)])

            nodes.append(feature)
            node_metadata.append((s_idx, organ_id))

    if len(nodes) == 0:
        return (torch.zeros(0, 16), torch.zeros(2, 0, dtype=torch.long),
                torch.zeros(0, 3), torch.zeros(2, 0, dtype=torch.long),
                torch.zeros(0, 4), [])

    # Build edges
    intra_src, intra_dst, intra_feats = [], [], []
    inter_src, inter_dst, inter_feats = [], [], []

    for s_idx in slice_indices:
        organs_in_slice = [(nid, org) for (si, org), nid in node_id_map.items() if si == s_idx]
        for i, (nid_a, org_a) in enumerate(organs_in_slice):
            for j, (nid_b, org_b) in enumerate(organs_in_slice):
                if i >= j:
                    continue
                fa, fb = nodes[nid_a], nodes[nid_b]
                dist = np.sqrt((fa[11] - fb[11])**2 + (fa[12] - fb[12])**2)
                cooccur = float(training_cooccurrence[org_a-1, org_b-1]) if training_cooccurrence is not None else 0.5
                ef = np.array([dist, 0.0, cooccur], dtype=np.float32)
                intra_src.extend([nid_a, nid_b])
                intra_dst.extend([nid_b, nid_a])
                intra_feats.extend([ef, ef])

    for i, s_a in enumerate(slice_indices[:-1]):
        s_b = slice_indices[i + 1]
        for organ_id in range(1, 8):
            if (s_a, organ_id) in node_id_map and (s_b, organ_id) in node_id_map:
                nid_a = node_id_map[(s_a, organ_id)]
                nid_b = node_id_map[(s_b, organ_id)]
                fa, fb = nodes[nid_a], nodes[nid_b]
                area_ratio = np.clip((fb[10] + 1e-8) / (fa[10] + 1e-8), 0.1, 10.0)
                dx = fb[11] - fa[11]
                dy = fb[12] - fa[12]
                ef = np.array([area_ratio, dx, dy, 0.5], dtype=np.float32)
                inter_src.extend([nid_a, nid_b])
                inter_dst.extend([nid_b, nid_a])
                inter_feats.extend([ef, ef])

    max_dim = max(n.shape[0] for n in nodes)
    padded = [np.concatenate([n, np.zeros(max_dim - n.shape[0], dtype=np.float32)]) if n.shape[0] < max_dim else n for n in nodes]

    nodes_t = torch.tensor(np.stack(padded), dtype=torch.float32)
    intra_ei = torch.tensor([intra_src, intra_dst], dtype=torch.long) if intra_src else torch.zeros(2, 0, dtype=torch.long)
    intra_ef = torch.tensor(np.stack(intra_feats), dtype=torch.float32) if intra_feats else torch.zeros(0, 3)
    inter_ei = torch.tensor([inter_src, inter_dst], dtype=torch.long) if inter_src else torch.zeros(2, 0, dtype=torch.long)
    inter_ef = torch.tensor(np.stack(inter_feats), dtype=torch.float32) if inter_feats else torch.zeros(0, 4)

    return nodes_t, intra_ei, intra_ef, inter_ei, inter_ef, node_metadata


class GATLayer(nn.Module):
    """Graph Attention layer with edge features."""
    def __init__(self, in_dim, out_dim, num_heads=4, edge_dim=0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = out_dim // num_heads
        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.attn = nn.Parameter(torch.zeros(num_heads, 2 * self.head_dim + edge_dim))
        nn.init.xavier_uniform_(self.attn.unsqueeze(0))
        self.leaky_relu = nn.LeakyReLU(0.2)

    def forward(self, x, edge_index, edge_features=None):
        N = x.size(0)
        E = edge_index.size(1)
        if E == 0:
            return self.W(x), torch.zeros(0, self.num_heads, device=x.device)

        h = self.W(x).view(N, self.num_heads, self.head_dim)
        src, dst = edge_index[0], edge_index[1]
        h_src, h_dst = h[src], h[dst]

        attn_input = torch.cat([h_src, h_dst], dim=-1)
        if edge_features is not None and edge_features.size(0) > 0:
            ef = edge_features.unsqueeze(1).expand(-1, self.num_heads, -1)
            attn_input = torch.cat([attn_input, ef], dim=-1)

        attn_logits = (attn_input * self.attn.unsqueeze(0)).sum(dim=-1)
        attn_logits = self.leaky_relu(attn_logits)

        attn_weights = torch.zeros(E, self.num_heads, device=x.device)
        for head in range(self.num_heads):
            logits = attn_logits[:, head]
            max_vals = torch.zeros(N, device=x.device).fill_(-1e9)
            max_vals.scatter_reduce_(0, dst, logits, reduce='amax', include_self=False)
            exp_logits = torch.exp(logits - max_vals[dst])
            sum_exp = torch.zeros(N, device=x.device)
            sum_exp.scatter_add_(0, dst, exp_logits)
            attn_weights[:, head] = exp_logits / (sum_exp[dst] + 1e-10)

        weighted = h_src * attn_weights.unsqueeze(-1)
        out = torch.zeros(N, self.num_heads, self.head_dim, device=x.device)
        out.scatter_add_(0, dst.unsqueeze(-1).unsqueeze(-1).expand_as(weighted), weighted)
        return out.reshape(N, -1), attn_weights


class OrganGAT(nn.Module):
    """Organ-instance Graph Attention Network."""
    def __init__(self, config: dict, node_feature_dim: int):
        super().__init__()
        gnn_cfg = config.get('gnn', {})
        hidden_dim = gnn_cfg.get('hidden_dim', 128)
        num_heads = gnn_cfg.get('num_heads', 4)
        num_classes = config.get('classes', {}).get('num_classes', 8)

        self.input_proj = nn.Linear(node_feature_dim, hidden_dim)
        self.intra_gat1 = GATLayer(hidden_dim, hidden_dim, num_heads, edge_dim=3)
        self.inter_gat1 = GATLayer(hidden_dim, hidden_dim, num_heads, edge_dim=4)
        self.intra_gat2 = GATLayer(hidden_dim, hidden_dim, num_heads, edge_dim=3)
        self.inter_gat2 = GATLayer(hidden_dim, hidden_dim, num_heads, edge_dim=4)
        self.output_head = nn.Linear(hidden_dim, num_classes)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, nodes, intra_edges, intra_feats, inter_edges, inter_feats):
        h = F.relu(self.input_proj(nodes))
        h_intra, attn_intra1 = self.intra_gat1(h, intra_edges, intra_feats)
        h_inter, attn_inter1 = self.inter_gat1(h, inter_edges, inter_feats)
        h = self.norm1(h + F.elu(h_intra + h_inter))
        h_intra, attn_intra2 = self.intra_gat2(h, intra_edges, intra_feats)
        h_inter, attn_inter2 = self.inter_gat2(h, inter_edges, inter_feats)
        h = self.norm2(h + F.elu(h_intra + h_inter))
        corrections = self.output_head(h)
        return corrections, {
            'intra_layer1': attn_intra1, 'inter_layer1': attn_inter1,
            'intra_layer2': attn_intra2, 'inter_layer2': attn_inter2,
        }

"""
SE(3)-Equivariant Graph Neural Network for RW-CD
Based on E(n) Equivariant Graph Neural Networks (Satorras et al., 2021)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class RadialBasisFunction(nn.Module):
    """Radial basis function expansion for distances."""
    
    def __init__(self, num_rbf=64, cutoff=1.2):
        super().__init__()
        self.num_rbf = num_rbf
        self.cutoff = cutoff
        
        # Gaussian centers
        self.register_buffer('centers', torch.linspace(0, cutoff, num_rbf))
        self.register_buffer('widths', torch.ones(num_rbf) * (cutoff / num_rbf))
    
    def forward(self, distances):
        """
        Args:
            distances: (batch, n_edges) edge distances
        Returns:
            rbf: (batch, n_edges, num_rbf) radial basis features
        """
        distances = distances.unsqueeze(-1)  # (batch, n_edges, 1)
        rbf = torch.exp(-((distances - self.centers) ** 2) / (2 * self.widths ** 2))
        
        # Apply cutoff
        cutoff_mask = (distances.squeeze(-1) < self.cutoff).float().unsqueeze(-1)
        rbf = rbf * cutoff_mask
        
        return rbf


class EGNNLayer(nn.Module):
    """SE(3)-Equivariant Graph Neural Network Layer."""
    
    def __init__(self, hidden_dim, num_rbf=64, cutoff=1.2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.cutoff = cutoff
        
        # Edge model
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + num_rbf + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU()
        )
        
        # Coordinate model (equivariant)
        self.coord_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1, bias=False)
        )
        
        # Node model
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        self.rbf = RadialBasisFunction(num_rbf, cutoff)
    
    def forward(self, h, x, edge_index):
        """
        Args:
            h: (batch, n_nodes, hidden_dim) node features
            x: (batch, n_nodes, 3) node coordinates
            edge_index: (2, n_edges) edge connectivity
        Returns:
            h_out: (batch, n_nodes, hidden_dim) updated node features
            x_out: (batch, n_nodes, 3) updated coordinates
        """
        batch_size, n_nodes, _ = h.shape
        src, dst = edge_index
        
        # Compute edge features
        h_src = h[:, src]  # (batch, n_edges, hidden_dim)
        h_dst = h[:, dst]  # (batch, n_edges, hidden_dim)
        
        x_src = x[:, src]  # (batch, n_edges, 3)
        x_dst = x[:, dst]  # (batch, n_edges, 3)
        
        # Relative positions and distances
        rel_pos = x_src - x_dst  # (batch, n_edges, 3)
        distances = torch.norm(rel_pos, dim=-1, keepdim=True)  # (batch, n_edges, 1)
        
        # Radial basis features
        rbf_features = self.rbf(distances.squeeze(-1))  # (batch, n_edges, num_rbf)
        
        # Edge features
        edge_feat = torch.cat([h_src, h_dst, rbf_features, distances], dim=-1)
        edge_msg = self.edge_mlp(edge_feat)  # (batch, n_edges, hidden_dim)
        
        # Update coordinates (equivariant)
        coord_weights = self.coord_mlp(edge_msg)  # (batch, n_edges, 1)
        coord_diff = rel_pos * coord_weights  # (batch, n_edges, 3)
        
        # Aggregate coordinate updates
        x_out = x.clone()
        for b in range(batch_size):
            x_out[b] = x[b] + torch.zeros_like(x[b]).index_add_(0, dst, coord_diff[b])
        
        # Aggregate node messages
        h_agg = torch.zeros_like(h)
        for b in range(batch_size):
            h_agg[b] = torch.zeros_like(h[b]).index_add_(0, dst, edge_msg[b])
        
        # Update node features
        h_out = h + self.node_mlp(torch.cat([h, h_agg], dim=-1))
        
        return h_out, x_out


class TimeEmbedding(nn.Module):
    """Sinusoidal time embedding."""
    
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
    
    def forward(self, t):
        """
        Args:
            t: (batch,) timesteps
        Returns:
            emb: (batch, dim) time embeddings
        """
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb


class EGNN(nn.Module):
    """SE(3)-Equivariant Graph Neural Network for diffusion denoising."""
    
    def __init__(
        self,
        hidden_dim=256,
        num_layers=8,
        num_rbf=64,
        cutoff=1.2,
        node_feat_dim=16,
        time_dim=256
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Time embedding
        self.time_embed = TimeEmbedding(time_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Node feature embedding
        self.node_embed = nn.Linear(node_feat_dim, hidden_dim)
        
        # EGNN layers
        self.layers = nn.ModuleList([
            EGNNLayer(hidden_dim, num_rbf, cutoff)
            for _ in range(num_layers)
        ])
        
        # Output layer (predicts noise)
        self.output_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3)
        )
    
    def forward(self, x, t, node_feat, edge_index):
        """
        Args:
            x: (batch, n_nodes, 3) noisy coordinates
            t: (batch,) timesteps
            node_feat: (batch, n_nodes, node_feat_dim) node features
            edge_index: (2, n_edges) edge connectivity
        Returns:
            noise_pred: (batch, n_nodes, 3) predicted noise
        """
        # Time embedding
        t_emb = self.time_embed(t)  # (batch, time_dim)
        t_emb = self.time_mlp(t_emb)  # (batch, hidden_dim)
        
        # Node embedding
        h = self.node_embed(node_feat)  # (batch, n_nodes, hidden_dim)
        
        # Add time embedding to all nodes
        h = h + t_emb.unsqueeze(1)  # (batch, n_nodes, hidden_dim)
        
        # Apply EGNN layers
        for layer in self.layers:
            h, x = layer(h, x, edge_index)
        
        # Predict noise
        noise_pred = self.output_mlp(h)  # (batch, n_nodes, 3)
        
        return noise_pred

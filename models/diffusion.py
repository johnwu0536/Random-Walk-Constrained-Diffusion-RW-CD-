"""
Random Walk Prior and Diffusion Process for RW-CD
"""

import torch
import torch.nn as nn
import numpy as np


class RandomWalkPrior:
    """Graph random-walk prior for polymer initialization."""
    
    def __init__(self, sigma_T=1.0):
        self.sigma_T = sigma_T
    
    def compute_laplacian(self, edge_index, n_nodes):
        """
        Compute graph Laplacian matrix.
        
        Args:
            edge_index: (2, n_edges) edge connectivity
            n_nodes: number of nodes
        Returns:
            L: (n_nodes, n_nodes) Laplacian matrix
        """
        # Adjacency matrix
        A = torch.zeros(n_nodes, n_nodes, device=edge_index.device)
        A[edge_index[0], edge_index[1]] = 1.0
        A[edge_index[1], edge_index[0]] = 1.0
        
        # Degree matrix
        D = torch.diag(A.sum(dim=1))
        
        # Laplacian
        L = D - A
        
        return L
    
    def sample(self, edge_index, n_nodes, batch_size, device):
        """
        Sample from graph random-walk prior.
        
        Args:
            edge_index: (2, n_edges) edge connectivity
            n_nodes: number of nodes
            batch_size: batch size
            device: torch device
        Returns:
            x_T: (batch_size, n_nodes, 3) initial coordinates
        """
        # Compute Laplacian
        L = self.compute_laplacian(edge_index, n_nodes)
        
        # Add small regularization for numerical stability
        L_reg = L + 1e-6 * torch.eye(n_nodes, device=device)
        
        # Sample from Gaussian Markov Random Field
        # p(x) ∝ exp(-1/(2σ²) tr(x^T L x))
        # Covariance: Σ = σ² L^(-1)
        try:
            L_inv = torch.linalg.inv(L_reg)
        except:
            # Fallback to pseudo-inverse
            L_inv = torch.linalg.pinv(L_reg)
        
        cov = self.sigma_T ** 2 * L_inv
        
        # Sample for each dimension independently
        x_T = []
        for _ in range(batch_size):
            coords = []
            for dim in range(3):
                # Sample from multivariate Gaussian
                sample = torch.distributions.MultivariateNormal(
                    torch.zeros(n_nodes, device=device),
                    cov
                ).sample()
                coords.append(sample)
            x_T.append(torch.stack(coords, dim=-1))
        
        x_T = torch.stack(x_T, dim=0)  # (batch_size, n_nodes, 3)
        
        # Center coordinates
        x_T = x_T - x_T.mean(dim=1, keepdim=True)
        
        return x_T
    
    def project_cycle_closure(self, x_T, topology_type):
        """
        Project coordinates to satisfy cycle closure for ring polymers.
        
        Args:
            x_T: (batch_size, n_nodes, 3) coordinates
            topology_type: 'linear', 'cyclic', or 'branched'
        Returns:
            x_T: (batch_size, n_nodes, 3) projected coordinates
        """
        if topology_type != 'cyclic':
            return x_T
        
        # For cyclic polymers, ensure sum of edge vectors is zero
        # This is approximately satisfied by centering
        x_T = x_T - x_T.mean(dim=1, keepdim=True)
        
        return x_T


class CosineNoiseSchedule:
    """Cosine variance schedule for diffusion."""
    
    def __init__(self, T=1000, s=0.008):
        self.T = T
        self.s = s
        
        # Compute schedule
        t = torch.arange(T + 1, dtype=torch.float32) / T
        alpha_bar = torch.cos((t + s) / (1 + s) * np.pi / 2) ** 2
        alpha_bar = alpha_bar / alpha_bar[0]
        
        self.alpha_bar = alpha_bar
        self.alpha = torch.cat([
            torch.tensor([1.0]),
            alpha_bar[1:] / alpha_bar[:-1]
        ])
        self.beta = 1 - self.alpha
        
        # Precompute useful quantities
        self.sqrt_alpha = torch.sqrt(self.alpha)
        self.sqrt_alpha_bar = torch.sqrt(self.alpha_bar)
        self.sqrt_one_minus_alpha_bar = torch.sqrt(1 - self.alpha_bar)
    
    def get_alpha_bar(self, t):
        """Get alpha_bar at timestep t."""
        return self.alpha_bar[t]
    
    def get_alpha(self, t):
        """Get alpha at timestep t."""
        return self.alpha[t]
    
    def get_beta(self, t):
        """Get beta at timestep t."""
        return self.beta[t]


class DiffusionProcess:
    """Diffusion process for RW-CD."""
    
    def __init__(self, T=1000, schedule='cosine'):
        self.T = T
        
        if schedule == 'cosine':
            self.schedule = CosineNoiseSchedule(T)
        else:
            raise ValueError(f"Unknown schedule: {schedule}")
    
    def q_sample(self, x_0, t, noise=None):
        """
        Forward diffusion: q(x_t | x_0)
        
        Args:
            x_0: (batch, n_nodes, 3) clean coordinates
            t: (batch,) timesteps
            noise: (batch, n_nodes, 3) noise (optional)
        Returns:
            x_t: (batch, n_nodes, 3) noisy coordinates
            noise: (batch, n_nodes, 3) noise used
        """
        if noise is None:
            noise = torch.randn_like(x_0)
        
        # Get schedule values (ensure device compatibility)
        device = x_0.device
        sqrt_alpha_bar = self.schedule.sqrt_alpha_bar.to(device)[t].view(-1, 1, 1)
        sqrt_one_minus_alpha_bar = self.schedule.sqrt_one_minus_alpha_bar.to(device)[t].view(-1, 1, 1)
        
        # x_t = sqrt(alpha_bar) * x_0 + sqrt(1 - alpha_bar) * noise
        x_t = sqrt_alpha_bar * x_0 + sqrt_one_minus_alpha_bar * noise
        
        return x_t, noise
    
    def p_sample(self, model, x_t, t, node_feat, edge_index, guidance_fn=None, guidance_scale=0.2):
        """
        Reverse diffusion: p(x_{t-1} | x_t)
        
        Args:
            model: denoising model
            x_t: (batch, n_nodes, 3) noisy coordinates
            t: (batch,) timesteps
            node_feat: (batch, n_nodes, feat_dim) node features
            edge_index: (2, n_edges) edge connectivity
            guidance_fn: optional guidance function
            guidance_scale: guidance scale lambda
        Returns:
            x_{t-1}: (batch, n_nodes, 3) denoised coordinates
        """
        # Predict noise
        noise_pred = model(x_t, t, node_feat, edge_index)
        
        # Apply guidance if provided
        if guidance_fn is not None:
            # Need to enable gradient computation
            with torch.enable_grad():
                x_t_grad = x_t.detach().requires_grad_(True)
                energy = guidance_fn(x_t_grad, edge_index)
                grad = torch.autograd.grad(energy.sum(), x_t_grad)[0]
            noise_pred = noise_pred - guidance_scale * grad.detach()
        
        # Get schedule values (ensure device compatibility)
        device = x_t.device
        alpha = self.schedule.alpha.to(device)[t].view(-1, 1, 1)
        alpha_bar = self.schedule.alpha_bar.to(device)[t].view(-1, 1, 1)
        alpha_bar_prev = self.schedule.alpha_bar.to(device)[t - 1].view(-1, 1, 1)
        beta = self.schedule.beta.to(device)[t].view(-1, 1, 1)
        
        # Compute mean
        x_0_pred = (x_t - torch.sqrt(1 - alpha_bar) * noise_pred) / torch.sqrt(alpha_bar)
        
        # Compute x_{t-1}
        if t[0] > 0:
            # Add noise for t > 0
            noise = torch.randn_like(x_t)
            sigma = torch.sqrt(beta * (1 - alpha_bar_prev) / (1 - alpha_bar))
            x_prev = torch.sqrt(alpha_bar_prev) * x_0_pred + \
                     torch.sqrt(1 - alpha_bar_prev - sigma ** 2) * noise_pred + \
                     sigma * noise
        else:
            # No noise for t = 0
            x_prev = x_0_pred
        
        return x_prev
    
    def ddim_sample(self, model, x_t, t, t_prev, node_feat, edge_index, 
                    guidance_fn=None, guidance_scale=0.2, eta=0.0):
        """
        DDIM sampling for faster generation.
        
        Args:
            model: denoising model
            x_t: (batch, n_nodes, 3) noisy coordinates
            t: (batch,) current timesteps
            t_prev: (batch,) previous timesteps
            node_feat: (batch, n_nodes, feat_dim) node features
            edge_index: (2, n_edges) edge connectivity
            guidance_fn: optional guidance function
            guidance_scale: guidance scale lambda
            eta: DDIM parameter (0 for deterministic)
        Returns:
            x_{t_prev}: (batch, n_nodes, 3) denoised coordinates
        """
        # Predict noise
        noise_pred = model(x_t, t, node_feat, edge_index)
        
        # Apply guidance if provided
        if guidance_fn is not None:
            # Need to enable gradient computation
            with torch.enable_grad():
                x_t_grad = x_t.detach().requires_grad_(True)
                energy = guidance_fn(x_t_grad, edge_index)
                grad = torch.autograd.grad(energy.sum(), x_t_grad)[0]
            noise_pred = noise_pred - guidance_scale * grad.detach()
        
        # Get schedule values (ensure device compatibility)
        device = x_t.device
        alpha_bar_t = self.schedule.alpha_bar.to(device)[t].view(-1, 1, 1)
        alpha_bar_prev = self.schedule.alpha_bar.to(device)[t_prev].view(-1, 1, 1)
        
        # Predict x_0
        x_0_pred = (x_t - torch.sqrt(1 - alpha_bar_t) * noise_pred) / torch.sqrt(alpha_bar_t)
        
        # Compute direction pointing to x_t
        dir_xt = torch.sqrt(1 - alpha_bar_prev - eta ** 2 * (1 - alpha_bar_t)) * noise_pred
        
        # Compute x_{t_prev}
        x_prev = torch.sqrt(alpha_bar_prev) * x_0_pred + dir_xt
        
        if eta > 0 and t_prev[0] > 0:
            noise = torch.randn_like(x_t)
            sigma = eta * torch.sqrt((1 - alpha_bar_prev) / (1 - alpha_bar_t)) * \
                    torch.sqrt(1 - alpha_bar_t / alpha_bar_prev)
            x_prev = x_prev + sigma * noise
        
        return x_prev

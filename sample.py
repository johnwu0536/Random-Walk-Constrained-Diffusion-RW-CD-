"""
Sampling script for RW-CD
"""

import torch
import argparse
import os
import numpy as np
from tqdm import tqdm

from models.egnn import EGNN
from models.diffusion import DiffusionProcess, RandomWalkPrior
from models.constraints import PhysicsConstraints, create_guidance_fn
from utils.dataset import PolymerDataset


class Sampler:
    """Sampler for RW-CD."""
    
    def __init__(self, args):
        self.args = args
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load checkpoint
        print(f"Loading checkpoint from {args.checkpoint_path}")
        checkpoint = torch.load(args.checkpoint_path, map_location=self.device)
        
        # Create model
        self.model = EGNN(
            hidden_dim=checkpoint['args'].hidden_dim,
            num_layers=checkpoint['args'].num_layers,
            num_rbf=checkpoint['args'].num_rbf,
            cutoff=checkpoint['args'].cutoff,
            node_feat_dim=checkpoint['args'].node_feat_dim,
            time_dim=checkpoint['args'].time_dim
        ).to(self.device)
        
        # Load weights (use EMA if available)
        if 'ema' in checkpoint:
            # Load EMA parameters
            state_dict = {}
            for name, param in self.model.named_parameters():
                if name in checkpoint['ema']:
                    state_dict[name] = checkpoint['ema'][name]
            # Also need to load buffers (like RBF centers and widths)
            for name, buffer in self.model.named_buffers():
                if name in checkpoint['model']:
                    state_dict[name] = checkpoint['model'][name]
            self.model.load_state_dict(state_dict, strict=False)
        else:
            self.model.load_state_dict(checkpoint['model'])
        
        self.model.eval()
        
        # Diffusion process
        self.diffusion = DiffusionProcess(T=args.num_timesteps, schedule='cosine')
        
        # Random walk prior
        self.rw_prior = RandomWalkPrior(sigma_T=args.sigma_T)
        
        # Physics constraints
        self.constraints = PhysicsConstraints(
            target_bond_length=args.target_bond_length,
            excluded_volume_radius=args.excluded_volume_radius,
            bending_stiffness=args.bending_stiffness
        )
        
        # Load reference data for node features and edge index
        if os.path.exists(args.data_path):
            self.dataset = PolymerDataset(args.data_path, args.topology_type)
            self.node_features = self.dataset.node_features[0:1].to(self.device)
            self.edge_index = self.dataset.edge_index.to(self.device)
            self.n_nodes = self.dataset.n_nodes
        else:
            # Create default
            self.n_nodes = args.n_nodes
            self.edge_index = self._create_edge_index(args.topology_type)
            self.node_features = self._create_node_features(args.topology_type)
    
    def _create_edge_index(self, topology_type):
        """Create edge index based on topology."""
        edges = []
        
        if topology_type == 'linear':
            for i in range(self.n_nodes - 1):
                edges.append([i, i + 1])
        elif topology_type == 'cyclic':
            for i in range(self.n_nodes - 1):
                edges.append([i, i + 1])
            edges.append([self.n_nodes - 1, 0])
        elif topology_type == 'branched':
            mid = self.n_nodes // 3
            for i in range(mid):
                edges.append([i, i + 1])
            for i in range(mid, 2 * mid):
                edges.append([i, i + 1])
            edges.append([mid, mid + 1])
            for i in range(2 * mid, self.n_nodes - 1):
                edges.append([i, i + 1])
            edges.append([mid, 2 * mid])
        
        return torch.LongTensor(edges).t().to(self.device)
    
    def _create_node_features(self, topology_type):
        """Create default node features."""
        topology_map = {'linear': 0, 'cyclic': 1, 'branched': 2}
        feat = torch.zeros(1, self.n_nodes, 5, device=self.device)
        feat[0, :, topology_map[topology_type]] = 1.0
        feat[0, :, 3] = torch.arange(self.n_nodes, device=self.device).float() / self.n_nodes
        return feat
    
    @torch.no_grad()
    def sample(self, num_samples, use_guidance=True):
        """
        Generate polymer conformations.
        
        Args:
            num_samples: number of samples to generate
            use_guidance: whether to use physics-guided sampling
        Returns:
            samples: (num_samples, n_nodes, 3) generated coordinates
        """
        print(f"Generating {num_samples} samples...")
        
        all_samples = []
        
        # Sample in batches
        batch_size = min(self.args.batch_size, num_samples)
        num_batches = (num_samples + batch_size - 1) // batch_size
        
        for batch_idx in tqdm(range(num_batches)):
            current_batch_size = min(batch_size, num_samples - batch_idx * batch_size)
            
            # Initialize from random walk prior
            x_T = self.rw_prior.sample(
                self.edge_index,
                self.n_nodes,
                current_batch_size,
                self.device
            )
            
            # Apply cycle closure projection if needed
            x_T = self.rw_prior.project_cycle_closure(x_T, self.args.topology_type)
            
            # Prepare node features
            node_feat = self.node_features.repeat(current_batch_size, 1, 1)
            
            # Create guidance function if needed
            if use_guidance:
                guidance_fn = create_guidance_fn(
                    self.constraints,
                    self.edge_index,
                    self.args.topology_type,
                    bond_weight=1.0,
                    bending_weight=0.1,
                    ev_weight=1.0,
                    closure_weight=1.0
                )
            else:
                guidance_fn = None
            
            # Reverse diffusion (DDIM)
            x_t = x_T
            
            # Create sampling schedule
            if self.args.num_sampling_steps < self.diffusion.T:
                # Subsample timesteps for faster sampling
                timesteps = torch.linspace(
                    self.diffusion.T - 1,
                    0,
                    self.args.num_sampling_steps,
                    dtype=torch.long
                )
            else:
                timesteps = torch.arange(self.diffusion.T - 1, -1, -1, dtype=torch.long)
            
            for i, t in enumerate(timesteps):
                t_batch = torch.full((current_batch_size,), t, device=self.device, dtype=torch.long)
                
                # Get previous timestep
                if i < len(timesteps) - 1:
                    t_prev = timesteps[i + 1]
                else:
                    t_prev = torch.tensor(0, dtype=torch.long)
                
                t_prev_batch = torch.full((current_batch_size,), t_prev, device=self.device, dtype=torch.long)
                
                # DDIM step
                x_t = self.diffusion.ddim_sample(
                    self.model,
                    x_t,
                    t_batch,
                    t_prev_batch,
                    node_feat,
                    self.edge_index,
                    guidance_fn=guidance_fn,
                    guidance_scale=self.args.guidance_scale,
                    eta=0.0
                )
            
            # Final samples
            samples = x_t.cpu().numpy()
            all_samples.append(samples)
        
        # Concatenate all batches
        all_samples = np.concatenate(all_samples, axis=0)[:num_samples]
        
        return all_samples
    
    def save_samples(self, samples, output_path):
        """Save generated samples."""
        np.savez(
            output_path,
            coordinates=samples,
            topology_type=self.args.topology_type,
            n_nodes=self.n_nodes
        )
        print(f"Saved {len(samples)} samples to {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Sample from RW-CD')
    
    # Model
    parser.add_argument('--checkpoint_path', type=str, required=True,
                       help='Path to model checkpoint')
    
    # Sampling
    parser.add_argument('--num_samples', type=int, default=1000,
                       help='Number of samples to generate')
    parser.add_argument('--batch_size', type=int, default=64,
                       help='Batch size for sampling')
    parser.add_argument('--num_timesteps', type=int, default=1000,
                       help='Number of diffusion timesteps')
    parser.add_argument('--num_sampling_steps', type=int, default=20,
                       help='Number of sampling steps (DDIM)')
    parser.add_argument('--use_guidance', action='store_true', default=False,
                       help='Use physics-guided sampling')
    parser.add_argument('--guidance_scale', type=float, default=0.2,
                       help='Guidance scale lambda')
    
    # Random walk prior
    parser.add_argument('--sigma_T', type=float, default=1.0,
                       help='Random walk prior variance')
    
    # Physics constraints
    parser.add_argument('--target_bond_length', type=float, default=0.28)
    parser.add_argument('--excluded_volume_radius', type=float, default=0.35)
    parser.add_argument('--bending_stiffness', type=float, default=1.0)
    
    # Data
    parser.add_argument('--data_path', type=str, default='data/polymer_data.npz',
                       help='Path to reference data (for node features)')
    parser.add_argument('--topology_type', type=str, default='linear',
                       choices=['linear', 'cyclic', 'branched'])
    parser.add_argument('--n_nodes', type=int, default=50,
                       help='Number of nodes (if no reference data)')
    
    # Output
    parser.add_argument('--output_path', type=str, default='samples/generated_samples.npz',
                       help='Path to save generated samples')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    
    # Sample
    sampler = Sampler(args)
    samples = sampler.sample(args.num_samples, use_guidance=args.use_guidance)
    sampler.save_samples(samples, args.output_path)


if __name__ == '__main__':
    main()

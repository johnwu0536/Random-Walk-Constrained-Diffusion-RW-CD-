"""
Physics-based constraints for guided sampling
"""

import torch
import torch.nn.functional as F


class PhysicsConstraints:
    """Differentiable physics constraints for polymer conformations."""
    
    def __init__(
        self,
        target_bond_length=0.28,  # nm
        excluded_volume_radius=0.35,  # nm
        bending_stiffness=1.0
    ):
        self.target_bond_length = target_bond_length
        self.excluded_volume_radius = excluded_volume_radius
        self.bending_stiffness = bending_stiffness
    
    def bond_energy(self, x, edge_index):
        """
        Bond connectivity constraint.
        E_bond = Σ_{(i,j)∈E} (||x_i - x_j|| - b)²
        
        Args:
            x: (batch, n_nodes, 3) coordinates
            edge_index: (2, n_edges) edge connectivity
        Returns:
            energy: (batch,) bond energy
        """
        src, dst = edge_index
        x_src = x[:, src]  # (batch, n_edges, 3)
        x_dst = x[:, dst]  # (batch, n_edges, 3)
        
        # Compute distances
        distances = torch.norm(x_src - x_dst, dim=-1)  # (batch, n_edges)
        
        # Bond length deviation
        deviation = (distances - self.target_bond_length) ** 2
        
        # Sum over edges
        energy = deviation.sum(dim=-1)  # (batch,)
        
        return energy
    
    def bending_energy(self, x, edge_index):
        """
        Bending stiffness constraint.
        E_bend = Σ_{i,j,k} (1 - cos(θ_ijk))
        
        Args:
            x: (batch, n_nodes, 3) coordinates
            edge_index: (2, n_edges) edge connectivity
        Returns:
            energy: (batch,) bending energy
        """
        batch_size, n_nodes, _ = x.shape
        src, dst = edge_index
        
        # Find triplets (consecutive edges)
        # For each node, find pairs of edges that share it
        energy = torch.zeros(batch_size, device=x.device)
        
        for node in range(n_nodes):
            # Find edges connected to this node
            edges_src = (src == node).nonzero(as_tuple=True)[0]
            edges_dst = (dst == node).nonzero(as_tuple=True)[0]
            
            # Get neighbors
            neighbors_src = dst[edges_src]
            neighbors_dst = src[edges_dst]
            neighbors = torch.cat([neighbors_src, neighbors_dst])
            
            if len(neighbors) < 2:
                continue
            
            # Compute angles for all pairs of neighbors
            for i in range(len(neighbors)):
                for j in range(i + 1, len(neighbors)):
                    n1, n2 = neighbors[i], neighbors[j]
                    
                    # Vectors from node to neighbors
                    v1 = x[:, n1] - x[:, node]  # (batch, 3)
                    v2 = x[:, n2] - x[:, node]  # (batch, 3)
                    
                    # Normalize
                    v1_norm = F.normalize(v1, dim=-1)
                    v2_norm = F.normalize(v2, dim=-1)
                    
                    # Cosine of angle
                    cos_theta = (v1_norm * v2_norm).sum(dim=-1)  # (batch,)
                    
                    # Add to energy
                    energy += self.bending_stiffness * (1 - cos_theta)
        
        return energy
    
    def excluded_volume_energy(self, x, edge_index):
        """
        Excluded volume constraint (soft repulsion).
        E_ev = Σ_{|i-j|>2} ReLU(r_0 - ||x_i - x_j||)²
        
        Args:
            x: (batch, n_nodes, 3) coordinates
            edge_index: (2, n_edges) edge connectivity
        Returns:
            energy: (batch,) excluded volume energy
        """
        batch_size, n_nodes, _ = x.shape
        
        # Compute all pairwise distances
        x_i = x.unsqueeze(2)  # (batch, n_nodes, 1, 3)
        x_j = x.unsqueeze(1)  # (batch, 1, n_nodes, 3)
        distances = torch.norm(x_i - x_j, dim=-1)  # (batch, n_nodes, n_nodes)
        
        # Create mask for non-bonded pairs (|i-j| > 2)
        # First, create adjacency matrix
        adj = torch.zeros(n_nodes, n_nodes, device=x.device)
        src, dst = edge_index
        adj[src, dst] = 1
        adj[dst, src] = 1
        
        # Mask for bonded and next-nearest neighbors
        bonded_mask = adj > 0
        
        # Add diagonal (self)
        bonded_mask = bonded_mask | torch.eye(n_nodes, device=x.device, dtype=torch.bool)
        
        # Add next-nearest neighbors (|i-j| = 2)
        adj2 = torch.matmul(adj, adj)
        bonded_mask = bonded_mask | (adj2 > 0)
        
        # Non-bonded mask
        non_bonded_mask = ~bonded_mask
        
        # Compute repulsion for non-bonded pairs
        repulsion = F.relu(self.excluded_volume_radius - distances) ** 2
        repulsion = repulsion * non_bonded_mask.float()
        
        # Sum over all pairs (divide by 2 to avoid double counting)
        energy = repulsion.sum(dim=[1, 2]) / 2  # (batch,)
        
        return energy
    
    def cycle_closure_energy(self, x, topology_type):
        """
        Cycle closure constraint for ring polymers.
        Ensures the sum of edge vectors is approximately zero.
        
        Args:
            x: (batch, n_nodes, 3) coordinates
            topology_type: 'linear', 'cyclic', or 'branched'
        Returns:
            energy: (batch,) cycle closure energy
        """
        if topology_type != 'cyclic':
            return torch.zeros(x.shape[0], device=x.device)
        
        # For cyclic polymers, the sum of consecutive edge vectors should be zero
        # This is equivalent to x[0] ≈ x[-1] after going around the ring
        edge_vectors = x[:, 1:] - x[:, :-1]  # (batch, n_nodes-1, 3)
        closure_vector = x[:, 0] - x[:, -1]  # (batch, 3)
        
        # The sum of all edge vectors plus closure should be small
        total_displacement = edge_vectors.sum(dim=1) + closure_vector  # (batch, 3)
        
        energy = (total_displacement ** 2).sum(dim=-1)  # (batch,)
        
        return energy
    
    def total_energy(self, x, edge_index, topology_type='linear', 
                     bond_weight=1.0, bending_weight=0.1, 
                     ev_weight=1.0, closure_weight=1.0):
        """
        Compute total energy for guided sampling.
        
        Args:
            x: (batch, n_nodes, 3) coordinates
            edge_index: (2, n_edges) edge connectivity
            topology_type: 'linear', 'cyclic', or 'branched'
            bond_weight: weight for bond energy
            bending_weight: weight for bending energy
            ev_weight: weight for excluded volume energy
            closure_weight: weight for cycle closure energy
        Returns:
            energy: (batch,) total energy
        """
        energy = torch.zeros(x.shape[0], device=x.device)
        
        if bond_weight > 0:
            energy += bond_weight * self.bond_energy(x, edge_index)
        
        if bending_weight > 0:
            energy += bending_weight * self.bending_energy(x, edge_index)
        
        if ev_weight > 0:
            energy += ev_weight * self.excluded_volume_energy(x, edge_index)
        
        if closure_weight > 0 and topology_type == 'cyclic':
            energy += closure_weight * self.cycle_closure_energy(x, topology_type)
        
        return energy


def create_guidance_fn(constraints, edge_index, topology_type='linear',
                       bond_weight=1.0, bending_weight=0.1,
                       ev_weight=1.0, closure_weight=1.0):
    """
    Create a guidance function for sampling.
    
    Args:
        constraints: PhysicsConstraints object
        edge_index: (2, n_edges) edge connectivity
        topology_type: 'linear', 'cyclic', or 'branched'
        bond_weight: weight for bond energy
        bending_weight: weight for bending energy
        ev_weight: weight for excluded volume energy
        closure_weight: weight for cycle closure energy
    Returns:
        guidance_fn: function that computes energy given coordinates
    """
    def guidance_fn(x, edge_idx=None):
        if edge_idx is None:
            edge_idx = edge_index
        return constraints.total_energy(
            x, edge_idx, topology_type,
            bond_weight, bending_weight, ev_weight, closure_weight
        )
    
    return guidance_fn

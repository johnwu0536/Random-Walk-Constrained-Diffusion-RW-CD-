"""
Dataset and data loading utilities for RW-CD
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pickle


class PolymerDataset(Dataset):
    """Dataset for polymer conformations."""
    
    def __init__(self, data_path, topology_type='linear'):
        """
        Args:
            data_path: path to data file (pickle or npz)
            topology_type: 'linear', 'cyclic', or 'branched'
        """
        self.topology_type = topology_type
        
        # Load data
        if data_path.endswith('.pkl'):
            with open(data_path, 'rb') as f:
                data = pickle.load(f)
        elif data_path.endswith('.npz'):
            data = np.load(data_path)
        else:
            raise ValueError(f"Unsupported file format: {data_path}")
        
        # Extract coordinates and features
        self.coordinates = torch.FloatTensor(data['coordinates'])  # (n_samples, n_nodes, 3)
        self.n_samples, self.n_nodes, _ = self.coordinates.shape
        
        # Node features (topology, chemistry, temperature, etc.)
        if 'node_features' in data:
            self.node_features = torch.FloatTensor(data['node_features'])
        else:
            # Create default node features
            self.node_features = self._create_default_features()
        
        # Edge index
        if 'edge_index' in data:
            self.edge_index = torch.LongTensor(data['edge_index'])
        else:
            self.edge_index = self._create_edge_index()
        
        # Center coordinates
        self.coordinates = self.coordinates - self.coordinates.mean(dim=1, keepdim=True)
    
    def _create_default_features(self):
        """Create default node features."""
        features = []
        
        # Topology type (one-hot)
        topology_map = {'linear': 0, 'cyclic': 1, 'branched': 2}
        topology_feat = torch.zeros(self.n_samples, self.n_nodes, 3)
        topology_feat[:, :, topology_map[self.topology_type]] = 1.0
        features.append(topology_feat)
        
        # Node degree (for branched)
        degree_feat = torch.zeros(self.n_samples, self.n_nodes, 1)
        if self.topology_type == 'linear':
            degree_feat[:, 0, 0] = 1.0
            degree_feat[:, -1, 0] = 1.0
            degree_feat[:, 1:-1, 0] = 2.0
        elif self.topology_type == 'cyclic':
            degree_feat[:, :, 0] = 2.0
        features.append(degree_feat)
        
        # Positional encoding
        pos_enc = torch.arange(self.n_nodes).float().unsqueeze(0).unsqueeze(-1)
        pos_enc = pos_enc.repeat(self.n_samples, 1, 1) / self.n_nodes
        features.append(pos_enc)
        
        # Concatenate
        node_features = torch.cat(features, dim=-1)  # (n_samples, n_nodes, feat_dim)
        
        return node_features
    
    def _create_edge_index(self):
        """Create edge index based on topology."""
        edges = []
        
        if self.topology_type == 'linear':
            # Chain: 0-1-2-...-N
            for i in range(self.n_nodes - 1):
                edges.append([i, i + 1])
        
        elif self.topology_type == 'cyclic':
            # Ring: 0-1-2-...-N-0
            for i in range(self.n_nodes - 1):
                edges.append([i, i + 1])
            edges.append([self.n_nodes - 1, 0])
        
        elif self.topology_type == 'branched':
            # Simple branched: assume trifunctional junction at middle
            mid = self.n_nodes // 3
            # Main chain
            for i in range(mid):
                edges.append([i, i + 1])
            # Branch 1
            for i in range(mid, 2 * mid):
                edges.append([i, i + 1])
            edges.append([mid, mid + 1])
            # Branch 2
            for i in range(2 * mid, self.n_nodes - 1):
                edges.append([i, i + 1])
            edges.append([mid, 2 * mid])
        
        edge_index = torch.LongTensor(edges).t()  # (2, n_edges)
        
        return edge_index
    
    def __len__(self):
        return self.n_samples
    
    def __getitem__(self, idx):
        return {
            'coordinates': self.coordinates[idx],
            'node_features': self.node_features[idx],
            'edge_index': self.edge_index,
            'topology_type': self.topology_type
        }


def collate_fn(batch):
    """Collate function for batching."""
    coordinates = torch.stack([item['coordinates'] for item in batch])
    node_features = torch.stack([item['node_features'] for item in batch])
    edge_index = batch[0]['edge_index']  # Same for all samples
    topology_type = batch[0]['topology_type']
    
    return {
        'coordinates': coordinates,
        'node_features': node_features,
        'edge_index': edge_index,
        'topology_type': topology_type
    }


def create_dataloader(data_path, topology_type='linear', batch_size=256, 
                      shuffle=True, num_workers=4):
    """Create data loader."""
    dataset = PolymerDataset(data_path, topology_type)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )
    return dataloader


def create_synthetic_data(n_samples=1000, n_nodes=50, topology_type='linear', 
                          save_path=None):
    """
    Create synthetic polymer data for testing.
    
    Args:
        n_samples: number of samples
        n_nodes: number of nodes per polymer
        topology_type: 'linear', 'cyclic', or 'branched'
        save_path: path to save data (optional)
    """
    # Generate random walk conformations
    coordinates = []
    
    for _ in range(n_samples):
        # Random walk
        steps = np.random.randn(n_nodes, 3) * 0.28  # ~bond length
        coords = np.cumsum(steps, axis=0)
        
        # Center
        coords = coords - coords.mean(axis=0)
        
        coordinates.append(coords)
    
    coordinates = np.array(coordinates)
    
    # Create data dict
    data = {
        'coordinates': coordinates,
        'topology_type': topology_type
    }
    
    # Save if path provided
    if save_path:
        np.savez(save_path, **data)
        print(f"Saved synthetic data to {save_path}")
    
    return data

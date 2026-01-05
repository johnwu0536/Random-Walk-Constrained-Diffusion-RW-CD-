"""
Quick test script to verify installation and basic functionality
"""

import torch
import numpy as np
import sys

def test_pytorch():
    """Test PyTorch installation."""
    print("Testing PyTorch...")
    print(f"  PyTorch version: {torch.__version__}")
    print(f"  CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  CUDA version: {torch.version.cuda}")
        print(f"  GPU device: {torch.cuda.get_device_name(0)}")
        print(f"  GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    print("  ✓ PyTorch OK\n")

def test_imports():
    """Test module imports."""
    print("Testing module imports...")
    try:
        from models.egnn import EGNN
        from models.diffusion import DiffusionProcess, RandomWalkPrior
        from models.constraints import PhysicsConstraints
        from utils.dataset import create_synthetic_data
        from utils.evaluation import compute_radius_of_gyration
        print("  ✓ All imports OK\n")
        return True
    except ImportError as e:
        print(f"  ✗ Import error: {e}\n")
        return False

def test_model_creation():
    """Test model creation."""
    print("Testing model creation...")
    try:
        from models.egnn import EGNN
        
        model = EGNN(
            hidden_dim=64,
            num_layers=2,
            num_rbf=16,
            cutoff=1.2,
            node_feat_dim=5,
            time_dim=64
        )
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = model.to(device)
        
        # Test forward pass
        batch_size = 4
        n_nodes = 10
        x = torch.randn(batch_size, n_nodes, 3, device=device)
        t = torch.randint(0, 100, (batch_size,), device=device)
        node_feat = torch.randn(batch_size, n_nodes, 5, device=device)
        
        # Create simple edge index (linear chain)
        edges = [[i, i+1] for i in range(n_nodes-1)]
        edge_index = torch.LongTensor(edges).t().to(device)
        
        with torch.no_grad():
            output = model(x, t, node_feat, edge_index)
        
        assert output.shape == (batch_size, n_nodes, 3), f"Expected shape {(batch_size, n_nodes, 3)}, got {output.shape}"
        
        print(f"  Model parameters: {sum(p.numel() for p in model.parameters()):,}")
        print(f"  Test forward pass: {output.shape}")
        print("  ✓ Model creation OK\n")
        return True
    except Exception as e:
        print(f"  ✗ Model creation error: {e}\n")
        return False

def test_diffusion():
    """Test diffusion process."""
    print("Testing diffusion process...")
    try:
        from models.diffusion import DiffusionProcess, RandomWalkPrior
        
        # Create diffusion process
        diffusion = DiffusionProcess(T=100, schedule='cosine')
        
        # Test forward diffusion
        batch_size = 4
        n_nodes = 10
        x_0 = torch.randn(batch_size, n_nodes, 3)
        t = torch.randint(0, 100, (batch_size,))
        
        x_t, noise = diffusion.q_sample(x_0, t)
        
        assert x_t.shape == x_0.shape, f"Expected shape {x_0.shape}, got {x_t.shape}"
        
        # Test random walk prior
        rw_prior = RandomWalkPrior(sigma_T=1.0)
        
        edges = [[i, i+1] for i in range(n_nodes-1)]
        edge_index = torch.LongTensor(edges).t()
        
        x_T = rw_prior.sample(edge_index, n_nodes, batch_size, torch.device('cpu'))
        
        assert x_T.shape == (batch_size, n_nodes, 3), f"Expected shape {(batch_size, n_nodes, 3)}, got {x_T.shape}"
        
        print("  ✓ Diffusion process OK\n")
        return True
    except Exception as e:
        print(f"  ✗ Diffusion error: {e}\n")
        return False

def test_constraints():
    """Test physics constraints."""
    print("Testing physics constraints...")
    try:
        from models.constraints import PhysicsConstraints
        
        constraints = PhysicsConstraints(
            target_bond_length=0.28,
            excluded_volume_radius=0.35,
            bending_stiffness=1.0
        )
        
        batch_size = 4
        n_nodes = 10
        x = torch.randn(batch_size, n_nodes, 3)
        
        edges = [[i, i+1] for i in range(n_nodes-1)]
        edge_index = torch.LongTensor(edges).t()
        
        # Test energy computation
        bond_energy = constraints.bond_energy(x, edge_index)
        ev_energy = constraints.excluded_volume_energy(x, edge_index)
        total_energy = constraints.total_energy(x, edge_index, 'linear')
        
        assert bond_energy.shape == (batch_size,), f"Expected shape {(batch_size,)}, got {bond_energy.shape}"
        assert ev_energy.shape == (batch_size,), f"Expected shape {(batch_size,)}, got {ev_energy.shape}"
        assert total_energy.shape == (batch_size,), f"Expected shape {(batch_size,)}, got {total_energy.shape}"
        
        print("  ✓ Physics constraints OK\n")
        return True
    except Exception as e:
        print(f"  ✗ Constraints error: {e}\n")
        return False

def test_data_creation():
    """Test synthetic data creation."""
    print("Testing data creation...")
    try:
        from utils.dataset import create_synthetic_data
        import os
        
        data = create_synthetic_data(
            n_samples=100,
            n_nodes=20,
            topology_type='linear',
            save_path=None
        )
        
        assert 'coordinates' in data, "Missing 'coordinates' in data"
        assert data['coordinates'].shape == (100, 20, 3), f"Expected shape (100, 20, 3), got {data['coordinates'].shape}"
        
        print("  ✓ Data creation OK\n")
        return True
    except Exception as e:
        print(f"  ✗ Data creation error: {e}\n")
        return False

def main():
    """Run all tests."""
    print("="*60)
    print("RW-CD Installation Test")
    print("="*60)
    print()
    
    results = []
    
    # Run tests
    test_pytorch()
    results.append(("Imports", test_imports()))
    results.append(("Model Creation", test_model_creation()))
    results.append(("Diffusion Process", test_diffusion()))
    results.append(("Physics Constraints", test_constraints()))
    results.append(("Data Creation", test_data_creation()))
    
    # Summary
    print("="*60)
    print("Test Summary")
    print("="*60)
    for name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"  {name}: {status}")
    
    all_passed = all(result[1] for result in results)
    
    print()
    if all_passed:
        print("✓ All tests passed! Installation is successful.")
        print()
        print("Next steps:")
        print("  1. Create or prepare your polymer data")
        print("  2. Run training: bash scripts/train_linear.sh")
        print("  3. Generate samples: bash scripts/sample_linear.sh")
        return 0
    else:
        print("✗ Some tests failed. Please check the errors above.")
        return 1

if __name__ == '__main__':
    sys.exit(main())

"""
Diagnostic script to check generated data quality
"""

import numpy as np
import argparse


def diagnose_data(data_path):
    """Diagnose data quality issues."""
    print(f"Loading data from {data_path}")
    data = np.load(data_path)
    
    print("\n" + "="*60)
    print("DATA STRUCTURE")
    print("="*60)
    print(f"Available keys: {list(data.keys())}")
    
    coords = data['coordinates']
    print(f"Coordinates shape: {coords.shape}")
    print(f"Data type: {coords.dtype}")
    
    print("\n" + "="*60)
    print("DATA QUALITY CHECKS")
    print("="*60)
    
    # Check for NaN
    nan_mask = np.isnan(coords)
    n_nan_samples = nan_mask.any(axis=(1, 2)).sum()
    n_nan_total = nan_mask.sum()
    print(f"NaN values:")
    print(f"  - Samples with NaN: {n_nan_samples} / {len(coords)} ({100*n_nan_samples/len(coords):.2f}%)")
    print(f"  - Total NaN values: {n_nan_total} / {coords.size} ({100*n_nan_total/coords.size:.4f}%)")
    
    # Check for Inf
    inf_mask = np.isinf(coords)
    n_inf_samples = inf_mask.any(axis=(1, 2)).sum()
    n_inf_total = inf_mask.sum()
    print(f"\nInf values:")
    print(f"  - Samples with Inf: {n_inf_samples} / {len(coords)} ({100*n_inf_samples/len(coords):.2f}%)")
    print(f"  - Total Inf values: {n_inf_total} / {coords.size} ({100*n_inf_total/coords.size:.4f}%)")
    
    # Valid samples
    valid_mask = ~(nan_mask.any(axis=(1, 2)) | inf_mask.any(axis=(1, 2)))
    n_valid = valid_mask.sum()
    print(f"\nValid samples: {n_valid} / {len(coords)} ({100*n_valid/len(coords):.2f}%)")
    
    if n_valid > 0:
        valid_coords = coords[valid_mask]
        
        print("\n" + "="*60)
        print("STATISTICS (Valid samples only)")
        print("="*60)
        
        # Coordinate ranges
        print(f"Coordinate ranges:")
        print(f"  X: [{valid_coords[:, :, 0].min():.3f}, {valid_coords[:, :, 0].max():.3f}]")
        print(f"  Y: [{valid_coords[:, :, 1].min():.3f}, {valid_coords[:, :, 1].max():.3f}]")
        print(f"  Z: [{valid_coords[:, :, 2].min():.3f}, {valid_coords[:, :, 2].max():.3f}]")
        
        # Radius of gyration
        com = valid_coords.mean(axis=1, keepdims=True)
        rg_sq = np.mean(np.sum((valid_coords - com)**2, axis=2), axis=1)
        rg = np.sqrt(rg_sq)
        print(f"\nRadius of Gyration:")
        print(f"  Mean: {rg.mean():.3f} nm")
        print(f"  Std:  {rg.std():.3f} nm")
        print(f"  Min:  {rg.min():.3f} nm")
        print(f"  Max:  {rg.max():.3f} nm")
        
        # End-to-end distance
        ree = np.linalg.norm(valid_coords[:, -1, :] - valid_coords[:, 0, :], axis=1)
        print(f"\nEnd-to-End Distance:")
        print(f"  Mean: {ree.mean():.3f} nm")
        print(f"  Std:  {ree.std():.3f} nm")
        print(f"  Min:  {ree.min():.3f} nm")
        print(f"  Max:  {ree.max():.3f} nm")
        
        # Bond lengths
        bonds = np.linalg.norm(valid_coords[:, 1:, :] - valid_coords[:, :-1, :], axis=2)
        print(f"\nBond Lengths:")
        print(f"  Mean: {bonds.mean():.4f} nm")
        print(f"  Std:  {bonds.std():.4f} nm")
        print(f"  Min:  {bonds.min():.4f} nm")
        print(f"  Max:  {bonds.max():.4f} nm")
        
        # Check for anomalies
        print("\n" + "="*60)
        print("ANOMALY DETECTION")
        print("="*60)
        
        # Very large Rg
        large_rg_mask = rg > 10.0
        if large_rg_mask.any():
            print(f"⚠️  Warning: {large_rg_mask.sum()} samples with Rg > 10 nm (possibly exploded)")
        
        # Very small Rg
        small_rg_mask = rg < 0.1
        if small_rg_mask.any():
            print(f"⚠️  Warning: {small_rg_mask.sum()} samples with Rg < 0.1 nm (possibly collapsed)")
        
        # Abnormal bond lengths
        abnormal_bonds = (bonds < 0.1) | (bonds > 1.0)
        if abnormal_bonds.any():
            n_abnormal = abnormal_bonds.sum()
            print(f"⚠️  Warning: {n_abnormal} bonds with length < 0.1 or > 1.0 nm")
        
        if not (large_rg_mask.any() or small_rg_mask.any() or abnormal_bonds.any()):
            print("✅ No obvious anomalies detected")
    
    print("\n" + "="*60)
    print("RECOMMENDATIONS")
    print("="*60)
    
    if n_nan_samples > 0 or n_inf_samples > 0:
        print("❌ Data contains NaN or Inf values!")
        print("\nPossible causes:")
        print("  1. Numerical instability during sampling")
        print("  2. Gradient explosion in guidance")
        print("  3. Division by zero in physics constraints")
        print("\nSolutions:")
        print("  1. Disable physics guidance: python sample.py (without --use_guidance)")
        print("  2. Reduce guidance scale: python sample.py --use_guidance --guidance_scale 0.1")
        print("  3. Check training stability")
        print("  4. Use the updated analyze_results.py which filters out invalid samples")
    elif n_valid == len(coords):
        print("✅ All samples are valid!")
    else:
        print(f"⚠️  {len(coords) - n_valid} samples have issues but were filtered")
    
    print("\n")


def main():
    parser = argparse.ArgumentParser(description='Diagnose data quality')
    parser.add_argument('data_path', type=str, help='Path to .npz file')
    args = parser.parse_args()
    
    diagnose_data(args.data_path)


if __name__ == '__main__':
    main()

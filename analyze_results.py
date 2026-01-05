"""
Comprehensive analysis and visualization script for RW-CD results
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.spatial.distance import pdist, squareform
import argparse
import os

# Set style
plt.style.use('seaborn-v0_8-paper')
sns.set_palette("husl")


def load_data(generated_path, reference_path=None):
    """Load generated and reference data."""
    print(f"Loading generated samples from {generated_path}")
    generated_data = np.load(generated_path)
    generated = generated_data['coordinates']
    
    # Check for NaN values
    nan_mask_gen = np.isnan(generated).any(axis=(1, 2))
    if nan_mask_gen.any():
        n_nan = nan_mask_gen.sum()
        print(f"Warning: Found {n_nan} samples with NaN values in generated data, removing them...")
        generated = generated[~nan_mask_gen]
    
    # Check for inf values
    inf_mask_gen = np.isinf(generated).any(axis=(1, 2))
    if inf_mask_gen.any():
        n_inf = inf_mask_gen.sum()
        print(f"Warning: Found {n_inf} samples with Inf values in generated data, removing them...")
        generated = generated[~inf_mask_gen]
    
    if reference_path and os.path.exists(reference_path):
        print(f"Loading reference data from {reference_path}")
        reference_data = np.load(reference_path)
        reference = reference_data['coordinates']
        
        # Check for NaN values in reference
        nan_mask_ref = np.isnan(reference).any(axis=(1, 2))
        if nan_mask_ref.any():
            n_nan = nan_mask_ref.sum()
            print(f"Warning: Found {n_nan} samples with NaN values in reference data, removing them...")
            reference = reference[~nan_mask_ref]
        
        # Check for inf values in reference
        inf_mask_ref = np.isinf(reference).any(axis=(1, 2))
        if inf_mask_ref.any():
            n_inf = inf_mask_ref.sum()
            print(f"Warning: Found {n_inf} samples with Inf values in reference data, removing them...")
            reference = reference[~inf_mask_ref]
    else:
        print("No reference data provided")
        reference = None
    
    print(f"Valid generated samples: {len(generated)}")
    if reference is not None:
        print(f"Valid reference samples: {len(reference)}")
    
    return generated, reference


def compute_radius_of_gyration(coords):
    """Compute radius of gyration for each conformation."""
    # coords: (n_samples, n_nodes, 3)
    center_of_mass = coords.mean(axis=1, keepdims=True)
    rg_squared = np.mean(np.sum((coords - center_of_mass)**2, axis=2), axis=1)
    rg = np.sqrt(rg_squared)
    return rg


def compute_end_to_end_distance(coords):
    """Compute end-to-end distance for linear polymers."""
    # Distance between first and last node
    ree = np.linalg.norm(coords[:, -1, :] - coords[:, 0, :], axis=1)
    return ree


def compute_bond_lengths(coords):
    """Compute all bond lengths."""
    # coords: (n_samples, n_nodes, 3)
    n_samples, n_nodes, _ = coords.shape
    bond_vectors = coords[:, 1:, :] - coords[:, :-1, :]
    bond_lengths = np.linalg.norm(bond_vectors, axis=2)
    return bond_lengths.flatten()


def compute_bond_angles(coords):
    """Compute all bond angles."""
    # coords: (n_samples, n_nodes, 3)
    n_samples, n_nodes, _ = coords.shape
    
    # Vectors between consecutive nodes
    v1 = coords[:, 1:-1, :] - coords[:, :-2, :]
    v2 = coords[:, 2:, :] - coords[:, 1:-1, :]
    
    # Normalize
    v1_norm = v1 / (np.linalg.norm(v1, axis=2, keepdims=True) + 1e-8)
    v2_norm = v2 / (np.linalg.norm(v2, axis=2, keepdims=True) + 1e-8)
    
    # Compute angles
    cos_angles = np.sum(v1_norm * v2_norm, axis=2)
    cos_angles = np.clip(cos_angles, -1, 1)
    angles = np.arccos(cos_angles) * 180 / np.pi
    
    return angles.flatten()


def compute_intrachain_distances(coords, max_separation=None):
    """Compute mean intrachain distance vs contour separation."""
    n_samples, n_nodes, _ = coords.shape
    
    if max_separation is None:
        max_separation = n_nodes // 2
    
    separations = []
    distances = []
    
    for s in range(1, max_separation + 1):
        for i in range(n_nodes - s):
            j = i + s
            dist = np.linalg.norm(coords[:, j, :] - coords[:, i, :], axis=1)
            distances.extend(dist)
            separations.extend([s] * len(dist))
    
    separations = np.array(separations)
    distances = np.array(distances)
    
    # Compute mean and std for each separation
    unique_seps = np.arange(1, max_separation + 1)
    mean_dists = []
    std_dists = []
    
    for s in unique_seps:
        mask = separations == s
        mean_dists.append(distances[mask].mean())
        std_dists.append(distances[mask].std())
    
    return unique_seps, np.array(mean_dists), np.array(std_dists)


def plot_distribution_comparison(generated_values, reference_values, 
                                 xlabel, title, save_path):
    """Plot histogram comparison with KS test."""
    # Remove any remaining NaN/Inf values
    generated_values = generated_values[np.isfinite(generated_values)]
    if reference_values is not None:
        reference_values = reference_values[np.isfinite(reference_values)]
    
    # Check if we have valid data
    if len(generated_values) == 0:
        print(f"Warning: No valid data for {title}, skipping plot")
        return
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Plot histograms
    ax.hist(generated_values, bins=50, alpha=0.6, label='Generated', 
            density=True, color='#3498db')
    
    if reference_values is not None:
        ax.hist(reference_values, bins=50, alpha=0.6, label='Reference', 
                density=True, color='#e74c3c')
        
        # KS test
        ks_stat, p_value = stats.ks_2samp(generated_values, reference_values)
        
        # Add statistics text
        stats_text = f'Generated: μ={generated_values.mean():.3f}, σ={generated_values.std():.3f}\n'
        stats_text += f'Reference: μ={reference_values.mean():.3f}, σ={reference_values.std():.3f}\n'
        stats_text += f'KS statistic: {ks_stat:.4f} (p={p_value:.4f})'
        
        ax.text(0.95, 0.95, stats_text, transform=ax.transAxes,
                verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                fontsize=9)
    else:
        stats_text = f'μ={generated_values.mean():.3f}, σ={generated_values.std():.3f}'
        ax.text(0.95, 0.95, stats_text, transform=ax.transAxes,
                verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                fontsize=10)
    
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel('Probability Density', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def plot_3d_conformations(coords, n_samples=5, save_path='conformations_3d.png'):
    """Plot 3D visualization of sample conformations."""
    # Check if we have valid data
    if len(coords) == 0:
        print(f"Warning: No valid data for 3D conformations, skipping plot")
        return
    
    n_samples = min(n_samples, len(coords))
    
    fig = plt.figure(figsize=(15, 3))
    
    for i in range(n_samples):
        ax = fig.add_subplot(1, n_samples, i+1, projection='3d')
        
        # Plot polymer chain
        x, y, z = coords[i, :, 0], coords[i, :, 1], coords[i, :, 2]
        
        # Plot bonds
        ax.plot(x, y, z, 'o-', color='#3498db', linewidth=2, 
                markersize=4, alpha=0.7)
        
        # Highlight start and end
        ax.scatter(x[0], y[0], z[0], c='green', s=100, marker='o', 
                  label='Start', edgecolors='black', linewidths=1)
        ax.scatter(x[-1], y[-1], z[-1], c='red', s=100, marker='s', 
                  label='End', edgecolors='black', linewidths=1)
        
        ax.set_xlabel('X (nm)', fontsize=9)
        ax.set_ylabel('Y (nm)', fontsize=9)
        ax.set_zlabel('Z (nm)', fontsize=9)
        ax.set_title(f'Sample {i+1}', fontsize=11, fontweight='bold')
        
        if i == 0:
            ax.legend(fontsize=8)
        
        # Equal aspect ratio
        max_range = np.array([x.max()-x.min(), y.max()-y.min(), 
                             z.max()-z.min()]).max() / 2.0
        mid_x = (x.max()+x.min()) * 0.5
        mid_y = (y.max()+y.min()) * 0.5
        mid_z = (z.max()+z.min()) * 0.5
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def plot_intrachain_scaling(generated_coords, reference_coords, save_path):
    """Plot intrachain distance scaling."""
    # Check if we have valid data
    if len(generated_coords) == 0:
        print(f"Warning: No valid data for intrachain scaling, skipping plot")
        return
    
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Generated
    seps_gen, dists_gen, stds_gen = compute_intrachain_distances(generated_coords)
    ax.plot(seps_gen, dists_gen, 'o-', label='Generated', 
            color='#3498db', linewidth=2, markersize=6)
    ax.fill_between(seps_gen, dists_gen - stds_gen, dists_gen + stds_gen, 
                     alpha=0.2, color='#3498db')
    
    # Reference
    if reference_coords is not None:
        seps_ref, dists_ref, stds_ref = compute_intrachain_distances(reference_coords)
        ax.plot(seps_ref, dists_ref, 's-', label='Reference', 
                color='#e74c3c', linewidth=2, markersize=6)
        ax.fill_between(seps_ref, dists_ref - stds_ref, dists_ref + stds_ref, 
                         alpha=0.2, color='#e74c3c')
    
    # Power law fit for generated
    log_seps = np.log(seps_gen[seps_gen > 0])
    log_dists = np.log(dists_gen[seps_gen > 0])
    slope, intercept = np.polyfit(log_seps, log_dists, 1)
    
    # Plot fit
    fit_line = np.exp(intercept) * seps_gen ** slope
    ax.plot(seps_gen, fit_line, '--', color='gray', linewidth=2, 
            label=f'Power law: ν={slope:.3f}')
    
    ax.set_xlabel('Contour Separation (nodes)', fontsize=12)
    ax.set_ylabel('Mean Distance (nm)', fontsize=12)
    ax.set_title('Intrachain Distance Scaling', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xscale('log')
    ax.set_yscale('log')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


def plot_summary_figure(generated_coords, reference_coords, output_dir):
    """Create a comprehensive summary figure."""
    # Check if we have valid data
    if len(generated_coords) == 0:
        print("Warning: No valid generated samples for summary figure, skipping...")
        return
    
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # 1. Radius of gyration
    ax1 = fig.add_subplot(gs[0, 0])
    rg_gen = compute_radius_of_gyration(generated_coords)
    ax1.hist(rg_gen, bins=50, alpha=0.7, color='#3498db', edgecolor='black')
    if reference_coords is not None:
        rg_ref = compute_radius_of_gyration(reference_coords)
        ax1.hist(rg_ref, bins=50, alpha=0.5, color='#e74c3c', edgecolor='black')
    ax1.set_xlabel('Radius of Gyration (nm)', fontsize=10)
    ax1.set_ylabel('Count', fontsize=10)
    ax1.set_title('(A) Radius of Gyration', fontsize=11, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # 2. End-to-end distance
    ax2 = fig.add_subplot(gs[0, 1])
    ree_gen = compute_end_to_end_distance(generated_coords)
    ax2.hist(ree_gen, bins=50, alpha=0.7, color='#3498db', edgecolor='black', 
             label='Generated')
    if reference_coords is not None:
        ree_ref = compute_end_to_end_distance(reference_coords)
        ax2.hist(ree_ref, bins=50, alpha=0.5, color='#e74c3c', edgecolor='black',
                label='Reference')
    ax2.set_xlabel('End-to-End Distance (nm)', fontsize=10)
    ax2.set_ylabel('Count', fontsize=10)
    ax2.set_title('(B) End-to-End Distance', fontsize=11, fontweight='bold')
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    
    # 3. Bond lengths
    ax3 = fig.add_subplot(gs[0, 2])
    bonds_gen = compute_bond_lengths(generated_coords)
    ax3.hist(bonds_gen, bins=50, alpha=0.7, color='#3498db', edgecolor='black')
    if reference_coords is not None:
        bonds_ref = compute_bond_lengths(reference_coords)
        ax3.hist(bonds_ref, bins=50, alpha=0.5, color='#e74c3c', edgecolor='black')
    ax3.axvline(0.28, color='green', linestyle='--', linewidth=2, label='Target')
    ax3.set_xlabel('Bond Length (nm)', fontsize=10)
    ax3.set_ylabel('Count', fontsize=10)
    ax3.set_title('(C) Bond Lengths', fontsize=11, fontweight='bold')
    ax3.legend(fontsize=9)
    ax3.grid(True, alpha=0.3)
    
    # 4. Bond angles
    ax4 = fig.add_subplot(gs[1, 0])
    angles_gen = compute_bond_angles(generated_coords)
    ax4.hist(angles_gen, bins=50, alpha=0.7, color='#3498db', edgecolor='black')
    if reference_coords is not None:
        angles_ref = compute_bond_angles(reference_coords)
        ax4.hist(angles_ref, bins=50, alpha=0.5, color='#e74c3c', edgecolor='black')
    ax4.set_xlabel('Bond Angle (degrees)', fontsize=10)
    ax4.set_ylabel('Count', fontsize=10)
    ax4.set_title('(D) Bond Angles', fontsize=11, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    
    # 5. Intrachain scaling
    ax5 = fig.add_subplot(gs[1, 1])
    seps_gen, dists_gen, _ = compute_intrachain_distances(generated_coords, max_separation=20)
    ax5.plot(seps_gen, dists_gen, 'o-', color='#3498db', linewidth=2, label='Generated')
    if reference_coords is not None:
        seps_ref, dists_ref, _ = compute_intrachain_distances(reference_coords, max_separation=20)
        ax5.plot(seps_ref, dists_ref, 's-', color='#e74c3c', linewidth=2, label='Reference')
    ax5.set_xlabel('Contour Separation', fontsize=10)
    ax5.set_ylabel('Mean Distance (nm)', fontsize=10)
    ax5.set_title('(E) Intrachain Scaling', fontsize=11, fontweight='bold')
    ax5.legend(fontsize=9)
    ax5.grid(True, alpha=0.3)
    ax5.set_xscale('log')
    ax5.set_yscale('log')
    
    # 6. 3D conformation example
    ax6 = fig.add_subplot(gs[1, 2], projection='3d')
    sample_idx = 0
    x, y, z = generated_coords[sample_idx, :, 0], generated_coords[sample_idx, :, 1], generated_coords[sample_idx, :, 2]
    ax6.plot(x, y, z, 'o-', color='#3498db', linewidth=2, markersize=3)
    ax6.scatter(x[0], y[0], z[0], c='green', s=50, marker='o')
    ax6.scatter(x[-1], y[-1], z[-1], c='red', s=50, marker='s')
    ax6.set_xlabel('X (nm)', fontsize=9)
    ax6.set_ylabel('Y (nm)', fontsize=9)
    ax6.set_zlabel('Z (nm)', fontsize=9)
    ax6.set_title('(F) Example Conformation', fontsize=11, fontweight='bold')
    
    # 7-9. Statistics table
    ax7 = fig.add_subplot(gs[2, :])
    ax7.axis('off')
    
    # Compute statistics
    stats_data = []
    stats_data.append(['Metric', 'Generated (mean ± std)', 'Reference (mean ± std)', 'KS p-value'])
    stats_data.append(['─' * 20, '─' * 25, '─' * 25, '─' * 12])
    
    # Rg
    rg_gen_mean, rg_gen_std = rg_gen.mean(), rg_gen.std()
    if reference_coords is not None:
        rg_ref_mean, rg_ref_std = rg_ref.mean(), rg_ref.std()
        _, p_rg = stats.ks_2samp(rg_gen, rg_ref)
        stats_data.append(['Rg (nm)', f'{rg_gen_mean:.3f} ± {rg_gen_std:.3f}', 
                          f'{rg_ref_mean:.3f} ± {rg_ref_std:.3f}', f'{p_rg:.4f}'])
    else:
        stats_data.append(['Rg (nm)', f'{rg_gen_mean:.3f} ± {rg_gen_std:.3f}', 'N/A', 'N/A'])
    
    # Ree
    ree_gen_mean, ree_gen_std = ree_gen.mean(), ree_gen.std()
    if reference_coords is not None:
        ree_ref_mean, ree_ref_std = ree_ref.mean(), ree_ref.std()
        _, p_ree = stats.ks_2samp(ree_gen, ree_ref)
        stats_data.append(['Ree (nm)', f'{ree_gen_mean:.3f} ± {ree_gen_std:.3f}', 
                          f'{ree_ref_mean:.3f} ± {ree_ref_std:.3f}', f'{p_ree:.4f}'])
    else:
        stats_data.append(['Ree (nm)', f'{ree_gen_mean:.3f} ± {ree_gen_std:.3f}', 'N/A', 'N/A'])
    
    # Bond length
    bond_gen_mean, bond_gen_std = bonds_gen.mean(), bonds_gen.std()
    if reference_coords is not None:
        bond_ref_mean, bond_ref_std = bonds_ref.mean(), bonds_ref.std()
        _, p_bond = stats.ks_2samp(bonds_gen, bonds_ref)
        stats_data.append(['Bond length (nm)', f'{bond_gen_mean:.3f} ± {bond_gen_std:.3f}', 
                          f'{bond_ref_mean:.3f} ± {bond_ref_std:.3f}', f'{p_bond:.4f}'])
    else:
        stats_data.append(['Bond length (nm)', f'{bond_gen_mean:.3f} ± {bond_gen_std:.3f}', 'N/A', 'N/A'])
    
    # Bond angle
    angle_gen_mean, angle_gen_std = angles_gen.mean(), angles_gen.std()
    if reference_coords is not None:
        angle_ref_mean, angle_ref_std = angles_ref.mean(), angles_ref.std()
        _, p_angle = stats.ks_2samp(angles_gen, angles_ref)
        stats_data.append(['Bond angle (°)', f'{angle_gen_mean:.1f} ± {angle_gen_std:.1f}', 
                          f'{angle_ref_mean:.1f} ± {angle_ref_std:.1f}', f'{p_angle:.4f}'])
    else:
        stats_data.append(['Bond angle (°)', f'{angle_gen_mean:.1f} ± {angle_gen_std:.1f}', 'N/A', 'N/A'])
    
    # Create table
    table = ax7.table(cellText=stats_data, cellLoc='left', loc='center',
                     colWidths=[0.25, 0.25, 0.25, 0.15])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # Style header
    for i in range(4):
        table[(0, i)].set_facecolor('#3498db')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    ax7.set_title('(G) Statistical Summary', fontsize=11, fontweight='bold', 
                 loc='left', pad=20)
    
    plt.savefig(os.path.join(output_dir, 'summary_figure.png'), 
                dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {os.path.join(output_dir, 'summary_figure.png')}")


def main():
    parser = argparse.ArgumentParser(description='Analyze RW-CD results')
    parser.add_argument('--generated', type=str, required=True,
                       help='Path to generated samples (.npz)')
    parser.add_argument('--reference', type=str, default=None,
                       help='Path to reference data (.npz)')
    parser.add_argument('--output_dir', type=str, default='analysis_results',
                       help='Output directory for plots')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load data
    generated, reference = load_data(args.generated, args.reference)
    
    print(f"\nGenerated samples: {generated.shape}")
    if reference is not None:
        print(f"Reference samples: {reference.shape}")
    
    # Check if we have any valid data
    if len(generated) == 0:
        print("\n" + "="*60)
        print("ERROR: No valid samples found!")
        print("="*60)
        print("\nAll generated samples contain NaN or Inf values.")
        print("\nPlease:")
        print("  1. Run diagnose_data.py to check data quality")
        print("  2. Regenerate samples without physics guidance")
        print("  3. Or use lower guidance scale (--guidance_scale 0.1)")
        print("\nExiting...\n")
        return
    
    # Compute metrics
    print("\n" + "="*60)
    print("Computing metrics...")
    print("="*60)
    
    rg_gen = compute_radius_of_gyration(generated)
    ree_gen = compute_end_to_end_distance(generated)
    bonds_gen = compute_bond_lengths(generated)
    angles_gen = compute_bond_angles(generated)
    
    if reference is not None:
        rg_ref = compute_radius_of_gyration(reference)
        ree_ref = compute_end_to_end_distance(reference)
        bonds_ref = compute_bond_lengths(reference)
        angles_ref = compute_bond_angles(reference)
    else:
        rg_ref = ree_ref = bonds_ref = angles_ref = None
    
    # Generate plots
    print("\n" + "="*60)
    print("Generating plots...")
    print("="*60)
    
    # Individual distribution plots
    plot_distribution_comparison(
        rg_gen, rg_ref,
        'Radius of Gyration (nm)',
        'Radius of Gyration Distribution',
        os.path.join(args.output_dir, 'rg_distribution.png')
    )
    
    plot_distribution_comparison(
        ree_gen, ree_ref,
        'End-to-End Distance (nm)',
        'End-to-End Distance Distribution',
        os.path.join(args.output_dir, 'ree_distribution.png')
    )
    
    plot_distribution_comparison(
        bonds_gen, bonds_ref,
        'Bond Length (nm)',
        'Bond Length Distribution',
        os.path.join(args.output_dir, 'bond_distribution.png')
    )
    
    plot_distribution_comparison(
        angles_gen, angles_ref,
        'Bond Angle (degrees)',
        'Bond Angle Distribution',
        os.path.join(args.output_dir, 'angle_distribution.png')
    )
    
    # 3D conformations
    plot_3d_conformations(
        generated, n_samples=5,
        save_path=os.path.join(args.output_dir, 'conformations_3d.png')
    )
    
    # Intrachain scaling
    plot_intrachain_scaling(
        generated, reference,
        os.path.join(args.output_dir, 'intrachain_scaling.png')
    )
    
    # Summary figure
    plot_summary_figure(generated, reference, args.output_dir)
    
    print("\n" + "="*60)
    print("Analysis complete!")
    print(f"Results saved to: {args.output_dir}")
    print("="*60)


if __name__ == '__main__':
    main()

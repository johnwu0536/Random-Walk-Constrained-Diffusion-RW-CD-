"""
Evaluation metrics for polymer conformations
"""

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import ks_2samp


def compute_radius_of_gyration(coords):
    """
    Compute radius of gyration for polymer conformations.
    
    Args:
        coords: (n_samples, n_nodes, 3) coordinates
    Returns:
        rg: (n_samples,) radius of gyration
    """
    # Center coordinates
    coords_centered = coords - coords.mean(axis=1, keepdim=True)
    
    # Rg = sqrt(mean(||r_i||^2))
    rg = np.sqrt(np.mean(np.sum(coords_centered ** 2, axis=2), axis=1))
    
    return rg


def compute_end_to_end_distance(coords):
    """
    Compute end-to-end distance for linear polymers.
    
    Args:
        coords: (n_samples, n_nodes, 3) coordinates
    Returns:
        ete: (n_samples,) end-to-end distance
    """
    ete = np.linalg.norm(coords[:, -1] - coords[:, 0], axis=1)
    return ete


def compute_bond_lengths(coords, edge_index):
    """
    Compute bond lengths.
    
    Args:
        coords: (n_samples, n_nodes, 3) coordinates
        edge_index: (2, n_edges) edge connectivity
    Returns:
        bond_lengths: (n_samples, n_edges) bond lengths
    """
    src, dst = edge_index
    bond_vectors = coords[:, src] - coords[:, dst]
    bond_lengths = np.linalg.norm(bond_vectors, axis=2)
    return bond_lengths


def compute_bond_angles(coords, edge_index):
    """
    Compute bond angles.
    
    Args:
        coords: (n_samples, n_nodes, 3) coordinates
        edge_index: (2, n_edges) edge connectivity
    Returns:
        angles: list of angles in degrees
    """
    n_samples, n_nodes, _ = coords.shape
    src, dst = edge_index
    
    angles = []
    
    # Find consecutive edges
    for node in range(n_nodes):
        # Find neighbors
        neighbors = []
        for i in range(len(src)):
            if src[i] == node:
                neighbors.append(dst[i])
            elif dst[i] == node:
                neighbors.append(src[i])
        
        if len(neighbors) >= 2:
            # Compute angle between first two neighbors
            for sample in range(n_samples):
                v1 = coords[sample, neighbors[0]] - coords[sample, node]
                v2 = coords[sample, neighbors[1]] - coords[sample, node]
                
                # Normalize
                v1 = v1 / np.linalg.norm(v1)
                v2 = v2 / np.linalg.norm(v2)
                
                # Angle
                cos_angle = np.dot(v1, v2)
                angle = np.arccos(np.clip(cos_angle, -1, 1))
                angles.append(np.degrees(angle))
    
    return np.array(angles)


def compute_structure_factor(coords, q_values):
    """
    Compute structure factor S(q).
    
    Args:
        coords: (n_samples, n_nodes, 3) coordinates
        q_values: array of q values (nm^-1)
    Returns:
        S_q: (len(q_values),) structure factor
    """
    n_samples, n_nodes, _ = coords.shape
    S_q = np.zeros(len(q_values))
    
    for sample in range(n_samples):
        for i, q in enumerate(q_values):
            # Compute pairwise distances
            distances = cdist(coords[sample], coords[sample])
            
            # S(q) = (1/N) * sum_ij sin(q*r_ij) / (q*r_ij)
            with np.errstate(divide='ignore', invalid='ignore'):
                sinc = np.sin(q * distances) / (q * distances)
                sinc[np.isnan(sinc)] = 1.0  # sin(0)/0 = 1
            
            S_q[i] += sinc.sum() / n_nodes
    
    S_q /= n_samples
    
    return S_q


def compute_intrachain_distance_scaling(coords, max_separation=None):
    """
    Compute intrachain distance scaling <R(s)> vs contour separation s.
    
    Args:
        coords: (n_samples, n_nodes, 3) coordinates
        max_separation: maximum contour separation to compute
    Returns:
        separations: array of contour separations
        mean_distances: array of mean distances
    """
    n_samples, n_nodes, _ = coords.shape
    
    if max_separation is None:
        max_separation = n_nodes // 2
    
    separations = np.arange(1, max_separation + 1)
    mean_distances = np.zeros(len(separations))
    
    for s_idx, s in enumerate(separations):
        distances = []
        for sample in range(n_samples):
            for i in range(n_nodes - s):
                dist = np.linalg.norm(coords[sample, i + s] - coords[sample, i])
                distances.append(dist)
        mean_distances[s_idx] = np.mean(distances)
    
    return separations, mean_distances


def check_excluded_volume_violations(coords, threshold=0.30):
    """
    Check for excluded volume violations.
    
    Args:
        coords: (n_samples, n_nodes, 3) coordinates
        threshold: minimum distance threshold (nm)
    Returns:
        violation_fraction: fraction of samples with violations
        mean_violations_per_sample: mean number of violations per sample
    """
    n_samples, n_nodes, _ = coords.shape
    
    violations = []
    samples_with_violations = 0
    
    for sample in range(n_samples):
        # Compute pairwise distances
        distances = cdist(coords[sample], coords[sample])
        
        # Mask out bonded pairs (|i-j| <= 2)
        mask = np.ones((n_nodes, n_nodes), dtype=bool)
        for i in range(n_nodes):
            for j in range(max(0, i - 2), min(n_nodes, i + 3)):
                mask[i, j] = False
        
        # Count violations
        violation_count = np.sum((distances < threshold) & mask)
        violations.append(violation_count)
        
        if violation_count > 0:
            samples_with_violations += 1
    
    violation_fraction = samples_with_violations / n_samples
    mean_violations = np.mean(violations)
    
    return violation_fraction, mean_violations


def compare_distributions(generated_coords, reference_coords):
    """
    Compare generated and reference distributions using various metrics.
    
    Args:
        generated_coords: (n_gen, n_nodes, 3) generated coordinates
        reference_coords: (n_ref, n_nodes, 3) reference coordinates
    Returns:
        metrics: dict of comparison metrics
    """
    metrics = {}
    
    # Radius of gyration
    rg_gen = compute_radius_of_gyration(generated_coords)
    rg_ref = compute_radius_of_gyration(reference_coords)
    ks_stat, ks_pval = ks_2samp(rg_gen, rg_ref)
    
    metrics['rg_mean_gen'] = np.mean(rg_gen)
    metrics['rg_std_gen'] = np.std(rg_gen)
    metrics['rg_mean_ref'] = np.mean(rg_ref)
    metrics['rg_std_ref'] = np.std(rg_ref)
    metrics['rg_ks_statistic'] = ks_stat
    metrics['rg_ks_pvalue'] = ks_pval
    
    # End-to-end distance (for linear)
    ete_gen = compute_end_to_end_distance(generated_coords)
    ete_ref = compute_end_to_end_distance(reference_coords)
    ks_stat, ks_pval = ks_2samp(ete_gen, ete_ref)
    
    metrics['ete_mean_gen'] = np.mean(ete_gen)
    metrics['ete_std_gen'] = np.std(ete_gen)
    metrics['ete_mean_ref'] = np.mean(ete_ref)
    metrics['ete_std_ref'] = np.std(ete_ref)
    metrics['ete_ks_statistic'] = ks_stat
    metrics['ete_ks_pvalue'] = ks_pval
    
    return metrics


def print_evaluation_report(metrics):
    """Print evaluation report."""
    print("\n" + "="*60)
    print("EVALUATION REPORT")
    print("="*60)
    
    print("\nRadius of Gyration:")
    print(f"  Generated: {metrics['rg_mean_gen']:.4f} ± {metrics['rg_std_gen']:.4f} nm")
    print(f"  Reference: {metrics['rg_mean_ref']:.4f} ± {metrics['rg_std_ref']:.4f} nm")
    print(f"  KS statistic: {metrics['rg_ks_statistic']:.4f}")
    print(f"  KS p-value: {metrics['rg_ks_pvalue']:.4e}")
    
    print("\nEnd-to-End Distance:")
    print(f"  Generated: {metrics['ete_mean_gen']:.4f} ± {metrics['ete_std_gen']:.4f} nm")
    print(f"  Reference: {metrics['ete_mean_ref']:.4f} ± {metrics['ete_std_ref']:.4f} nm")
    print(f"  KS statistic: {metrics['ete_ks_statistic']:.4f}")
    print(f"  KS p-value: {metrics['ete_ks_pvalue']:.4e}")
    
    print("\n" + "="*60)

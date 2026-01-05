"""
RW-CD Utilities
"""

from .dataset import PolymerDataset, create_dataloader, create_synthetic_data
from .evaluation import (
    compute_radius_of_gyration,
    compute_end_to_end_distance,
    compute_bond_lengths,
    compute_bond_angles,
    compute_structure_factor,
    compute_intrachain_distance_scaling,
    check_excluded_volume_violations,
    compare_distributions,
    print_evaluation_report
)

__all__ = [
    'PolymerDataset',
    'create_dataloader',
    'create_synthetic_data',
    'compute_radius_of_gyration',
    'compute_end_to_end_distance',
    'compute_bond_lengths',
    'compute_bond_angles',
    'compute_structure_factor',
    'compute_intrachain_distance_scaling',
    'check_excluded_volume_violations',
    'compare_distributions',
    'print_evaluation_report'
]

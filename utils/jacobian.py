"""
Jacobian determinant computation for deformation fields.

Used to measure:
  - Percentage of folding (negative Jacobian determinant) pixels
  - Overall regularity of the deformation
"""

import torch
import numpy as np


def jacobian_determinant_2d(flow):
    """
    Compute the Jacobian determinant of a 2D displacement field.

    The deformation is phi = id + flow, so the Jacobian of phi is:
        J = [[1 + du_y/dy, du_y/dx],
             [du_x/dy, 1 + du_x/dx]]

    det(J) = (1 + du_y/dy)(1 + du_x/dx) - (du_y/dx)(du_x/dy)

    Args:
        flow: (B, 2, H, W) displacement field where flow[:,0] = dy, flow[:,1] = dx

    Returns:
        det_J: (B, 1, H-2, W-2) Jacobian determinant (interior pixels only)
    """
    # Central differences
    # du_y/dy and du_y/dx
    du_y_dy = (flow[:, 0:1, 2:, 1:-1] - flow[:, 0:1, :-2, 1:-1]) / 2.0
    du_y_dx = (flow[:, 0:1, 1:-1, 2:] - flow[:, 0:1, 1:-1, :-2]) / 2.0

    # du_x/dy and du_x/dx
    du_x_dy = (flow[:, 1:2, 2:, 1:-1] - flow[:, 1:2, :-2, 1:-1]) / 2.0
    du_x_dx = (flow[:, 1:2, 1:-1, 2:] - flow[:, 1:2, 1:-1, :-2]) / 2.0

    det_J = (1 + du_y_dy) * (1 + du_x_dx) - du_y_dx * du_x_dy

    return det_J


def percent_negative_jacobian(flow):
    """
    Compute the percentage of pixels with negative Jacobian determinant.

    A negative Jacobian means the deformation is folding (non-diffeomorphic).

    Args:
        flow: (B, 2, H, W) displacement field

    Returns:
        float: percentage of negative Jacobian pixels [0, 100]
    """
    det_J = jacobian_determinant_2d(flow)
    negative = (det_J < 0).float()
    return float(negative.mean().item() * 100.0)


def jacobian_stats(flow):
    """
    Compute statistics of the Jacobian determinant.

    Args:
        flow: (B, 2, H, W) displacement field

    Returns:
        dict with 'mean', 'std', 'min', 'max', 'pct_negative'
    """
    det_J = jacobian_determinant_2d(flow)
    det_np = det_J.detach().cpu().numpy()

    return {
        'mean': float(np.mean(det_np)),
        'std': float(np.std(det_np)),
        'min': float(np.min(det_np)),
        'max': float(np.max(det_np)),
        'pct_negative': float((det_np < 0).mean() * 100.0),
    }

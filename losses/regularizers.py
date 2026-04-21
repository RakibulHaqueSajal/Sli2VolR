"""
Regularization losses for deformation fields.

Includes:
  - Diffusion regularizer (penalizes spatial gradients of the displacement field)
  - Bending energy regularizer (penalizes second-order spatial derivatives)

These are used for TransMorph (not needed for GradICON which uses
gradient inverse consistency instead).
"""

import torch


def diffusion_regularizer(flow):
    """
    Diffusion regularizer: penalizes the L2 norm of spatial gradients.

    L_diffusion = mean(||nabla u||^2) where u is the displacement field.

    Args:
        flow: (B, 2, H, W) displacement field

    Returns:
        scalar loss
    """
    dy = flow[:, :, 1:, :] - flow[:, :, :-1, :]
    dx = flow[:, :, :, 1:] - flow[:, :, :, :-1]

    return (dy ** 2).mean() + (dx ** 2).mean()


def bending_energy_regularizer(flow):
    """
    Bending energy regularizer: penalizes second-order spatial derivatives.

    Smoother than diffusion -- allows affine-like deformations but penalizes
    high-frequency distortions.

    L_bending = mean(||d^2u/dy^2||^2 + ||d^2u/dx^2||^2 + 2*||d^2u/dydx||^2)

    Args:
        flow: (B, 2, H, W) displacement field

    Returns:
        scalar loss
    """
    # Second derivatives
    d2y = flow[:, :, 2:, :] - 2 * flow[:, :, 1:-1, :] + flow[:, :, :-2, :]
    d2x = flow[:, :, :, 2:] - 2 * flow[:, :, :, 1:-1] + flow[:, :, :, :-2]

    # Mixed derivative
    dy = flow[:, :, 1:, :] - flow[:, :, :-1, :]
    dydx = dy[:, :, :, 1:] - dy[:, :, :, :-1]

    return (d2y ** 2).mean() + (d2x ** 2).mean() + 2.0 * (dydx ** 2).mean()

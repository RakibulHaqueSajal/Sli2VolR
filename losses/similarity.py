"""
Image similarity losses for registration.

Includes:
  - MSE (Mean Squared Error)
  - Smooth L1 (Huber loss) -- used by original Sli2Vol
  - NCC (Normalized Cross-Correlation)
  - LNCC (Local Normalized Cross-Correlation) -- used by GradICON / MORPH-LER
"""

import torch
import torch.nn.functional as F


def mse_loss(pred, target):
    """Mean squared error."""
    return F.mse_loss(pred, target)


def smooth_l1_loss(pred, target):
    """Smooth L1 / Huber loss (original Sli2Vol training loss)."""
    return F.smooth_l1_loss(pred, target)


def ncc_loss(pred, target, eps=1e-5):
    """
    Global normalized cross-correlation loss.

    NCC = 1 means perfect correlation, so loss = 1 - NCC.

    Args:
        pred:   (B, C, H, W)
        target: (B, C, H, W)
        eps: small constant for numerical stability

    Returns:
        scalar loss (1 - NCC), averaged over batch
    """
    B = pred.shape[0]
    pred_flat = pred.reshape(B, -1)
    target_flat = target.reshape(B, -1)

    pred_mean = pred_flat.mean(dim=1, keepdim=True)
    target_mean = target_flat.mean(dim=1, keepdim=True)

    pred_centered = pred_flat - pred_mean
    target_centered = target_flat - target_mean

    numerator = (pred_centered * target_centered).sum(dim=1)
    denominator = torch.sqrt(
        (pred_centered ** 2).sum(dim=1) * (target_centered ** 2).sum(dim=1) + eps
    )

    ncc = numerator / denominator
    return (1.0 - ncc).mean()


def lncc_loss(pred, target, win_size=9, eps=1e-5):
    """
    Local normalized cross-correlation loss.

    Computes NCC within local windows and averages over the image.
    This is the standard similarity metric for GradICON and MORPH-LER.

    Args:
        pred:     (B, C, H, W)
        target:   (B, C, H, W)
        win_size: size of local window (odd integer)
        eps: small constant for numerical stability

    Returns:
        scalar loss (1 - mean_local_NCC)
    """
    ndims = 2
    win = [win_size] * ndims

    # Sum filter
    pad_size = win_size // 2
    sum_filt = torch.ones(1, 1, *win, device=pred.device, dtype=pred.dtype)
    win_volume = float(win_size ** ndims)

    # Process each channel independently
    total_loss = 0.0
    C = pred.shape[1]
    for c in range(C):
        I = pred[:, c:c + 1]
        J = target[:, c:c + 1]

        # Local sums via convolution
        I_sum = F.conv2d(I, sum_filt, padding=pad_size)
        J_sum = F.conv2d(J, sum_filt, padding=pad_size)
        I2_sum = F.conv2d(I * I, sum_filt, padding=pad_size)
        J2_sum = F.conv2d(J * J, sum_filt, padding=pad_size)
        IJ_sum = F.conv2d(I * J, sum_filt, padding=pad_size)

        # Local means
        I_mean = I_sum / win_volume
        J_mean = J_sum / win_volume

        # Local cross-correlation
        cross = IJ_sum - I_mean * J_sum - J_mean * I_sum + I_mean * J_mean * win_volume
        I_var = I2_sum - 2 * I_mean * I_sum + I_mean * I_mean * win_volume
        J_var = J2_sum - 2 * J_mean * J_sum + J_mean * J_mean * win_volume

        cc = cross * cross / (I_var * J_var + eps)
        total_loss += (1.0 - cc.mean())

    return total_loss / C

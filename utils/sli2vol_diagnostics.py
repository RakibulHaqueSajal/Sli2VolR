"""
Training-time diagnostics for the original Sli2Vol correlation backend.

Three failure modes we want to distinguish:

  1. BLUR COLLAPSE
     - softmax is nearly uniform across the (2R+1)^2 displacement window
     - warped output is noticeably smoother than the target
     - training loss can still drop (averaging many source pixels hides mismatch)
     - Dice at eval time is bad because masks get smeared, not matched
     Signature: entropy_norm > 0.8   AND   sharpness_ratio < 0.5

  2. NOISY CORRESPONDENCES
     - entropy stays moderately high, peakiness moderate
     - predictions jitter between runs / epochs
     Signature: 0.6 < entropy_norm < 0.85   AND   peakiness < 0.4

  3. OVERCONFIDENT WRONG MATCHES
     - softmax collapses to near-delta very early
     - but the picked displacement is wrong, so reconstruction MSE is bad
     Signature: entropy_norm < 0.1   AND   reconstruction error high

All metrics are computed from the softmax correlation weights `corr` of
shape (B, K, H, W) with K = (2R+1)^2, plus the warped-vs-target images.
Each call returns plain Python floats so the results can go straight into
Comet / the training log.
"""

import math

import torch
import torch.nn.functional as F


# ----------------------------------------------------------------------
# Primitive measures
# ----------------------------------------------------------------------

def correspondence_entropy(corr, eps=1e-9):
    """
    Mean per-pixel Shannon entropy of the softmax weights.

    H(p) = -sum_k p_k log p_k.

    Uniform over K displacements gives log(K) (~5.13 for R=6).
    A delta gives 0. Lower = more confident correspondence.
    """
    with torch.no_grad():
        p = corr.clamp_min(eps)
        H = -(p * p.log()).sum(dim=1)  # (B, H, W)
        return H.mean().item()


def correspondence_peakiness(corr):
    """
    Mean of max_k p_k over spatial positions and batch.

    1.0 = perfect delta, 1/K = uniform.
    """
    with torch.no_grad():
        return corr.max(dim=1).values.mean().item()


def effective_support_from_entropy(entropy_val):
    """
    Effective number of source pixels being averaged per target pixel:
        N_eff = exp(H).
    N_eff = 1 -> one-to-one match, N_eff = K -> uniform average.
    """
    return math.exp(entropy_val)


def laplacian_variance(img):
    """
    Variance of the discrete Laplacian as a crude sharpness proxy.
    High = sharp edges present, low = smooth / blurry.
    """
    kernel = torch.tensor(
        [[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]],
        device=img.device, dtype=img.dtype,
    ).view(1, 1, 3, 3)
    with torch.no_grad():
        # Handle multi-channel inputs channel-wise (only single-channel here
        # in practice, but keep it safe).
        C = img.shape[1]
        k = kernel.expand(C, 1, 3, 3)
        lap = F.conv2d(img, k, padding=1, groups=C)
        return lap.var().item()


def displacement_stats(corr, R):
    """
    Weighted-mean and weighted-stdev of the matched displacement at each
    pixel, averaged over the image.

    Interpretation:
        - `displacement_mag_mean`: average magnitude of the expected match.
          Near 0 suggests many pixels are copied in place (low motion or
          model collapsed to identity).
        - `displacement_spread`: typical per-pixel stdev of the match.
          Large spread = ambiguous / blurred attention; small spread =
          concentrated correspondence (which can be right OR wrong).
    """
    B, K, H, W = corr.shape
    side = 2 * R + 1
    assert K == side * side, f"corr has K={K} but expected {side*side}"

    with torch.no_grad():
        dy = torch.arange(side, device=corr.device, dtype=corr.dtype) - R
        dx = torch.arange(side, device=corr.device, dtype=corr.dtype) - R
        DY, DX = torch.meshgrid(dy, dx, indexing='ij')
        DY = DY.reshape(1, K, 1, 1)
        DX = DX.reshape(1, K, 1, 1)

        mu_y = (corr * DY).sum(dim=1)  # (B, H, W)
        mu_x = (corr * DX).sum(dim=1)
        var_y = (corr * (DY - mu_y.unsqueeze(1)) ** 2).sum(dim=1)
        var_x = (corr * (DX - mu_x.unsqueeze(1)) ** 2).sum(dim=1)

        mag_mean = (mu_y.pow(2) + mu_x.pow(2)).sqrt().mean().item()
        spread = (var_y + var_x).clamp_min(0).sqrt().mean().item()

    return mag_mean, spread


# ----------------------------------------------------------------------
# Combined summary with interpretation flags
# ----------------------------------------------------------------------

def compute_sli2vol_diagnostics(corr, warped, target, R):
    """
    One-stop diagnostic bundle. Returns a dict of floats ready to log.

    Args:
        corr:   (B, K, H, W) softmax correspondence weights, K=(2R+1)^2
        warped: (B, 1, H, W) reconstructed target from source
        target: (B, 1, H, W) ground-truth target slice
        R:      correlation window radius

    Returns:
        dict with keys:
            entropy, entropy_norm, peakiness, n_eff,
            sharpness_warped, sharpness_target, sharpness_ratio,
            displacement_mag_mean, displacement_spread,
            recon_mse,
            flag_blur_collapse, flag_noisy, flag_overconfident
    """
    K = (2 * R + 1) ** 2
    log_K = math.log(K)

    entropy = correspondence_entropy(corr)
    peakiness = correspondence_peakiness(corr)
    n_eff = effective_support_from_entropy(entropy)
    entropy_norm = entropy / log_K

    sharp_w = laplacian_variance(warped)
    sharp_t = laplacian_variance(target)
    sharp_ratio = sharp_w / (sharp_t + 1e-12)

    disp_mag, disp_spread = displacement_stats(corr, R)

    with torch.no_grad():
        recon_mse = F.mse_loss(warped, target).item()

    # Failure-mode flags: 0/1 floats so they can be logged and averaged.
    # Thresholds are heuristics -- tune once you have a few runs.
    flag_blur_collapse = float(entropy_norm > 0.8 and sharp_ratio < 0.5)
    flag_noisy         = float(0.6 < entropy_norm <= 0.85 and peakiness < 0.4)
    flag_overconfident = float(entropy_norm < 0.1)

    return {
        'entropy': entropy,
        'entropy_norm': entropy_norm,
        'peakiness': peakiness,
        'n_eff': n_eff,
        'sharpness_warped': sharp_w,
        'sharpness_target': sharp_t,
        'sharpness_ratio': sharp_ratio,
        'displacement_mag_mean': disp_mag,
        'displacement_spread': disp_spread,
        'recon_mse': recon_mse,
        'flag_blur_collapse': flag_blur_collapse,
        'flag_noisy': flag_noisy,
        'flag_overconfident': flag_overconfident,
    }


def format_diagnostic_line(diag):
    """
    Short one-line human-readable summary, with a verdict tag.

    Example:
        diag[BLUR] H=0.91 peak=0.012 Neff=142.1 sr=0.31 spread=3.4 mse=0.041
    """
    if diag['flag_blur_collapse']:
        tag = 'BLUR'
    elif diag['flag_overconfident']:
        tag = 'OVERCONF'
    elif diag['flag_noisy']:
        tag = 'NOISY'
    else:
        tag = 'OK'
    return (
        f"diag[{tag}] H={diag['entropy_norm']:.2f} "
        f"peak={diag['peakiness']:.3f} "
        f"Neff={diag['n_eff']:.1f} "
        f"sr={diag['sharpness_ratio']:.2f} "
        f"spread={diag['displacement_spread']:.2f} "
        f"mse={diag['recon_mse']:.4f}"
    )

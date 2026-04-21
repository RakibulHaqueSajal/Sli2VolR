"""
Training-time diagnostics for the TransMorph deformation backend.

Five things we want to see per epoch:

  1. IS THE DEFORMATION CORRECT?
     - similarity loss (LNCC or MSE) -- tracked by the training loop already
  2. IS THE DEFORMATION SMOOTH AND REALISTIC?
     - diffusion loss (already tracked)
     - mean gradient magnitude of the flow
  3. IS THE DEFORMATION PHYSICALLY VALID?
     - Jacobian determinant stats: mean/min/% negative
     - |J(phi)| > 0 everywhere means diffeomorphic (no folding)
  4. HOW BIG IS THE MOTION?
     - mean / p95 / max displacement magnitude in pixel units
  5. IS IT SOLVING THE TASK?
     - evaluated at test time via Dice / Hausdorff (not computable during
       unsupervised training)

Failure-mode flags this module raises during training:

  * identity_collapse: disp_mag_p95 < IDENT_THRESH_PX
    -> deformation is essentially zero. Regularizer too strong, LR too
    low, or the network is stuck at init.

  * folding:         jac_neg_pct > FOLD_THRESH_PCT
    -> deformation is non-diffeomorphic over enough of the image to
    matter. Regularizer too weak.

  * oversmooth:      flow_grad_mag_mean < SMOOTH_THRESH_GRAD and
                     disp_mag_p95 > IDENT_THRESH_PX
    -> there IS displacement but it barely varies spatially (affine-like
    flow). Reg too strong for the task; can't capture local detail.

Thresholds are heuristics; tune once you have a few runs.
"""

import math

import torch

from utils.jacobian import jacobian_determinant_2d


# Flag thresholds. Deliberately conservative so the training log stays
# quiet unless something is actually wrong.
IDENT_THRESH_PX = 0.5       # below this, call it identity collapse
FOLD_THRESH_PCT = 1.0       # over 1% negative-Jacobian pixels = folding
SMOOTH_THRESH_GRAD = 0.02   # per-pixel grad mag below this = too smooth


# ----------------------------------------------------------------------
# Primitive measures
# ----------------------------------------------------------------------

def displacement_stats(flow):
    """
    Statistics of the displacement magnitude ||u|| per pixel.

    Args:
        flow: (B, 2, H, W) displacement field in pixel units (dy, dx).

    Returns:
        dict with mean / p95 / max of ||u||.
    """
    with torch.no_grad():
        mag = torch.sqrt(flow.pow(2).sum(dim=1) + 1e-12)  # (B, H, W)
        mag_flat = mag.reshape(-1)
        # Sampled p95 -- exact quantile on a 256*256*B tensor is fine on GPU,
        # but torch.quantile blows up past a couple million elements. Subsample
        # if needed.
        if mag_flat.numel() > 1_000_000:
            idx = torch.randint(0, mag_flat.numel(), (1_000_000,), device=mag_flat.device)
            mag_sample = mag_flat[idx]
        else:
            mag_sample = mag_flat
        return {
            'disp_mag_mean': mag.mean().item(),
            'disp_mag_std': mag.std().item(),
            'disp_mag_p95': torch.quantile(mag_sample, 0.95).item(),
            'disp_mag_max': mag.max().item(),
        }


def flow_gradient_magnitude(flow):
    """
    Mean per-pixel gradient magnitude of the displacement field.

    Low = flow is spatially smooth / near-constant. High = flow is wavy.

    Args:
        flow: (B, 2, H, W) displacement field.

    Returns:
        float: mean ||grad u||.
    """
    with torch.no_grad():
        dy = flow[:, :, 1:, :] - flow[:, :, :-1, :]  # (B, 2, H-1, W)
        dx = flow[:, :, :, 1:] - flow[:, :, :, :-1]  # (B, 2, H, W-1)
        mag = (dy.pow(2).mean().sqrt() + dx.pow(2).mean().sqrt()) / 2.0
        return mag.item()


def jacobian_diagnostics(flow):
    """
    Jacobian determinant statistics.

    Returns:
        dict with mean / std / min / max of |J(phi)| and pct_negative.
    """
    with torch.no_grad():
        det_J = jacobian_determinant_2d(flow)
        return {
            'jac_det_mean': det_J.mean().item(),
            'jac_det_std': det_J.std().item(),
            'jac_det_min': det_J.min().item(),
            'jac_det_max': det_J.max().item(),
            'jac_neg_pct': (det_J < 0).float().mean().item() * 100.0,
        }


# ----------------------------------------------------------------------
# Combined summary with interpretation flags
# ----------------------------------------------------------------------

def compute_transmorph_diagnostics(flow):
    """
    One-stop diagnostic bundle for TransMorph-style deformation fields.
    Returns a dict of Python floats ready to log to Comet.

    Args:
        flow: (B, 2, H, W) displacement field in pixel units.
    """
    disp = displacement_stats(flow)
    grad_mag = flow_gradient_magnitude(flow)
    jac = jacobian_diagnostics(flow)

    flag_identity_collapse = float(disp['disp_mag_p95'] < IDENT_THRESH_PX)
    flag_folding = float(jac['jac_neg_pct'] > FOLD_THRESH_PCT)
    flag_oversmooth = float(
        grad_mag < SMOOTH_THRESH_GRAD and disp['disp_mag_p95'] > IDENT_THRESH_PX
    )

    return {
        **disp,
        'flow_grad_mag_mean': grad_mag,
        **jac,
        'flag_identity_collapse': flag_identity_collapse,
        'flag_folding': flag_folding,
        'flag_oversmooth': flag_oversmooth,
    }


def format_diagnostic_line(diag):
    """
    Short one-line human-readable summary with a verdict tag. Precedence:
    FOLDING > IDENTITY > OVERSMOOTH > OK, because folding is the most
    dangerous failure (breaks anatomy).
    """
    if diag['flag_folding']:
        tag = 'FOLDING'
    elif diag['flag_identity_collapse']:
        tag = 'IDENTITY'
    elif diag['flag_oversmooth']:
        tag = 'OVERSMOOTH'
    else:
        tag = 'OK'
    return (
        f"diag[{tag}] "
        f"disp(mean/p95/max)={diag['disp_mag_mean']:.2f}/"
        f"{diag['disp_mag_p95']:.2f}/{diag['disp_mag_max']:.2f} "
        f"grad={diag['flow_grad_mag_mean']:.3f} "
        f"|J|(min/mean)={diag['jac_det_min']:.2f}/{diag['jac_det_mean']:.2f} "
        f"neg%={diag['jac_neg_pct']:.2f}"
    )

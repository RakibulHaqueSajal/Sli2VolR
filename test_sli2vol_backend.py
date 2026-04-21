"""
Verification test for the Sli2Vol registration backend.

Tests:
  1. Model instantiation and weight init
  2. Forward pass with random data (training mode)
  3. Forward pass with mask warping (inference mode)
  4. Edge profile feature computation
  5. Loss functions
  6. Spatial transformer (for future deformation-based backends)
  7. Jacobian computation

Run:
    python test_sli2vol_backend.py
"""

import sys
import torch
import numpy as np

def test_model_instantiation():
    """Test 1: Model can be created and initialized."""
    from models.sli2vol_original import Sli2VolRegistration, weight_init

    model = Sli2VolRegistration(
        R=6, is_training=True,
        use_edge_profile=True, edge_radius=3, edge_interval=1,
    )
    model.apply(weight_init)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  [PASS] Model created with {n_params:,} parameters")
    return model


def test_forward_pass(model):
    """Test 2: Forward pass produces correct output shapes."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device)
    model.train()

    B, C, H, W = 2, 1, 256, 256
    source = torch.randn(B, C, H, W, device=device)
    target = torch.randn(B, C, H, W, device=device)

    outputs = model(source, target)

    assert 'warped_source' in outputs, "Missing 'warped_source' key"
    assert 'deformation' in outputs, "Missing 'deformation' key"
    assert outputs['deformation'] is None, "Sli2Vol should return deformation=None"

    ws = outputs['warped_source']
    assert ws.shape[0] == B, f"Batch mismatch: {ws.shape[0]} vs {B}"
    assert ws.shape[2] == H and ws.shape[3] == W, f"Spatial mismatch: {ws.shape}"

    print(f"  [PASS] Forward pass: input {source.shape} -> warped {ws.shape}")
    return True


def test_mask_warping(model):
    """Test 3: Mask warping at inference time."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device)
    model.eval()

    B, C, H, W = 1, 1, 256, 256
    source = torch.randn(B, C, H, W, device=device)
    target = torch.randn(B, C, H, W, device=device)

    # Create a simple circular mask
    mask = torch.zeros(B, C, H, W, device=device)
    cy, cx = H // 2, W // 2
    for y in range(H):
        for x in range(W):
            if (y - cy) ** 2 + (x - cx) ** 2 < 30 ** 2:
                mask[0, 0, y, x] = 1.0

    with torch.no_grad():
        warped_mask, logits = model.forward_with_mask(source, target, mask)

    assert warped_mask.shape == mask.shape, f"Shape mismatch: {warped_mask.shape} vs {mask.shape}"
    unique_vals = torch.unique(warped_mask)
    print(f"  [PASS] Mask warping: input mask sum={mask.sum().item():.0f}, "
          f"output mask sum={warped_mask.sum().item():.0f}, "
          f"unique values={unique_vals.cpu().numpy()}")
    return True


def test_edge_profile():
    """Test 4: Edge profile feature computation."""
    from models.sli2vol_original import edge_profile

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    img = torch.randn(2, 1, 64, 64, device=device)

    result = edge_profile([img], False, radius=3, interval=1)

    expected_channels = (2 * 3 + 1) ** 2 - 1  # 48
    assert result[0].shape[1] == expected_channels, \
        f"Expected {expected_channels} channels, got {result[0].shape[1]}"
    print(f"  [PASS] Edge profile: (2,1,64,64) -> {tuple(result[0].shape)}")
    return True


def test_loss_functions():
    """Test 5: All loss functions compute and produce finite values."""
    from losses.similarity import mse_loss, smooth_l1_loss, ncc_loss, lncc_loss

    pred = torch.randn(2, 1, 64, 64)
    target = torch.randn(2, 1, 64, 64)

    l_mse = mse_loss(pred, target)
    l_sl1 = smooth_l1_loss(pred, target)
    l_ncc = ncc_loss(pred, target)
    l_lncc = lncc_loss(pred, target)

    for name, val in [('MSE', l_mse), ('Smooth L1', l_sl1), ('NCC', l_ncc), ('LNCC', l_lncc)]:
        assert torch.isfinite(val), f"{name} loss is not finite: {val}"

    print(f"  [PASS] Losses: MSE={l_mse:.4f}, SmoothL1={l_sl1:.4f}, "
          f"NCC={l_ncc:.4f}, LNCC={l_lncc:.4f}")
    return True


def test_regularizers():
    """Test 5b: Regularization losses."""
    from losses.regularizers import diffusion_regularizer, bending_energy_regularizer

    flow = torch.randn(2, 2, 64, 64)
    l_diff = diffusion_regularizer(flow)
    l_bend = bending_energy_regularizer(flow)

    assert torch.isfinite(l_diff), f"Diffusion loss not finite: {l_diff}"
    assert torch.isfinite(l_bend), f"Bending energy not finite: {l_bend}"

    print(f"  [PASS] Regularizers: Diffusion={l_diff:.4f}, Bending={l_bend:.4f}")
    return True


def test_spatial_transformer():
    """Test 6: Spatial transformer warps correctly."""
    from models.spatial_transformer import SpatialTransformer, warp_image

    B, C, H, W = 2, 1, 64, 64

    # Identity flow should produce the same image
    src = torch.randn(B, C, H, W)
    flow_zero = torch.zeros(B, 2, H, W)

    st = SpatialTransformer((H, W))
    warped = st(src, flow_zero)

    diff = (warped - src).abs().mean()
    assert diff < 1e-4, f"Identity warp error too large: {diff:.6f}"

    # Functional version
    warped_fn = warp_image(src, flow_zero)
    diff_fn = (warped_fn - src).abs().mean()
    assert diff_fn < 1e-4, f"Functional identity warp error: {diff_fn:.6f}"

    print(f"  [PASS] Spatial transformer: identity warp error = {diff:.6f}")
    return True


def test_jacobian():
    """Test 7: Jacobian determinant computation."""
    from utils.jacobian import jacobian_determinant_2d, percent_negative_jacobian, jacobian_stats

    # Identity flow -> Jacobian should be ~1.0 everywhere
    flow_zero = torch.zeros(1, 2, 64, 64)
    det_J = jacobian_determinant_2d(flow_zero)
    assert (det_J - 1.0).abs().max() < 1e-5, "Identity Jacobian should be 1.0"

    pct = percent_negative_jacobian(flow_zero)
    assert pct == 0.0, f"Identity flow should have 0% negative Jacobian, got {pct}%"

    # Random flow
    flow_random = torch.randn(1, 2, 64, 64) * 5
    stats = jacobian_stats(flow_random)
    print(f"  [PASS] Jacobian: identity det=1.0, random flow stats: "
          f"min={stats['min']:.2f}, max={stats['max']:.2f}, "
          f"pct_neg={stats['pct_negative']:.1f}%")
    return True


def test_backward_pass(model):
    """Test 8: Gradient flow through the model."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device)
    model.train()

    source = torch.randn(2, 1, 128, 128, device=device)
    target = torch.randn(2, 1, 128, 128, device=device)

    outputs = model(source, target)
    loss = torch.nn.functional.mse_loss(outputs['warped_source'], target)
    loss.backward()

    # Check that gradients exist
    has_grad = any(p.grad is not None and p.grad.abs().sum() > 0
                   for p in model.parameters())
    assert has_grad, "No gradients found after backward pass"

    print(f"  [PASS] Backward pass: loss={loss.item():.4f}, gradients flowing")
    return True


def main():
    print("=" * 60)
    print("Sli2Vol Backend Verification Tests")
    print("=" * 60)

    passed = 0
    failed = 0

    tests = [
        ("1. Model instantiation", lambda: test_model_instantiation()),
        ("4. Edge profile", lambda: test_edge_profile()),
        ("5. Loss functions", lambda: test_loss_functions()),
        ("5b. Regularizers", lambda: test_regularizers()),
        ("6. Spatial transformer", lambda: test_spatial_transformer()),
        ("7. Jacobian computation", lambda: test_jacobian()),
    ]

    model = None
    for name, test_fn in tests:
        print(f"\n{name}:")
        try:
            result = test_fn()
            if isinstance(result, torch.nn.Module):
                model = result
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {e}")
            failed += 1

    # Tests that need model and GPU
    if model is not None:
        gpu_tests = [
            ("2. Forward pass (training)", lambda: test_forward_pass(model)),
            ("3. Mask warping (inference)", lambda: test_mask_warping(model)),
            ("8. Backward pass (gradient flow)", lambda: test_backward_pass(model)),
        ]
        for name, test_fn in gpu_tests:
            print(f"\n{name}:")
            try:
                test_fn()
                passed += 1
            except Exception as e:
                print(f"  [FAIL] {e}")
                failed += 1

    print(f"\n{'=' * 60}")
    print(f"Results: {passed} passed, {failed} failed")
    print(f"{'=' * 60}")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

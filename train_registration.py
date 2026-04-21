"""
Config-driven training script for registration backends.

Supports:
  --backend sli2vol     (correlation-based correspondence flow)
  --backend transmorph  (transformer-based deformable registration)

Self-supervised image-reconstruction training: pairs of slices are sampled
from unannotated 3D volumes and the model learns to warp the source slice
to match the target slice. No segmentation labels are used during training.

Usage example (Sli2Vol baseline):
    python train_registration.py \
        --backend sli2vol \
        --sourceA_root /path/to/sourceA \
        --sourceB_root /path/to/sourceB \
        --setting B --train_sources SourceA --test_sources SourceB \
        --save_dir checkpoints/sli2vol_baseline \
        --max_epochs 350 --lr 1e-4 --batch_size 16
"""

import os
import json
import random
import argparse
import numpy as np

import torch
import torch.optim as optim

from models.sli2vol_original import Sli2VolRegistration, weight_init
from losses.similarity import smooth_l1_loss, mse_loss, lncc_loss, ncc_loss
from losses.regularizers import diffusion_regularizer
from comet_utils import add_comet_args, init_comet_experiment, log_metrics, end_experiment


# ============================================================
# Reproducibility
# ============================================================
def set_seed(seed=10):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


# ============================================================
# Early stopping
# ============================================================
class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.0):
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.best = None
        self.bad_count = 0

    def step(self, val_loss):
        if self.best is None:
            self.best = val_loss
            self.bad_count = 0
            return False
        if val_loss < (self.best - self.min_delta):
            self.best = val_loss
            self.bad_count = 0
            return False
        self.bad_count += 1
        return self.bad_count >= self.patience


# ============================================================
# Loss selector
# ============================================================
def get_similarity_loss_fn(name):
    return {
        'smooth_l1': smooth_l1_loss,
        'mse': mse_loss,
        'lncc': lncc_loss,
        'ncc': ncc_loss,
    }[name]


# ============================================================
# Model factory
# ============================================================
def build_model(args, device):
    if args.backend == 'sli2vol':
        use_edge = not args.no_edge_profile
        model = Sli2VolRegistration(
            R=args.R,
            is_training=True,
            use_edge_profile=use_edge,
            edge_radius=args.edge_radius,
            edge_interval=args.edge_interval,
            temperature=args.corr_temperature,
        ).to(device)
        model.apply(weight_init)
    elif args.backend == 'transmorph':
        from models.transmorph_backend import TransMorphRegistration
        model = TransMorphRegistration(
            img_size=(args.img_size, args.img_size),
            config_name=args.transmorph_config,
        ).to(device)
    else:
        raise ValueError(f"Unknown backend: {args.backend}")
    return model


# ============================================================
# Training loop (one epoch)
# ============================================================
def run_train_epoch(model, train_loader, optimizer, loss_fn, backend, device,
                    transmorph_reg_lambda=0.01,
                    sli2vol_diag_cfg=None,
                    transmorph_diag_cfg=None):
    """
    Run one training epoch for either sli2vol or transmorph.
    """
    model.train()
    running = 0.0
    running_parts = {'sim': 0.0, 'reg': 0.0}

    sli2vol_diag_acc = None
    sli2vol_diag_n = 0
    sli2vol_diag_interval = 1
    sli2vol_diag_R = 6
    if backend == 'sli2vol' and sli2vol_diag_cfg is not None and sli2vol_diag_cfg.get('enabled', False):
        sli2vol_diag_interval = int(sli2vol_diag_cfg.get('interval', 1))
        sli2vol_diag_R = int(sli2vol_diag_cfg.get('R', 6))

    tm_diag_acc = None
    tm_diag_n = 0
    tm_diag_interval = 1
    tm_diag_enabled = (
        backend == 'transmorph'
        and transmorph_diag_cfg is not None
        and transmorph_diag_cfg.get('enabled', False)
    )
    if tm_diag_enabled:
        tm_diag_interval = int(transmorph_diag_cfg.get('interval', 1))

    n = 0

    for batch in train_loader:
        if batch is None:
            continue
        frame1_input, frame2_input, frame1, frame2 = batch

        frame1_input = frame1_input.float().to(device, non_blocking=True)
        frame2_input = frame2_input.float().to(device, non_blocking=True)
        frame1 = frame1.float().to(device, non_blocking=True)
        frame2 = frame2.float().to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if backend == 'sli2vol':
            want_diag = (
                sli2vol_diag_cfg is not None
                and sli2vol_diag_cfg.get('enabled', False)
                and (n % sli2vol_diag_interval == 0)
            )
            outputs = model(frame1, frame2, return_corr=want_diag)
            warped = outputs['warped_source']
            loss = loss_fn(warped, frame2)

            if want_diag and 'corr_weights' in outputs:
                from utils.sli2vol_diagnostics import compute_sli2vol_diagnostics
                with torch.no_grad():
                    diag = compute_sli2vol_diagnostics(
                        outputs['corr_weights'].detach(),
                        warped.detach(),
                        frame2.detach(),
                        R=sli2vol_diag_R,
                    )
                if sli2vol_diag_acc is None:
                    sli2vol_diag_acc = {k: 0.0 for k in diag}
                for k, v in diag.items():
                    sli2vol_diag_acc[k] += float(v)
                sli2vol_diag_n += 1
        elif backend == 'transmorph':
            outputs = model(frame1, frame2)
            warped = outputs['warped_source']
            sim = loss_fn(warped, frame2)
            reg = transmorph_reg_lambda * diffusion_regularizer(outputs['deformation'])
            loss = sim + reg
            running_parts['sim'] += float(sim.item())
            running_parts['reg'] += float(reg.item())

            if tm_diag_enabled and (n % tm_diag_interval == 0):
                from utils.transmorph_diagnostics import compute_transmorph_diagnostics
                with torch.no_grad():
                    td = compute_transmorph_diagnostics(outputs['deformation'].detach())
                if tm_diag_acc is None:
                    tm_diag_acc = {k: 0.0 for k in td}
                for k, v in td.items():
                    tm_diag_acc[k] += float(v)
                tm_diag_n += 1
        else:
            raise ValueError(f"Unknown backend: {backend}")

        loss.backward()
        optimizer.step()

        running += float(loss.item())
        n += 1

    avg = running / max(1, n)
    parts = {k: v / max(1, n) for k, v in running_parts.items()}

    if sli2vol_diag_acc is not None and sli2vol_diag_n > 0:
        parts['sli2vol_diag'] = {
            k: v / sli2vol_diag_n for k, v in sli2vol_diag_acc.items()
        }

    if tm_diag_acc is not None and tm_diag_n > 0:
        parts['transmorph_diag'] = {
            k: v / tm_diag_n for k, v in tm_diag_acc.items()
        }

    return avg, parts


# ============================================================
# Validation
# ============================================================
def run_validation(model, val_loader, loss_fn, backend, device):
    """
    Validation computes the backbone similarity on warped_source vs target.
    """
    model.eval()
    total = 0.0
    n = 0

    with torch.no_grad():
        for batch in val_loader:
            if batch is None:
                continue
            frame1_input, frame2_input, frame1, frame2 = batch

            frame1 = frame1.float().to(device, non_blocking=True)
            frame2 = frame2.float().to(device, non_blocking=True)

            outputs = model(frame1, frame2)
            warped = outputs['warped_source']
            loss = loss_fn(warped, frame2)
            total += float(loss.item())
            n += 1

    return total / max(1, n)


# ============================================================
# CLI
# ============================================================
def parse_args():
    p = argparse.ArgumentParser("Registration training (sli2vol / transmorph)")

    p.add_argument('--backend', choices=['sli2vol', 'transmorph'], default='sli2vol')

    # Data sources
    p.add_argument("--sourceA_root", type=str, required=True)
    p.add_argument("--sourceB_root", type=str, required=True)
    p.add_argument("--sourceC_root", type=str, default=None)
    p.add_argument("--sourceD_root", type=str, default=None)
    p.add_argument("--sourceE_root", type=str, default=None)
    p.add_argument("--sourceF_root", type=str, default=None)

    p.add_argument("--setting", type=str, default="B", choices=["A", "B"])
    p.add_argument("--train_sources", type=str, default="SourceA")
    p.add_argument("--test_sources", type=str, default="SourceB")

    # Training hyperparams
    p.add_argument("--seed", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--max_epochs", type=int, default=350)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--step_size", type=int, default=2)
    p.add_argument("--gamma", type=float, default=0.5)

    # Loss
    p.add_argument('--similarity_loss', choices=['smooth_l1', 'mse', 'lncc', 'ncc'],
                   default='smooth_l1')
    p.add_argument('--slice_interval', type=str, default='2,3,4',
                   help='Comma-separated slice gap choices. "1" for paper-faithful adjacent, '
                        '"2,3,4" for original implementation (default).')

    # Sli2Vol-specific
    p.add_argument("--R", type=int, default=6)
    p.add_argument("--no_edge_profile", action="store_true")
    p.add_argument("--edge_radius", type=int, default=3)
    p.add_argument("--edge_interval", type=int, default=1)
    p.add_argument("--corr_temperature", type=float, default=1.0,
                   help="Softmax temperature for correlation attention.")

    # Sli2Vol diagnostics
    p.add_argument("--log_sli2vol_diagnostics", action="store_true", default=True)
    p.add_argument("--no_sli2vol_diagnostics", dest="log_sli2vol_diagnostics",
                   action="store_false")
    p.add_argument("--sli2vol_diag_interval", type=int, default=10)

    # TransMorph-specific
    p.add_argument("--img_size", type=int, default=256)
    p.add_argument("--transmorph_config", type=str, default="TransMorph")
    p.add_argument("--lambda_transmorph_reg", type=float, default=0.01,
                   help="Diffusion regularizer weight for TransMorph.")

    # TransMorph diagnostics
    p.add_argument("--log_transmorph_diagnostics", action="store_true", default=True)
    p.add_argument("--no_transmorph_diagnostics", dest="log_transmorph_diagnostics",
                   action="store_false")
    p.add_argument("--transmorph_diag_interval", type=int, default=10)

    # Validation
    p.add_argument("--val_every", type=int, default=1)
    p.add_argument("--early_stop", action="store_true")
    p.add_argument("--patience", type=int, default=50)
    p.add_argument("--min_delta", type=float, default=0.0)

    # Checkpointing
    p.add_argument("--save_dir", type=str, required=True)
    p.add_argument("--run_name", type=str, default="Registration_Run")

    # Device
    p.add_argument("--device", type=str, default="cuda")

    # Comet ML logging
    add_comet_args(p, default_project="sli2vol")

    return p.parse_args()


# ============================================================
# Data loaders
# ============================================================
def build_data_loaders(args):
    """Build train/val/test loaders using MONAI CacheDataset pipeline."""
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '_reference_sli2vol'))
    from data_creator.pancreas_dataset import build_multi_source_loaders

    source_roots = [
        ("SourceA", args.sourceA_root),
        ("SourceB", args.sourceB_root),
    ]
    if args.sourceC_root:
        source_roots.append(("SourceC", args.sourceC_root))
    if args.sourceD_root:
        source_roots.append(("SourceD", args.sourceD_root))
    if args.sourceE_root:
        source_roots.append(("SourceE", args.sourceE_root))
    if args.sourceF_root:
        source_roots.append(("SourceF", args.sourceF_root))

    train_sources = [s.strip() for s in args.train_sources.split(",") if s.strip()]
    test_sources = [s.strip() for s in args.test_sources.split(",") if s.strip()]

    interval_choices = tuple(int(x) for x in args.slice_interval.split(","))

    return build_multi_source_loaders(
        source_roots=source_roots,
        setting=args.setting.upper(),
        train_sources=train_sources if args.setting.upper() == "B" else None,
        test_sources=test_sources if args.setting.upper() == "B" else None,
        seed=args.seed,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        train_cache_rate=0.1,
        test_cache_rate=0.0,
        interval_choices=interval_choices,
    )


# ============================================================
# Main
# ============================================================
def main():
    args = parse_args()
    set_seed(args.seed)

    device = args.device if torch.cuda.is_available() else "cpu"

    train_loader, val_loader, test_loader = build_data_loaders(args)

    model = build_model(args, device)
    print(f"Backend: {args.backend}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    optimizer = optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999))
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=args.step_size,
                                          gamma=args.gamma)
    loss_fn = get_similarity_loss_fn(args.similarity_loss)

    early = EarlyStopping(patience=args.patience, min_delta=args.min_delta) if args.early_stop else None

    os.makedirs(args.save_dir, exist_ok=True)
    best_model_path = os.path.join(args.save_dir, "best_model.pth")
    current_model_path = os.path.join(args.save_dir, "current_model.pth")
    meta_path = os.path.join(args.save_dir, "run_config.json")
    with open(meta_path, "w") as f:
        json.dump(vars(args), f, indent=2)

    experiment = init_comet_experiment(args, run_name=args.run_name, params=vars(args))

    best_val = float("inf")

    for epoch in range(1, args.max_epochs + 1):
        sli2vol_diag_cfg = None
        if args.backend == 'sli2vol' and args.log_sli2vol_diagnostics:
            sli2vol_diag_cfg = {
                'enabled': True,
                'interval': args.sli2vol_diag_interval,
                'R': args.R,
            }
        transmorph_diag_cfg = None
        if args.backend == 'transmorph' and args.log_transmorph_diagnostics:
            transmorph_diag_cfg = {
                'enabled': True,
                'interval': args.transmorph_diag_interval,
            }
        train_loss, train_parts = run_train_epoch(
            model, train_loader, optimizer, loss_fn, args.backend, device,
            transmorph_reg_lambda=args.lambda_transmorph_reg,
            sli2vol_diag_cfg=sli2vol_diag_cfg,
            transmorph_diag_cfg=transmorph_diag_cfg,
        )
        scheduler.step()
        lr_now = optimizer.param_groups[0]["lr"]

        do_val = (epoch % args.val_every == 0) or (epoch == args.max_epochs)

        epoch_log = {"train_loss": train_loss, "lr": lr_now}
        if args.backend == 'transmorph':
            epoch_log.update({
                "train_sim": train_parts['sim'],
                "train_reg": train_parts['reg'],
            })

        if args.backend == 'sli2vol' and 'sli2vol_diag' in train_parts:
            from utils.sli2vol_diagnostics import format_diagnostic_line
            diag = train_parts['sli2vol_diag']
            if diag['flag_blur_collapse']:
                verdict_code = 2
            elif diag['flag_overconfident']:
                verdict_code = 3
            elif diag['flag_noisy']:
                verdict_code = 1
            else:
                verdict_code = 0
            for k, v in diag.items():
                epoch_log[f"diag/{k}"] = v
            epoch_log["diag/verdict"] = verdict_code
            print(f"  {format_diagnostic_line(diag)}")

        if args.backend == 'transmorph' and 'transmorph_diag' in train_parts:
            from utils.transmorph_diagnostics import format_diagnostic_line as fmt_tm
            diag = train_parts['transmorph_diag']
            if diag['flag_folding']:
                verdict_code = 3
            elif diag['flag_identity_collapse']:
                verdict_code = 2
            elif diag['flag_oversmooth']:
                verdict_code = 1
            else:
                verdict_code = 0
            for k, v in diag.items():
                epoch_log[f"diag/{k}"] = v
            epoch_log["diag/verdict"] = verdict_code
            print(f"  {fmt_tm(diag)}")

        if do_val:
            val_loss = run_validation(
                model, val_loader, loss_fn, args.backend, device
            )
            print(f"Epoch {epoch:03d} | train={train_loss:.6f} | val={val_loss:.6f} | lr={lr_now:.2e}")
            epoch_log["val_loss"] = val_loss
            log_metrics(experiment, epoch_log, step=epoch)

            if val_loss < best_val:
                best_val = val_loss
                torch.save(model.state_dict(), best_model_path)

            if early is not None and early.step(val_loss):
                print(f"[EARLY STOP] epoch={epoch} best_val={early.best:.6f}")
                break
        else:
            print(f"Epoch {epoch:03d} | train={train_loss:.6f} | val=SKIP | lr={lr_now:.2e}")
            log_metrics(experiment, epoch_log, step=epoch)

        torch.save(model.state_dict(), current_model_path)

    print(f"Done. Best val: {best_val:.6f}")
    print(f"Saved best:    {best_model_path}")
    print(f"Saved current: {current_model_path}")

    log_metrics(experiment, {"best_val_loss": best_val})
    end_experiment(experiment)


if __name__ == "__main__":
    main()

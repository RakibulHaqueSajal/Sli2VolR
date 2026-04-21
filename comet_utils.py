import os
from pathlib import Path
from typing import Dict, Optional

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass

try:
    from comet_ml import Experiment
except Exception:
    Experiment = None


def add_comet_args(parser, default_project: str):
    parser.add_argument("--use_comet", action="store_true")
    parser.add_argument("--comet_api_key", type=str, default=None)
    parser.add_argument("--comet_project", type=str, default=default_project)
    parser.add_argument("--comet_workspace", type=str, default=None)
    parser.add_argument("--comet_tags", type=str, default="")
    return parser


def init_comet_experiment(args, run_name: Optional[str] = None, params: Optional[Dict] = None):
    if not getattr(args, "use_comet", False):
        return None

    if Experiment is None:
        print("[comet] comet_ml is not installed; continuing without Comet logging.")
        return None

    api_key = getattr(args, "comet_api_key", None) or os.environ.get("COMET_API_KEY")
    if not api_key:
        print("[comet] Missing API key (--comet_api_key or COMET_API_KEY); continuing without Comet logging.")
        return None

    project_name = getattr(args, "comet_project", None) or "default-project"
    workspace = getattr(args, "comet_workspace", None) or os.environ.get("COMET_WORKSPACE")

    experiment = Experiment(
        api_key=api_key,
        project_name=project_name,
        workspace=workspace,
        log_code=True,
        disabled=False,
    )

    if run_name:
        experiment.set_name(run_name)

    tags = [t.strip() for t in str(getattr(args, "comet_tags", "")).split(",") if t.strip()]
    if tags:
        experiment.add_tags(tags)

    if params:
        experiment.log_parameters(params)
    return experiment


def log_metrics(experiment, metrics: Dict[str, float], step: Optional[int] = None, prefix: Optional[str] = None):
    if experiment is None:
        return
    payload = {}
    for key, value in metrics.items():
        if value is None:
            continue
        name = f"{prefix}{key}" if prefix else key
        payload[name] = value
    if payload:
        experiment.log_metrics(payload, step=step)


def log_figure(experiment, figure, name: str, step: Optional[int] = None):
    """Log a matplotlib Figure to Comet. No-op when experiment is None."""
    if experiment is None or figure is None:
        return
    experiment.log_figure(figure_name=name, figure=figure, step=step)


def log_summary_stats(experiment, summary: Dict, prefix: str = "summary/"):
    if experiment is None or not summary:
        return

    dice_vals = []
    sd_vals = []
    hd_vals = []
    for item in summary.values():
        if not isinstance(item, dict):
            continue
        if "mean_dice_organ_range" in item:
            dice_vals.append(float(item["mean_dice_organ_range"]))
        if "mean_surface_distance_organ_range_pixels" in item:
            sd_vals.append(float(item["mean_surface_distance_organ_range_pixels"]))
        if "mean_hausdorff_organ_range_pixels" in item:
            hd_vals.append(float(item["mean_hausdorff_organ_range_pixels"]))

    metrics = {"num_cases": len(summary)}
    if dice_vals:
        metrics["mean_dice"] = sum(dice_vals) / len(dice_vals)
    if sd_vals:
        metrics["mean_surface_distance_px"] = sum(sd_vals) / len(sd_vals)
    if hd_vals:
        metrics["mean_hausdorff_px"] = sum(hd_vals) / len(hd_vals)
    log_metrics(experiment, metrics, prefix=prefix)


def end_experiment(experiment):
    if experiment is not None:
        experiment.end()

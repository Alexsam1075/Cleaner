from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    project_dir = Path(__file__).resolve().parent
    sys.path.insert(0, str(project_dir.parent))
    __package__ = project_dir.name

from .datasets.common import PROJECT_ROOT, resolve_data_root
from .inference.predictor import predict_ids, sample_submission_ids


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create an Astramis test submission.")
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--output", default=str(PROJECT_ROOT))
    parser.add_argument("--experiment", default="C_joint")
    parser.add_argument("--fusion", default="intermediate_geom")
    parser.add_argument("--detector", default=None)
    parser.add_argument("--attributes", default=None)
    parser.add_argument("--sample-submission", default=None)
    parser.add_argument("--submission", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--conf", type=float, default=0.08)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--visualize", action="store_true")
    parser.add_argument("--classification-checkpoint", default=None,
                        help="Optional RGB-D form/material classifier checkpoint")
    parser.add_argument("--classification-tasks", nargs="+", choices=("form", "material"),
                        default=["material"],
                        help="Classification fields to override; default is material only")
    parser.add_argument("--classification-blend", type=float, default=1.0,
                        help="Weight of RGB-D material probabilities: 0 keeps base, 1 replaces it")
    parser.add_argument("--classification-form-blend", type=float, default=1.0,
                        help="Weight of RGB-D form probabilities when form is selected")
    parser.add_argument("--material-glare-metal-override", action="store_true",
                        help="Experimental material-only override for strong RGB glare with missing depth")
    parser.add_argument("--observations", type=Path,
                        help="Write experimental RGB-D observations as JSON.")
    parser.add_argument("--volume-backend", choices=["net", "parts"], default="net")
    parser.add_argument("--volume-calibrator", default=None,
                        help="calibrator.json from evaluation.volume_parts_cv (needed for parts)")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.volume_backend == "parts" and not args.volume_calibrator:
        parser.error("--volume-backend parts needs --volume-calibrator")
    output = Path(args.output).resolve()
    data_root = resolve_data_root(args.data_root)
    detector = Path(args.detector).resolve() if args.detector else \
        output / "checkpoints" / "experiments" / args.experiment / "detector.pt"
    attributes = Path(args.attributes).resolve() if args.attributes else \
        output / "checkpoints" / "experiments" / args.experiment / f"attributes_{args.fusion}.pt"
    sample = Path(args.sample_submission).resolve() if args.sample_submission else \
        (output / "references" / "sample_submission.csv" if (output / "references" / "sample_submission.csv").is_file()
         else output.parent / "sample_submission.csv")
    submission = Path(args.submission).resolve() if args.submission else output / "submissions" / "submission.csv"
    if args.observations and args.observations.resolve() == submission.resolve():
        parser.error("--observations and --submission must use different paths")
    visual_dir = output / "visualizations" / "test" if args.visualize else None
    predict_ids(data_root, sample_submission_ids(sample), detector, attributes, submission,
                args.conf, args.imgsz, args.device, visualize_dir=visual_dir,
                max_visualizations=24, classification_checkpoint=args.classification_checkpoint,
                classification_tasks=tuple(args.classification_tasks),
                classification_blend=args.classification_blend,
                classification_form_blend=args.classification_form_blend,
                material_glare_metal_override=args.material_glare_metal_override,
                observations_path=args.observations,
                volume_backend=args.volume_backend,
                volume_calibrator_path=args.volume_calibrator)
    print(f"Wrote {submission}")
    if visual_dir is not None:
        print(f"Saved overlays under {visual_dir}")


if __name__ == "__main__":
    main()


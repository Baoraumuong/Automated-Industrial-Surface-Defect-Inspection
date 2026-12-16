"""Export both frozen splits as COCO detections in original pixel coordinates."""

if __package__ in (None, ""):
    from _bootstrap import add_project_root

    add_project_root()


from evaluation.runner import collect_detections
from src.artifacts import write_json
from src.config import MODELS, outputs, parser, run_name
from src.detectors import Detector, auto_device, setup
from src.samples import Samples


def export(name: str, variant: str, smoke: bool, device: str) -> None:
    setup()
    out = outputs(smoke)
    tag = run_name(name, variant)
    detector = Detector.load(name, out / "checkpoints" / f"{tag}.pt", device, smoke)
    for split in ("val", "test"):
        records = collect_detections(detector, Samples(split, smoke), batch_size=1)
        write_json(out / "predictions" / f"{tag}_{split}_preds.json", records)


if __name__ == "__main__":
    p = parser(__doc__, MODELS)
    p.add_argument("--device", default=auto_device())
    args = p.parse_args()
    export(args.model, args.variant, args.smoke_test, args.device)

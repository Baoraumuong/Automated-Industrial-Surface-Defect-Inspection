"""Select a confidence threshold on validation and score standardized test predictions."""

if __package__ in (None, ""):
    from _bootstrap import add_project_root

    add_project_root()


from evaluation.metrics import (
    average_precision,
    evaluate_detections,
    select_score_threshold,
)
from src.artifacts import read_json, write_json
from src.config import MODELS, outputs, parser, processed, run_name
from src.samples import split_hash


def averages(point: dict) -> dict:
    return {
        f"{kind}_{metric}": value
        for metric in ("precision", "recall", "f1")
        for kind, value in (
            ("micro", point[metric]),
            ("macro", sum(row[metric] for row in point["by_class"].values()) / len(point["by_class"])),
        )
    }


def evaluate(name: str, variant: str, smoke: bool) -> dict:
    out = outputs(smoke)
    tag = run_name(name, variant)

    def records(split):
        return (
            read_json(processed(smoke) / "coco" / f"{split}.json"),
            read_json(out / "predictions" / f"{tag}_{split}_preds.json"),
        )

    val, vp = records("val")
    test, tp = records("test")
    if {im["id"] for im in val["images"]} & {im["id"] for im in test["images"]} or val[
        "categories"
    ] != test["categories"]:
        raise ValueError("Inconsistent evaluation splits.")
    selected = select_score_threshold(val, vp, thresholds=[i / 100 for i in range(5, 96)], macro=True)
    threshold = selected["score_threshold"]
    result = evaluate_detections(test, tp, score_threshold=threshold)
    report = dict(
        model=name,
        variant=variant,
        split_hash=split_hash(smoke),
        threshold=threshold,
        validation={**average_precision(val, vp), **averages(selected)},
        test={**result, **averages(result["operating_point"])},
    )
    write_json(out / "metrics" / f"{tag}_evaluation.json", report)
    print(f"{tag}: test mAP {result['map_50_95']:.2f}, validation threshold {threshold:.2f}")
    return report


if __name__ == "__main__":
    args = parser(__doc__, MODELS).parse_args()
    evaluate(args.model, args.variant, args.smoke_test)

"""Select a confidence threshold on validation and score standardized test predictions."""

if __package__ in (None, ""):
    from _bootstrap import add_project_root

    add_project_root()


from evaluation.runner import evaluate_splits
from src.artifacts import read_json, write_json
from src.config import MODELS, outputs, parser, processed, run_name
from src.samples import split_hash


def evaluate(name: str, variant: str, smoke: bool) -> dict:
    out = outputs(smoke)
    tag = run_name(name, variant)

    def records(split):
        return (
            read_json(processed(smoke) / "coco" / f"{split}.json"),
            read_json(out / "predictions" / f"{tag}_{split}_preds.json"),
        )

    report = dict(
        model=name,
        variant=variant,
        split_hash=split_hash(smoke),
        **evaluate_splits(*records("val"), *records("test")),
    )
    write_json(out / "metrics" / f"{tag}_evaluation.json", report)
    print(
        f"{tag}: test mAP {report['test']['map_50_95']:.2f}, validation threshold {report['threshold']:.2f}"
    )
    return report


if __name__ == "__main__":
    args = parser(__doc__, MODELS).parse_args()
    evaluate(args.model, args.variant, args.smoke_test)

"""Train and resume COCO-initialized Torchvision detectors on NEU-DET."""

if __package__ in (None, ""):
    from _bootstrap import add_project_root

    add_project_root()

from src.config import parser
from src.detectors import auto_device
from src.trainers.train_fasterrcnn import train_fasterrcnn
from src.trainers.train_retinet import train_retinanet
from src.trainers.train_ssd import train_ssd300

TRAINERS = {
    "ssd300": train_ssd300,
    "retinanet": train_retinanet,
    "fasterrcnn": train_fasterrcnn,
}


def train(name: str, variant: str, smoke: bool, device: str) -> None:
    TRAINERS[name](variant, smoke, device)


if __name__ == "__main__":
    p = parser(__doc__, tuple(TRAINERS))
    p.add_argument("--device", default=auto_device())
    args = p.parse_args()
    train(args.model, args.variant, args.smoke_test, args.device)

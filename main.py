import argparse
from pathlib import Path
from ultralytics import YOLO
import prep

# Definitions

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="", help="device to calculate on, \"mps\" for Mac, \"0\" for NVIDIA ")
    parser.add_argument("--name", type=str, default="rdd_training", help="save name")
    parser.add_argument("--model", type=str, default=None, help="model file name")
    parser.add_argument("--resume", action="store_true", help="continue an interrupted run from runs/NAME/weights/last.pt")
    parser.add_argument("--archive", default="RDD2022_released_through_CRDDC2022.zip",
                        help="path to RDD2022 zip (used only if rdd_full does not exist yet)")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--no-amp", action="store_true", help="disable mixed precision (GTX 16xx)")
    return parser.parse_args()

# Consts

ROOT = Path(__file__).parent
EPOCHS = 35
FRACTION = 1    # part of training data to use

   # model
def train(args):
    if args.resume:
        last = ROOT / "runs" / args.name / "weights" / "last.pt"
        if not last.exists():
            raise SystemExit(f"No checkpoint: {last}")
        YOLO(str(last)).train(resume=True)  # Last epoch resume
        return
    if args.model is None:
        raise SystemExit("Enter model file name")

    MODEL_PATH = ROOT / args.model
    model = YOLO(str(MODEL_PATH))
    DEVICE = args.device
    NAME = args.name

    model.train(
        data=str(ROOT / "rdd_full/data.yaml"),   # data path
        epochs=EPOCHS,
        fraction=FRACTION,
        imgsz=640,          # image size
        batch=args.batch,            # pictures per iteration
        workers=2,
        amp=not args.no_amp,
        device=DEVICE,       # calculate on exact graphics card
        project=str(ROOT / "runs"),               # save path
        name=NAME,                     # name of save
    )

if __name__ == "__main__":
    args = parse_args()
    if not (ROOT / "rdd_full" / "data.yaml").exists():
        prep.collect(args.archive)
    train(args)
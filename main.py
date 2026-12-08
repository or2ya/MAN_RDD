import argparse
from pathlib import Path
from ultralytics import YOLO
import prep
import shlex

# Definitions

class FileParser(argparse.ArgumentParser):
    def convert_arg_line_to_args(self, line):
        return shlex.split(line, comments=True)

def parse_args():
    """Parse command line arguments."""
    parser = FileParser(fromfile_prefix_chars="@")
    parser.add_argument("--device", "-d", type=str, default="", help="device to calculate on, \"mps\" for Mac, \"0\" for NVIDIA ")
    parser.add_argument("--name", "-n", type=str, default="rdd_training", help="save name")
    parser.add_argument("--model", "-m", type=str, default=None, help="model file name")
    parser.add_argument("--resume", action="store_true", help="continue an interrupted run from runs/NAME/weights/last.pt")
    parser.add_argument("--archive", default="RDD2022_released_through_CRDDC2022.zip",
                        help="path to RDD2022 zip (used only if rdd_full does not exist yet)")
    parser.add_argument("--fraction", "-f",type=float, default=1.0, help="part of training data to use")
    parser.add_argument("--epochs", "-e", type=int, default=35, help="set number of epochs")
    parser.add_argument("--batch", "-b", type=int, default=8, help="set batch size")
    parser.add_argument("--workers", "-w", type=int, default=0, help="set number of workers")
    parser.add_argument("--no-amp", action="store_true", help="disable mixed precision (GTX 16xx)")
    return parser.parse_args()

# Consts

ROOT = Path(__file__).parent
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

    model = YOLO(str(ROOT / args.model))

    model.train(
        data=str(ROOT / "rdd_full/data.yaml"),   # data path
        epochs=args.epochs,
        fraction=args.fraction,
        imgsz=640,          # image size
        batch=args.batch,            # pictures per iteration
        workers=args.workers,
        amp=not args.no_amp,
        device=args.device,       # calculate on exact graphics card
        project=str(ROOT / "runs"),               # save path
        name=args.name,                     # name of save
    )

if __name__ == "__main__":
    args = parse_args()
    if not (ROOT / "rdd_full" / "data.yaml").exists():
        prep.collect(args.archive)
    train(args)
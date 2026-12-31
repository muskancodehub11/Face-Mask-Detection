"""Train on a Colab GPU:  python train.py --data /content/yolo --project <Drive folder>"""
import argparse
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="/content/yolo", help="folder holding data.yaml")
parser.add_argument("--project", default="/content/runs")
parser.add_argument("--name", default="mask_yolo")
parser.add_argument("--model", default="yolo11n.pt")
parser.add_argument("--epochs", type=int, default=100)
parser.add_argument("--patience", type=int, default=20)
parser.add_argument("--imgsz", type=int, default=640)
parser.add_argument("--batch", type=int, default=16)
args = parser.parse_args()

if not torch.cuda.is_available():
    raise SystemExit("No GPU. In Colab choose Runtime > Change runtime type > T4 GPU.")

root = Path(args.data).resolve()
config = yaml.safe_load((root / "data.yaml").read_text())
config["path"] = str(root)
data = root / "data_colab.yaml"
data.write_text(yaml.safe_dump(config))

model = YOLO(args.model)
model.train(data=str(data), epochs=args.epochs, patience=args.patience,
            imgsz=args.imgsz, batch=args.batch, project=args.project,
            name=args.name, seed=42, device=0, plots=True)

best = model.trainer.best
print("Best weights:", best)
YOLO(best).val(data=str(data), split="test", project=args.project,
               name=f"{args.name}_test", plots=True)

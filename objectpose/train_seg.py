"""Fine-tune and export the segmentation front end."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--size", type=int, default=416)
    parser.add_argument("--weights", type=Path, default=Path("data/archives/yolo26n-seg.pt"))
    parser.add_argument("--name", default="segment")
    args = parser.parse_args()
    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    model.train(data=str(args.dataset.resolve()), epochs=args.epochs, batch=args.batch,
                imgsz=args.size, device=0, workers=0, project=str(Path("artifacts").resolve()),
                name=args.name, seed=42, mosaic=0.7, close_mosaic=5,
                patience=12, plots=True, amp=False)
    weights = Path(model.trainer.best)
    print(f"Checkpoint: {weights}", flush=True)
    exported = YOLO(str(weights)).export(
        format="onnx", imgsz=args.size, batch=1, dynamic=False,
        simplify=False, opset=17, device="cpu",
    )
    print(f"ONNX: {exported}", flush=True)


if __name__ == "__main__":
    main()

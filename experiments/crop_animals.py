"""Generate EXIF-oriented pixel crop boxes, with optional runtime-only YOLO inference."""

import argparse
import csv
import json
import math
from pathlib import Path

from animalclef import normalize_crop_box


def select_primary_box(boxes, width, height, padding=0.05, min_area_ratio=0.01):
    """Select the largest valid foreground box; input may be xyxy arrays or box dictionaries."""
    candidates = []
    if boxes is None:
        return None
    for detection in boxes:
        raw = (detection.get("xyxy", detection.get("box", detection.get("bbox")))
               if isinstance(detection, dict) else detection)
        box = normalize_crop_box(raw, width, height, min_area_ratio=min_area_ratio)
        if box is not None:
            candidates.append(box)
    if not candidates:
        return None
    best = max(candidates, key=lambda b: ((b[2] - b[0]) * (b[3] - b[1]), tuple(b)))
    return normalize_crop_box(best, width, height, padding)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("crops.json"))
    parser.add_argument("--detector", choices=["none", "yolo"], default="none")
    parser.add_argument("--weights", help="Local Ultralytics model weights; required for --detector yolo")
    parser.add_argument("--padding", type=float, default=0.05)
    parser.add_argument("--min-area-ratio", type=float, default=0.01)
    parser.add_argument("--confidence", type=float, default=0.25)
    args = parser.parse_args()
    if not math.isfinite(args.confidence) or not 0 <= args.confidence <= 1:
        parser.error("--confidence must be in [0, 1]")
    normalize_crop_box(None, 1, 1, args.padding, args.min_area_ratio)
    detector = None
    if args.detector == "yolo":
        if not args.weights or not Path(args.weights).is_file():
            parser.error("--detector yolo requires existing local --weights")
        from ultralytics import YOLO
        detector = YOLO(args.weights)
    from PIL import Image, ImageOps
    with (args.data / "metadata.csv").open(newline="") as source:
        reader = csv.DictReader(source)
        if not {"image_id", "path"}.issubset(reader.fieldnames or []):
            raise ValueError("metadata.csv requires image_id and path")
        rows = list(reader)
    if not rows:
        raise ValueError("metadata.csv is empty")
    crops = {}
    for row in rows:
        image_id = row["image_id"]
        if not image_id or not image_id.strip() or image_id in crops or not row["path"]:
            raise ValueError("Empty/duplicate image_id or empty path in metadata.csv")
        with Image.open(args.data / row["path"]) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        boxes = []
        if detector is not None:
            result = detector.predict(image, conf=args.confidence, verbose=False)[0]
            if result.boxes is not None:
                boxes = result.boxes.xyxy.cpu().numpy().tolist()
        width, height = image.size
        crops[image_id] = (select_primary_box(boxes, width, height, args.padding, args.min_area_ratio)
                           or [0, 0, width, height])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(crops, indent=2) + "\n")
    print(f"Saved {args.output}: {len(crops)} crops")


if __name__ == "__main__":
    main()

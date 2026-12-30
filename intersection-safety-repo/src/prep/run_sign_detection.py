# -*- coding: utf-8 -*-
"""Run best.pt (YOLO traffic-sign detector) on Street View images."""

import argparse
import csv
import gc
import os
from pathlib import Path

import pandas as pd
from ultralytics import YOLO


CSV_FIELDS = [
    "identifier",
    "heading",
    "image",
    "class_id",
    "class_name",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
]


def parse_filename(path):
    stem = Path(path).stem
    identifier, sep, heading = stem.partition("_heading_")
    if not sep:
        return identifier, ""
    return identifier, heading


def empty_row(identifier, heading, image):
    return {
        "identifier": identifier,
        "heading": heading,
        "image": image,
        "class_id": "",
        "class_name": "",
        "confidence": "",
        "x1": "",
        "y1": "",
        "x2": "",
        "y2": "",
    }


def rows_from_result(result, names):
    identifier, heading = parse_filename(result.path)
    image = os.path.basename(result.path)
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return [empty_row(identifier, heading, image)]

    xyxy = boxes.xyxy.cpu().numpy()
    cls_ids = boxes.cls.cpu().numpy().astype(int)
    confs = boxes.conf.cpu().numpy()
    rows = []
    for i, class_id in enumerate(cls_ids):
        rows.append(
            {
                "identifier": identifier,
                "heading": heading,
                "image": image,
                "class_id": int(class_id),
                "class_name": names[int(class_id)],
                "confidence": round(float(confs[i]), 4),
                "x1": round(float(xyxy[i][0]), 1),
                "y1": round(float(xyxy[i][1]), 1),
                "x2": round(float(xyxy[i][2]), 1),
                "y2": round(float(xyxy[i][3]), 1),
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description="Detect traffic signs in Street View images.")
    parser.add_argument(
        "--images",
        default=None,
        help="Folder of .jpg images (default: streetview_images next to this script).",
    )
    parser.add_argument(
        "--weights",
        default=None,
        help="Path to best.pt (default: best.pt next to this script).",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument(
        "--save-images",
        action="store_true",
        help="Also write boxed JPEGs to detections/annotated (uses more memory).",
    )
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    image_dir = Path(args.images) if args.images else script_dir / "streetview_images"
    weights = Path(args.weights) if args.weights else script_dir / "best.pt"
    out_dir = script_dir / "detections"
    annotated_dir = out_dir / "annotated"
    csv_path = out_dir / "detections.csv"

    images = sorted(image_dir.glob("*.jpg"))
    if not images:
        raise SystemExit(f"No .jpg files found in {image_dir}")
    if not weights.is_file():
        raise SystemExit(f"Weights not found: {weights}")

    out_dir.mkdir(parents=True, exist_ok=True)

    already_done = set()
    resume = csv_path.is_file() and csv_path.stat().st_size > 0
    if resume:
        existing = pd.read_csv(csv_path)
        already_done = set(existing["image"].dropna().astype(str))
        images = [path for path in images if path.name not in already_done]
        print(f"Resuming: {len(already_done)} images already in CSV, {len(images)} remaining.")

    if not images:
        print("Nothing left to process.")
        print(f"CSV: {csv_path}")
        return

    print(f"Loading model: {weights}")
    model = YOLO(str(weights))
    print(f"Classes ({len(model.names)}): {list(model.names.values())}")
    print(f"Running on {len(images)} image(s) in {image_dir}")
    print("Processing 4 images at a time. Boxed preview images are off unless --save-images is set.")

    detection_count = 0
    images_with_hits = 0
    processed = 0
    batch_size = 4
    total = len(images)

    csv_mode = "a" if resume else "w"
    with open(csv_path, csv_mode, newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        if not resume:
            writer.writeheader()
            csv_file.flush()

        for start in range(0, len(images), batch_size):
            batch = images[start : start + batch_size]
            results = model.predict(
                source=[str(p) for p in batch],
                conf=args.conf,
                stream=True,
                save=args.save_images,
                project=str(out_dir),
                name="annotated",
                exist_ok=True,
                verbose=False,
            )

            for result in results:
                rows = rows_from_result(result, model.names)
                writer.writerows(rows)
                csv_file.flush()
                processed += 1
                hits = [row for row in rows if row["class_name"] != ""]
                detection_count += len(hits)
                if hits:
                    images_with_hits += 1
                if processed % 50 == 0 or processed == total:
                    print(
                        f"Processed {processed}/{total} remaining images "
                        f"({detection_count} new detections so far)"
                    )
            gc.collect()

    detections = pd.read_csv(csv_path)
    hits = detections[detections["class_name"].notna() & (detections["class_name"] != "")]
    print("-" * 50)
    print(f"Images processed: {processed}")
    print(f"Detections (conf >= {args.conf}): {len(hits)}")
    print(f"Images with at least one detection: {images_with_hits}")
    if len(hits):
        print("Counts by class:")
        print(hits["class_name"].value_counts().to_string())
    print(f"\nAnnotated images: {annotated_dir}")
    print(f"CSV: {csv_path}")


if __name__ == "__main__":
    main()

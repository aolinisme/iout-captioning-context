import argparse
import json
from pathlib import Path

import numpy as np
from ultralytics import YOLO


def image_features(result, image_size):
    boxes = result.boxes
    width, height = image_size
    if len(boxes) == 0:
        return [0.0] * 8
    xyxy = boxes.xyxy.cpu().numpy()
    conf = boxes.conf.cpu().numpy()
    cls = boxes.cls.cpu().numpy().astype(int)
    areas = ((xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])) / max(width * height, 1)
    centers_x = ((xyxy[:, 0] + xyxy[:, 2]) * 0.5) / max(width, 1)
    centers_y = ((xyxy[:, 1] + xyxy[:, 3]) * 0.5) / max(height, 1)
    person_count = float(np.sum(cls == 0))
    animal_ids = {14, 15, 16, 17, 18, 19, 20, 21, 22, 23}
    animal_count = float(sum(1 for item in cls if int(item) in animal_ids))
    return [
        float(min(len(boxes), 10) / 10.0),
        float(conf.max()),
        float(conf.mean()),
        float(areas.sum()),
        float(areas.max()),
        float(np.mean(np.abs(centers_x - 0.5) + np.abs(centers_y - 0.5))),
        float(min(person_count, 5.0) / 5.0),
        float(min(animal_count, 5.0) / 5.0),
    ]


def main():
    parser = argparse.ArgumentParser(description="Precompute YOLOv11 objectness context features.")
    parser.add_argument("--root", default="uic_data")
    parser.add_argument("--splits", nargs="+", default=["uic_train", "uic_val", "uic_test"])
    parser.add_argument("--limit-per-split", type=int, default=0)
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    model = YOLO("yolo11n.pt")
    root = Path(args.root)
    context = {}
    summary = {}
    for split in args.splits:
        paths = sorted((root / split).glob("*.jpg"))
        if args.limit_per_split > 0:
            paths = paths[:args.limit_per_split]
        counts = []
        for path in paths:
            result = model(str(path), imgsz=640, conf=args.conf, verbose=False)[0]
            context[path.name] = image_features(result, result.orig_shape[::-1])
            counts.append(len(result.boxes))
        summary[split] = {
            "images": len(paths),
            "with_boxes": int(sum(c > 0 for c in counts)),
            "avg_boxes": float(sum(counts) / max(len(counts), 1)),
        }

    payload = {
        "feature_names": [
            "box_count_norm",
            "max_conf",
            "mean_conf",
            "area_sum",
            "area_max",
            "center_offset",
            "person_count_norm",
            "animal_count_norm",
        ],
        "conf": args.conf,
        "summary": summary,
        "context": context,
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

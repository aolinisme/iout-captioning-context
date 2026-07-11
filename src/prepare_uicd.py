import argparse
import json
import shutil
import zipfile
import random
import re
from pathlib import Path

import numpy as np


EXPECTED_ANNOTATIONS = [
    "uic_train_caption.json",
    "uic_val_caption.json",
    "uic_test_caption.json",
    "uic_train_ids.npy",
    "uic_val_ids.npy",
    "uic_test_ids.npy",
]


def image_sort_key(name):
    match = re.search(r"uic_img_(\d+)\.jpg$", name)
    if match:
        return int(match.group(1))
    return name


def find_child(root, name):
    matches = [p for p in root.rglob(name) if p.name == name]
    return matches[0] if matches else None


def copy_tree_contents(src, dst):
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        target = dst / item.name
        if item.is_dir():
            shutil.copytree(item, target, dirs_exist_ok=True)
        elif not target.exists() or item.stat().st_size != target.stat().st_size:
            shutil.copy2(item, target)


def parse_caption_lines(lines):
    captions = {}
    for line in lines:
        line = line.strip()
        if not line:
            continue
        image_part, caption = line.split(" ", 1)
        image_name = image_part.split("#", 1)[0]
        captions.setdefault(image_name, []).append(caption.strip())
    return captions


def write_coco(captions, image_names, path):
    images = []
    annotations = []
    ann_ids = []
    ann_id = 1
    for image_id, image_name in enumerate(image_names, start=1):
        images.append({"id": image_id, "file_name": image_name})
        for caption in captions[image_name]:
            annotations.append({
                "id": ann_id,
                "image_id": image_id,
                "caption": caption,
            })
            ann_ids.append(ann_id)
            ann_id += 1
    path.write_text(json.dumps({
        "images": images,
        "annotations": annotations,
        "type": "captions",
        "licenses": [],
        "info": {
            "description": "UICD local reproducible split generated from the official dataset zip.",
        },
    }, indent=2), encoding="utf-8")
    return np.array(ann_ids, dtype=np.int64)


def prepare_official_zip(zip_path, out, train_ratio, val_ratio, seed):
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        caption_name = next((n for n in names if n.endswith("/UIC-captions.txt")), None)
        image_names = [
            n for n in names
            if "/uic_224x224_image/" in n and n.lower().endswith(".jpg")
        ]
        if caption_name is None or not image_names:
            return None

        caption_lines = zf.read(caption_name).decode("utf-8", errors="replace").splitlines()
        captions = parse_caption_lines(caption_lines)
        by_base = {Path(n).name: n for n in image_names}
        image_bases = sorted(
            [name for name in by_base if name in captions],
            key=image_sort_key,
        )
        if not image_bases:
            raise RuntimeError("No images in uic_224x224_image matched UIC-captions.txt")

        rng = random.Random(seed)
        shuffled = image_bases[:]
        rng.shuffle(shuffled)
        n_total = len(shuffled)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)
        splits = {
            "train": sorted(shuffled[:n_train], key=image_sort_key),
            "val": sorted(shuffled[n_train:n_train + n_val], key=image_sort_key),
            "test": sorted(shuffled[n_train + n_val:], key=image_sort_key),
        }

        out.mkdir(parents=True, exist_ok=True)
        for split, split_images in splits.items():
            split_dir = out / f"uic_{split}"
            split_dir.mkdir(parents=True, exist_ok=True)
            for image_name in split_images:
                target = split_dir / image_name
                if not target.exists() or target.stat().st_size != zf.getinfo(by_base[image_name]).file_size:
                    with zf.open(by_base[image_name]) as src, target.open("wb") as dst:
                        shutil.copyfileobj(src, dst)

        ann_out = out / "annotations"
        ann_out.mkdir(parents=True, exist_ok=True)
        annotation_counts = {}
        for split, split_images in splits.items():
            ids = write_coco(captions, split_images, ann_out / f"uic_{split}_caption.json")
            np.save(ann_out / f"uic_{split}_ids.npy", ids)
            annotation_counts[split] = int(ids.shape[0])

        return {
            "source_format": "official_uicd_zip",
            "split_policy": f"local reproducible random split, seed={seed}, ratios={train_ratio}/{val_ratio}/{1 - train_ratio - val_ratio:.2f}",
            "out": str(out),
            "images": {split: len(items) for split, items in splits.items()},
            "annotations": annotation_counts,
            "caption_lines": len(caption_lines),
            "captioned_images": len(image_bases),
        }


def main():
    parser = argparse.ArgumentParser(description="Prepare the UICD dataset for UICM-SOFF.")
    parser.add_argument("--zip", required=True, help="Path to UIC(underwater image captioning dataset).zip")
    parser.add_argument("--out", default="uic_data", help="Output dataset directory")
    parser.add_argument("--work", default="../data_raw/uicd_extracted", help="Temporary extraction directory")
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=115201)
    args = parser.parse_args()

    zip_path = Path(args.zip).resolve()
    out = Path(args.out).resolve()
    work = Path(args.work).resolve()

    if not zip_path.exists():
        raise FileNotFoundError(zip_path)

    summary = prepare_official_zip(zip_path, out, args.train_ratio, args.val_ratio, args.seed)
    if summary is not None:
        print(json.dumps(summary, indent=2))
        return

    work.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(work)

    for split in ["uic_train", "uic_val", "uic_test"]:
        src = find_child(work, split)
        if src is None or not src.is_dir():
            raise FileNotFoundError(f"Could not find image folder {split} under {work}")
        copy_tree_contents(src, out / split)

    ann_out = out / "annotations"
    ann_out.mkdir(parents=True, exist_ok=True)
    for name in EXPECTED_ANNOTATIONS:
        src = find_child(work, name)
        if src is None:
            raise FileNotFoundError(f"Could not find annotation file {name} under {work}")
        shutil.copy2(src, ann_out / name)

    summary = {
        "out": str(out),
        "train_images": len(list((out / "uic_train").glob("*"))),
        "val_images": len(list((out / "uic_val").glob("*"))),
        "test_images": len(list((out / "uic_test").glob("*"))),
        "annotations": [str(ann_out / name) for name in EXPECTED_ANNOTATIONS],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

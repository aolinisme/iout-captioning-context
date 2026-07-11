import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from data import DataLoader, ImageField, TextField, UIC


def main():
    parser = argparse.ArgumentParser(description="Smoke test UICD loading and vocabulary building.")
    parser.add_argument("--img-root-path", default="./uic_data/")
    parser.add_argument("--annotation-folder", default="./uic_data/annotations")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--log", default="")
    args = parser.parse_args()

    config = SimpleNamespace(img_root_path=args.img_root_path)
    image_field = ImageField(config=config)
    text_field = TextField(
        init_token="<bos>",
        eos_token="<eos>",
        lower=True,
        tokenize="spacy",
        remove_punctuation=True,
        nopoints=False,
    )
    dataset = UIC(image_field, text_field, "/", args.annotation_folder, args.annotation_folder)
    train_dataset, val_dataset, test_dataset = dataset.splits
    text_field.build_vocab(train_dataset.text(), val_dataset.text(), min_freq=5)

    loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    images, image_ids, captions = next(iter(loader))
    summary = {
        "train_examples": len(train_dataset),
        "val_examples": len(val_dataset),
        "test_examples": len(test_dataset),
        "vocab_size": len(text_field.vocab),
        "batch_image_shape": list(images.shape),
        "batch_image_ids": list(image_ids),
        "batch_caption_shape": list(captions.shape),
        "first_decoded_caption": text_field.decode(captions[0]),
    }
    print(json.dumps(summary, indent=2))
    if args.log:
        path = Path(args.log)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

import json
import tempfile

import torch
from torch import nn

from models.uicnet import Transformer, TransformerDecoderLayer, encoders


class TinyBackbone(nn.Module):
    def forward(self, images):
        return torch.randn(images.shape[0], 2048, 7, 7, device=images.device)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_ids = ["uic_img000001.jpg", "uic_img000002.jpg"]
    boxes = {image_id: {"box": [([1, 2], [1, 2])]} for image_id in image_ids}

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(boxes, f)
        box_path = f.name

    old_cuda = torch.Tensor.cuda

    if device.type == "cpu":
        torch.Tensor.cuda = lambda self, *args, **kwargs: self
    try:
        vocab_size = 12
        pad_idx = 0
        bos_idx = 1
        model = Transformer(
            bos_idx,
            TinyBackbone(),
            encoders.Grid_Align_Dimension_reduction(
                file_saf_path=box_path,
                normalize_input=True,
                number_of_objects_threshold=1,
            ),
            encoders.Dual_Branch_Cross_Fusion(N=1, padding_idx=0, d_model=512),
            TransformerDecoderLayer(vocab_size, 16, 1, pad_idx, d_model=512),
        ).to(device)
        images = torch.randn(len(image_ids), 3, 224, 224, device=device)
        seq = torch.tensor([[bos_idx, 3, 4, 2], [bos_idx, 5, 6, 2]], device=device)
        out = model(mode="xe", img_id=(images, image_ids), seq=seq)
    finally:
        torch.Tensor.cuda = old_cuda

    print({
        "device": str(device),
        "output_shape": tuple(out.shape),
        "finite": bool(torch.isfinite(out).all().item()),
    })


if __name__ == "__main__":
    main()

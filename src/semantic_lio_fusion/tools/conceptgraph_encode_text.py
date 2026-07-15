#!/usr/bin/env python3
"""Encode text queries with ConceptGraph's OpenCLIP model.

This helper is intentionally standalone so the ROS node can run it inside the
ConceptGraph micromamba environment even when the active ROS Python environment
does not provide open_clip.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import open_clip


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="ViT-H-14")
    parser.add_argument("--pretrained", default="laion2b_s32b_b79k")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    if args.checkpoint:
        model, _, _ = open_clip.create_model_and_transforms(args.model, pretrained=None)
        open_clip.factory.load_checkpoint(model, args.checkpoint, strict=True)
    else:
        model, _, _ = open_clip.create_model_and_transforms(args.model, args.pretrained)
    model = model.to(device)
    model.eval()
    tokenizer = open_clip.get_tokenizer(args.model)

    tokens = tokenizer(args.text).to(device)
    with torch.no_grad():
        features = model.encode_text(tokens)
        features = features / features.norm(dim=-1, keepdim=True)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(output), features.detach().cpu().numpy().astype(np.float32))


if __name__ == "__main__":
    main()

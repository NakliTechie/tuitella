"""Lightweight 32x32 grayscale motion gate to skip VLM inference on unchanged frames."""

from __future__ import annotations

import io

from PIL import Image

THUMB_SIZE = (32, 32)


def frame_signature(jpeg_bytes: bytes) -> bytes:
    """Downsample a JPEG frame to a 32x32 8-bit grayscale signature (<0.3 ms)."""
    with Image.open(io.BytesIO(jpeg_bytes)) as img:
        return img.convert("L").resize(THUMB_SIZE, Image.Resampling.BILINEAR).tobytes()


def signature_diff(sig_a: bytes, sig_b: bytes) -> float:
    """Mean absolute pixel difference in [0.0, 1.0] between two frame signatures."""
    if len(sig_a) != len(sig_b) or not sig_a:
        return 1.0
    total = sum(abs(a - b) for a, b in zip(sig_a, sig_b, strict=True))
    return total / (len(sig_a) * 255.0)

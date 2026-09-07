"""Перцептивный хеш pHash (64 бита)."""
from __future__ import annotations

import io

import imagehash
from PIL import Image

from .models import ImageBlob


def compute_phash(blob: ImageBlob) -> int:
    """Нормализация → pHash → целое 64 бита."""
    with Image.open(io.BytesIO(blob.data)) as im:
        im = im.convert("RGB")
        h = imagehash.phash(im)
    return int(str(h), 16)


def phash_to_hex(value: int) -> str:
    return f"{value:016x}"


def phash_from_hex(hex_str: str) -> int:
    return int(hex_str, 16)


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()

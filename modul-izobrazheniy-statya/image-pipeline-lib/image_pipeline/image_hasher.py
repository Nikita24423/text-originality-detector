"""Перцептивный хеш pHash (64 бита) и расстояние Хэмминга."""
from __future__ import annotations

import io

import imagehash
from PIL import Image

from .models import ImageBlob


def compute_phash(blob: ImageBlob) -> int:
    """Картинка → pHash → целое 64 бита."""
    return compute_phash_bytes(blob.data)


def compute_phash_bytes(data: bytes) -> int:
    with Image.open(io.BytesIO(data)) as im:
        im = im.convert("RGB")
        digest = imagehash.phash(im)
    return int(str(digest), 16)


def phash_to_hex(value: int) -> str:
    return f"{value:016x}"


def phash_from_hex(hex_str: str) -> int:
    return int(hex_str, 16)


def hamming_distance(a: int, b: int) -> int:
    """Число различающихся бит: 0 — идентичны, 64 — полностью разные."""
    return (a ^ b).bit_count()

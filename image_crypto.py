
import argparse
import hashlib
import os
import sys
from typing import Tuple

import cv2
import numpy as np

def read_image(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img

def write_image(path: str, img: np.ndarray) -> None:
    ok = cv2.imwrite(path, img)
    if not ok:
        raise IOError(f"Failed to write image: {path}")

def key_to_byte(key: int) -> int:
    if not (0 <= key <= 255):
        raise ValueError("--key must be in [0, 255]")
    return int(key)

def key_to_seed(key: int) -> int:
    h = hashlib.sha256(str(key).encode("utf-8")).digest()
    return int.from_bytes(h[:4], byteorder="big", signed=False)

def xor_bytes(img: np.ndarray, k: int) -> np.ndarray:
    return np.bitwise_xor(img, np.uint8(k))

def make_permutation(n: int, seed: int) -> np.ndarray:
    rng = np.random.RandomState(seed)
    perm = np.arange(n, dtype=np.int64)
    rng.shuffle(perm)
    return perm

def invert_permutation(perm: np.ndarray) -> np.ndarray:
    inv = np.empty_like(perm)
    inv[perm] = np.arange(perm.size, dtype=perm.dtype)
    return inv

def shuffle_pixels(img: np.ndarray, seed: int, inverse: bool = False) -> np.ndarray:
    h, w = img.shape[:2]
    c = 1 if img.ndim == 2 else img.shape[2]
    flat = img.reshape(-1, c)
    n = flat.shape[0]
    perm = make_permutation(n, seed)
    if inverse:
        perm = invert_permutation(perm)
    shuffled = flat[perm]
    return shuffled.reshape(h, w, c) if c > 1 else shuffled.reshape(h, w)

def process(mode: str, in_path: str, out_path: str, key: int, use_shuffle: bool) -> None:
    img = read_image(in_path)
    kbyte = key_to_byte(key)
    seed = key_to_seed(key)

    if mode == "encrypt":
        out = xor_bytes(img, kbyte)
        if use_shuffle:
            out = shuffle_pixels(out, seed, inverse=False)
    elif mode == "decrypt":
        out = img
        if use_shuffle:
            out = shuffle_pixels(out, seed, inverse=True)
        out = xor_bytes(out, kbyte)
    else:
        raise ValueError("--mode must be encrypt or decrypt")

    write_image(out_path, out)

def parse_args():
    p = argparse.ArgumentParser(description="Image encryption via XOR and optional pixel shuffle.")
    p.add_argument("--mode", choices=["encrypt", "decrypt"], required=True)
    p.add_argument("--in", dest="inp", required=True, help="Input image path")
    p.add_argument("--out", dest="out", required=True, help="Output image path")
    p.add_argument("--key", type=int, required=True, help="Key (0-255)")
    p.add_argument("--shuffle", action="store_true", help="Enable key-seeded pixel shuffle")
    return p.parse_args()

def main():
    args = parse_args()
    if os.path.abspath(args.inp) == os.path.abspath(args.out):
        print("Input and output paths must differ.", file=sys.stderr)
        sys.exit(2)
    try:
        process(args.mode, args.inp, args.out, args.key, args.shuffle)
        print(f"✅ {args.mode.capitalize()}ed: {args.out}")
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()

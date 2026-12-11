"""Turn the public Stanford Dogs download into the Train/Valid/Test folders the training code reads.

    python split.py --images PATH/Images --out PATH/dogs [--valid 0.15] [--test 0.15] [--seed 0] [--link]

PATH/Images holds one folder per breed. Each breed's photos are shuffled with the seed and split on their own
(so every split has every breed): about --valid of them go to OUT/Valid/<breed>/, --test to OUT/Test/<breed>/,
the rest to OUT/Train/<breed>/. Files are copied, or hard-linked with --link (same disk only, no extra space).
OUT must be missing or empty. Standard library only.
"""
import argparse
import os
import random
import shutil
import sys
from pathlib import Path

PHOTOS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}


def split_counts(n, valid, test):
    """(n_valid, n_test) for a breed with n photos: at least one each while that leaves one for Train."""
    n_valid, n_test = max(1, round(n * valid)), max(1, round(n * test))
    while n_valid + n_test >= n and (n_valid > 1 or n_test > 1):
        if n_valid >= n_test and n_valid > 1:
            n_valid -= 1
        else:
            n_test -= 1
    return n_valid, n_test


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", required=True, help="folder with one sub-folder of photos per breed")
    p.add_argument("--out", required=True, help="folder to create Train/, Valid/ and Test/ in (must be empty)")
    p.add_argument("--valid", type=float, default=0.15, help="share of each breed for Valid (default 0.15)")
    p.add_argument("--test", type=float, default=0.15, help="share of each breed for Test (default 0.15)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--link", action="store_true", help="hard-link the photos instead of copying them")
    args = p.parse_args()
    if args.valid <= 0 or args.test <= 0 or args.valid + args.test >= 1:
        sys.exit("split.py: --valid and --test must be positive and add up to less than 1")
    images, out = Path(args.images), Path(args.out)
    breeds = sorted(d for d in images.iterdir() if d.is_dir()) if images.is_dir() else []
    if not breeds:
        sys.exit(f"split.py: no breed folders in {images}")
    if out.exists() and any(out.iterdir()):
        sys.exit(f"split.py: {out} is not empty; pick a new --out")

    place = os.link if args.link else shutil.copyfile
    counts = {"Train": 0, "Valid": 0, "Test": 0}
    for breed in breeds:
        files = sorted(f for f in breed.iterdir() if f.suffix.lower() in PHOTOS)
        random.Random(f"{args.seed}/{breed.name}").shuffle(files)
        n_valid, n_test = split_counts(len(files), args.valid, args.test)
        parts = {"Valid": files[:n_valid], "Test": files[n_valid:n_valid + n_test], "Train": files[n_valid + n_test:]}
        for split, chosen in parts.items():
            (out / split / breed.name).mkdir(parents=True)
            for f in chosen:
                place(f, out / split / breed.name / f.name)
            counts[split] += len(chosen)
    print(f"{len(breeds)} breeds into {out}: " + ", ".join(f"{s} {n}" for s, n in counts.items()))


if __name__ == "__main__":
    main()

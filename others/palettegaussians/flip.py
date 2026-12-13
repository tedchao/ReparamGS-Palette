"""
Compute FLIP between two folders of rendered images.

Pairs images by filename. Saves per-pair FLIP heatmaps and prints
mean / std across all matched pairs.
"""

import argparse
from pathlib import Path

import flip_evaluator as flip
import numpy as np
from PIL import Image


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ref",  required=True, help="reference image folder")
    p.add_argument("--test", required=True, help="test image folder")
    p.add_argument("--out",  default="renders/flip", help="output folder for FLIP heatmaps")
    p.add_argument("--ext",  default="png",        help="image extension to match (default: png)")
    return p.parse_args()


def main():
    args = parse_args()
    ref_dir = Path(args.ref)
    test_dir = Path(args.test)
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)

    print(f"reference: {ref_dir}")
    print(f"test:      {test_dir}")
    print(f"output:    {out_dir}")
    print()

    scores = []
    skipped = []
    for ref in sorted(ref_dir.glob(f"*.{args.ext}")):
        test = test_dir / ref.name
        if not test.exists():
            skipped.append(ref.name)
            continue
        heatmap, score, _ = flip.evaluate(str(ref), str(test), "LDR")
        scores.append(score)
        heatmap_u8 = (np.clip(heatmap, 0, 1) * 255).astype(np.uint8)
        Image.fromarray(heatmap_u8).save(out_dir / f"flip_{ref.name}")
        print(f"  {ref.name}: {score:.4f}")

    if skipped:
        print(f"\nskipped {len(skipped)} files with no match in {test_dir}:")
        for name in skipped[:10]:
            print(f"  {name}")
        if len(skipped) > 10:
            print(f"  ...and {len(skipped) - 10} more")

    if not scores:
        print("\nno pairs matched — check your folder paths and filenames")
        return

    arr = np.array(scores)
    print(f"\n{len(arr)} pairs")
    print(f"mean FLIP: {arr.mean():.4f}")
    print(f"std FLIP:  {arr.std():.4f}")
    print(f"min FLIP:  {arr.min():.4f}  ({sorted(ref_dir.glob(f'*.{args.ext}'))[arr.argmin()].name})")
    print(f"max FLIP:  {arr.max():.4f}  ({sorted(ref_dir.glob(f'*.{args.ext}'))[arr.argmax()].name})")


if __name__ == "__main__":
    main()
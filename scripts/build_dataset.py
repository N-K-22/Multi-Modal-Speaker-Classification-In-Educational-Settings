"""Step 1: build the shared dataset manifest (+ stratified splits) and optionally pre-compute the preprocessing cache."""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse

from src.cli import BO, setup_logging
from src.dataset import DEFAULT_TRANSCRIPT_TEMPLATE, build_manifest, describe_splits, make_splits
from src.gpu_storage import set_seed
from src.preprocessing import warm_cache


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audio-glob", required=True, help='e.g. "data/ed_wav/*/*.wav" or a directory')
    p.add_argument("--transcript-template", default=DEFAULT_TRANSCRIPT_TEMPLATE,
                   help="Excel path with a {file} placeholder for the recording number")
    p.add_argument("--out-root", default="outputs")
    p.add_argument("-s", "--seed", type=int, default=42)
    p.add_argument("-f", "--file", default="logging.txt")
    p.add_argument("--encoder-frac", type=float, default=0.5,
                   help="share of data used ONLY for encoder fine-tuning (the rest is for multimodal train/val/test)")
    p.add_argument("--max-files", type=int, default=0)
    p.add_argument("--warm-cache", action=BO, default=True, help="pre-compute waveforms (denoised + raw)")
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    setup_logging(a.file)
    set_seed(a.seed)
    df = build_manifest(a.audio_glob, a.transcript_template, max_files=a.max_files or None)
    if df.empty:
        raise SystemExit("[DATASET] Nothing usable found - check --audio-glob / --transcript-template")
    df = make_splits(df, seed=a.seed, encoder_frac=a.encoder_frac)
    os.makedirs(a.out_root, exist_ok=True)
    path = f"{a.out_root}/manifest.csv"
    df.to_csv(path, index=False)
    describe_splits(df)
    print(f"[DATASET] Manifest saved to {path}")
    if a.warm_cache:
        cache = a.cache_dir or f"{a.out_root}/cache"
        for dn in (True, False):
            warm_cache(df.audio_path.tolist(), denoise=dn, cache_dir=cache, workers=a.workers)


if __name__ == "__main__":
    main()

"""Attention-based fusion models (cross attention, dual head attention, multi-head output concatenation).
Each is trained with the same encoders/data as concat+MLP; best weights per type are saved as .pt."""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse

from src.attention_models import ATTENTION_TYPES
from src.cli import add_common_args, data_cfg, resolve_paths, setup_logging, train_cfg
from src.multimodal_trainer import sweep_fusion_dims


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--fusion-types", nargs="+", choices=ATTENTION_TYPES, default=list(ATTENTION_TYPES))
    p.add_argument("--attn-dim", type=int, default=256)
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--keep-fusion-residual", action=argparse.BooleanOptionalAction, default=True,
                   help="also concatenate pooled [text;audio] vectors to the attention output")
    a = resolve_paths(p.parse_args())
    setup_logging(a.file)
    kw = dict(dropout=a.dropout, unfreeze_last=a.unfreeze_last, audio_pool=a.audio_pool, text_pool=a.text_pool,
              attn_dim=a.attn_dim, num_heads=a.num_heads, keep_fusion_residual=a.keep_fusion_residual)
    for t in a.fusion_types:
        sweep_fusion_dims(t, a.fusion_dims, kw, data_cfg(a), train_cfg(a),
                          f"{a.out_root}/results", f"{a.out_root}/best_models")


if __name__ == "__main__":
    main()

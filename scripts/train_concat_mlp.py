"""Concatenation + MLP multimodal model (the core fusion model): sweep fusion dims, save best weights as .pt."""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse

from src.cli import add_common_args, data_cfg, resolve_paths, setup_logging, train_cfg
from src.multimodal_trainer import sweep_fusion_dims


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--modality", choices=["both", "audio", "text"], default="both")
    a = resolve_paths(p.parse_args())
    setup_logging(a.file)
    kw = dict(dropout=a.dropout, unfreeze_last=a.unfreeze_last, audio_pool=a.audio_pool,
              text_pool=a.text_pool, modality=a.modality)
    tag = "concat_mlp" if a.modality == "both" else f"concat_mlp_{a.modality}_only"
    sweep_fusion_dims("concat_mlp", a.fusion_dims, kw, data_cfg(a), train_cfg(a),
                      f"{a.out_root}/results", f"{a.out_root}/best_models", tag=tag)


if __name__ == "__main__":
    main()

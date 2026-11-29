"""Argument helpers + logging shared by all scripts."""
import argparse
import logging
import os
import sys

from .multimodal_trainer import DataConfig, TrainConfig
from .terminal_tracking import PrintToLogger

BO = argparse.BooleanOptionalAction


def add_common_args(p):
    g = p.add_argument_group("common")
    g.add_argument("-s", "--seed", type=int, default=42, help="Defaults to a seed value of 42")
    g.add_argument("-f", "--file", type=str, default="logging.txt", help="Log file (stdout is mirrored into it)")
    g.add_argument("--out-root", default="outputs")
    g.add_argument("--manifest", default=None, help="default: <out-root>/manifest.csv")
    g.add_argument("--cache-dir", default=None, help="default: <out-root>/cache")
    g.add_argument("--audio-encoder", default=None, help="fine-tuned audio encoder folder (default <out-root>/checkpoints/audio_encoder)")
    g.add_argument("--text-encoder", default=None, help="fine-tuned text encoder folder (default <out-root>/checkpoints/text_encoder)")
    g.add_argument("--max-samples", type=int, default=0, help="subsample each split (smoke tests)")
    g.add_argument("--batch-size", type=int, default=16)
    g.add_argument("--num-workers", type=int, default=2)
    pre = p.add_argument_group("preprocessing toggles")
    pre.add_argument("--denoise", action=BO, default=True, help="noise reduction on/off")
    pre.add_argument("--audio-masking", action=BO, default=False, help="time-masking augmentation (train split only) on/off")
    pre.add_argument("--mask-ratio", type=float, default=0.2, help="share of audio patches zeroed out when masking is on")
    pre.add_argument("--mask-patch-ms", type=float, default=50.0, help="patch length in ms")
    pre.add_argument("--mask-prob", type=float, default=0.8, help="probability a training clip is masked")
    pre.add_argument("--max-audio-seconds", type=float, default=5.0)
    t = p.add_argument_group("training")
    t.add_argument("--epochs", type=int, default=15)
    t.add_argument("--lr-head", type=float, default=3e-4)
    t.add_argument("--lr-encoder", type=float, default=1e-5)
    t.add_argument("--weight-decay", type=float, default=0.01)
    t.add_argument("--patience", type=int, default=5, help="early stopping: epochs without validation improvement before stopping")
    t.add_argument("--min-delta", type=float, default=0.0, help="early stopping: minimum improvement that counts")
    t.add_argument("--amp", action=BO, default=True)
    t.add_argument("--select-metric", default="loss", help="validation metric monitored for early stopping / best epoch (loss|f1_macro|accuracy|balanced_accuracy|mcc)")
    t.add_argument("--class-weight", action=BO, default=False)
    m = p.add_argument_group("model")
    m.add_argument("--fusion-dims", type=int, nargs="+", default=[256, 512, 768, 1024])
    m.add_argument("--dropout", type=float, default=0.3)
    m.add_argument("--unfreeze-last", type=int, default=2, help="# of last encoder layers trained (0 = frozen encoders)")
    m.add_argument("--audio-pool", choices=["max", "mean"], default="max")
    m.add_argument("--text-pool", choices=["cls", "mean"], default="cls")
    return p


def resolve_paths(a):
    r = a.out_root
    a.manifest = a.manifest or f"{r}/manifest.csv"
    a.cache_dir = a.cache_dir or f"{r}/cache"
    a.audio_encoder = a.audio_encoder or f"{r}/checkpoints/audio_encoder"
    a.text_encoder = a.text_encoder or f"{r}/checkpoints/text_encoder"
    return a


def data_cfg(a):
    return DataConfig(manifest=a.manifest, cache_dir=a.cache_dir, audio_encoder=a.audio_encoder,
                      text_encoder=a.text_encoder, denoise=a.denoise, audio_masking=a.audio_masking,
                      mask_ratio=a.mask_ratio, mask_patch_ms=a.mask_patch_ms, mask_prob=a.mask_prob,
                      max_audio_seconds=a.max_audio_seconds, batch_size=a.batch_size,
                      num_workers=a.num_workers, max_samples=a.max_samples)


def train_cfg(a):
    return TrainConfig(epochs=a.epochs, lr_head=a.lr_head, lr_encoder=a.lr_encoder,
                       weight_decay=a.weight_decay, patience=a.patience, min_delta=a.min_delta, amp=a.amp,
                       select_metric=a.select_metric, class_weight=a.class_weight, seed=a.seed)


def setup_logging(log_file):
    os.makedirs(os.path.dirname(os.path.abspath(log_file)), exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s", force=True,
                        handlers=[logging.FileHandler(log_file, mode="w"), logging.StreamHandler(sys.stdout)])
    sys.stdout = PrintToLogger(sys.stdout)
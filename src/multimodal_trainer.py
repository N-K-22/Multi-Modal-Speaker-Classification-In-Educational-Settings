"""Training / evaluation loop shared by concat+MLP, the attention models and the ablation study."""
import copy
import json
import os
import shutil
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoFeatureExtractor, AutoTokenizer

from .attention_models import build_model
from .dataset import MultimodalCollator, SpeakerDataset, get_split, load_manifest
from .gpu_storage import select_device, set_seed
from .metrics import compute_full_metrics, display_matrix
from .preprocessing import AudioMaskConfig, AudioMasker


@dataclass
class DataConfig:
    manifest: str = "outputs/manifest.csv"
    cache_dir: str = "outputs/cache"
    audio_encoder: str = "outputs/checkpoints/audio_encoder"   # also provides the feature extractor
    text_encoder: str = "outputs/checkpoints/text_encoder"     # also provides the tokenizer
    denoise: bool = True
    audio_masking: bool = False          # <- toggle for the audio-masking preprocessing feature
    mask_ratio: float = 0.2              # share of audio patches zeroed (train split only)
    mask_patch_ms: float = 50.0
    mask_prob: float = 0.8
    max_audio_seconds: float = 5.0
    max_text_length: int = 128
    batch_size: int = 16
    num_workers: int = 2
    max_samples: int = 0                 # >0 = smoke-test subsample


@dataclass
class TrainConfig:
    epochs: int = 15
    lr_head: float = 3e-4
    lr_encoder: float = 1e-5
    weight_decay: float = 0.01
    patience: int = 5                    # EARLY STOPPING: stop after this many epochs without validation improvement
    min_delta: float = 0.0               # minimum improvement that counts (same unit as select_metric)
    grad_clip: float = 1.0
    amp: bool = True
    select_metric: str = "loss"          # monitored on VALIDATION for early stopping + best-epoch choice ('loss' = minimise)
    class_weight: bool = False
    seed: int = 42


def load_splits(dc: DataConfig, seed=42):
    df = load_manifest(dc.manifest)
    cap = dc.max_samples or None
    return {s: get_split(df, "downstream", s, (cap if s == "train" else (cap // 2 if cap else None)), seed)
            for s in ("train", "val", "test")}


def _loader(df, dc, extractor, tokenizer, train, seed):
    masker = None
    if train and dc.audio_masking:
        masker = AudioMasker(AudioMaskConfig(True, dc.mask_ratio, dc.mask_patch_ms, dc.mask_prob, seed))
    ds = SpeakerDataset(df, "multimodal", denoise=dc.denoise, masker=masker, cache_dir=dc.cache_dir)
    coll = MultimodalCollator(extractor, tokenizer, max_audio_seconds=dc.max_audio_seconds,
                              max_text_length=dc.max_text_length)
    g = torch.Generator()
    g.manual_seed(seed)
    dl = DataLoader(ds, batch_size=dc.batch_size, shuffle=train, collate_fn=coll, generator=g,
                    num_workers=dc.num_workers, pin_memory=torch.cuda.is_available())
    return ds, dl


def _to_device(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def evaluate(model, loader, device, criterion, amp=False):
    model.eval()
    ys, preds, probs, total, n = [], [], [], 0.0, 0
    t0 = time.time()
    for batch in loader:
        batch = _to_device(batch, device)
        labels = batch.pop("labels")
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(batch)
        logits = logits.float()
        total += criterion(logits, labels).item() * len(labels)
        n += len(labels)
        probs.append(torch.softmax(logits, -1).cpu().numpy())
        preds.append(logits.argmax(-1).cpu().numpy())
        ys.append(labels.cpu().numpy())
    y, p, pr = np.concatenate(ys), np.concatenate(preds), np.concatenate(probs)
    m = compute_full_metrics(y, p, pr)
    m["loss"] = total / max(n, 1)
    m["infer_ms_per_sample"] = 1000 * (time.time() - t0) / max(n, 1)
    return m, y, p, pr


def _score(metrics, select):
    return -metrics["loss"] if select == "loss" else metrics.get(select, float("-inf"))


def run_experiment(model_type, model_kwargs, dc: DataConfig, tc: TrainConfig, run_name="run",
                   save_path=None, splits=None, device=None, verbose=True, confusion_png=None):
    """Train one model, pick the best epoch on validation, report TEST metrics of that epoch.
    Returns a JSON-serialisable dict. save_path -> best weights saved as .pt (+ .json sidecar)."""
    device = device or select_device()
    set_seed(tc.seed)
    splits = splits or load_splits(dc, tc.seed)
    extractor = AutoFeatureExtractor.from_pretrained(dc.audio_encoder)
    tokenizer = AutoTokenizer.from_pretrained(dc.text_encoder)
    tr_ds, tr_dl = _loader(splits["train"], dc, extractor, tokenizer, True, tc.seed)
    _, va_dl = _loader(splits["val"], dc, extractor, tokenizer, False, tc.seed)
    _, te_dl = _loader(splits["test"], dc, extractor, tokenizer, False, tc.seed)

    model = build_model(model_type, dc.audio_encoder, dc.text_encoder, **model_kwargs).to(device)
    print(model.describe())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameter_groups(tc.lr_head, tc.lr_encoder), weight_decay=tc.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", patience=2, factor=0.5)
    weight = None
    if tc.class_weight:
        cnt = np.bincount(tr_ds.labels(), minlength=2).astype(np.float64)
        weight = torch.tensor(cnt.sum() / (2 * np.maximum(cnt, 1)), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight)
    amp = tc.amp and device.type == "cuda"
    try:
        scaler = torch.amp.GradScaler(device.type, enabled=amp)
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=amp)
    params = [p for g in opt.param_groups for p in g["params"]]

    best, best_state, best_epoch, bad, history = None, None, -1, 0, []
    best_score, stopped_early = float("-inf"), False
    t_start = time.time()
    for epoch in range(tc.epochs):
        model.train()
        tr_ds.set_epoch(epoch)
        run_loss, seen = 0.0, 0
        for batch in tr_dl:
            batch = _to_device(batch, device)
            labels = batch.pop("labels")
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(batch)
            loss = criterion(logits.float(), labels)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, tc.grad_clip)
            scaler.step(opt)
            scaler.update()
            run_loss += loss.item() * len(labels)
            seen += len(labels)
        val, *_ = evaluate(model, va_dl, device, criterion, amp)
        sched.step(val["loss"])
        history.append({"epoch": epoch, "train_loss": run_loss / max(seen, 1),
                        "val_loss": val["loss"], "val_accuracy": val["accuracy"], "val_f1_macro": val["f1_macro"]})
        if verbose:
            print(f"[MODEL TRAINING] {run_name} epoch {epoch}: train_loss={history[-1]['train_loss']:.4f} "
                  f"val_loss={val['loss']:.4f} val_acc={val['accuracy']:.4f} val_f1_macro={val['f1_macro']:.4f}")
        score = _score(val, tc.select_metric)
        if best is None or score > best_score + tc.min_delta:       # genuine improvement
            best, best_score, best_epoch, bad = val, score, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if verbose:
                print(f"[MODEL TRAINING] new best at epoch {epoch} (val {tc.select_metric})")
        else:
            bad += 1
            if bad >= tc.patience:                                   # early stopping -> prevents overfitting
                stopped_early = True
                print(f"[MODEL TRAINING] {run_name}: EARLY STOPPING at epoch {epoch} "
                      f"(no val-{tc.select_metric} improvement for {tc.patience} epochs; best epoch {best_epoch})")
                break
    train_seconds = time.time() - t_start

    model.load_state_dict(best_state)
    test, y, p, _ = evaluate(model, te_dl, device, criterion, amp)
    if verbose:
        print(f"[MODEL TEST] {run_name}: " + ", ".join(
            f"{k}={test[k]:.4f}" for k in ("accuracy", "balanced_accuracy", "f1_macro", "mcc", "roc_auc")))
        display_matrix(y, p, save_path=confusion_png)

    result = {"run_name": run_name, "model_type": model_type, "model_kwargs": model_kwargs,
              "data_config": asdict(dc), "train_config": asdict(tc),
              "best_epoch": best_epoch, "epochs_run": len(history), "early_stopped": stopped_early, "history": history,
              "fusion_stage": model.intermediate_fusion.fusion_stage,
              "fusion_module": type(model.intermediate_fusion).__name__,
              "val": best, "test": test, "trainable_params": n_train, "total_params": n_total,
              "train_seconds": train_seconds,
              "split_sizes": {k: len(v) for k, v in splits.items()}, "weights": None}
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        torch.save(best_state, save_path)
        result["weights"] = save_path
        with open(os.path.splitext(save_path)[0] + ".json", "w") as f:
            json.dump(result, f, indent=2, default=float)
    del model, opt, best_state
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def sweep_fusion_dims(model_type, fusion_dims, base_kwargs, dc, tc, out_dir, best_dir, tag=None):
    """Train one model per fusion_dim, keep the best (by validation metric) as best_dir/<model_type>_best.pt."""
    tag = tag or model_type
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(best_dir, exist_ok=True)
    splits, device, results, best = load_splits(dc, tc.seed), select_device(), [], None
    for fd in fusion_dims:
        print(f"[MODEL] {tag}: fusion_dim={fd}")
        tmp = os.path.join(out_dir, f"{tag}_fd{fd}.pt")
        done_json = os.path.splitext(tmp)[0] + ".json"
        if os.path.exists(tmp) and os.path.exists(done_json):          # resume after a crash / requeue
            print(f"[MODEL] {tag}: fusion_dim={fd} already finished -> reusing")
            r = json.load(open(done_json))
            results.append(r)
            if best is None or _score(r["val"], tc.select_metric) > _score(best["val"], tc.select_metric):
                best = r
            continue
        r = run_experiment(model_type, {**base_kwargs, "fusion_dim": fd}, dc, tc, f"{tag}_fd{fd}",
                           save_path=tmp, splits=splits, device=device,
                           confusion_png=os.path.join(out_dir, f"{tag}_fd{fd}_confusion.png"))
        results.append(r)
        if best is None or _score(r["val"], tc.select_metric) > _score(best["val"], tc.select_metric):
            best = r
    for r in results:   # keep only the winner's weights
        if r is not best and r["weights"] and os.path.exists(r["weights"]):
            os.remove(r["weights"])
    dst = os.path.join(best_dir, f"{tag}_best.pt")
    shutil.copyfile(best["weights"], dst)
    best = {**best, "weights": dst}
    with open(os.path.join(best_dir, f"{tag}_best.json"), "w") as f:
        json.dump(best, f, indent=2, default=float)
    with open(os.path.join(out_dir, f"{tag}_sweep.json"), "w") as f:
        json.dump([{k: v for k, v in r.items() if k != "history"} for r in results], f, indent=2, default=float)
    print(f"[MODEL] BEST {tag}: fusion_dim={best['model_kwargs']['fusion_dim']} "
          f"val_f1={best['val']['f1_macro']:.4f} test_f1={best['test']['f1_macro']:.4f} -> {dst}")
    return best


def load_best_model(json_path, device=None):
    """Rebuild a saved model from its .json sidecar and load its .pt weights."""
    with open(json_path) as f:
        info = json.load(f)
    dc = info["data_config"]
    model = build_model(info["model_type"], dc["audio_encoder"], dc["text_encoder"], **info["model_kwargs"])
    model.load_state_dict(torch.load(info["weights"], map_location="cpu"))
    return model.to(device or "cpu").eval(), info
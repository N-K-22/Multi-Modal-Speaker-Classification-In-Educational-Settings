"""Ablation study for the multimodal architecture.

One-factor-at-a-time: a BASELINE config is trained, then every feature is changed on its own (modality, fusion
method, fusion dim, dropout, encoder unfreezing, noise reduction, audio masking, pooling, class weighting,
LayerNorm, attention-specific knobs). Every config is repeated over several seeds. Results are written to a
labelled paper-ready .txt (aligned tables + LaTeX), plus .csv / .json.

    python scripts/ablation_study.py --label my_paper_v1 --seeds 42 43 44
"""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse
import datetime
import hashlib
import json

import numpy as np
import pandas as pd

from src.attention_models import ATTENTION_TYPES, MODEL_TYPES
from src.cli import add_common_args, data_cfg, resolve_paths, setup_logging, train_cfg
from src.gpu_storage import select_device
from src.multimodal_trainer import load_splits, run_experiment

BASELINE = dict(model_type="concat_mlp", modality="both", fusion_dim=512, dropout=0.3, unfreeze_last=2,
                denoise=True, audio_masking=False, mask_ratio=0.2, mask_patch_ms=50.0, audio_pool="max", text_pool="cls", class_weight=False,
                use_layernorm=True, attn_dim=256, num_heads=4, keep_fusion_residual=True)

# (factor name, config key, alternative values, applies to model types or None = all)
FACTORS = [
    ("architecture", "model_type", list(MODEL_TYPES), {"concat_mlp"}),   # fusion-method comparison (run once)
    ("modality", "modality", ["audio", "text"], {"concat_mlp"}),
    ("fusion_dim", "fusion_dim", [256, 768, 1024], None),
    ("dropout", "dropout", [0.0, 0.1, 0.5], None),
    ("unfreeze_last", "unfreeze_last", [0, 4], None),
    ("denoise", "denoise", [False], None),
    ("audio_masking", "audio_masking", [True], None),
    ("mask_ratio", "mask_ratio", [0.1, 0.4], None),          # implies audio_masking=True
    ("mask_patch_ms", "mask_patch_ms", [20.0, 200.0], None),  # implies audio_masking=True
    ("audio_pool", "audio_pool", ["mean"], None),
    ("text_pool", "text_pool", ["mean"], None),
    ("layernorm", "use_layernorm", [False], None),
    ("fusion_residual", "keep_fusion_residual", [False], set(ATTENTION_TYPES)),
    ("num_heads", "num_heads", [1, 8], set(ATTENTION_TYPES)),
    ("attn_dim", "attn_dim", [128, 512], set(ATTENTION_TYPES)),
]
DATA_KEYS, TRAIN_KEYS = {"denoise", "audio_masking", "mask_ratio", "mask_patch_ms"}, {"class_weight"}
IMPLIES = {"mask_ratio": {"audio_masking": True}, "mask_patch_ms": {"audio_masking": True}}

METRICS = [("accuracy", "Acc"), ("balanced_accuracy", "BalAcc"), ("f1_macro", "F1-macro"), ("f1_weighted", "F1-wtd"),
           ("precision_macro", "P-macro"), ("recall_macro", "R-macro"), ("mcc", "MCC"), ("cohen_kappa", "Kappa"),
           ("roc_auc", "AUROC"), ("pr_auc", "AUPRC")]
PER_CLASS = [("precision_teacher", "P-Teach"), ("recall_teacher", "R-Teach"), ("f1_teacher", "F1-Teach"),
             ("precision_student", "P-Stud"), ("recall_student", "R-Stud"), ("f1_student", "F1-Stud"),
             ("specificity", "Specif.")]


def build_configs(baseline_type, only=None, skip=None):
    base = {**BASELINE, "model_type": baseline_type}
    cfgs = [("baseline", "baseline", "-", base)]
    for factor, key, values, applies in FACTORS:
        if (only and factor not in only) or (skip and factor in skip):
            continue
        if applies is not None and baseline_type not in applies:
            continue
        for v in values:
            if base[key] == v:
                continue
            cfgs.append((f"{factor}={v}", factor, v, {**base, key: v, **IMPLIES.get(factor, {})}))
    return cfgs


def run_id(name, cfg, seed):
    h = hashlib.md5(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:8]
    return f"{name.replace('=', '-').replace('/', '_')}_{h}_seed{seed}"


def run_one(cfg, seed, dc_base, tc_base, splits, device, runs_dir, name, resume):
    rid = run_id(name, cfg, seed)
    path = os.path.join(runs_dir, rid + ".json")
    if resume and os.path.exists(path):
        print(f"[ABLATION] resume: {rid}")
        return json.load(open(path))
    dc = type(dc_base)(**{**dc_base.__dict__, **{k: cfg[k] for k in DATA_KEYS}})
    tc = type(tc_base)(**{**tc_base.__dict__, "seed": seed, **{k: cfg[k] for k in TRAIN_KEYS}})
    mk = {k: v for k, v in cfg.items() if k not in DATA_KEYS | TRAIN_KEYS | {"model_type"}}
    res = run_experiment(cfg["model_type"], mk, dc, tc, rid, splits=splits, device=device, verbose=False)
    res["history"] = res["history"][-1:]   # keep files small
    res["ablation_name"] = name
    with open(path, "w") as f:
        json.dump(res, f, indent=2, default=float)
    t = res["test"]
    print(f"[ABLATION] {rid}: acc={t['accuracy']:.4f} f1_macro={t['f1_macro']:.4f} mcc={t['mcc']:.4f}")
    return res


# ------------------------------------------------------------------------------ reporting
def _ms(vals):
    v = np.array([x for x in vals if x is not None and not np.isnan(x)], dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan")
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def aggregate(groups):
    rows = []
    for g in groups:
        runs = g["runs"]
        row = {"baseline": g["baseline"], "config": g["label"], "factor": g["factor"], "value": g["value"],
               "n_seeds": len(runs)}
        for key, _ in METRICS + PER_CLASS:
            row[key], row[key + "_std"] = _ms([r["test"].get(key) for r in runs])
        for key in ("tn", "fp", "fn", "tp"):
            row[key] = int(sum(r["test"].get(key, 0) for r in runs))
        row["val_f1_macro"], _ = _ms([r["val"]["f1_macro"] for r in runs])
        row["trainable_params_M"] = runs[0]["trainable_params"] / 1e6
        row["train_min"], _ = _ms([r["train_seconds"] / 60 for r in runs])
        row["infer_ms"], _ = _ms([r["test"].get("infer_ms_per_sample") for r in runs])
        row["best_epoch"], _ = _ms([r["best_epoch"] for r in runs])
        row["epochs_run"], _ = _ms([r["epochs_run"] for r in runs])
        row["early_stop_pct"] = 100.0 * float(np.mean([bool(r.get("early_stopped", False)) for r in runs]))
        rows.append(row)
    return pd.DataFrame(rows)


def text_table(headers, rows):
    w = [max(len(str(h)), *(len(str(r[i])) for r in rows)) for i, h in enumerate(headers)]
    line = "+-" + "-+-".join("-" * x for x in w) + "-+"
    fmt = lambda r: "| " + " | ".join(str(c).ljust(w[i]) for i, c in enumerate(r)) + " |"
    return "\n".join([line, fmt(headers), line, *(fmt(r) for r in rows), line])


def latex_table(df, cols, caption, label):
    esc = lambda s: str(s).replace("_", r"\_").replace("%", r"\%")
    best = {k: np.nanmax(df[k].values) for k, _ in cols}
    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule",
             "Configuration & " + " & ".join(h for _, h in cols) + r" \\", r"\midrule"]
    for _, r in df.iterrows():
        cells = []
        for k, _ in cols:
            s = f"{r[k]:.3f}" + (f"$\\pm${r[k + '_std']:.3f}" if r["n_seeds"] > 1 else "")
            cells.append(r"\textbf{" + s + "}" if abs(r[k] - best[k]) < 1e-12 else s)
        lines.append(esc(r["config"]) + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\end{table}"]
    return "\n".join(lines)


def write_report(groups, df, meta, out_prefix):
    pm = lambda r, k: f"{r[k]:.3f}" + (f"±{r[k + '_std']:.3f}" if r["n_seeds"] > 1 else "")
    out = []
    out += ["=" * 100, f"ABLATION STUDY: {meta['label']}", "=" * 100,
            f"Generated        : {meta['date']}", f"Seeds            : {meta['seeds']}  (mean ± sample std over seeds)",
            f"Epochs (max)     : {meta['epochs']}",
            f"Early stopping   : monitored on VALIDATION {meta['select_metric']}, patience={meta['patience']}, min_delta={meta['min_delta']} (best epoch restored)",
            f"Fusion stage     : every model = encoders -> INTERMEDIATE fusion module -> classifier (concat_mlp | cross_attention | dual_head | multihead_concat)",
            f"Model selection  : best epoch on VALIDATION {meta['select_metric']}; all numbers below are TEST-set",
            f"Split sizes      : {meta['splits']}",
            f"Classes          : 0=Teacher, 1=Student (Student = positive class for AUROC/AUPRC/TP/FP)",
            f"Baseline configs : {meta['baselines']}", f"Baseline detail  : {json.dumps(BASELINE)}", ""]
    for b, sub in df.groupby("baseline", sort=False):
        base = sub[sub.config == "baseline"].iloc[0]
        sub = sub.copy()
        sub["d_f1"] = sub["f1_macro"] - base["f1_macro"]
        out += ["-" * 100, f"BASELINE = {b}", "-" * 100, "",
                f"Table A. Overall test performance - baseline '{b}' (Δ = change in macro-F1 vs. baseline)"]
        hdr = ["Configuration"] + [h for _, h in METRICS] + ["ΔF1-mac"]
        rows = [[r["config"]] + [pm(r, k) for k, _ in METRICS] + [f"{r['d_f1']:+.3f}"] for _, r in sub.iterrows()]
        out += [text_table(hdr, rows), "", f"Table B. Per-class test performance - baseline '{b}'"]
        hdr = ["Configuration"] + [h for _, h in PER_CLASS]
        rows = [[r["config"]] + [pm(r, k) for k, _ in PER_CLASS] for _, r in sub.iterrows()]
        out += [text_table(hdr, rows), "",
                f"Table C. Confusion counts (summed over seeds) and cost - baseline '{b}'"]
        hdr = ["Configuration", "TN", "FP", "FN", "TP", "Val F1-mac", "Trainable params (M)", "Train min", "ms/sample", "Best epoch", "Epochs run", "Early-stopped %"]
        rows = [[r["config"], r.tn, r.fp, r.fn, r.tp, f"{r.val_f1_macro:.3f}", f"{r.trainable_params_M:.2f}",
                 f"{r.train_min:.1f}", f"{r.infer_ms:.1f}", f"{r.best_epoch:.1f}", f"{r.epochs_run:.1f}", f"{r.early_stop_pct:.0f}"] for _, r in sub.iterrows()]
        out += [text_table(hdr, rows), ""]
        cols = [("accuracy", "Acc"), ("balanced_accuracy", "BalAcc"), ("f1_macro", "F1"), ("mcc", "MCC"), ("roc_auc", "AUROC")]
        tag = b.replace("_", "-")
        out += [f"LaTeX (booktabs, best value per column in bold) - baseline '{b}'", "",
                latex_table(sub, cols, f"Ablation study with the {b.replace('_', ' ')} baseline (test set, mean $\\pm$ std over {len(meta['seeds'])} seeds).",
                            f"tab:ablation-{tag}"), ""]
    text = "\n".join(out)
    with open(out_prefix + ".txt", "w", encoding="utf-8") as f:
        f.write(text)
    df.to_csv(out_prefix + ".csv", index=False)
    with open(out_prefix + ".json", "w") as f:
        json.dump([{"baseline": g["baseline"], "config": g["label"], "runs": [
            {k: r[k] for k in ("run_name", "test", "val", "best_epoch", "train_seconds", "trainable_params", "model_kwargs")}
            for r in g["runs"]]} for g in groups], f, indent=2, default=float)
    print(text)
    print(f"[ABLATION] Report written to {out_prefix}.txt / .csv / .json")


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__))
    p.set_defaults(epochs=10)
    p.add_argument("--label", default="multimodal_ablation", help="name used in the output file names")
    p.add_argument("--baselines", nargs="+", choices=MODEL_TYPES, default=["concat_mlp"],
                   help="fusion method(s) used as the baseline; one full ablation per baseline")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--only", nargs="+", help="run only these factors (e.g. modality denoise)")
    p.add_argument("--skip", nargs="+", help="skip these factors")
    p.add_argument("--resume", action="store_true", default=True, help="reuse finished runs (default)")
    p.add_argument("--no-resume", dest="resume", action="store_false")
    p.add_argument("--shard", type=int, default=0, help="this task's index (SLURM array task id)")
    p.add_argument("--num-shards", type=int, default=1, help="split the runs over N parallel tasks/GPUs")
    p.add_argument("--report-only", action="store_true", help="skip training; aggregate finished runs into the report")
    p.add_argument("--list-factors", action="store_true")
    a = resolve_paths(p.parse_args())
    if a.list_factors:
        for f, k, v, ap in FACTORS:
            print(f"{f:<16} key={k:<22} values={v} applies_to={sorted(ap) if ap else 'all'}")
        return
    setup_logging(a.file)
    BASELINE.update(denoise=a.denoise, audio_masking=a.audio_masking, mask_ratio=a.mask_ratio,
                    mask_patch_ms=a.mask_patch_ms)
    dc, tc = data_cfg(a), train_cfg(a)
    out_dir = f"{a.out_root}/ablation/{a.label}"
    runs_dir = f"{out_dir}/runs"
    os.makedirs(runs_dir, exist_ok=True)
    device = select_device()
    splits = load_splits(dc, a.seed)
    jobs = []   # flat list of (group_key, baseline, label, factor, value, cfg, seed)
    for baseline in a.baselines:
        for label, factor, value, cfg in build_configs(baseline, a.only, a.skip):
            for sd in a.seeds:
                jobs.append((baseline, label, factor, value, cfg, sd))
    print(f"[ABLATION] {len(jobs)} runs in total; shard {a.shard}/{a.num_shards}")
    if not a.report_only:
        for i, (baseline, label, factor, value, cfg, sd) in enumerate(jobs):
            if i % a.num_shards == a.shard:
                run_one(cfg, sd, dc, tc, splits, device, runs_dir, f"{baseline}__{label}", a.resume)
        if a.num_shards > 1:
            print("[ABLATION] shard finished (run the report job / --report-only once all shards are done)")
            return
    groups, missing = [], []
    for baseline in a.baselines:
        for label, factor, value, cfg in build_configs(baseline, a.only, a.skip):
            runs = []
            for sd in a.seeds:
                pth = os.path.join(runs_dir, run_id(f"{baseline}__{label}", cfg, sd) + ".json")
                (runs.append(json.load(open(pth))) if os.path.exists(pth) else missing.append(pth))
            if runs:
                groups.append(dict(baseline=baseline, label=label, factor=factor, value=value, runs=runs))
    if missing:
        print(f"[ABLATION][WARN] {len(missing)} runs missing (re-run the array / this script to finish them):")
        print("\n".join("   " + m for m in missing[:20]))
        if not groups:
            raise SystemExit(1)
    df = aggregate(groups)
    meta = dict(label=a.label, date=datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), seeds=a.seeds,
                epochs=a.epochs, patience=a.patience, min_delta=a.min_delta, select_metric=a.select_metric,
                splits={k: len(v) for k, v in splits.items()}, baselines=a.baselines)
    write_report(groups, df, meta, f"{out_dir}/ablation_results_{a.label}")
    if missing:
        raise SystemExit(2)   # report written from partial data, but signal that it is incomplete


if __name__ == "__main__":
    main()
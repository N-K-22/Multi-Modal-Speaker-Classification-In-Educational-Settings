"""Ablation: spectral-gate noise reduction (noisereduce) ON vs OFF, end-to-end.

For each condition the AUDIO ENCODER IS RE-FINE-TUNED on audio preprocessed that way (so the comparison is not
confounded by an encoder that only ever saw denoised audio), then every fusion model (concat_mlp, cross_attention,
dual_head, multihead_concat) is trained over several seeds. Report: paired ON-vs-OFF tables, per-model and pooled
(paired t-test + Wilcoxon over model x seed pairs) in  <out-root>/ablation/<label>/denoise_ablation_<label>.txt

    python scripts/ablation_denoise.py --label denoise_ablation
Parallel (SLURM): --prepare-encoders once, then --shard i --num-shards N per task, then --report-only."""
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
sys.path.insert(0, HERE)

import argparse
import dataclasses
import datetime
import json
import subprocess

import numpy as np
import pandas as pd

from ablation_study import METRICS, text_table
from src.attention_models import MODEL_TYPES
from src.cli import add_common_args, data_cfg, resolve_paths, setup_logging, train_cfg
from src.gpu_storage import select_device
from src.multimodal_trainer import load_splits, run_experiment

KEY_METRICS = [("accuracy", "Acc"), ("balanced_accuracy", "BalAcc"), ("f1_macro", "F1-macro"),
               ("mcc", "MCC"), ("roc_auc", "AUROC")]
COND = {True: "denoise_ON", False: "denoise_OFF"}


def enc_dir(a, dn):
    return f"{a.out_root}/checkpoints/audio_encoder_{'denoise' if dn else 'raw'}"


def prepare_encoders(a):
    """Fine-tune the text encoder (if missing) and one audio encoder per denoise setting (if missing)."""
    fe = os.path.join(HERE, "finetune_encoders.py")
    base = ["--out-root", a.out_root, "--manifest", a.manifest, "--cache-dir", a.cache_dir, "-s", str(a.seed),
            "--max-samples", str(a.max_samples)] + (["--epochs", str(a.encoder_epochs)] if a.encoder_epochs else [])
    logs = f"{a.out_root}/logs"
    jobs = []
    if not os.path.exists(a.text_encoder + "/config.json"):
        jobs.append(["--modality", "text", "-f", f"{logs}/denoise_abl_text_encoder.log"])
    for dn in (True, False):
        if not os.path.exists(enc_dir(a, dn) + "/config.json"):
            jobs.append(["--modality", "audio", "--tag", "_denoise" if dn else "_raw",
                         "--denoise" if dn else "--no-denoise", "-f", f"{logs}/denoise_abl_audio_{COND[dn]}.log"])
    for j in jobs:
        cmd = [sys.executable, fe, *base, *j]
        print("[DENOISE-ABL] $", " ".join(cmd), flush=True)
        if subprocess.run(cmd).returncode != 0:
            raise SystemExit(f"[DENOISE-ABL] encoder fine-tuning failed: {' '.join(j)}")


def run_id(dn, model_type, seed):
    return f"{COND[dn]}__{model_type}__seed{seed}"


def paired_stats(x, y):
    """x = denoise ON, y = OFF (paired). -> mean diff, t-test p, Wilcoxon p"""
    from scipy import stats
    d = np.asarray(x) - np.asarray(y)
    out = {"n": len(d), "mean_diff": float(d.mean()) if len(d) else float("nan"), "p_ttest": float("nan"), "p_wilcoxon": float("nan")}
    if len(d) >= 2 and np.any(d != 0):
        try:
            out["p_ttest"] = float(stats.ttest_rel(x, y).pvalue)
        except Exception:
            pass
        try:
            out["p_wilcoxon"] = float(stats.wilcoxon(x, y).pvalue)
        except Exception:
            pass
    return out


def ms(v):
    v = np.array(v, dtype=float)
    v = v[~np.isnan(v)]
    return (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0) if len(v) else (float("nan"), float("nan"))


def write_report(runs, a, splits, out_prefix):
    R = {(dn, m, s): r for (dn, m, s), r in runs.items()}
    models = [m for m in a.models if any(k[1] == m for k in R)]
    rows, csv = [], []
    for m in models:
        for dn in (True, False):
            rr = [R[(dn, m, s)] for s in a.seeds if (dn, m, s) in R]
            if not rr:
                continue
            cells = []
            for k, _ in KEY_METRICS:
                mean, sd = ms([r["test"].get(k, float("nan")) for r in rr])
                cells.append(f"{mean:.3f}±{sd:.3f}" if len(rr) > 1 else f"{mean:.3f}")
                csv.append(dict(model=m, condition=COND[dn], metric=k, mean=mean, std=sd, n=len(rr)))
            ep = np.mean([r["epochs_run"] for r in rr])
            es = 100 * np.mean([bool(r.get("early_stopped")) for r in rr])
            rows.append([m, COND[dn], len(rr)] + cells + [f"{ep:.1f}", f"{es:.0f}"])
    out = ["=" * 100, f"DENOISE ABLATION (spectral gating, noisereduce): {a.label}", "=" * 100,
           f"Generated        : {datetime.datetime.now():%Y-%m-%d %H:%M}", f"Seeds            : {a.seeds}",
           f"Models           : {models}", f"Split sizes      : { {k: len(v) for k, v in splits.items()} }",
           "Protocol         : audio encoder re-fine-tuned per condition (denoise ON / OFF), then each fusion model trained",
           f"Early stopping   : val {a.select_metric}, patience={a.patience}, min_delta={a.min_delta}; all numbers are TEST-set",
           "", "Table A. Test performance, denoise ON vs OFF (mean ± std over seeds)",
           text_table(["Model", "Condition", "n"] + [h for _, h in KEY_METRICS] + ["Epochs run", "Early-stop %"], rows), ""]
    # paired differences
    drows, pooled = [], {k: ([], []) for k, _ in KEY_METRICS}
    for m in models:
        row = [m]
        for k, _ in KEY_METRICS:
            seeds = [s for s in a.seeds if (True, m, s) in R and (False, m, s) in R]
            x = [R[(True, m, s)]["test"].get(k, np.nan) for s in seeds]
            y = [R[(False, m, s)]["test"].get(k, np.nan) for s in seeds]
            pooled[k][0].extend(x); pooled[k][1].extend(y)
            st = paired_stats(x, y)
            row.append(f"{st['mean_diff']:+.3f}")
        drows.append(row)
    prow = ["ALL MODELS (pooled)"]
    prow2 = []
    for k, h in KEY_METRICS:
        st = paired_stats(*pooled[k])
        prow.append(f"{st['mean_diff']:+.3f}")
        prow2.append([h, st["n"], f"{st['mean_diff']:+.4f}", f"{st['p_ttest']:.4f}", f"{st['p_wilcoxon']:.4f}"])
    drows.append(prow)
    out += ["Table B. Paired difference  (denoise ON - denoise OFF), same seed & model; positive = denoising helps",
            text_table(["Model"] + [h for _, h in KEY_METRICS], drows), "",
            "Table C. Significance of the pooled paired difference (model x seed pairs)",
            text_table(["Metric", "n pairs", "mean diff (ON-OFF)", "paired t-test p", "Wilcoxon p"], prow2),
            "(small n: treat p-values as indicative; with 3 seeds x 4 models n=12)", ""]
    # LaTeX
    esc = lambda s: str(s).replace("_", r"\_")
    lat = [r"\begin{table}[t]", r"\centering", r"\small", r"\begin{tabular}{llccccc}", r"\toprule",
           "Model & Denoise & " + " & ".join(h for _, h in KEY_METRICS) + r" \\", r"\midrule"]
    for r in rows:
        lat.append(esc(r[0]) + " & " + ("ON" if "ON" in r[1] else "OFF") + " & " +
                   " & ".join(c.replace("±", r"$\pm$") for c in r[3:3 + len(KEY_METRICS)]) + r" \\")
    lat += [r"\bottomrule", r"\end{tabular}",
            rf"\caption{{Spectral-gate noise reduction ablation (test set, mean $\pm$ std over {len(a.seeds)} seeds).}}",
            r"\label{tab:ablation-denoise}", r"\end{table}"]
    out += ["LaTeX (booktabs)", "", "\n".join(lat), ""]
    text = "\n".join(out)
    open(out_prefix + ".txt", "w", encoding="utf-8").write(text)
    pd.DataFrame(csv).to_csv(out_prefix + ".csv", index=False)
    print(text)
    print(f"[DENOISE-ABL] Report written to {out_prefix}.txt / .csv")


def main():
    p = add_common_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    p.set_defaults(epochs=10)
    p.add_argument("--label", default="denoise_ablation")
    p.add_argument("--models", nargs="+", choices=MODEL_TYPES, default=list(MODEL_TYPES))
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--fusion-dim", type=int, default=512)
    p.add_argument("--encoder-epochs", type=int, default=None, help="override encoder fine-tuning epochs (e.g. 1 for smoke tests)")
    p.add_argument("--prepare-encoders", action="store_true", help="only fine-tune the needed encoders, then exit")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--resume", action="store_true", default=True)
    a = resolve_paths(p.parse_args())
    setup_logging(a.file)
    out_dir = f"{a.out_root}/ablation/{a.label}"
    runs_dir = f"{out_dir}/runs"
    os.makedirs(runs_dir, exist_ok=True)
    if a.prepare_encoders or (a.num_shards == 1 and not a.report_only):
        prepare_encoders(a)
        if a.prepare_encoders:
            return
    dc0, tc0 = data_cfg(a), train_cfg(a)
    splits = load_splits(dc0, a.seed)
    jobs = [(dn, m, s) for dn in (True, False) for m in a.models for s in a.seeds]
    print(f"[DENOISE-ABL] {len(jobs)} runs; shard {a.shard}/{a.num_shards}")
    if not a.report_only:
        device = select_device()
        mk = dict(fusion_dim=a.fusion_dim, dropout=a.dropout, unfreeze_last=a.unfreeze_last,
                  audio_pool=a.audio_pool, text_pool=a.text_pool)
        for i, (dn, m, s) in enumerate(jobs):
            if i % a.num_shards != a.shard:
                continue
            path = f"{runs_dir}/{run_id(dn, m, s)}.json"
            if a.resume and os.path.exists(path):
                print(f"[DENOISE-ABL] resume: {run_id(dn, m, s)}")
                continue
            dc = dataclasses.replace(dc0, denoise=dn, audio_encoder=enc_dir(a, dn))
            tc = dataclasses.replace(tc0, seed=s)
            res = run_experiment(m, mk, dc, tc, run_id(dn, m, s), splits=splits, device=device, verbose=False)
            res["history"] = res["history"][-1:]
            json.dump(res, open(path, "w"), indent=2, default=float)
            t = res["test"]
            print(f"[DENOISE-ABL] {run_id(dn, m, s)}: acc={t['accuracy']:.4f} f1_macro={t['f1_macro']:.4f}")
        if a.num_shards > 1:
            print("[DENOISE-ABL] shard finished (run --report-only once all shards are done)")
            return
    runs, missing = {}, []
    for dn, m, s in jobs:
        path = f"{runs_dir}/{run_id(dn, m, s)}.json"
        (runs.__setitem__((dn, m, s), json.load(open(path))) if os.path.exists(path) else missing.append(path))
    if missing:
        print(f"[DENOISE-ABL][WARN] {len(missing)} runs missing, e.g. {missing[:3]}")
    if not runs:
        raise SystemExit(1)
    write_report(runs, a, splits, f"{out_dir}/denoise_ablation_{a.label}")
    if missing:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
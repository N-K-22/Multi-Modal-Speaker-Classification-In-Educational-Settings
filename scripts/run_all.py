"""Run the WHOLE code base with no parameters:

    python run.py                      (or: python scripts/run_all.py)

Stages: dataset -> encoders -> concat+MLP -> attention models -> ablation study -> denoise ablation -> summary.
 * The audio folder is auto-detected (a folder named 'ed_wav' near the current directory); override with
   --audio-glob or the env var AUDIO_GLOB. Transcripts are expected in labeled_data/ (override: --transcript-template).
 * Finished stages are skipped on re-run (use --force to redo everything), so an interrupted run just resumes.
 * Everything is optional: --smoke (tiny check), --no-ablation, --stages ..., --audio-masking, --no-denoise, --dry-run.
Best weights for every model type end up in <out-root>/best_models/*.pt; the paper-ready ablation file in
<out-root>/ablation/<label>/ablation_results_<label>.txt and .../denoise_ablation_<label>.txt"""
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import argparse
import glob
import json

ALL = ["dataset", "encoders", "concat", "attention", "ablation", "denoise", "summary"]
DRY = False


def find_audio_dir():
    """Look for the audio folder (named ed_wav) close to the current directory."""
    here = os.getcwd()
    cands = [".", "data", "Data", "audio", ".."]
    pats = ["ed_wav", "*/ed_wav", "*/*/ed_wav"]
    for base in cands:
        for pat in pats:
            for hit in sorted(glob.glob(os.path.join(base, pat))):
                if os.path.isdir(hit):
                    return os.path.relpath(hit, here)
    return None


def done(stage, o):
    b = f"{o}/best_models"
    return {"dataset": os.path.exists(f"{o}/manifest.csv"),
            "encoders": all(os.path.exists(f"{o}/checkpoints/{m}_encoder/config.json") for m in ("audio", "text")),
            "concat": os.path.exists(f"{b}/concat_mlp_best.pt"),
            "attention": all(os.path.exists(f"{b}/{t}_best.pt") for t in ("cross_attention", "dual_head", "multihead_concat")),
            }.get(stage, False)


def run(script, *args):
    cmd = [sys.executable, os.path.join(ROOT, "scripts", script), *map(str, args)]
    print("\n[RUN_ALL] $", " ".join(cmd), flush=True)
    if DRY:
        return
    r = subprocess.run(cmd, cwd=os.getcwd())
    if r.returncode != 0:
        raise SystemExit(f"[RUN_ALL] {script} failed (exit {r.returncode})")


def summary(out_root):
    rows, best_dir = [], f"{out_root}/best_models"
    for fn in sorted(os.listdir(best_dir)) if os.path.isdir(best_dir) else []:
        if not fn.endswith("_best.json"):
            continue
        info = json.load(open(os.path.join(best_dir, fn)))
        t = info.get("test", {})
        name = fn.replace("_best.json", "")
        rows.append((name, t.get("accuracy", float("nan")), t.get("balanced_accuracy", float("nan")),
                     t.get("f1_macro", float("nan")), t.get("mcc", float("nan")), t.get("roc_auc", float("nan")),
                     info.get("weights", "")))
    lines = [f"{'model':<28}{'acc':>7}{'bal_acc':>9}{'f1_mac':>8}{'mcc':>7}{'auroc':>7}  weights"]
    lines += [f"{n:<28}{a:7.3f}{b:9.3f}{f:8.3f}{m:7.3f}{u:7.3f}  {w}" for n, a, b, f, m, u, w in rows]
    text = "BEST MODELS (test set; selected on validation)\n" + "\n".join(lines)
    print("\n" + text)
    os.makedirs(best_dir, exist_ok=True)
    with open(f"{best_dir}/best_models_summary.txt", "w") as f:
        f.write(text + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--audio-glob", default=os.environ.get("AUDIO_GLOB"),
                   help="audio folder or glob (default: auto-detect an 'ed_wav' folder, or env AUDIO_GLOB)")
    p.add_argument("--transcript-template", default=None)
    p.add_argument("--out-root", default="outputs")
    p.add_argument("--stages", nargs="+", choices=ALL, default=None)
    p.add_argument("--no-ablation", action="store_true", help="skip the (long) ablation studies (feature ablation + denoise ablation)")
    p.add_argument("--force", action="store_true", help="redo stages that already finished")
    p.add_argument("--dry-run", action="store_true", help="only print the commands")
    p.add_argument("--label", default="multimodal_ablation")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=15, help="multimodal epochs")
    p.add_argument("--denoise-label", default="denoise_ablation")
    p.add_argument("--ablation-seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--denoise", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--audio-masking", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--smoke", action="store_true", help="tiny subsample, 1 epoch, 1 fusion dim")
    a = p.parse_args()
    global DRY
    DRY = a.dry_run
    stages = a.stages or [x for x in ALL if not (x in ("ablation", "denoise") and a.no_ablation)]
    o, logs = a.out_root, f"{a.out_root}/logs"
    os.makedirs(logs, exist_ok=True)
    smoke = ["--max-samples", 48] if a.smoke else []
    ep = 1 if a.smoke else a.epochs
    tog = ["--denoise" if a.denoise else "--no-denoise", "--audio-masking" if a.audio_masking else "--no-audio-masking"]
    fd = ["--fusion-dims", 256] if a.smoke else []
    skip = lambda st: (not a.force) and done(st, o) and print(f"[RUN_ALL] stage '{st}' already finished -> skipping (use --force to redo)") is None
    if "dataset" in stages and not skip("dataset"):
        a.audio_glob = a.audio_glob or find_audio_dir()
        if not a.audio_glob:
            raise SystemExit("[RUN_ALL] Could not find the audio folder. Run from the folder that contains 'ed_wav' "
                             "or pass --audio-glob <folder> (or set env AUDIO_GLOB).")
        if not a.transcript_template and not os.path.isdir("labeled_data"):
            raise SystemExit("[RUN_ALL] 'labeled_data/' (transcript .xlsx files) not found in the current directory. "
                             "Run from the project/data root or pass --transcript-template.")
        print(f"[RUN_ALL] audio source: {a.audio_glob}")
        extra = ["--transcript-template", a.transcript_template] if a.transcript_template else []
        run("build_dataset.py", "--audio-glob", a.audio_glob, "--out-root", o, "-s", a.seed,
            "-f", f"{logs}/dataset.log", *extra, *(["--max-files", 300] if a.smoke else []))
    if "encoders" in stages and not skip("encoders"):
        run("finetune_encoders.py", "--out-root", o, "-s", a.seed, "-f", f"{logs}/encoders.log",
            *(["--epochs", 1] if a.smoke else []), *tog, *smoke)
    common = ["--out-root", o, "-s", a.seed, "--epochs", ep, *tog, *smoke, *fd]
    if "concat" in stages and not skip("concat"):
        run("train_concat_mlp.py", *common, "-f", f"{logs}/concat_mlp.log")
    if "attention" in stages and not skip("attention"):
        run("train_attention.py", *common, "-f", f"{logs}/attention.log")
    if "ablation" in stages:
        run("ablation_study.py", "--out-root", o, "--label", a.label, "--seeds", *(a.ablation_seeds[:1] if a.smoke else a.ablation_seeds),
            "--epochs", 1 if a.smoke else 10, *smoke, "-f", f"{logs}/ablation.log")
    if "denoise" in stages:   # spectral-gate denoising ON vs OFF (re-fine-tunes the audio encoder per condition)
        run("ablation_denoise.py", "--out-root", o, "--label", a.denoise_label, "-s", a.seed,
            "--epochs", 1 if a.smoke else 10, *(["--encoder-epochs", 1, "--seeds", 42] if a.smoke else []),
            *smoke, "-f", f"{logs}/denoise_ablation.log")
    if "summary" in stages:
        summary(o)


if __name__ == "__main__":
    main()
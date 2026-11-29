"""Step 2: fine-tune the audio (wav2vec2) and text (BERT) encoders on the 'encoder' half of the manifest.
Saves HuggingFace folders (used as encoders by every multimodal model) and the best weights as .pt.

TrainingArguments follow the original scripts exactly (see train_evaluate_audio / train_evaluate_text):
  audio: lr_scheduler=reduce_lr_on_plateau, eval/save per epoch, load_best_model_at_end='accuracy',
         batch 16/16, weight_decay 0.01, 15 epochs, optim sgd, schedule_args=None
  text : the same + save_total_limit=3, include_for_metrics='loss', schedule_args={num_warmup_steps, num_decay_steps}
Early stopping (EarlyStoppingCallback on eval loss) is added to both to prevent overfitting."""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse
import itertools
import json
import math
import shutil

import torch
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, EarlyStoppingCallback, Trainer,
                          TrainingArguments, Wav2Vec2FeatureExtractor, Wav2Vec2ForSequenceClassification)

from src.cli import BO, setup_logging
from src.dataset import (ID2LABEL, LABEL2ID, FilteredCollator, MultimodalCollator, SpeakerDataset,
                         get_split, load_manifest)
from src.gpu_storage import set_seed
from src.metrics import compute_full_metrics, display_matrix, hf_compute_metrics
from src.preprocessing import AudioMaskConfig, AudioMasker

AUDIO_BASE, TEXT_BASE = "facebook/wav2vec2-base", "google-bert/bert-base-uncased"   # unchanged from original code
_PLATEAU_KEYS = {"mode", "factor", "patience", "threshold", "threshold_mode", "cooldown", "min_lr", "eps"}


# ----------------------------------------------------------------------------- training arguments
def compatible_scheduler_kwargs(learning_scheduler, schedule_args):
    """lr_scheduler_kwargs go straight into the scheduler constructor. num_warmup_steps / num_decay_steps exist only
    for 'warmup_stable_decay'; ReduceLROnPlateau (and linear/cosine) would raise a TypeError, so keys the chosen
    scheduler cannot accept are dropped (with a warning) instead of crashing the job."""
    if not schedule_args:
        return None
    if learning_scheduler == "warmup_stable_decay":
        return schedule_args
    keep = {k: v for k, v in schedule_args.items() if learning_scheduler == "reduce_lr_on_plateau" and k in _PLATEAU_KEYS}
    dropped = sorted(set(schedule_args) - set(keep))
    if dropped:
        print(f"[TRAINING][WARN] schedule_args {dropped} are not valid for lr_scheduler_type='{learning_scheduler}' "
              f"-> not passed (they apply to 'warmup_stable_decay')")
    return keep or None


def _make_args(**kw):
    try:
        return TrainingArguments(**kw)
    except (TypeError, ValueError) as e:      # e.g. a transformers version that validates load_best_model_at_end as bool
        if isinstance(kw.get("load_best_model_at_end"), str):
            print(f"[TRAINING][WARN] {e} -> retrying with load_best_model_at_end=True")
            kw["load_best_model_at_end"] = True
            return TrainingArguments(**kw)
        raise


def _infra(learning_rate=None, seed=42, num_workers=2, fp16=False, **_):
    kw = dict(report_to="none", remove_unused_columns=False, seed=seed, dataloader_num_workers=num_workers, fp16=fp16)
    if learning_rate:                         # not in the requested list -> HF default (5e-5) unless --learning-rate is given
        kw["learning_rate"] = learning_rate
    return kw


def _trainer(model, args, train_ds, val_ds, collator, run):
    cb = [EarlyStoppingCallback(early_stopping_patience=run.get("early_stopping_patience", 3),
                                early_stopping_threshold=run.get("early_stopping_threshold", 0.0))]
    return Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds, data_collator=collator,
                   compute_metrics=hf_compute_metrics, callbacks=cb)


def train_evaluate_audio(count, model, train_ds, val_ds, collator, work_dir,
                         learning_scheduler="reduce_lr_on_plateau", do_train=True, do_eval=True, do_predict=True,
                         eval_strategy='epoch', save_strategy='epoch', load_best_model_at_end='accuracy',
                         per_device_eval_batch_size=16, per_device_train_batch_size=16, weight_decay=0.01,
                         num_train_epochs=15, optim='sgd', schedule_args=None, **run):
    """AUDIO training arguments - the requested parameter list and defaults."""
    kw = {}
    sk = compatible_scheduler_kwargs(learning_scheduler, schedule_args)
    if sk:
        kw["lr_scheduler_kwargs"] = sk
    args = _make_args(output_dir=f"{work_dir}/wav2vec2_audio_classifier_{count}", lr_scheduler_type=learning_scheduler,
                      do_train=do_train, do_eval=do_eval, do_predict=do_predict, eval_strategy=eval_strategy,
                      save_strategy=save_strategy, load_best_model_at_end=load_best_model_at_end,
                      per_device_train_batch_size=per_device_train_batch_size,
                      per_device_eval_batch_size=per_device_eval_batch_size, weight_decay=weight_decay,
                      num_train_epochs=num_train_epochs, optim=optim, **kw, **_infra(**run))
    trainer = _trainer(model, args, train_ds, val_ds, collator, run)
    print(f"[TRAINING] Audio Training Arguments: {args}")
    print("[TRAINING] Start Training")
    trainer.train()
    return trainer


def train_evaluate_text(count, model, train_ds, val_ds, collator, work_dir,
                        save_total_limit=3, include_for_metrics='loss',
                        learning_scheduler="reduce_lr_on_plateau", do_train=True, do_eval=True, do_predict=True,
                        eval_strategy='epoch', save_strategy='epoch', load_best_model_at_end='accuracy',
                        per_device_eval_batch_size=16, per_device_train_batch_size=16, weight_decay=0.01,
                        num_train_epochs=15, optim='sgd', schedule_args=None, **run):
    """TEXT training arguments - the requested parameter list and defaults
    (schedule_args={"num_warmup_steps": warmup_step, "num_decay_steps": decay_steps} is supplied by the caller)."""
    kw = {}
    sk = compatible_scheduler_kwargs(learning_scheduler, schedule_args)
    if sk:
        kw["lr_scheduler_kwargs"] = sk
    args = _make_args(output_dir=f"{work_dir}/classifier_{count}", save_total_limit=save_total_limit,
                      include_for_metrics=include_for_metrics, lr_scheduler_type=learning_scheduler,
                      do_train=do_train, do_eval=do_eval, do_predict=do_predict, eval_strategy=eval_strategy,
                      save_strategy=save_strategy, load_best_model_at_end=load_best_model_at_end,
                      per_device_train_batch_size=per_device_train_batch_size,
                      per_device_eval_batch_size=per_device_eval_batch_size, weight_decay=weight_decay,
                      num_train_epochs=num_train_epochs, optim=optim, **kw, **_infra(**run))
    trainer = _trainer(model, args, train_ds, val_ds, collator, run)
    print(f"[TRAIN] Training Arguments: \n {args}")
    print("[TRAIN] Training has started")
    trainer.train()
    return trainer


# ----------------------------------------------------------------------------- orchestration
def configs(modality, a):
    if not a.sweep:   # default: exactly the requested single configuration
        return [dict(optim=a.optim, epochs=a.epochs, wd=a.weight_decay, scheduler=a.scheduler)]
    if modality == "audio":   # original audio grid
        grid = itertools.product(["sgd", "adamw_torch"], [10, 15], [1e-3], ["reduce_lr_on_plateau"])
    else:                     # original text grid
        grid = itertools.product(["sgd"], [15, 25], [0.01, 0.5, 1e-5], ["reduce_lr_on_plateau", "linear"])
    return [dict(optim=o, epochs=e, wd=w, scheduler=s) for o, e, w, s in grid]


def finetune(modality, a, df):
    if modality == "audio":
        proc = Wav2Vec2FeatureExtractor(feature_size=1, sampling_rate=16000, padding_value=0.0,
                                        do_normalize=True, return_attention_mask=False)
        new_model = lambda: Wav2Vec2ForSequenceClassification.from_pretrained(
            AUDIO_BASE, num_labels=2, label2id=LABEL2ID, id2label=ID2LABEL)
        base = MultimodalCollator(audio_extractor=proc, max_audio_seconds=a.max_audio_seconds)
        keys = ("input_values", "labels")
    else:
        proc = AutoTokenizer.from_pretrained(TEXT_BASE)
        new_model = lambda: AutoModelForSequenceClassification.from_pretrained(
            TEXT_BASE, num_labels=2, label2id=LABEL2ID, id2label=ID2LABEL)
        base = MultimodalCollator(text_tokenizer=proc, max_text_length=a.max_text_length)
        keys = ("input_ids", "attention_mask", "labels")
    cap = a.max_samples or None
    train_df = get_split(df, "encoder", "train", cap, a.seed)
    val_df = get_split(df, "encoder", "val", cap, a.seed)
    test_df = get_split(df, "downstream", "test", cap, a.seed)   # unseen by the encoder
    masker = AudioMasker(AudioMaskConfig(a.audio_masking, a.mask_ratio, a.mask_patch_ms, a.mask_prob, a.seed)) \
        if modality == "audio" and a.audio_masking else None
    mk = lambda d, m=None: SpeakerDataset(d, modality, denoise=a.denoise, masker=m, cache_dir=a.cache_dir)
    train_ds, val_ds, test_ds = mk(train_df, masker), mk(val_df), mk(test_df)
    coll = FilteredCollator(base, keys)
    run = dict(learning_rate=a.learning_rate, seed=a.seed, num_workers=a.num_workers,
               fp16=torch.cuda.is_available() and a.amp, early_stopping_patience=a.early_stopping_patience,
               early_stopping_threshold=a.early_stopping_threshold)

    work, ckpt, best = f"{a.out_root}/hf_work/{modality}{a.tag}", f"{a.out_root}/checkpoints", None
    for i, c in enumerate(configs(modality, a)):
        print(f"[TRAINING] {modality} config {i}: {c}")
        set_seed(a.seed)
        model = new_model()
        common = dict(learning_scheduler=c["scheduler"], eval_strategy="epoch", save_strategy="epoch",
                      per_device_train_batch_size=a.batch_size, per_device_eval_batch_size=a.batch_size,
                      weight_decay=c["wd"], num_train_epochs=c["epochs"], optim=c["optim"])
        if modality == "audio":
            trainer = train_evaluate_audio(i, model, train_ds, val_ds, coll, work, **common, **run)
        else:
            steps = math.ceil(len(train_ds) / a.batch_size) * c["epochs"]
            warmup_step, decay_steps = max(1, int(0.1 * steps)), max(1, int(0.2 * steps))
            trainer = train_evaluate_text(i, model, train_ds, val_ds, coll, work, **common, **run,
                                          schedule_args={"num_warmup_steps": warmup_step, "num_decay_steps": decay_steps})
        print("[VERIFICATION] Starting Evaluation")
        val = trainer.evaluate()
        out = trainer.predict(test_ds)
        probs = torch.softmax(torch.tensor(out.predictions), -1).numpy()
        test = compute_full_metrics(out.label_ids, probs.argmax(-1), probs)
        print(f"[VERIFICATION] {modality} cfg{i} val_f1={val['eval_f1_macro']:.4f} "
              f"test(acc={test['accuracy']:.4f}, f1_macro={test['f1_macro']:.4f}, mcc={test['mcc']:.4f})")
        if best is None or val["eval_f1_macro"] > best["val_f1_macro"]:
            folder = f"{ckpt}/{modality}_cfg{i}{a.tag}"
            trainer.save_model(folder)
            proc.save_pretrained(folder)            # feature extractor / tokenizer travel with the encoder
            best = dict(cfg=i, **c, lr=a.learning_rate or "hf-default", folder=folder,
                        val_f1_macro=val["eval_f1_macro"], test=test)
            best_state = {k: v.detach().cpu().clone() for k, v in trainer.model.state_dict().items()}
            best_pred = (out.label_ids, probs.argmax(-1))
        shutil.rmtree(f"{work}/{'wav2vec2_audio_classifier' if modality == 'audio' else 'classifier'}_{i}", ignore_errors=True)
        del trainer, model
        torch.cuda.empty_cache()

    final = f"{ckpt}/{modality}_encoder{a.tag}"
    shutil.rmtree(final, ignore_errors=True)
    shutil.move(best["folder"], final)
    for d in [os.path.join(ckpt, x) for x in os.listdir(ckpt) if x.startswith(f"{modality}_cfg") and x.endswith(a.tag)]:
        shutil.rmtree(d, ignore_errors=True)
    shutil.rmtree(work, ignore_errors=True)
    best["folder"] = final
    os.makedirs(f"{a.out_root}/best_models", exist_ok=True)
    pt = f"{a.out_root}/best_models/{modality}_encoder{a.tag}_best.pt"
    torch.save(best_state, pt)
    best["weights"] = pt
    with open(f"{a.out_root}/best_models/{modality}_encoder{a.tag}_best.json", "w") as f:
        json.dump(best, f, indent=2, default=float)
    display_matrix(*best_pred, save_path=f"{a.out_root}/results/{modality}_encoder{a.tag}_confusion.png")
    print(f"[MODEL] BEST {modality} encoder -> {final} and {pt}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modality", choices=["audio", "text", "both"], default="both")
    p.add_argument("--out-root", default="outputs")
    p.add_argument("--manifest", default=None)
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--tag", default="", help="suffix for the output folder, e.g. _raw -> checkpoints/audio_encoder_raw")
    p.add_argument("-s", "--seed", type=int, default=42)
    p.add_argument("-f", "--file", default="logging.txt")
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--amp", action=BO, default=True)
    p.add_argument("--denoise", action=BO, default=True)
    p.add_argument("--audio-masking", action=BO, default=False)
    p.add_argument("--mask-ratio", type=float, default=0.2)
    p.add_argument("--mask-patch-ms", type=float, default=50.0)
    p.add_argument("--mask-prob", type=float, default=0.8)
    p.add_argument("--max-audio-seconds", type=float, default=5.0)
    p.add_argument("--max-text-length", type=int, default=128)
    g = p.add_argument_group("training arguments (defaults = the requested ones)")
    g.add_argument("--batch-size", type=int, default=16, help="per_device_train/eval_batch_size")
    g.add_argument("--epochs", type=int, default=15, help="num_train_epochs")
    g.add_argument("--optim", default="sgd")
    g.add_argument("--weight-decay", type=float, default=0.01)
    g.add_argument("--scheduler", default="reduce_lr_on_plateau", help="lr_scheduler_type")
    g.add_argument("--learning-rate", type=float, default=None, help="default: HF default (5e-5), as in the original")
    g.add_argument("--sweep", action="store_true", help="run the original hyper-parameter grids instead of one config")
    g.add_argument("--early-stopping-patience", type=int, default=3, help="evals (epochs) without eval-loss improvement")
    g.add_argument("--early-stopping-threshold", type=float, default=0.0)
    a = p.parse_args()
    a.manifest = a.manifest or f"{a.out_root}/manifest.csv"
    a.cache_dir = a.cache_dir or f"{a.out_root}/cache"
    setup_logging(a.file)
    set_seed(a.seed)
    df = load_manifest(a.manifest)
    for m in (["audio", "text"] if a.modality == "both" else [a.modality]):
        finetune(m, a, df)


if __name__ == "__main__":
    main()
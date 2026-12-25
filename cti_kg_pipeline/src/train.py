"""Milestone 3: train both models the same way and select one on VALIDATION.

python -m src.train                 full training (resumes by itself if interrupted)
python -m src.train --smoke-test    tiny check of the whole flow; its scores mean nothing
"""
import argparse
import copy
import json
import os
import platform
import random
import shutil
import time
from pathlib import Path

os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
import numpy as np
import torch
from torch.nn.functional import cross_entropy

from src import data, metrics, preprocess as pp
from src.model import Extractor, load_encoder


def smoke_config(cfg):
    cfg = copy.deepcopy(cfg)
    cfg["output_dir"] = "outputs/smoke_test"
    cfg["smoke_test"] = True
    cfg["training"].update(encoder_learning_rates=[5.0e-5], max_epochs=2)
    return cfg


def load_splits(cfg):
    """Examples by split. The smoke test uses short TRAINING reports only, so it never sees real test data."""
    examples, labels = pp.build_examples(cfg)
    if cfg.get("smoke_test"):
        short = sorted((e for e in examples if e["split"] == "train" and e["triples"]), key=lambda e: len(e["text"]))[:8]
        return {"train": short[:4], "validation": short[4:6], "test": short[6:]}, labels
    return {s: [e for e in examples if e["split"] == s] for s in ("train", "validation", "test")}, labels


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)          # also seeds the GPU


def save(obj, path):
    """Write to a temporary file first, so a crash cannot leave a broken checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def sample_pairs(example, ratio, seed):
    """All real relations plus a few random "no relation" pairs. Depends only on the seed,
    so both models see exactly the same pairs in the same epoch."""
    rows = pp.label_pairs(example)
    real = [r for r in rows if r[2] != pp.NO_RELATION]
    none = [r for r in rows if r[2] == pp.NO_RELATION]
    rng = random.Random(f"{seed}-{example['report_id']}")
    return real + rng.sample(none, min(len(none), ratio * max(1, len(real))))


def report_loss(model, hidden, encoding, example, rows):
    labels = torch.tensor(encoding["labels"], device=hidden.device)
    loss = cross_entropy(model.entity_head(hidden).float(), labels, ignore_index=-100)
    if rows:
        logits = model.relation_logits(hidden, encoding["offsets"], example["mentions"], [(i, j) for i, j, _ in rows])
        target = torch.tensor([model.relations.index(r) for _, _, r in rows], device=hidden.device)
        loss = loss + cross_entropy(logits.float(), target)
    return loss


def predict_all(model, examples, tokenizer, cfg):
    return [model.predict(e["text"], pp.encode(e["text"], tokenizer, cfg["preprocessing"]["max_tokens"])) for e in examples]


def build(key, cfg, labels):
    model = Extractor(load_encoder(cfg["models"][key], cfg), labels["entity_types"], labels["relation_types"], cfg["training"]["dropout"])
    return model.to("cuda" if torch.cuda.is_available() else "cpu")


def run_folder(key, lr, cfg):
    return data.storage_dir(cfg) / ("checkpoints_smoke" if cfg.get("smoke_test") else "checkpoints") / f"{key}_lr{lr:g}"


def backup(folder, restore=False):
    """Copy a FINISHED run to CTI_BACKUP (Google Drive in Colab), or bring it back after a disconnect."""
    if not os.environ.get("CTI_BACKUP"):
        return
    store = Path(os.environ["CTI_BACKUP"]) / folder.parent.name / folder.name
    source, target = (store, folder) if restore else (folder, store)
    if (source / "result.json").exists() and not (target / "result.json").exists():
        target.mkdir(parents=True, exist_ok=True)
        for name in ("best.pt", "result.json"):      # result.json last: it marks a complete copy
            shutil.copyfile(source / name, target / name)


def train_one(key, lr, splits, labels, cfg, log=print):
    """Train one model with one learning rate. Returns its best validation result."""
    t, folder = cfg["training"], run_folder(key, lr, cfg)
    settings = {"model": cfg["models"][key], "encoder_learning_rate": lr, "seed": cfg["seed"],
                "max_tokens": cfg["preprocessing"]["max_tokens"],
                "training": {k: v for k, v in t.items() if k not in ("encoder_learning_rates", "micro_batch_size")}}
    backup(folder, restore=True)
    done = folder / "result.json"
    if done.exists():
        result = json.loads(done.read_text(encoding="utf-8"))
        if result["settings"] != settings:
            raise RuntimeError(f"{folder} was trained with different settings. Move it away before retraining.")
        return result

    set_seed(cfg["seed"])
    tokenizer = pp.load_tokenizer(cfg["models"][key])
    model = build(key, cfg, labels)
    device = model.entity_head.weight.device
    ids = {n: i for i, n in enumerate(model.tags)}
    train = splits["train"]
    encoded = [pp.encode(e["text"], tokenizer, cfg["preprocessing"]["max_tokens"], e["mentions"], ids) for e in train]
    heads = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    optimizer = torch.optim.AdamW([{"params": model.encoder.parameters(), "lr": lr},
                                   {"params": heads, "lr": t["head_learning_rate"]}], weight_decay=t["weight_decay"])
    updates = -(-len(train) // t["batch_size"]) * t["max_epochs"]
    warmup = max(1, int(t["warmup_fraction"] * updates))
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda n: min((n + 1) / warmup, max(0.0, (updates - n) / max(1, updates - warmup))))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    epoch, history, best, last = 0, [], None, folder / "last.pt"
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=False)
        if state["settings"] != settings:
            raise RuntimeError(f"{last} was made with different settings. Move it away before retraining.")
        model.load_state_dict(state["model"])
        for obj, name in [(optimizer, "optimizer"), (schedule, "schedule"), (scaler, "scaler")]:
            obj.load_state_dict(state[name])
        epoch, history, best = state["epoch"], state["history"], state["best"]
        del state
        log(f"{key} lr={lr:g}: resuming after epoch {epoch}")

    while epoch < t["max_epochs"] and not (best and epoch - best["epoch"] >= t["patience"]):
        epoch += 1
        started, total = time.time(), 0.0
        set_seed(cfg["seed"] + epoch)       # makes a resumed run follow the same path
        model.train()
        order = random.Random(cfg["seed"] + epoch).sample(range(len(train)), len(train))
        for b in range(0, len(order), t["batch_size"]):
            batch = order[b:b + t["batch_size"]]
            for c in range(0, len(batch), t["micro_batch_size"]):
                part = batch[c:c + t["micro_batch_size"]]
                with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                    hidden = model.encode([encoded[i] for i in part])
                    loss = sum(report_loss(model, h, encoded[i], train[i],
                                           sample_pairs(train[i], t["negatives_per_positive"], cfg["seed"] + epoch))
                               for h, i in zip(hidden, part)) / len(batch)
                scaler.scale(loss).backward()
                total += loss.item() * len(batch)
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            optimizer.zero_grad(set_to_none=True)
        predictions = predict_all(model, splits["validation"], tokenizer, cfg)
        scores, threshold = metrics.best_threshold(splits["validation"], predictions, t["thresholds"])
        row = {"epoch": epoch, "loss": total / len(train), "threshold": threshold, "entity_f1": scores["entity"]["f1"],
               "triple_f1": scores["triple"]["f1"], "seconds": round(time.time() - started)}
        history.append(row)
        log(f"{key} lr={lr:g} epoch {epoch}: loss {row['loss']:.3f}, validation entity F1 {row['entity_f1']:.3f}, "
            f"triple F1 {row['triple_f1']:.3f}, {row['seconds']} s")
        if best is None or (row["triple_f1"], row["entity_f1"]) > (best["triple"]["f1"], best["entity"]["f1"]):
            best = {"epoch": epoch, "threshold": threshold, **scores}
            save(model.state_dict(), folder / "best.pt")
        save({"settings": settings, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
              "schedule": schedule.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch,
              "history": history, "best": best}, last)
    result = {"model": key, "settings": settings, "validation": best, "history": history}
    data.save_json(result, done)
    backup(folder)
    return result


def ranking(result):
    return result["validation"]["triple"]["f1"], result["validation"]["entity"]["f1"]


def select(results):
    """Best learning rate per model, then the best model: triple F1 first, entity F1 breaks ties."""
    per_model = {}
    for r in results:
        if r["model"] not in per_model or ranking(r) > ranking(per_model[r["model"]]):
            per_model[r["model"]] = r
    return per_model, max(per_model.values(), key=ranking)["model"]


def versions():
    import transformers
    return {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
            "numpy": np.__version__, "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"}


def run(cfg, log=print):
    splits, labels = load_splits(cfg)
    results = [train_one(key, lr, splits, labels, cfg, log) for key in cfg["models"] for lr in cfg["training"]["encoder_learning_rates"]]
    per_model, winner = select(results)
    out = {"warning": "SMOKE TEST: these scores mean nothing"} if cfg.get("smoke_test") else {}
    out |= {"selected_model": winner, "rule": "highest validation triple F1, then entity F1", "versions": versions(),
            "models": {k: {"encoder_learning_rate": r["settings"]["encoder_learning_rate"], **r["validation"]} for k, r in per_model.items()},
            "all_runs": results}
    data.save_json(out, data.ROOT / cfg["output_dir"] / "extraction" / "selection.json")
    return out


def load_best(key, selection, cfg, labels):
    model = build(key, cfg, labels)
    weights = run_folder(key, selection["models"][key]["encoder_learning_rate"], cfg) / "best.pt"
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model


def extract_all(cfg):
    """Run the SELECTED model on every report. These predictions are the input of the graph milestone."""
    out = data.ROOT / cfg["output_dir"] / "extraction"
    selection = json.loads((out / "selection.json").read_text(encoding="utf-8"))
    splits, labels = load_splits(cfg)
    key = selection["selected_model"]
    model, tokenizer = load_best(key, selection, cfg, labels), pp.load_tokenizer(cfg["models"][key])
    reports = [{"report_id": e["report_id"], "split": split, **p} for split, part in splits.items()
               for e, p in zip(part, predict_all(model, part, tokenizer, cfg))]
    data.save_json({"model": key, "threshold": selection["models"][key]["threshold"], "reports": reports}, out / "extracted.json")
    return reports


def evaluate_test(cfg):
    """Locked: refuses to run until a model has been selected on validation."""
    path = data.ROOT / cfg["output_dir"] / "extraction" / "selection.json"
    if not path.exists():
        raise RuntimeError("The test set is locked until model selection is finished.")
    selection = json.loads(path.read_text(encoding="utf-8"))
    splits, labels = load_splits(cfg)
    scores = {}
    for key, chosen in selection["models"].items():
        model = load_best(key, selection, cfg, labels)
        predictions = predict_all(model, splits["test"], pp.load_tokenizer(cfg["models"][key]), cfg)
        scores[key] = metrics.score(splits["test"], predictions, chosen["threshold"])
        data.save_json([{"report_id": e["report_id"], **p} for e, p in zip(splits["test"], predictions)], path.parent / f"test_predictions_{key}.json")
        del model
    data.save_json(scores, path.parent / "test_scores.json")
    return scores


def load_results(cfg):
    """Return (selection, test scores). Trains only if there are no saved results."""
    folder = data.ROOT / cfg["output_dir"] / "extraction"
    for name, step in [("selection.json", run), ("test_scores.json", evaluate_test), ("extracted.json", extract_all)]:
        if not (folder / name).exists():
            step(cfg)
    return [json.loads((folder / n).read_text(encoding="utf-8")) for n in ("selection.json", "test_scores.json")]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    config = data.load_config()
    if args.smoke_test:
        config = smoke_config(config)
    result = run(config, log=lambda m: print(m, flush=True))
    print("Selected on validation:", result["selected_model"])
    if args.smoke_test:
        evaluate_test(config)
        extract_all(config)
        print("Smoke test passed. Its scores mean nothing.")

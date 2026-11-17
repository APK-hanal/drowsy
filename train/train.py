"""
Train the eye-state CNN.

    python3 train/train.py --sanity                      # 1. can the pipeline learn at all?
    python3 train/train.py --demo --epochs 15            # 2. model on ALL data (no honest score)
    python3 train/train.py --val bob --test carol        # 3. proper run, tested on an unseen person
    python3 train/train.py --loo                         # 4. every leave-one-person-out fold

Each run writes train/runs/<timestamp>_<mode>/ with the model (model.pt), settings, a per-epoch
log, results, and (when a test person exists) the images it got wrong.
"""
import argparse
import csv
import json
import os
import random
import sys
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import metrics
from eyecnn import EyeCNN, count_parameters, save_checkpoint
from eyedata import (DEFAULT_DATA, DEFAULT_SUSPECTS, EyeDataset, SplitError, describe,
                     leave_one_person_out, load_samples, pos_weight, split_by_person)

HERE = os.path.dirname(os.path.abspath(__file__))


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, dataset, device, criterion=None, batch=256):
    """Returns (closed-probabilities, labels, mean loss or None), in the dataset's order."""
    model.eval()
    probs, labels, loss_sum = [], [], 0.0
    for x, y in DataLoader(dataset, batch_size=batch, shuffle=False, num_workers=0):
        logits = model(x.to(device))
        if criterion is not None:
            loss_sum += criterion(logits, y.to(device)).item() * len(y)
        probs.append(torch.sigmoid(logits).cpu().numpy())
        labels.append(y.numpy())
    labels = np.concatenate(labels).astype(int)
    return np.concatenate(probs), labels, (loss_sum / len(labels) if criterion is not None else None)


def fmt(x):
    return "  -  " if x is None or x != x else f"{x * 100:5.1f}%"


def write_curve(log, path):
    """Optional training-curve picture (needs matplotlib)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib not installed, so no curve.png. Everything else is saved.)")
        return
    epochs = [r["epoch"] for r in log]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
    ax[0].plot(epochs, [r["train_loss"] for r in log], label="train")
    if "val_loss" in log[0]:
        ax[0].plot(epochs, [r["val_loss"] for r in log], label="validation")
    ax[0].set_title("loss")
    ax[0].set_xlabel("epoch")
    ax[0].legend()
    if "val_auc" in log[0]:
        ax[1].plot(epochs, [r["val_auc"] for r in log])
        ax[1].set_title("validation AUC (1.0 = perfect)")
        ax[1].set_xlabel("epoch")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def train_run(parts, args, run_dir, device, tag):
    """Trains on parts['train']; uses parts['val'] (if present) to pick the best epoch and the
    decision threshold; reports on parts['test'] (if present)."""
    os.makedirs(run_dir, exist_ok=True)
    set_seed(args.seed)

    train_s = parts["train"]
    train_ds = EyeDataset(train_s, train=True, seed=args.seed)
    val_ds = EyeDataset(parts["val"]) if parts.get("val") else None
    loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0)

    model = EyeCNN().to(device)
    print(f"Model: {count_parameters(model):,} parameters. Training on {len(train_s)} images.")
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight(train_s)], device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    log, best_key, best_epoch, best_state, stale = [], None, 0, None, 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_ds.set_epoch(epoch)          # new random augmentations every epoch
        model.train()
        loss_sum, correct, n = 0.0, 0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(y)
            correct += ((logits > 0).float() == y).sum().item()
            n += len(y)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        row = {"epoch": epoch, "train_loss": loss_sum / n, "train_acc": correct / n, "lr": lr}
        line = f"epoch {epoch:>2}/{args.epochs}  train loss {row['train_loss']:.3f} acc {fmt(row['train_acc'])}"
        if val_ds is not None:
            vp, vy, vloss = predict(model, val_ds, device, criterion)
            row.update(val_loss=vloss, val_auc=metrics.auc(vy, vp),
                       val_recall=metrics.summarize(vy, vp, 0.5)["recall"])
            line += f"  | val loss {vloss:.3f} AUC {row['val_auc']:.3f} closed-recall {fmt(row['val_recall'])}"
            key = (round(row["val_auc"], 4), -vloss)      # best epoch: highest AUC, ties -> lowest loss
            if best_key is None or key > best_key:
                best_key, best_epoch, stale = key, epoch, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                line += "  *best"
            else:
                stale += 1
        row["seconds"] = round(time.time() - t0, 1)
        log.append(row)
        print(line + f"  ({row['seconds']}s)", flush=True)
        if val_ds is not None and stale >= args.patience:
            print(f"No improvement for {args.patience} epochs, stopping early.")
            break

    if val_ds is None:                                   # no validation: keep the final weights
        best_epoch = len(log)
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)

    # ---- decision threshold: chosen on the validation person, never on the test person ----
    result = {"best_epoch": best_epoch, "epochs_run": len(log), "mode": tag}
    if val_ds is not None:
        vp, vy, _ = predict(model, val_ds, device)
        thr = metrics.best_threshold(vy, vp, beta=2.0)
        result["validation"] = metrics.summarize(vy, vp, thr)
    else:
        thr = 0.5
    result["threshold"] = thr

    # ---- final test on the unseen person, with the EAR baseline for comparison ----
    if parts.get("test"):
        test_ds = EyeDataset(parts["test"])
        tp_, ty, _ = predict(model, test_ds, device)
        ref = train_s + parts.get("val", [])
        ear_thr = metrics.best_threshold([s.label for s in ref], metrics.ear_scores(ref), beta=2.0)
        test_ear = metrics.ear_scores(parts["test"])
        result["test"] = metrics.summarize(ty, tp_, thr)
        result["ear_baseline"] = metrics.summarize(ty, test_ear, ear_thr)
        rows = metrics.breakdown(parts["test"], ty, tp_, thr, test_ear, ear_thr)
        result["by_condition"] = rows
        t, e = result["test"], result["ear_baseline"]
        print("\n=== TEST on unseen person(s): " + ", ".join(sorted({s.person for s in parts["test"]})) + " ===")
        print(f"CNN : accuracy {fmt(t['accuracy'])}  closed-recall {fmt(t['recall'])}  "
              f"precision {fmt(t['precision'])}  AUC {t['auc']:.3f}  (threshold {thr:.2f})")
        print(f"EAR : accuracy {fmt(e['accuracy'])}  closed-recall {fmt(e['recall'])}  "
              f"precision {fmt(e['precision'])}  AUC {e['auc']:.3f}  (best threshold from training people)\n")
        print(metrics.format_table(rows))
        n_wrong = metrics.save_errors(parts["test"], tp_, thr, os.path.join(run_dir, "errors"))
        print(f"\n{n_wrong} test mistakes. The worst are in {os.path.join(run_dir, 'errors')}")

    # ---- save everything ----
    meta = {"mode": tag, "best_epoch": best_epoch, "seed": args.seed,
            "people": {k: sorted({s.person for s in v}) for k, v in parts.items()}}
    save_checkpoint(os.path.join(run_dir, "model.pt"), model, thr, meta)
    with open(os.path.join(run_dir, "settings.json"), "w") as f:
        json.dump(metrics.to_jsonable({"args": vars(args), "device": str(device),
                                       "torch": torch.__version__, **meta}), f, indent=2)
    with open(os.path.join(run_dir, "results.json"), "w") as f:
        json.dump(metrics.to_jsonable(result), f, indent=2)
    fields = sorted({k for r in log for k in r}, key=lambda k: (k != "epoch", k))
    with open(os.path.join(run_dir, "log.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(log)
    write_curve(log, os.path.join(run_dir, "curve.png"))
    print(f"\nSaved to {run_dir}  (best epoch {best_epoch}, threshold {thr:.2f})")
    return result


def sanity_check(samples, args, device) -> bool:
    """Overfit 32 images. A healthy pipeline memorises them almost instantly; if it can't,
    something is broken (labels, preprocessing, model), so don't bother with a long run."""
    chosen = []
    for label in (0, 1):
        pool = [s for s in samples if s.label == label]
        if not pool:
            sys.exit("Sanity check needs both open and closed images.")
        chosen += pool[::max(1, len(pool) // 16)][:16]
    loader = DataLoader(EyeDataset(chosen, train=False), batch_size=32, shuffle=True, num_workers=0)
    set_seed(args.seed)
    model = EyeCNN().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    print(f"Sanity check: trying to memorise {len(chosen)} images...")
    for epoch in range(1, 81):
        model.train()
        correct = n = 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            criterion(logits, y).backward()
            optimizer.step()
            correct += ((logits > 0).float() == y).sum().item()
            n += len(y)
        if epoch % 5 == 0 or correct / n >= 0.98:
            print(f"  epoch {epoch:>2}: accuracy {fmt(correct / n)}")
        if correct / n >= 0.98:
            print("PASS: the model can learn from this data.")
            return True
    print("FAIL: could not memorise 32 images in 80 epochs. Check the preview.png from check_data.py "
          "(are labels right?) and the aug_preview.png from eyedata.py.")
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--suspects", default=DEFAULT_SUSPECTS)
    ap.add_argument("--out", default=os.path.join(HERE, "runs"))
    ap.add_argument("--sanity", action="store_true", help="overfit 32 images as a pipeline check")
    ap.add_argument("--demo", action="store_true", help="train on ALL data; no honest score")
    ap.add_argument("--loo", action="store_true", help="leave-one-person-out over everyone")
    ap.add_argument("--val", nargs="+", default=[], help="validation person(s)")
    ap.add_argument("--test", nargs="+", default=[], help="test person(s), never used for training")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--patience", type=int, default=6, help="stop after this many epochs without improvement")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch {torch.__version__}, device: {device}")
    if not os.path.isdir(args.data):
        sys.exit(f"No data folder at {args.data}")
    suspects = args.suspects if os.path.isfile(args.suspects) else None
    if suspects is None:
        print("Note: no suspects.csv found. Run check_data.py first to exclude bad frames.")
    samples, n_excl = load_samples(args.data, suspects)
    if not samples:
        sys.exit("No usable images found.")
    people = sorted({s.person for s in samples})
    print(f"{len(samples)} images from {len(people)} people {people} ({n_excl} excluded)\n")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if args.sanity:
        sys.exit(0 if sanity_check(samples, args, device) else 1)

    if args.demo:
        print("DEMO MODE: training on ALL data with nothing held out. The model is fine to play with,\n"
              "but its scores say NOTHING about how it handles new people. Don't quote them.\n")
        train_run({"train": samples}, args, os.path.join(args.out, f"{stamp}_demo"), device, "demo")
        return

    try:
        if args.loo:
            results = {}
            for test_person, parts in leave_one_person_out(samples):
                print(f"\n################ fold: test = {test_person} ################")
                for name in ("train", "val", "test"):
                    print(describe(name, parts[name]))
                results[test_person] = train_run(
                    parts, args, os.path.join(args.out, f"{stamp}_loo", test_person), device, "loo")
            print("\n================ LEAVE-ONE-PERSON-OUT SUMMARY ================")
            print(f"{'test person':<14}{'CNN recall':>11}{'CNN prec.':>10}{'CNN AUC':>9}"
                  f"{'EAR recall':>12}{'EAR prec.':>10}{'EAR AUC':>9}{'best ep.':>9}")
            for person, r in results.items():
                c, e = r["test"], r["ear_baseline"]
                print(f"{person:<14}{fmt(c['recall']):>11}{fmt(c['precision']):>10}{c['auc']:>9.3f}"
                      f"{fmt(e['recall']):>12}{fmt(e['precision']):>10}{e['auc']:>9.3f}{r['best_epoch']:>9}")
            mean = lambda vals: float(np.nanmean(vals))
            print(f"{'AVERAGE':<14}{fmt(mean([r['test']['recall'] for r in results.values()])):>11}"
                  f"{fmt(mean([r['test']['precision'] for r in results.values()])):>10}"
                  f"{mean([r['test']['auc'] for r in results.values()]):>9.3f}"
                  f"{fmt(mean([r['ear_baseline']['recall'] for r in results.values()])):>12}"
                  f"{fmt(mean([r['ear_baseline']['precision'] for r in results.values()])):>10}"
                  f"{mean([r['ear_baseline']['auc'] for r in results.values()]):>9.3f}")
            best_eps = sorted(r["best_epoch"] for r in results.values())
            print(f"\nMedian best epoch: {best_eps[len(best_eps) // 2]}. For the final model on everyone run:"
                  f"\n  python3 train/train.py --demo --epochs {best_eps[len(best_eps) // 2]}")
        elif args.val or args.test:
            parts = split_by_person(samples, args.val, args.test)
            for name in ("train", "val", "test"):
                print(describe(name, parts[name]))
            print()
            train_run(parts, args, os.path.join(args.out, f"{stamp}_split"), device, "split")
        else:
            print("Choose a mode: --sanity, --demo, --val X --test Y, or --loo (see --help).")
    except SplitError as err:
        sys.exit(f"Split problem: {err}")


if __name__ == "__main__":
    main()
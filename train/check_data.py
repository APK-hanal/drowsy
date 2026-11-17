"""
Audit the collected eye images before training. Reads only, never deletes.

    python3 train/check_data.py

Prints counts per person / condition, finds broken or blank images, and flags
frames that are probably mislabeled (using the EAR saved in each manifest).
Writes:  train/suspects.csv  (frames to exclude later)
         train/preview.png   (random sample of open and closed crops to eyeball)
"""
import argparse
import csv
import os
import random
import sys
from collections import defaultdict

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA = os.path.join(os.path.dirname(HERE), "data")
EXPECTED_SIZE = 96
MIN_EAR_GAP = 0.06      # open vs closed median EAR must differ by at least this


def load_rows(data_dir):
    rows = []
    for person in sorted(os.listdir(data_dir)):
        pdir = os.path.join(data_dir, person)
        if not os.path.isdir(pdir):
            continue
        for session in sorted(os.listdir(pdir)):
            manifest = os.path.join(pdir, session, "manifest.csv")
            if not os.path.isfile(manifest):
                continue
            with open(manifest, newline="") as f:
                for r in csv.DictReader(f):
                    if not r.get("file") or r.get("label") not in ("open", "closed"):
                        continue   # skip a truncated last line
                    r["path"] = os.path.join(pdir, session, *r["file"].split("/"))
                    rows.append(r)
    return rows


def image_problem(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return "unreadable file"
    if img.shape != (EXPECTED_SIZE, EXPECTED_SIZE):
        return f"wrong size {img.shape[1]}x{img.shape[0]}"
    if img.std() < 3:
        return "blank image (no detail)"
    if img.mean() < 15:
        return "too dark"
    if img.mean() > 240:
        return "overexposed"
    return None


def make_preview(rows, out_path, per_class=10, seed=0):
    rng = random.Random(seed)
    strips = []
    for label in ("open", "closed"):
        pool = [r for r in rows if r["label"] == label]
        picks = rng.sample(pool, min(per_class, len(pool)))
        tiles = [cv2.imread(r["path"], cv2.IMREAD_GRAYSCALE) for r in picks]
        tiles += [np.zeros((EXPECTED_SIZE, EXPECTED_SIZE), np.uint8)] * (per_class - len(tiles))
        row = np.hstack(tiles)
        bar = np.full((24, row.shape[1]), 40, np.uint8)
        cv2.putText(bar, label.upper(), (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, 255, 1)
        strips += [bar, row]
    cv2.imwrite(out_path, np.vstack(strips))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", default=DEFAULT_DATA, help="folder holding data/<person>/<session>/")
    ap.add_argument("--out-dir", default=HERE, help="where suspects.csv and preview.png go")
    ap.add_argument("--ear-skip", default="lookdown",
                    help="conditions where low EAR with open eyes is expected, so EAR checks are skipped")
    ap.add_argument("--no-preview", action="store_true")
    args = ap.parse_args()

    if not os.path.isdir(args.data):
        sys.exit(f"No data folder at {args.data}")
    rows = load_rows(args.data)
    if not rows:
        sys.exit("No images found (expected data/<person>/<session>/manifest.csv).")
    skip_ear = {c.strip() for c in args.ear_skip.split(",") if c.strip()}

    flagged = {}   # path -> reason (first reason wins)

    # 1. broken / blank / badly exposed images
    for r in rows:
        problem = image_problem(r["path"])
        if problem:
            flagged[r["path"]] = problem

    # 2. per-session EAR sanity check (catches blinks while "open", peeking while "closed")
    sessions = defaultdict(list)
    for r in rows:
        sessions[(r["person"], r["session"], r["condition"])].append(r)

    session_notes = []
    for (person, session, condition), rs in sessions.items():
        if condition in skip_ear:
            continue
        ears = {"open": [], "closed": []}
        for r in rs:
            try:
                ears[r["label"]].append((float(r["ear"]), r))
            except (TypeError, ValueError):
                pass
        if not ears["open"] or not ears["closed"]:
            session_notes.append(f"{person}/{session}: missing the open or the closed class")
            continue
        med_open = float(np.median([e for e, _ in ears["open"]]))
        med_closed = float(np.median([e for e, _ in ears["closed"]]))
        if med_open - med_closed < MIN_EAR_GAP:
            session_notes.append(
                f"{person}/{session}: open EAR {med_open:.2f} vs closed {med_closed:.2f} "
                f"look too similar. Eyes not fully closed, or bad crops? Consider re-recording.")
            continue
        cutoff = (med_open + med_closed) / 2
        for e, r in ears["open"]:
            if e < cutoff:
                flagged.setdefault(r["path"], "open frame with closed-range EAR (blink?)")
        for e, r in ears["closed"]:
            if e > cutoff:
                flagged.setdefault(r["path"], "closed frame with open-range EAR (peeking?)")

    # ---- report ----
    table = defaultdict(lambda: {"open": 0, "closed": 0, "flagged": 0})
    for r in rows:
        key = (r["person"], r["condition"])
        table[key][r["label"]] += 1
        if r["path"] in flagged:
            table[key]["flagged"] += 1

    print(f"\nData folder: {args.data}\n")
    print(f"{'person':<14}{'condition':<14}{'open':>7}{'closed':>8}{'flagged':>9}")
    print("-" * 52)
    for (person, condition), c in sorted(table.items()):
        print(f"{person:<14}{condition:<14}{c['open']:>7}{c['closed']:>8}{c['flagged']:>9}")

    people = sorted({r["person"] for r in rows})
    n_open = sum(1 for r in rows if r["label"] == "open")
    n_closed = len(rows) - n_open
    print("-" * 52)
    print(f"Total: {len(rows)} crops from {len(people)} people "
          f"({n_open} open, {n_closed} closed). Flagged: {len(flagged)}")

    print("\nThings to look at:")
    notes = list(session_notes)
    if min(n_open, n_closed) == 0 or max(n_open, n_closed) > 1.5 * min(n_open, n_closed):
        notes.append(f"Classes are unbalanced overall ({n_open} open vs {n_closed} closed).")
    for person in people:
        po = sum(1 for r in rows if r["person"] == person and r["label"] == "open")
        pc = sum(1 for r in rows if r["person"] == person and r["label"] == "closed")
        if min(po, pc) == 0 or max(po, pc) > 1.5 * min(po, pc):
            notes.append(f"{person}: open/closed counts are uneven ({po} vs {pc}).")
    if len(people) >= 6:
        notes.append(f"{len(people)} people: enough for one validation person and one test person.")
    elif len(people) >= 3:
        notes.append(f"{len(people)} people: use leave-one-person-out evaluation; results will be rough.")
    else:
        notes.append(f"Only {len(people)} people: you can't honestly claim it works on unseen people yet.")
    for n in notes:
        print(f"  - {n}")

    # ---- outputs ----
    os.makedirs(args.out_dir, exist_ok=True)
    sus_path = os.path.join(args.out_dir, "suspects.csv")
    with open(sus_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "reason"])
        for path, reason in sorted(flagged.items()):
            w.writerow([os.path.relpath(path, args.data).replace(os.sep, "/"), reason])
    print(f"\nWrote {sus_path} ({len(flagged)} flagged frames, nothing deleted).")

    if not args.no_preview:
        good = [r for r in rows if r["path"] not in flagged]
        if any(r["label"] == "open" for r in good) and any(r["label"] == "closed" for r in good):
            prev = os.path.join(args.out_dir, "preview.png")
            make_preview(good, prev)
            print(f"Wrote {prev}. Open it and check that the top row is open eyes "
                  f"and the bottom row is closed eyes.")


if __name__ == "__main__":
    main()
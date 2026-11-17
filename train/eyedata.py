"""
Data pipeline for training the eye-state CNN: load -> split by person -> augment.

    python3 train/eyedata.py --val bob --test carol       # preview a split
    python3 train/eyedata.py --loo                        # preview leave-one-person-out folds
    python3 train/eyedata.py --aug-preview                # writes train/aug_preview.png

Conventions used everywhere in the training code:
    label 1 = CLOSED (the "positive" class we most want to catch), label 0 = OPEN.
    Images are 96x96 grayscale on disk, 64x64 and scaled to [-1, 1] for the model.
"""
import argparse
import csv
import os
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Set, Tuple

import cv2
import numpy as np

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:      # the loading / splitting / augmentation code below works without torch
    torch = None
    Dataset = object

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA = os.path.join(os.path.dirname(HERE), "data")
DEFAULT_SUSPECTS = os.path.join(HERE, "suspects.csv")

IN_SIZE = 96     # size of the saved crops
OUT_SIZE = 64    # size fed to the CNN
LABELS = {"open": 0, "closed": 1}


# --------------------------------------------------------------------------- loading
@dataclass
class Sample:
    path: str
    rel: str          # path relative to the data folder, "/" separated (matches suspects.csv)
    label: int        # 1 = closed, 0 = open
    person: str
    session: str
    condition: str
    eye: str
    ear: float        # nan if missing


def load_suspects(path: Optional[str]) -> Set[str]:
    """Reads the 'file' column of suspects.csv (written by check_data.py)."""
    if not path:
        return set()
    with open(path, newline="") as f:
        return {row["file"] for row in csv.DictReader(f) if row.get("file")}


def load_samples(data_dir: str, suspects_path: Optional[str] = None) -> Tuple[List[Sample], int]:
    """Returns (samples, number_excluded). Frames listed in suspects_path are skipped."""
    excluded = load_suspects(suspects_path)
    samples: List[Sample] = []
    n_excluded = 0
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
                    if not r.get("file") or r.get("label") not in LABELS:
                        continue   # truncated last line
                    rel = f"{person}/{session}/{r['file']}"
                    if rel in excluded:
                        n_excluded += 1
                        continue
                    try:
                        ear = float(r.get("ear", "nan"))
                    except ValueError:
                        ear = float("nan")
                    samples.append(Sample(
                        path=os.path.join(pdir, session, *r["file"].split("/")),
                        rel=rel, label=LABELS[r["label"]], person=person, session=session,
                        condition=r.get("condition", ""), eye=r.get("eye", ""), ear=ear))
    return samples, n_excluded


# --------------------------------------------------------------------------- splitting
class SplitError(Exception):
    pass


def _check_part(name: str, items: List[Sample]):
    if not items:
        raise SplitError(f"The {name} set is empty.")
    labels = {s.label for s in items}
    if labels != {0, 1}:
        missing = "closed" if 1 not in labels else "open"
        raise SplitError(f"The {name} set has no {missing} images.")


def split_by_person(samples: List[Sample], val_people: List[str],
                    test_people: List[str]) -> Dict[str, List[Sample]]:
    """Every person lands in exactly one set, so the model is always tested on faces it never saw."""
    everyone = sorted({s.person for s in samples})
    val, test = set(val_people), set(test_people)
    if not val or not test:
        raise SplitError("Name at least one validation person and one test person.")
    if val & test:
        raise SplitError(f"Same person in both val and test: {sorted(val & test)}")
    unknown = (val | test) - set(everyone)
    if unknown:
        raise SplitError(f"Unknown people {sorted(unknown)}. Available: {everyone}")
    parts = {"train": [], "val": [], "test": []}
    for s in samples:
        parts["val" if s.person in val else "test" if s.person in test else "train"].append(s)
    for name, items in parts.items():
        _check_part(name, items)
    return parts


def leave_one_person_out(samples: List[Sample]) -> Iterator[Tuple[str, Dict[str, List[Sample]]]]:
    """Each person takes a turn as the test set. The next person (alphabetically, wrapping
    round) is the validation set, and everyone else trains. Needs at least 3 people."""
    people = sorted({s.person for s in samples})
    if len(people) < 3:
        raise SplitError(f"Leave-one-person-out needs at least 3 people, found {len(people)}.")
    for i, test_person in enumerate(people):
        val_person = people[(i + 1) % len(people)]
        yield test_person, split_by_person(samples, [val_person], [test_person])


def describe(name: str, items: List[Sample]) -> str:
    people = sorted({s.person for s in items})
    c = Counter(s.label for s in items)
    conds = Counter(s.condition for s in items)
    cond_txt = ", ".join(f"{k}:{v}" for k, v in sorted(conds.items()))
    return (f"{name:<6} {len(items):>6} images | open {c[0]:>5} closed {c[1]:>5} | "
            f"people {people} | {cond_txt}")


def pos_weight(items: List[Sample]) -> float:
    """For BCEWithLogitsLoss(pos_weight=...): makes the rarer class count more."""
    n_closed = sum(s.label for s in items)
    n_open = len(items) - n_closed
    return n_open / max(1, n_closed)


# --------------------------------------------------------------------------- augmentation
def _augment(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random geometry + lighting on the 96x96 uint8 image. Mimics different head poses,
    camera distances, lighting and focus, so the CNN can't just memorise your friends' faces."""
    c = IN_SIZE / 2
    M = cv2.getRotationMatrix2D((c, c), rng.uniform(-10, 10), rng.uniform(0.88, 1.15))
    M[:, 2] += rng.uniform(-5, 5, size=2)
    out = cv2.warpAffine(img, M, (IN_SIZE, IN_SIZE), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)

    f = out.astype(np.float32) * rng.uniform(0.7, 1.3) + rng.uniform(-25, 25)   # contrast, brightness
    f = np.clip(f, 0, 255)
    f = 255.0 * (f / 255.0) ** rng.uniform(0.7, 1.4)                             # gamma
    out = f.astype(np.uint8)

    if rng.random() < 0.3:
        k = int(rng.choice([3, 5]))
        out = cv2.GaussianBlur(out, (k, k), 0)
    return out


def preprocess(img: np.ndarray, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """uint8 96x96 -> float32 64x64 in [-1, 1]. Pass an rng to augment (training only)."""
    if rng is not None:
        img = _augment(img, rng)
    img = cv2.resize(img, (OUT_SIZE, OUT_SIZE), interpolation=cv2.INTER_AREA)
    if rng is not None and rng.random() < 0.3:
        noisy = img.astype(np.float32) + rng.normal(0, rng.uniform(2, 8), img.shape)
        img = np.clip(noisy, 0, 255).astype(np.uint8)
    return (img.astype(np.float32) / 255.0 - 0.5) / 0.5


# --------------------------------------------------------------------------- torch dataset
def _read_gray(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Cannot read {path}. Run check_data.py and pass its suspects.csv.")
    if img.shape != (IN_SIZE, IN_SIZE):
        raise ValueError(f"{path} is {img.shape[1]}x{img.shape[0]}, expected {IN_SIZE}x{IN_SIZE}.")
    return img


class EyeDataset(Dataset):
    """Loads every image into memory once (a few thousand 96x96 crops is only tens of MB).

    train=True  -> random augmentation. Call set_epoch(e) each epoch so it changes between
                   epochs but stays reproducible for a given seed.
    train=False -> plain resize, identical every time (use for validation and test).
    Keep DataLoader num_workers=0 (the default) so set_epoch takes effect.
    """

    def __init__(self, samples: List[Sample], train: bool = False, seed: int = 0):
        self.samples = samples
        self.train = train
        self.seed = seed
        self.epoch = 0
        self.images = (np.stack([_read_gray(s.path) for s in samples])
                       if samples else np.zeros((0, IN_SIZE, IN_SIZE), np.uint8))

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i: int):
        if torch is None:
            raise RuntimeError("PyTorch is not installed. Run: pip install torch")
        rng = np.random.default_rng([self.seed, self.epoch, i]) if self.train else None
        x = preprocess(self.images[i], rng)
        return torch.from_numpy(x).unsqueeze(0), torch.tensor(float(self.samples[i].label))


# --------------------------------------------------------------------------- command line
def write_aug_preview(samples: List[Sample], out_path: str, n_aug: int = 9, seed: int = 0):
    rows = []
    for label, name in ((0, "OPEN"), (1, "CLOSED")):
        pick = next((s for s in samples if s.label == label), None)
        if pick is None:
            continue
        img = _read_gray(pick.path)
        tiles = [preprocess(img)] + [preprocess(img, np.random.default_rng([seed, k]))
                                      for k in range(n_aug)]
        tiles = [np.clip(t * 127.5 + 127.5, 0, 255).astype(np.uint8) for t in tiles]
        row = np.hstack(tiles)
        bar = np.full((22, row.shape[1]), 40, np.uint8)
        cv2.putText(bar, f"{name}: first tile = what validation/test sees, rest = training augmentations",
                    (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, 255, 1)
        rows += [bar, row]
    cv2.imwrite(out_path, np.vstack(rows))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--suspects", default=DEFAULT_SUSPECTS,
                    help="suspects.csv from check_data.py (frames to skip)")
    ap.add_argument("--val", nargs="+", default=[], help="person(s) for validation")
    ap.add_argument("--test", nargs="+", default=[], help="person(s) for the final test")
    ap.add_argument("--loo", action="store_true", help="show leave-one-person-out folds")
    ap.add_argument("--aug-preview", action="store_true")
    args = ap.parse_args()

    if not os.path.isdir(args.data):
        sys.exit(f"No data folder at {args.data}")
    suspects = args.suspects if os.path.isfile(args.suspects) else None
    if suspects is None:
        print("Note: no suspects.csv found. Run check_data.py first to exclude bad frames.\n")
    samples, n_excl = load_samples(args.data, suspects)
    if not samples:
        sys.exit("No usable images found.")

    people = sorted({s.person for s in samples})
    print(f"{len(samples)} usable images from {len(people)} people {people} "
          f"({n_excl} excluded via suspects.csv)\n")

    try:
        if args.loo:
            for test_person, parts in leave_one_person_out(samples):
                print(f"=== test: {test_person} ===")
                for name in ("train", "val", "test"):
                    print("  " + describe(name, parts[name]))
        elif args.val or args.test:
            parts = split_by_person(samples, args.val, args.test)
            for name in ("train", "val", "test"):
                print(describe(name, parts[name]))
            print(f"\npos_weight for the loss (train): {pos_weight(parts['train']):.2f}")
        elif not args.aug_preview:
            print("Choose a split, e.g.:  --val <person> --test <person>   or   --loo")
    except SplitError as err:
        sys.exit(f"Split problem: {err}")

    if args.aug_preview:
        out = os.path.join(HERE, "aug_preview.png")
        write_aug_preview(samples, out)
        print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
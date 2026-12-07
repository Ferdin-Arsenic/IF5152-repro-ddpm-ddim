"""E2: FID / IS of a sample dir (from src.sample) against CIFAR-10 train, with torch-fidelity
(TF-ported Inception, the same feature extractor as the papers' TF code). Appends one row to a CSV.

  python -m src.fid --samples /content/drive/.../ddim_S50_eta0 --csv results/e1_fid_table.csv
"""
import argparse
import csv
import json
from pathlib import Path

import torch
import torch_fidelity

from src.sample import load_samples

COLUMNS = ["sampler", "eta", "S", "n_samples", "seed", "fid", "is_mean", "is_std",
           "sample_time_s", "imgs_per_s", "gpu", "model", "spacing"]


class Uint8Images(torch.utils.data.Dataset):
    """torch-fidelity wants uint8 tensors shaped 3xHxW."""

    def __init__(self, imgs):
        self.imgs = imgs

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        return torch.from_numpy(self.imgs[i]).permute(2, 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True, help="dir written by src.sample")
    ap.add_argument("--n", type=int, default=None, help="score only the first n samples")
    ap.add_argument("--ref", default="cifar10-train")
    ap.add_argument("--csv", default="results/e1_fid_table.csv")
    ap.add_argument("--quick", action="store_true", help="CPU pipe test: FID of the samples against themselves (~0)")
    args = ap.parse_args()

    meta = json.loads((Path(args.samples) / "meta.json").read_text())
    imgs = load_samples(args.samples, args.n)
    ds = Uint8Images(imgs)
    m = torch_fidelity.calculate_metrics(
        input1=ds, input2=ds if args.quick else args.ref,
        fid=True, isc=True, isc_splits=2 if args.quick else 10,
        cuda=torch.cuda.is_available(), batch_size=200, verbose=False)
    row = {
        "sampler": meta["sampler"], "eta": meta["eta"] if meta["sampler"] == "ddim" else "sigma_hat",
        "S": meta["steps"], "n_samples": len(imgs), "seed": meta["seed"],
        "fid": round(m["frechet_inception_distance"], 3),
        "is_mean": round(m["inception_score_mean"], 3), "is_std": round(m["inception_score_std"], 3),
        "sample_time_s": meta["sample_time_s"], "imgs_per_s": meta["imgs_per_s"], "gpu": meta["device"], "model": meta["model"], "spacing": meta["spacing"],
    }
    if args.n and args.n < meta["n_generated"]:
        row["sample_time_s"] = None  # time was measured for all n_generated images, not this subset
    print(json.dumps(row))
    path = Path(args.csv)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)


if __name__ == "__main__":
    main()

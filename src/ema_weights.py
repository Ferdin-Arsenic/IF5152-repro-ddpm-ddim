"""Build the EMA version of the official CIFAR-10 DDPM as a diffusers UNet directory.

google/ddpm-cifar10-32 holds the NON-EMA weights (every tensor equals ermongroup's "cifar10"), while the official
DDIM code samples from "ema_cifar10". That exact equality gives the name mapping, so nothing is mapped by hand.

  python -m src.ema_weights --out /content/drive/MyDrive/if5152_g1/ema_cifar10
  python -m src.sample ... --unet /content/drive/MyDrive/if5152_g1/ema_cifar10
"""
import argparse
import hashlib
import urllib.request
from pathlib import Path

import torch

from src.sample import load_unet

CKPTS = {  # URLs and MD5 sums from ermongroup/ddim, functions/ckpt_util.py
    "raw": ("https://heibox.uni-heidelberg.de/f/869980b53bf5416c8a28/?dl=1", "82ed3067fd1002f5cf4c339fb80c4669"),
    "ema": ("https://heibox.uni-heidelberg.de/f/2e4f01e2d9ee49bab1d5/?dl=1", "1fa350b952534ae442b1d5235cce5cd3"),
}


def fetch(name, cache):
    url, md5 = CKPTS[name]
    path = cache / f"{name}.ckpt"
    if not path.exists():
        urllib.request.urlretrieve(url, path)
    assert hashlib.md5(path.read_bytes()).hexdigest() == md5, f"{path} is corrupt: delete it and rerun"
    return torch.load(path, map_location="cpu", weights_only=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = Path(ap.parse_args().out)
    cache = out / "original"
    cache.mkdir(parents=True, exist_ok=True)
    raw, ema = fetch("raw", cache), fetch("ema", cache)

    unet = load_unet("cpu")
    state, used = {}, set()
    for name, v in unet.state_dict().items():
        # squeeze: attention layers are 1x1 convs in the original and linear layers in diffusers
        hits = [k for k, r in raw.items() if r.squeeze().shape == v.squeeze().shape and torch.equal(r.squeeze(), v.squeeze())]
        # some biases are identical twins (summed at the same point, so same gradients): fine only if EMA agrees too
        assert hits and all(torch.equal(ema[k], ema[hits[0]]) for k in hits), f"{name}: ambiguous match {hits}"
        state[name] = ema[hits[0]].reshape(v.shape)
        used.update(hits)
    assert len(used) == len(state) == len(raw), "some original tensors were not mapped"

    unet.load_state_dict(state)
    unet.save_pretrained(out)
    print(f"mapped {len(state)} tensors, EMA UNet saved to {out}")


if __name__ == "__main__":
    main()

"""Observation-only retrieval features; tap the exact three JPEGs sent to Ora."""
from io import BytesIO

import numpy as np
from PIL import Image


def describe(images, state):
    visual, chroma = [], []
    for frame in images:
        im = Image.open(BytesIO(frame)).convert("RGB")
        visual.extend((np.asarray(im.resize((4, 4), Image.Resampling.BOX)).ravel() / 255.).tolist())
        rgb = np.asarray(im, dtype=float)
        # Permutation invariant to a change of hue. Used only for prototype applicability.
        chroma.extend(np.quantile(np.ptp(rgb, axis=2), [.90, .98, .995, .999]).tolist())
    return dict(visual=visual, proprio=list(map(float, state)), chroma=chroma)


def opening(path):
    with np.load(path / "first.npz") as z:
        return describe([z[f"jpeg{i}"].tobytes() for i in range(3)], z["state"])


def distance(a, b):
    def rms(key):
        return np.mean(np.square(np.subtract(a[key], b[key]))) ** .5
    return float(rms("visual") + .25 * rms("proprio"))

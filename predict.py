#!/usr/bin/env python3
"""Load exported weights.bin/vocab.json/config.json and predict next words.

weights.bin is the raw float32 little-endian payload; weights.js (loaded by
the browser demo, index.html) is base64 of the identical bytes. train.py
writes both from the same bytes, and parity_test.js verifies they match.

Used for the Python side of the JS parity test (parity_test.js) and as a
standalone sanity check that the exported files are self-contained.
Generation is argmax only; no temperature sampling.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from train import MAX_CONTEXT, tokenize

ROOT = Path(__file__).resolve().parent
DEFAULT_PROMPTS = [
    "what is the course fee for",
    "the total duration of the course is",
    "i am late can i join",
    "will i get a recording",
    "what is the syllabus of",
    "where can we contact",
    "quantum bananas dance",  # all out-of-vocabulary
]


def load_model():
    for name in ("config.json", "vocab.json", "weights.bin"):
        if not (ROOT / name).is_file():
            raise SystemExit(
                f"missing {name} in {ROOT} — run `python3 train.py` to "
                "regenerate the exported weights/vocab/config")
    config = json.loads((ROOT / "config.json").read_text())
    vocab = json.loads((ROOT / "vocab.json").read_text())
    flat = np.fromfile(ROOT / "weights.bin", dtype="<f4")
    expected = sum(int(np.prod(e["shape"])) for e in config["weights_order"])
    if flat.size != expected:
        raise SystemExit(
            f"weights.bin size mismatch with config.json: config expects "
            f"{expected} float32 values, file has {flat.size} — rerun "
            "`python3 train.py` so weights.bin/weights.js/config.json match")
    weights, offset = {}, 0
    for entry in config["weights_order"]:
        count = int(np.prod(entry["shape"]))
        weights[entry["key"]] = flat[offset:offset + count].reshape(entry["shape"])
        offset += count
    return config, vocab, weights


def predict_probs(config, weights, ids):
    H = config["lstm_units"]
    h = np.zeros(H, dtype=np.float64)
    c = np.zeros(H, dtype=np.float64)
    for tok in ids[-MAX_CONTEXT:]:
        z = (weights["E"][tok].astype(np.float64) @ weights["Wx"]
             + h @ weights["Wh"] + weights["b"])
        i = 1 / (1 + np.exp(-z[:H]))
        f = 1 / (1 + np.exp(-z[H:2 * H]))
        g = np.tanh(z[2 * H:3 * H])
        o = 1 / (1 + np.exp(-z[3 * H:]))
        c = f * c + i * g
        h = o * np.tanh(c)
    logits = h @ weights["Wd"] + weights["bd"]
    logits -= logits.max()
    exp = np.exp(logits)
    return exp / exp.sum()


def top_k(config, vocab, weights, ids, k=5):
    probs = predict_probs(config, weights, ids)
    ranked = sorted(range(1, len(probs)), key=lambda idx: -probs[idx])[:k]
    return [{"index": int(idx), "word": vocab["index_to_word"][str(idx)],
             "prob": float(probs[idx])} for idx in ranked]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompts", nargs="*", default=DEFAULT_PROMPTS)
    ap.add_argument("--out", default=None, help="also write JSON results here")
    args = ap.parse_args()
    config, vocab, weights = load_model()
    word_to_index = vocab["word_to_index"]
    results = []
    for prompt in args.prompts:
        words = tokenize(prompt)
        ids = [word_to_index[w] for w in words if w in word_to_index]
        oov = [w for w in words if w not in word_to_index]
        top5 = top_k(config, vocab, weights, ids) if ids else []
        results.append({"prompt": prompt, "ids": ids, "oov": oov, "top5": top5})
        print(f"{prompt!r} ids={ids} oov={oov} "
              f"top5={[(t['word'], round(t['prob'], 4)) for t in top5]}")
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()

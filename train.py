#!/usr/bin/env python3
"""Retrain the Next Word Prediction LSTM in pure NumPy and export browser weights.

Original notebook architecture (NextWordPredictor.ipynb):
    Embedding(306, 100) -> LSTM(150) -> Dense(306, softmax)
306 = 305 words + padding, trained on a tiny CampusX DSMP FAQ corpus.

This retrain keeps the same architecture shape (100-dim embeddings, one
LSTM(150), softmax over the vocabulary) but the corpus is cleaned first
(third-party email addresses, URLs and a personal line removed; see
README.md), so the cleaned vocabulary is smaller and the embedding/dense
sizes shrink accordingly. TensorFlow/PyTorch were not available in the
retrain environment, so training is implemented here with NumPy
(backpropagation through time + Adam). No temperature sampling: generation
is plain argmax, exactly as in the notebook.

Deviation from the notebook, documented honestly: the notebook pre-padded
every prefix to length 56, so the LSTM first consumed dozens of padding
tokens. This retrain/inference uses variable-length sequences (zero initial
state, real tokens only, context truncated to the last 56 tokens). The set
of (prefix -> next word) training pairs is identical to the notebook's;
only the padding burn-in is dropped, which makes short prompts behave
sensibly and keeps Python/JS inference in exact parity.
"""
import argparse
import base64
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
# Keras Tokenizer default filters (apostrophe is NOT filtered).
FILTERS = '!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n'
EMB_DIM = 100
LSTM_UNITS = 150
MAX_CONTEXT = 56


def tokenize(text):
    """Keras-Tokenizer-compatible: lowercase, filter punctuation, split.

    One documented normalisation: curly apostrophe -> straight apostrophe,
    so typing "don't" matches the corpus token.
    """
    text = text.lower().replace("\u2019", "'")
    for ch in FILTERS:
        text = text.replace(ch, " ")
    return text.split()


def build_vocab(lines):
    counts = Counter()
    first_seen = {}
    for line in lines:
        for tok in tokenize(line):
            counts[tok] += 1
            first_seen.setdefault(tok, len(first_seen))
    # Frequency descending, ties by first occurrence (Keras-like ordering).
    words = sorted(counts, key=lambda w: (-counts[w], first_seen[w]))
    word_to_index = {w: i + 1 for i, w in enumerate(words)}  # 0 = padding
    return word_to_index


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class LSTMModel:
    def __init__(self, vocab_size, emb_dim=EMB_DIM, units=LSTM_UNITS, seed=42):
        rng = np.random.default_rng(seed)
        self.vocab_size = vocab_size
        self.emb_dim = emb_dim
        self.units = units
        glorot = lambda fan_in, fan_out: np.sqrt(6.0 / (fan_in + fan_out))
        E = rng.uniform(-0.05, 0.05, (vocab_size, emb_dim)).astype(np.float32)
        E[0] = 0.0  # padding row, never trained (no pad tokens are fed)
        Wx = rng.uniform(-glorot(emb_dim, 4 * units), glorot(emb_dim, 4 * units),
                         (emb_dim, 4 * units)).astype(np.float32)
        # Orthogonal recurrent kernel (Keras default), rows orthonormal.
        q, _ = np.linalg.qr(rng.normal(size=(4 * units, units)))
        Wh = q.T.astype(np.float32)
        b = np.zeros(4 * units, dtype=np.float32)
        b[units:2 * units] = 1.0  # Keras unit_forget_bias
        Wd = rng.uniform(-glorot(units, vocab_size), glorot(units, vocab_size),
                         (units, vocab_size)).astype(np.float32)
        bd = np.zeros(vocab_size, dtype=np.float32)
        self.params = {"E": E, "Wx": Wx, "Wh": Wh, "b": b, "Wd": Wd, "bd": bd}

    def forward_batch(self, X, lengths, cache=False):
        """X: (B, T) input ids, lengths: input length per row.

        Returns probs (B, T, V) and optionally the BPTT cache.
        Rows past their length keep their state frozen (masked).
        """
        p = self.params
        B, T = X.shape
        H = self.units
        h = np.zeros((B, H), dtype=np.float32)
        c = np.zeros((B, H), dtype=np.float32)
        probs = np.zeros((B, T, self.vocab_size), dtype=np.float32)
        steps = []
        for t in range(T):
            active = (t < lengths).astype(np.float32)[:, None]
            emb = p["E"][X[:, t]]
            z = emb @ p["Wx"] + h @ p["Wh"] + p["b"]
            i = sigmoid(z[:, :H])
            f = sigmoid(z[:, H:2 * H])
            g = np.tanh(z[:, 2 * H:3 * H])
            o = sigmoid(z[:, 3 * H:])
            c_new = f * c + i * g
            tanh_c = np.tanh(c_new)
            h_new = o * tanh_c
            if cache:
                steps.append(dict(emb=emb, h_prev=h, c_prev=c, i=i, f=f, g=g,
                                  o=o, tanh_c=tanh_c, active=active,
                                  h=h_new * active + h * (1 - active)))
            c = c_new * active + c * (1 - active)
            h = h_new * active + h * (1 - active)
            logits = h @ p["Wd"] + p["bd"]
            logits = logits - logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            probs[:, t] = exp / exp.sum(axis=1, keepdims=True)
        return probs, steps

    def loss_and_grads(self, X, Y, lengths):
        """Mean cross-entropy over valid (prefix -> next word) pairs + grads."""
        p = self.params
        B, T = X.shape
        H = self.units
        probs, steps = self.forward_batch(X, lengths, cache=True)
        mask = (np.arange(T)[None, :] < lengths[:, None])
        n_pairs = int(mask.sum())
        picked = np.take_along_axis(probs, Y[:, :, None], axis=2)[:, :, 0]
        loss = -float(np.log(np.maximum(picked[mask], 1e-12)).mean())
        acc = float((probs.argmax(axis=2)[mask] == Y[mask]).mean())

        grads = {k: np.zeros_like(v) for k, v in p.items()}
        dh_next = np.zeros((B, H), dtype=np.float32)
        dc_next = np.zeros((B, H), dtype=np.float32)
        for t in reversed(range(T)):
            s = steps[t]
            active = s["active"]
            dlogits = probs[:, t].copy()
            dlogits[np.arange(B), Y[:, t]] -= 1.0
            dlogits *= active
            dlogits /= n_pairs
            grads["Wd"] += s["h"].T @ dlogits
            grads["bd"] += dlogits.sum(axis=0)
            dh = dlogits @ p["Wd"].T + dh_next
            dh_new = dh * active
            dh_prev = dh * (1 - active)
            do = dh_new * s["tanh_c"]
            dc = (dc_next + dh_new * s["o"] * (1 - s["tanh_c"] ** 2)) * active
            df = dc * s["c_prev"]
            di = dc * s["g"]
            dg = dc * s["i"]
            dc_prev = dc * s["f"] + dc_next * (1 - active)
            dz = np.concatenate([
                di * s["i"] * (1 - s["i"]),
                df * s["f"] * (1 - s["f"]),
                dg * (1 - s["g"] ** 2),
                do * s["o"] * (1 - s["o"]),
            ], axis=1)
            grads["Wx"] += s["emb"].T @ dz
            grads["Wh"] += s["h_prev"].T @ dz
            grads["b"] += dz.sum(axis=0)
            np.add.at(grads["E"], X[:, t], dz @ p["Wx"].T)
            dh_next = dz @ p["Wh"].T + dh_prev
            dc_next = dc_prev
        return loss, acc, grads

    def predict_probs(self, ids):
        """Next-word probabilities for one token-id sequence (no padding)."""
        p = self.params
        H = self.units
        h = np.zeros(H, dtype=np.float32)
        c = np.zeros(H, dtype=np.float32)
        for tok in ids[-MAX_CONTEXT:]:
            z = p["E"][tok] @ p["Wx"] + h @ p["Wh"] + p["b"]
            i = sigmoid(z[:H]); f = sigmoid(z[H:2 * H])
            g = np.tanh(z[2 * H:3 * H]); o = sigmoid(z[3 * H:])
            c = f * c + i * g
            h = o * np.tanh(c)
        logits = h @ p["Wd"] + p["bd"]
        logits = logits - logits.max()
        exp = np.exp(logits)
        return exp / exp.sum()


def make_batches(seqs, batch_size):
    """seqs: list of token-id lines. Sorted by length to minimise padding."""
    usable = [s for s in seqs if len(s) >= 2]
    usable.sort(key=len)
    batches = []
    for start in range(0, len(usable), batch_size):
        chunk = usable[start:start + batch_size]
        T = max(len(s) for s in chunk) - 1
        X = np.zeros((len(chunk), T), dtype=np.int64)
        Y = np.zeros((len(chunk), T), dtype=np.int64)
        lengths = np.zeros(len(chunk), dtype=np.int64)
        for r, s in enumerate(chunk):
            X[r, :len(s) - 1] = s[:-1]
            Y[r, :len(s) - 1] = s[1:]
            lengths[r] = len(s) - 1
        batches.append((X, Y, lengths))
    return batches


def evaluate(model, batches):
    total_loss, total_acc, total_pairs = 0.0, 0.0, 0
    for X, Y, lengths in batches:
        probs, _ = model.forward_batch(X, lengths)
        mask = (np.arange(X.shape[1])[None, :] < lengths[:, None])
        picked = np.take_along_axis(probs, Y[:, :, None], axis=2)[:, :, 0]
        n = int(mask.sum())
        total_loss += -float(np.log(np.maximum(picked[mask], 1e-12)).sum())
        total_acc += float((probs.argmax(axis=2)[mask] == Y[mask]).sum())
        total_pairs += n
    return total_loss / total_pairs, total_acc / total_pairs, total_pairs


def gradcheck():
    rng = np.random.default_rng(0)
    model = LSTMModel(vocab_size=11, emb_dim=5, units=4, seed=1)
    seqs = [[1, 2, 3, 4], [5, 6, 7], [2, 2, 9, 10, 3]]
    (X, Y, lengths), = make_batches(seqs, 16)
    _, _, grads = model.loss_and_grads(X, Y, lengths)
    eps = 1e-3
    worst = 0.0
    for name in model.params:
        param = model.params[name]
        for _ in range(8):
            idx = tuple(rng.integers(0, d) for d in param.shape)
            orig = param[idx]
            param[idx] = orig + eps
            lp, _, _ = model.loss_and_grads(X, Y, lengths)
            param[idx] = orig - eps
            lm, _, _ = model.loss_and_grads(X, Y, lengths)
            param[idx] = orig
            numeric = (lp - lm) / (2 * eps)
            worst = max(worst, abs(numeric - grads[name][idx]))
    print(f"gradcheck max |numeric - analytic| = {worst:.2e}")
    assert worst < 5e-3, "gradient check failed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=0.008)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gradcheck", action="store_true")
    args = ap.parse_args()
    if args.gradcheck:
        gradcheck()
        return

    started = time.time()
    lines = [l for l in (ROOT / "data" / "corpus.txt").read_text().splitlines() if l.strip()]
    word_to_index = build_vocab(lines)
    index_to_word = {i: w for w, i in word_to_index.items()}
    vocab_size = len(word_to_index) + 1  # + padding index 0
    seqs = [[word_to_index[t] for t in tokenize(l)] for l in lines]
    batches = make_batches(seqs, args.batch_size)
    model = LSTMModel(vocab_size, seed=args.seed)
    n_params = int(sum(v.size for v in model.params.values()))
    init_loss, init_acc, n_pairs = evaluate(model, batches)
    print(f"corpus lines={len(lines)} vocab={len(word_to_index)} (+pad={vocab_size}) "
          f"pairs={n_pairs} params={n_params}")
    print(f"init loss={init_loss:.4f} acc={init_acc:.4f}")

    # Adam state
    m = {k: np.zeros_like(v) for k, v in model.params.items()}
    v = {k: np.zeros_like(v) for k, v in model.params.items()}
    rng = np.random.default_rng(args.seed)
    history = [{"epoch": 0, "loss": init_loss, "accuracy": init_acc}]
    step = 0
    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(len(batches))
        for bi in order:
            X, Y, lengths = batches[bi]
            _, _, grads = model.loss_and_grads(X, Y, lengths)
            norm = np.sqrt(sum(float((g.astype(np.float64) ** 2).sum())
                               for g in grads.values()))
            if norm > 5.0:
                grads = {k: g * (5.0 / norm) for k, g in grads.items()}
            step += 1
            for k in model.params:
                m[k] = 0.9 * m[k] + 0.1 * grads[k]
                v[k] = 0.999 * v[k] + 0.001 * grads[k] ** 2
                m_hat = m[k] / (1 - 0.9 ** step)
                v_hat = v[k] / (1 - 0.999 ** step)
                model.params[k] -= args.lr * m_hat / (np.sqrt(v_hat) + 1e-8)
            model.params["E"][0] = 0.0
        if epoch % 20 == 0 or epoch == args.epochs:
            loss, acc, _ = evaluate(model, batches)
            history.append({"epoch": epoch, "loss": loss, "accuracy": acc})
            print(f"epoch {epoch}/{args.epochs} loss={loss:.4f} acc={acc:.4f} "
                  f"({time.time() - started:.0f}s)")

    final_loss, final_acc, _ = evaluate(model, batches)

    def generate(prompt, n=10):
        ids = [word_to_index[t] for t in tokenize(prompt) if t in word_to_index]
        out = list(tokenize(prompt))
        for _ in range(n):
            probs = model.predict_probs(ids)
            probs[0] = -1  # never emit padding
            nxt = int(np.argmax(probs))
            ids.append(nxt)
            out.append(index_to_word[nxt])
        return " ".join(out)

    prompts = ["what is the course fee for", "the total duration of the course is",
               "i am late can i join", "will i get a recording",
               "what is the syllabus of", "where can we contact"]
    samples = {p: generate(p) for p in prompts}
    for p, s in samples.items():
        print(f"sample: {p!r} -> {s!r}")

    # ---- export ----
    # One canonical weight payload, two encodings of the exact same bytes:
    #   weights.bin - raw float32 little-endian, read by predict.py and
    #                 parity_test.js
    #   weights.js  - base64 of those bytes as window.WEIGHTS_B64, loaded
    #                 via <script> by index.html (the browser demo)
    # Both are written here on every retrain so they can never desync.
    order = ["E", "Wx", "Wh", "b", "Wd", "bd"]
    shapes = {k: list(model.params[k].shape) for k in order}
    raw = b"".join(model.params[k].astype("<f4").tobytes() for k in order)
    (ROOT / "weights.bin").write_bytes(raw)
    (ROOT / "weights.js").write_text(
        'window.WEIGHTS_B64="' + base64.b64encode(raw).decode("ascii") + '";\n')
    config = {
        "architecture": f"Embedding({vocab_size}, {EMB_DIM}) -> LSTM({LSTM_UNITS}) "
                        f"-> Dense({vocab_size}, softmax)",
        "original_notebook_architecture": "Embedding(306, 100) -> LSTM(150) -> "
                                          "Dense(306, softmax) on 305-word vocab",
        "vocab_size_incl_padding": vocab_size,
        "vocab_words": len(word_to_index),
        "embedding_dim": EMB_DIM,
        "lstm_units": LSTM_UNITS,
        "max_context": MAX_CONTEXT,
        "gate_order": "i, f, c, o (Keras)",
        "padding": "none at inference; zero initial state, last 56 tokens "
                   "(notebook pre-padded to 56; see README)",
        "generation": "argmax only, no temperature sampling",
        "weights_file": "weights.bin",
        "browser_weights_file": "weights.js",
        "weights_dtype": "float32 little-endian",
        "weights_encoding": "weights.bin is the raw float32-LE payload; "
                            "weights.js is base64 of the identical bytes as "
                            "window.WEIGHTS_B64 for the browser demo. "
                            "train.py writes both from the same bytes.",
        "weights_order": [
            {"name": "embedding", "key": "E", "shape": shapes["E"]},
            {"name": "lstm_kernel", "key": "Wx", "shape": shapes["Wx"]},
            {"name": "lstm_recurrent_kernel", "key": "Wh", "shape": shapes["Wh"]},
            {"name": "lstm_bias", "key": "b", "shape": shapes["b"]},
            {"name": "dense_kernel", "key": "Wd", "shape": shapes["Wd"]},
            {"name": "dense_bias", "key": "bd", "shape": shapes["bd"]},
        ],
        "tokenizer_filters": FILTERS,
        "corpus": "data/corpus.txt (cleaned CampusX DSMP FAQ text from the "
                  "notebook; emails/URLs/personal line removed)",
    }
    (ROOT / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (ROOT / "vocab.json").write_text(json.dumps({
        "word_to_index": word_to_index,
        "index_to_word": {str(i): w for i, w in index_to_word.items()},
    }, indent=2) + "\n")
    metrics = {
        "corpus_lines": len(lines),
        "vocab_words": len(word_to_index),
        "vocab_size_incl_padding": vocab_size,
        "training_pairs": n_pairs,
        "parameters": n_params,
        "epochs": args.epochs,
        "batch_size_lines": args.batch_size,
        "optimizer": f"Adam lr={args.lr}, grad-clip 5.0, seed={args.seed}",
        "framework": f"NumPy {np.__version__} (TensorFlow/PyTorch unavailable "
                     "in retrain environment)",
        "initial_loss": init_loss, "initial_accuracy": init_acc,
        "final_train_loss": final_loss, "final_train_accuracy": final_acc,
        "note": "Train-set (memorisation) metrics on a tiny FAQ corpus; "
                "not a general-English quality measure. No held-out set: "
                "the corpus is 78 lines.",
        "history": history,
        "sample_generations_argmax_10": samples,
        "runtime_seconds": round(time.time() - started, 1),
    }
    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"exported weights.bin ({(ROOT / 'weights.bin').stat().st_size} bytes), "
          f"weights.js (base64 of the same bytes), "
          f"vocab.json, config.json, metrics.json")
    print(f"final loss={final_loss:.4f} acc={final_acc:.4f}")


if __name__ == "__main__":
    main()

# Next Word Prediction Using LSTM and Word Embedding

**Live demo:** https://wordflow-lstm.vercel.app

A next-word prediction model with a static browser demo: type a prompt and
the model predicts the most probable next word, entirely client-side.

## Honest scope — read this first

- The training corpus is **tiny and domain-specific**: 78 lines of FAQ text
  about a Data Science Mentorship Program (the CampusX DSMP FAQ text embedded
  in the original notebook, `NextWordPredictor.ipynb`). It is **not** a
  general-English corpus, and the model is not a general language model.
- Vocabulary is **276 words** (+1 padding class). Any word outside that
  vocabulary is out-of-vocabulary (OOV): the demo ignores it and shows a
  warning naming the ignored words. Prompts outside the FAQ domain produce
  poor predictions.
- Reported accuracy/loss are **train-set (memorisation) metrics** on those
  78 lines. There is no held-out test set, so do not read them as
  generalisation quality.

## Model

Original notebook architecture:

```
Embedding(306, 100) -> LSTM(150) -> Dense(306, softmax)
```

(306 = 305 corpus words + padding.) This retrain keeps the same shape —
100-dimensional embeddings, a single LSTM layer with 150 units, softmax over
the vocabulary — but on the **cleaned** corpus (below), so the vocabulary is
276 words and the model is:

```
Embedding(277, 100) -> LSTM(150) -> Dense(277, softmax)   # 220,127 parameters
```

There are **no** stacked SimpleRNN(256) layers and **no temperature
sampling**; generation is plain argmax, exactly as in the notebook. Earlier
README/profile wording claiming SimpleRNN/temperature was incorrect.

### Corpus cleaning (documented changes from the notebook text)

`data/corpus.txt` is the notebook FAQ text with:

1. A personal/introduction line removed entirely.
2. Three third-party email addresses removed (the sentences now end at
   "…mail us" / "…sending a mail").
3. Three URLs removed (including a spreadsheet/course link with ID tokens).
4. Curly apostrophes normalised to straight apostrophes so typing `don't`
   matches the corpus token.

That cleaning is why the vocabulary dropped from 305 to 276 words: the
removed email/URL/personal tokens are gone rather than kept as dead classes.

### Retrain details and deviations

- The notebook saved no weights or tokenizer, so the model was retrained
  from scratch. TensorFlow and PyTorch were unavailable in the retrain
  environment, so `train.py` implements the LSTM in **NumPy** (BPTT + Adam,
  gradient-checked: max numeric/analytic gradient difference 3.2e-04).
- Training pairs are the same (prefix → next word) pairs as the notebook:
  845 pairs from 78 lines. Optimiser: Adam, lr 0.008, batch 16 lines,
  100 epochs, seed 42, gradient clipping at norm 5.
- One deviation: the notebook pre-padded every prefix to length 56, so the
  LSTM first consumed dozens of padding tokens. This retrain and the browser
  inference use variable-length sequences (zero initial state, real tokens
  only, context truncated to the last 56 tokens). Short prompts therefore
  behave sensibly, and Python/JS inference match exactly.
- Tokenizer matches Keras defaults: lowercase, punctuation filters
  `!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~` plus tab/newline (apostrophe kept),
  split on whitespace.

### Results (train set)

| | loss | accuracy |
|---|---|---|
| Initial | 5.624 | 1.1% |
| After 100 epochs | **0.107** | **94.9%** |

(For reference, the original notebook run reported loss 0.117 / 96.5% at
epoch 100 on the uncleaned corpus.) Full history in `metrics.json`.

Sample argmax generations (10 words) — note the drift/repetition typical of
a tiny-corpus model:

- `what is the course fee for` → "…data science mentorship program dsmp 2023 2023 you will be"
- `the total duration of the course is` → "…7 months so the total course fee becomes 799 7"
- `i am late can i join` → "…the program in the middle will i be able to"
- `where can we contact` → "…you make the payment you will be able to see"

## Browser demo

Static files, no backend: `index.html` + `model.js` fetch `config.json` and
`vocab.json`, load the weights from `weights.js`, and run a hand-written
JavaScript LSTM forward pass (Keras gate order i, f, c, o). Serve the folder
over HTTP (browsers block `fetch()` from `file://`):

```bash
python3 -m http.server 8000   # then open http://localhost:8000
```

The UI shows top-5 predictions with probabilities, sample FAQ prompts, an
OOV warning, and the corpus disclosure above.

There is one weight payload (~0.9 MB) in two encodings of the **identical
bytes**, both written by `train.py` on every retrain so they cannot desync:

- `weights.bin` — raw float32 little-endian arrays concatenated in the order
  documented in `config.json` (`weights_order`): embedding, LSTM kernel,
  LSTM recurrent kernel, LSTM bias, dense kernel, dense bias. Read by
  `predict.py` and `parity_test.js`.
- `weights.js` — base64 of those exact bytes as `window.WEIGHTS_B64`,
  loaded via `<script src="weights.js">` by the browser demo (so the static
  page needs no binary fetch). `parity_test.js` verifies it decodes
  byte-identically to `weights.bin`.

## Reproduce / verify

Needs Python 3.12 with NumPy (pinned in `requirements.txt`; that is the only
Python dependency — training/inference are pure NumPy + stdlib) and Node.js
for the parity test.

```bash
pip install -r requirements.txt  # numpy==1.26.4
python3 train.py --gradcheck     # BPTT gradient check
python3 train.py                 # retrain + export weights.bin AND weights.js,
                                 # vocab.json, config.json, metrics.json (~1 minute)
python3 predict.py --out python_predictions.json
node parity_test.js              # needs weights.bin from train.py (above);
                                 # weights.js==weights.bin byte check, then
                                 # JS vs Python parity on fixed prompts
```

Parity test result for the exported weights: all 7 prompts pass (including
an all-OOV prompt), top-1 predictions identical, maximum top-5 probability
difference ~2e-15. See `parity_results.json`.

## Files

| File | Purpose |
|---|---|
| `data/corpus.txt` | Cleaned FAQ corpus (78 lines) |
| `train.py` | NumPy training + export |
| `predict.py` | Load exported weights, predict (Python reference) |
| `model.js` | Tokenizer + LSTM forward pass (browser and Node) |
| `index.html` | Static demo UI |
| `vocab.json` / `config.json` | Vocabulary and model/weights layout |
| `weights.bin` | Trained float32 weights (raw payload; Python/parity). Generated by `train.py` and not committed as a binary — run `python3 train.py` first; the browser demo uses the committed `weights.js` |
| `weights.js` | Base64 of the identical bytes (`window.WEIGHTS_B64`; browser demo) |
| `requirements.txt` | Pinned Python dependency (`numpy==1.26.4`) |
| `metrics.json` | Training metrics and sample generations |
| `parity_test.js` / `parity_results.json` | JS↔Python parity test and result |
| `python_predictions.json` | Python reference predictions for parity |
| `NextWordPredictor.ipynb` | Original notebook (reference only; privacy-scrubbed — third-party emails/URLs and a personal line removed, cell outputs cleared; the cleaned corpus in `data/corpus.txt` is what `train.py` uses) |
| `NLP_PRESENTATION_2024.pptx` / `Next Word Prediction Using RNN and Word Embedding.pdf` | Original presentation/report (reference only, not used by the demo or retrain) |

## Author
Gaikwad Siddanth — https://github.com/siddanthgaikwad · https://www.linkedin.com/in/siddanthgaikwad

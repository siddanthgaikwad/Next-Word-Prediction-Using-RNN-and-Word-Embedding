/* Parity test: JS (model.js) vs Python (predict.py -> python_predictions.json)
 * on fixed prompts. Run:  python3 predict.py --out python_predictions.json
 *                         node parity_test.js
 * Weights: weights.bin is the raw float32-LE payload read here and by
 * predict.py; weights.js is base64 of the identical bytes
 * (window.WEIGHTS_B64) loaded by the browser demo. This test first verifies
 * the two encodings match byte-for-byte, so a retrain cannot desync the demo.
 * Writes parity_results.json; exits non-zero on encoding mismatch, top-1
 * mismatch, or max top-5 probability difference above 1e-4.
 */
"use strict";
const fs = require("fs");
const path = require("path");
const model = require("./model.js");

const root = __dirname;
const config = JSON.parse(fs.readFileSync(path.join(root, "config.json"), "utf8"));
const vocab = JSON.parse(fs.readFileSync(path.join(root, "vocab.json"), "utf8"));
const buf = fs.readFileSync(path.join(root, "weights.bin"));
const weightsJs = fs.readFileSync(path.join(root, "weights.js"), "utf8");
const b64Match = weightsJs.match(/window\.WEIGHTS_B64="([A-Za-z0-9+/=]+)";/);
if (!b64Match || !Buffer.from(b64Match[1], "base64").equals(buf)) {
  console.error("FAIL weights.js (base64) does not decode to weights.bin — " +
                "rerun `python3 train.py` to regenerate both from the same bytes.");
  process.exit(1);
}
console.log("PASS weights.js base64 decodes byte-identically to weights.bin");
const weights = model.parseWeights(
  buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength), config);
const python = JSON.parse(
  fs.readFileSync(path.join(root, "python_predictions.json"), "utf8"));

let failures = 0;
const results = python.map((entry) => {
  const enc = model.encode(entry.prompt, vocab.word_to_index);
  const jsTop5 = enc.ids.length ? model.topK(weights, config, vocab, enc.ids, 5) : [];
  const idsMatch = JSON.stringify(enc.ids) === JSON.stringify(entry.ids);
  const oovMatch = JSON.stringify(enc.oov) === JSON.stringify(entry.oov);
  let maxProbDiff = 0;
  entry.top5.forEach((py, i) => {
    if (jsTop5[i]) maxProbDiff = Math.max(maxProbDiff, Math.abs(py.prob - jsTop5[i].prob));
  });
  const top1Match = entry.top5.length === 0
    ? jsTop5.length === 0
    : jsTop5.length > 0 && jsTop5[0].index === entry.top5[0].index;
  const pass = idsMatch && oovMatch && top1Match && maxProbDiff <= 1e-4;
  if (!pass) failures++;
  console.log(
    `${pass ? "PASS" : "FAIL"} ${JSON.stringify(entry.prompt)} ` +
    `py_top1=${entry.top5[0] ? entry.top5[0].word : "(none)"} ` +
    `js_top1=${jsTop5[0] ? jsTop5[0].word : "(none)"} ` +
    `max_prob_diff=${maxProbDiff.toExponential(2)} oov=${JSON.stringify(enc.oov)}`);
  return { prompt: entry.prompt, ids_match: idsMatch, oov_match: oovMatch,
           top1_match: top1Match, max_top5_prob_diff: maxProbDiff,
           python_top5: entry.top5, js_top5: jsTop5, pass };
});

fs.writeFileSync(path.join(root, "parity_results.json"),
  JSON.stringify({ tolerance: 1e-4, failures, results }, null, 2) + "\n");
console.log(failures === 0 ? "All parity checks passed." : `${failures} parity check(s) FAILED.`);
process.exit(failures === 0 ? 0 : 1);

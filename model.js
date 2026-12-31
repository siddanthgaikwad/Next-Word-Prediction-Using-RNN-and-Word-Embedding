/* Next-word LSTM inference in plain JS. Shared by index.html (browser)
 * and parity_test.js (Node). Architecture:
 *   Embedding(V, 100) -> LSTM(150) -> Dense(V, softmax), gate order i,f,c,o.
 * Generation is argmax only; there is no temperature sampling.
 */
(function (global) {
  "use strict";
  // Keras Tokenizer default filters (apostrophe is NOT filtered).
  var FILTERS = '!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n';

  function tokenize(text) {
    var t = String(text).toLowerCase().replace(/\u2019/g, "'");
    for (var i = 0; i < FILTERS.length; i++) {
      t = t.split(FILTERS[i]).join(" ");
    }
    return t.split(/\s+/).filter(Boolean);
  }

  function encode(text, wordToIndex) {
    var words = tokenize(text);
    var ids = [], known = [], oov = [];
    words.forEach(function (w) {
      if (Object.prototype.hasOwnProperty.call(wordToIndex, w)) {
        ids.push(wordToIndex[w]); known.push(w);
      } else {
        oov.push(w);
      }
    });
    return { words: words, ids: ids, known: known, oov: oov };
  }

  /* Slice the weight payload (float32 LE) per config.weights_order.
   * The payload arrives as raw bytes from weights.bin (Node/parity) or
   * base64-decoded from weights.js / window.WEIGHTS_B64 (browser);
   * both are the identical bytes, written together by train.py. */
  function parseWeights(arrayBuffer, config) {
    var flat = new Float32Array(arrayBuffer);
    var weights = {}, offset = 0;
    config.weights_order.forEach(function (entry) {
      var count = entry.shape.reduce(function (a, b) { return a * b; }, 1);
      weights[entry.key] = { data: flat.subarray(offset, offset + count), shape: entry.shape };
      offset += count;
    });
    if (offset !== flat.length) {
      throw new Error("weights size mismatch: config expects " + offset +
                      " floats, payload has " + flat.length +
                      " (weights.bin / weights.js out of sync with config.json?)");
    }
    return weights;
  }

  function sigmoid(x) { return 1 / (1 + Math.exp(-x)); }

  /* Next-word probabilities for a token-id sequence. Zero initial state,
   * no padding tokens, context truncated to the last max_context tokens.
   * Returns Float64Array of length vocab_size (index 0 = padding class). */
  function predictProbs(weights, config, ids) {
    var H = config.lstm_units, D = config.embedding_dim, V = config.vocab_size_incl_padding;
    var E = weights.E.data, Wx = weights.Wx.data, Wh = weights.Wh.data,
        b = weights.b.data, Wd = weights.Wd.data, bd = weights.bd.data;
    var h = new Float64Array(H), c = new Float64Array(H);
    var seq = ids.slice(-config.max_context);
    var z = new Float64Array(4 * H);
    for (var s = 0; s < seq.length; s++) {
      var tok = seq[s];
      for (var j = 0; j < 4 * H; j++) {
        var sum = b[j];
        for (var d = 0; d < D; d++) sum += E[tok * D + d] * Wx[d * 4 * H + j];
        for (var k = 0; k < H; k++) sum += h[k] * Wh[k * 4 * H + j];
        z[j] = sum;
      }
      for (var u = 0; u < H; u++) {
        var i = sigmoid(z[u]), f = sigmoid(z[H + u]),
            g = Math.tanh(z[2 * H + u]), o = sigmoid(z[3 * H + u]);
        c[u] = f * c[u] + i * g;
        h[u] = o * Math.tanh(c[u]);
      }
    }
    var logits = new Float64Array(V), max = -Infinity;
    for (var v = 0; v < V; v++) {
      var acc = bd[v];
      for (var u2 = 0; u2 < H; u2++) acc += h[u2] * Wd[u2 * V + v];
      logits[v] = acc;
      if (acc > max) max = acc;
    }
    var probs = new Float64Array(V), total = 0;
    for (var v2 = 0; v2 < V; v2++) { probs[v2] = Math.exp(logits[v2] - max); total += probs[v2]; }
    for (var v3 = 0; v3 < V; v3++) probs[v3] /= total;
    return probs;
  }

  /* Top-k predictions, padding class (index 0) excluded. */
  function topK(weights, config, vocab, ids, k) {
    var probs = predictProbs(weights, config, ids);
    var ranked = [];
    for (var idx = 1; idx < probs.length; idx++) {
      ranked.push({ index: idx, word: vocab.index_to_word[String(idx)], prob: probs[idx] });
    }
    ranked.sort(function (a, b2) { return b2.prob - a.prob; });
    return ranked.slice(0, k || 5);
  }

  /* Argmax generation, as in the original notebook. */
  function generate(weights, config, vocab, text, nWords) {
    var enc = encode(text, vocab.word_to_index);
    if (!enc.ids.length) return { text: "", oov: enc.oov };
    var ids = enc.ids.slice();
    var out = enc.known.slice();
    for (var n = 0; n < nWords; n++) {
      var best = topK(weights, config, vocab, ids, 1)[0];
      ids.push(best.index);
      out.push(best.word);
    }
    return { text: out.join(" "), oov: enc.oov };
  }

  var api = { tokenize: tokenize, encode: encode, parseWeights: parseWeights,
              predictProbs: predictProbs, topK: topK, generate: generate };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  global.NextWordModel = api;
})(typeof window !== "undefined" ? window : globalThis);

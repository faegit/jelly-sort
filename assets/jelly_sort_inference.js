(function (root) {
  'use strict';

  // The policy is memoryless, so greedy argmax can walk into short cycles and fail to
  // finish a board. This session guard keeps the states already visited during the current
  // demo, and picks the best legal move that neither undoes the previous one nor repeats a
  // board state. It is reset automatically whenever the board is not the successor of the
  // last chosen move (new game, undo, manual move, stopped demo).
  var session = { seen: null, last: null, next: null };

  var MAX_TUBES = 10;
  var MAX_CHANNELS = 11;
  var EMPTY_CHANNEL = 9;
  var PAD_CHANNEL = 10;

  function isUniversal(policy) {
    return !!policy && policy.version === 2 && policy.universal === true;
  }

  function compatible(policy, colorCount, capacity, tubeCount) {
    if (!policy || !Array.isArray(policy.layers) || policy.layers.length !== 3) return false;
    if (isUniversal(policy)) {
      return policy.capacity === capacity &&
        policy.inputSize === MAX_TUBES * capacity * MAX_CHANNELS &&
        policy.actionCount === MAX_TUBES * MAX_TUBES &&
        Number.isInteger(colorCount) && colorCount >= 3 && colorCount <= 9 &&
        tubeCount === colorCount + 1;
    }
    return policy.version === 1 && policy.colorCount === colorCount &&
      policy.capacity === capacity && policy.inputSize === tubeCount * capacity * (colorCount + 1) &&
      policy.actionCount === tubeCount * tubeCount;
  }

  function encode(tubes, colorCount, capacity) {
    var tubeCount = colorCount + 1;
    var channels = colorCount + 1;
    var input = new Float32Array(tubeCount * capacity * channels);
    for (var t = 0; t < tubeCount; t++) {
      var tube = tubes[t] || [];
      for (var slot = 0; slot < capacity; slot++) {
        var color = slot < tube.length ? tube[slot] : colorCount;
        if (!Number.isInteger(color) || color < 0 || color > colorCount) return null;
        input[(t * capacity + slot) * channels + color] = 1;
      }
    }
    return input;
  }

  // Universal encoding used by the 3-9 colour model: every board is padded onto a fixed
  // 10-tube grid. Channels 0-8 are colours, 9 marks an empty slot and 10 marks a tube that
  // does not exist in this game. The legal-action mask keeps padded tubes unreachable.
  function encodeUniversal(tubes, capacity) {
    var tubeCount = tubes.length;
    if (!Number.isInteger(tubeCount) || tubeCount < 4 || tubeCount > MAX_TUBES) return null;
    var input = new Float32Array(MAX_TUBES * capacity * MAX_CHANNELS);
    for (var t = 0; t < MAX_TUBES; t++) {
      var tube = t < tubeCount ? (tubes[t] || []) : null;
      for (var slot = 0; slot < capacity; slot++) {
        var channel;
        if (tube === null) channel = PAD_CHANNEL;
        else if (slot < tube.length) channel = tube[slot];
        else channel = EMPTY_CHANNEL;
        if (!Number.isInteger(channel) || channel < 0 || channel > PAD_CHANNEL) return null;
        input[(t * capacity + slot) * MAX_CHANNELS + channel] = 1;
      }
    }
    return input;
  }

  function decodeBase64(text) {
    if (typeof atob === 'function') {
      var binary = atob(text);
      var bytes = new Uint8Array(binary.length);
      for (var i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
      return bytes;
    }
    if (typeof Buffer !== 'undefined') return new Uint8Array(Buffer.from(text, 'base64'));
    return null;
  }

  // Quantised exports store weights as base64 int16 plus a per-layer scale. Decoding is
  // done once per layer and cached on the layer object, so the hot loop stays float32.
  function materialize(layer) {
    if (Array.isArray(layer.weights)) return true;
    if (typeof layer.weights !== 'string') return false;
    if (layer._weights) return true;
    var raw = decodeBase64(layer.weights);
    var biasRaw = decodeBase64(layer.bias);
    if (!raw || !biasRaw) return false;
    var codes = new Int16Array(raw.buffer, raw.byteOffset, raw.byteLength / 2);
    var biasCodes = new Int16Array(biasRaw.buffer, biasRaw.byteOffset, biasRaw.byteLength / 2);
    var weights = new Float32Array(codes.length);
    var bias = new Float32Array(biasCodes.length);
    var scale = layer.weightScale || 1;
    var biasScale = layer.biasScale || 1;
    for (var i = 0; i < codes.length; i++) weights[i] = codes[i] * scale;
    for (var j = 0; j < biasCodes.length; j++) bias[j] = biasCodes[j] * biasScale;
    layer._weights = weights;
    layer._bias = bias;
    return true;
  }

  // Scratch activation buffers, one per layer depth. `forward` is called once per demo
  // move (millions of times over a full verification run) and allocating 1-4 KB per layer
  // per call dominated the cost, so the buffers are reused. The result is consumed
  // immediately by chooseAction, before the next forward call.
  var scratch = [];

  var activeGroups = [];

  function forward(input, layers, oneHot) {
    // One-hot inputs have many groups of four zeros. Keep the dense sum's
    // grouping and order for nonzero groups so exported policies score identically.
    var groupedEnd = input.length - input.length % 4;
    if (oneHot) {
      activeGroups.length = 0;
      for (var col = 0; col < groupedEnd; col += 4) {
        if (input[col] || input[col + 1] || input[col + 2] || input[col + 3]) activeGroups.push(col);
      }
    }
    var activations = input;
    for (var layerIndex = 0; layerIndex < layers.length; layerIndex++) {
      var layer = layers[layerIndex];
      if (!materialize(layer)) return null;
      var weights = layer._weights || layer.weights;
      var bias = layer._bias || layer.bias;
      var inSize = layer.inputSize;
      var outSize = layer.outputSize;
      if (activations.length !== inSize || weights.length !== inSize * outSize || bias.length !== outSize) return null;
      var output = scratch[layerIndex];
      if (!output || output.length !== outSize) output = scratch[layerIndex] = new Float32Array(outSize);
      var act = activations;
      var relu = layer.relu;
      var offset = 0;
      for (var row = 0; row < outSize; row++, offset += inSize) {
        var sum = bias[row];
        var col = 0;
        if (oneHot && layerIndex === 0) {
          for (var group = 0; group < activeGroups.length; group++) {
            col = activeGroups[group];
            sum += weights[offset + col] * act[col] +
              weights[offset + col + 1] * act[col + 1] +
              weights[offset + col + 2] * act[col + 2] +
              weights[offset + col + 3] * act[col + 3];
          }
          col = groupedEnd;
        } else for (; col + 3 < inSize; col += 4) {
          sum += weights[offset + col] * act[col] +
            weights[offset + col + 1] * act[col + 1] +
            weights[offset + col + 2] * act[col + 2] +
            weights[offset + col + 3] * act[col + 3];
        }
        for (; col < inSize; col++) sum += weights[offset + col] * act[col];
        output[row] = relu && sum < 0 ? 0 : sum;
      }
      activations = output;
    }
    return activations;
  }

  function boardKey(tubes) {
    var parts = new Array(tubes.length);
    for (var i = 0; i < tubes.length; i++) parts[i] = tubes[i].join('.');
    return parts.join('|');
  }

  function resultKey(tubes, from, to) {
    var copy = new Array(tubes.length);
    for (var i = 0; i < tubes.length; i++) copy[i] = (i === from || i === to) ? tubes[i].slice() : tubes[i];
    copy[to].push(copy[from].pop());
    return boardKey(copy);
  }

  function resetSession() {
    session.seen = null;
    session.last = null;
    session.next = null;
  }

  function chooseAction(policy, tubes, colorCount, capacity, legalActions) {
    return pickAction(policy, tubes, colorCount, capacity, legalActions, session);
  }

  function pickAction(policy, tubes, colorCount, capacity, legalActions, state) {
    var tubeCount = colorCount + 1;
    if (!compatible(policy, colorCount, capacity, tubeCount) || !Array.isArray(legalActions) || !legalActions.length) {
      state.seen = null;
      state.last = null;
      state.next = null;
      return null;
    }
    var universal = isUniversal(policy);
    var stride = universal ? MAX_TUBES : tubeCount;
    var input = universal ? encodeUniversal(tubes, capacity) : encode(tubes, colorCount, capacity);
    if (!input || input.length !== policy.inputSize) return null;
    var q = forward(input, policy.layers, true);
    if (!q || q.length !== policy.actionCount) return null;

    var key = boardKey(tubes);
    if (!state.seen || key !== state.next) {
      state.seen = Object.create(null);
      state.last = null;
    }
    state.seen[key] = 1;

    var bestSafe = null, bestSafeQ = -Infinity, bestSafeNext = null;
    var bestAny = null, bestAnyQ = -Infinity, bestAnyNext = null;
    for (var i = 0; i < legalActions.length; i++) {
      var action = legalActions[i];
      if (!action || !Number.isInteger(action.from) || !Number.isInteger(action.to) ||
          action.from < 0 || action.to < 0 || action.from >= tubeCount || action.to >= tubeCount) continue;
      var value = q[action.from * stride + action.to];
      if (!Number.isFinite(value)) continue;
      if (value <= bestAnyQ && value <= bestSafeQ) continue;
      var next = resultKey(tubes, action.from, action.to);
      if (value > bestAnyQ) { bestAnyQ = value; bestAny = action; bestAnyNext = next; }
      if (state.last && state.last.from === action.to && state.last.to === action.from) continue;
      if (state.seen[next]) continue;
      if (value > bestSafeQ) { bestSafeQ = value; bestSafe = action; bestSafeNext = next; }
    }

    var pick = bestSafe || bestAny;
    if (!pick) { state.seen = null; state.last = null; state.next = null; return null; }
    var pickNext = bestSafe ? bestSafeNext : bestAnyNext;
    state.last = { from: pick.from, to: pick.to };
    state.next = pickNext;
    return {
      from: pick.from,
      to: pick.to,
      q: bestSafe ? bestSafeQ : bestAnyQ,
      stuck: !bestSafe
    };
  }

  // ---- demo controller -------------------------------------------------------------
  // The network is a reactive policy, so a long shuffle can stall without ever repeating a
  // board. The controller watches how much of the board is consolidated and hands over to
  // the greedy solver (assets/jelly_sort_solver.js) when the policy stops making progress.
  // index.html and training/verify_policies.mjs both drive the demo through this object,
  // so the acceptance script exercises exactly the browser pipeline.
  var STALL_LIMIT = 240;
  var LONG_PATH = 600;
  var PATH_ATTEMPTS = 3;

  function consolidated(tubes) {
    var total = 0;
    for (var i = 0; i < tubes.length; i++) {
      var tube = tubes[i] || [];
      if (!tube.length) continue;
      var mono = true;
      for (var k = 1; k < tube.length; k++) if (tube[k] !== tube[0]) { mono = false; break; }
      if (mono) total += tube.length;
    }
    return total;
  }

  // A -> B and B -> C can become A -> C when no intervening move
  // touches those tubes. With C equal to A, both moves can be dropped.
  function skipTransfers(tubeCount, moves) {
    var touched = new Array(tubeCount).fill(-1);
    var path = [];
    for (var i = 0; i < moves.length; i++) {
      var from = moves[i][0], to = moves[i][1];
      var index = touched[from];
      var previous = path[index];
      if (previous && previous.to === from && touched[previous.from] === index && touched[to] <= index) {
        touched[from] = previous.beforeTo;
        if (previous.from === to) {
          touched[to] = previous.beforeFrom;
          path[index] = null;
        } else {
          previous.to = to;
          previous.beforeTo = touched[to];
          touched[to] = index;
        }
      } else {
        path.push({ from: from, to: to, beforeFrom: touched[from], beforeTo: touched[to] });
        touched[from] = touched[to] = path.length - 1;
      }
    }
    return path.filter(Boolean).map(function (move) { return [move.from, move.to]; });
  }

  // A successful greedy search can revisit a board after its short history expires.
  // Drop the intervening moves before replaying the solution.
  function trimLoops(tubes, moves) {
    var board = tubes.map(function (tube) { return tube.slice(); });
    var keys = [boardKey(board)];
    var positions = new Map([[keys[0], 0]]);
    var path = [];
    for (var i = 0; i < moves.length; i++) {
      var move = moves[i];
      board[move[1]].push(board[move[0]].pop());
      var key = boardKey(board);
      var position = positions.get(key);
      if (position !== undefined) {
        while (keys.length > position + 1) positions.delete(keys.pop());
        path.length = position;
      } else {
        path.push(move);
        keys.push(key);
        positions.set(key, path.length);
      }
    }
    return path;
  }

  function createController(policy, colorCount, capacity, options) {
    var opts = options || {};
    var defaultLimit = colorCount >= 9 ? 64 : colorCount === 8 ? 128 : STALL_LIMIT;
    var stallLimit = Number.isInteger(opts.stallLimit) ? opts.stallLimit : defaultLimit;
    var state = { seen: null, last: null, next: null };
    var queue = null;
    var best = -1;
    var stale = 0;
    var nextTry = 0;
    var usedFallback = false;

    function reset() {
      state.seen = null;
      state.last = null;
      state.next = null;
      queue = null;
      best = -1;
      stale = 0;
      nextTry = 0;
      usedFallback = false;
    }

    function* takeSolverPath(tubes) {
      var solver = root.JellySortSolver;
      if (!solver || typeof solver.solveGreedy !== 'function') return null;
      var path = null;
      for (var attempt = 0; attempt < PATH_ATTEMPTS; attempt++) {
        var result = solver.greedySearch
          ? yield* solver.greedySearch(tubes, capacity, 12000)
          : solver.solveGreedy(tubes, capacity, 12000);
        if (!result || !result.ok || !result.moves || !result.moves.length) {
          if (!path) return null;
          continue;
        }
        var candidate = trimLoops(tubes, skipTransfers(tubes.length, result.moves));
        if (!path || candidate.length < path.length) path = candidate;
        if (path.length <= LONG_PATH) break;
      }
      if (!path || !path.length) return null;
      queue = path.slice(1);
      usedFallback = true;
      return path[0];
    }

    function* stepSearch(tubes, legalActions) {
      if (!Array.isArray(legalActions) || !legalActions.length) return null;

      var progress = consolidated(tubes);
      if (progress > best) { best = progress; stale = 0; } else { stale += 1; }

      if (queue && queue.length) {
        var next = queue.shift();
        if (!queue.length) { best = -1; stale = 0; nextTry = 0; }
        return { from: next[0], to: next[1], q: 0, stuck: false, fallback: true };
      }

      var picked = pickAction(policy, tubes, colorCount, capacity, legalActions, state);
      var stalled = (!picked || picked.stuck || stale >= stallLimit) && stale >= nextTry;
      if (stalled) {
        nextTry = stale + stallLimit;
        var move = yield* takeSolverPath(tubes);
        if (move) {
          state.seen = null;
          state.last = null;
          state.next = null;
          return { from: move[0], to: move[1], q: 0, stuck: false, fallback: true };
        }
      }
      if (!picked) return null;
      picked.fallback = false;
      return picked;
    }

    return {
      step: function (tubes, legalActions) {
        var search = stepSearch(tubes, legalActions);
        var result;
        do { result = search.next(); } while (!result.done);
        return result.value;
      },
      stepSearch: stepSearch,
      reset: reset,
      usedFallback: function () { return usedFallback; },
      queued: function () { return queue ? queue.length : 0; }
    };
  }

  root.JellySortInference = {
    MAX_TUBES: MAX_TUBES,
    MAX_CHANNELS: MAX_CHANNELS,
    compatible: compatible,
    encode: encode,
    encodeUniversal: encodeUniversal,
    forward: forward,
    chooseAction: chooseAction,
    createController: createController,
    resetSession: resetSession,
    sessionSize: function () { return session.seen ? Object.keys(session.seen).length : 0; }
  };
})(typeof window !== 'undefined' ? window : globalThis);

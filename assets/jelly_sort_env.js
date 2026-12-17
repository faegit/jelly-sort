(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.JellySortEnv = factory();
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  var CAP = 10, VERSION = 1;
  function copyBoard(board) { return board.map(function (tube) { return tube.slice(); }); }
  function solved(board, colors, cap) {
    var full = 0, empty = 0;
    for (var i = 0; i < board.length; i++) {
      var tube = board[i];
      if (!tube.length) { empty++; continue; }
      if (tube.length !== cap) return false;
      for (var k = 1; k < tube.length; k++) if (tube[k] !== tube[0]) return false;
      full++;
    }
    return full === colors && empty === 1;
  }
  function valid(board, colors, cap) {
    if (!Array.isArray(board) || board.length !== colors + 1) return false;
    var counts = Array(colors).fill(0), total = 0;
    for (var i = 0; i < board.length; i++) {
      if (!Array.isArray(board[i]) || board[i].length > cap) return false;
      for (var k = 0; k < board[i].length; k++) {
        var c = board[i][k];
        if (!Number.isInteger(c) || c < 0 || c >= colors) return false;
        counts[c]++; total++;
      }
    }
    return total === colors * cap && counts.every(function (n) { return n === cap; });
  }
  function legal(board, cap) {
    var out = [];
    for (var from = 0; from < board.length; from++) {
      if (!board[from].length) continue;
      for (var to = 0; to < board.length; to++) {
        if (from !== to && board[to].length < cap) out.push({ from: from, to: to });
      }
    }
    return out;
  }
  function create(options) {
    options = options || {};
    var cap = Number.isInteger(options.capacity) ? options.capacity : CAP;
    var colors = Number.isInteger(options.colorCount) ? options.colorCount : 3;
    var board = null, seed = 0, rngState = 0, steps = 0, terminated = false;
    function rng() {
      rngState = (rngState + 0x6D2B79F5) | 0;
      var t = rngState;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    }
    function generate(n) {
      var items = [];
      for (var c = 0; c < n; c++) for (var k = 0; k < cap; k++) items.push(c);
      for (var i = items.length - 1; i > 0; i--) {
        var j = Math.floor(rng() * (i + 1));
        var tmp = items[i]; items[i] = items[j]; items[j] = tmp;
      }
      var tubes = Array.from({ length: n + 1 }, function () { return []; });
      for (var x = 0; x < n * cap; x++) tubes[Math.floor(x / cap)].push(items[x]);
      return tubes;
    }
    function observe() {
      return { tubes: copyBoard(board), capacity: cap, colorCount: colors, steps: steps, terminated: terminated };
    }
    function reset(opts) {
      opts = opts || {};
      var nextCap = Number.isInteger(opts.capacity) ? opts.capacity : cap;
      var nextColors = Number.isInteger(opts.colorCount) ? opts.colorCount : colors;
      if (nextCap < 1 || nextColors < 1) return { error: 'invalid-options' };
      var nextSeed = Number.isFinite(Number(opts.seed)) ? Number(opts.seed) >>> 0 : (Date.now() >>> 0);
      var old = { cap: cap, colors: colors, seed: seed, rngState: rngState, steps: steps, terminated: terminated, board: board };
      cap = nextCap; colors = nextColors; seed = nextSeed; rngState = seed; steps = 0;
      var nextBoard = opts.tubes ? copyBoard(opts.tubes) : generate(colors);
      if (!valid(nextBoard, colors, cap)) {
        cap = old.cap; colors = old.colors; seed = old.seed; rngState = old.rngState; steps = old.steps; terminated = old.terminated; board = old.board;
        return { error: 'invalid-board' };
      }
      board = nextBoard; terminated = solved(board, colors, cap);
      return { observation: observe(), info: { seed: seed } };
    }
    function step(action) {
      if (!action || !Number.isInteger(action.from) || !Number.isInteger(action.to) || !board || terminated || action.from < 0 || action.to < 0 || action.from >= board.length || action.to >= board.length || action.from === action.to || !board[action.from].length || board[action.to].length >= cap) {
        return { observation: board ? observe() : null, reward: 0, terminated: !!terminated, truncated: false, info: { error: terminated ? 'episode-terminated' : 'invalid-action', valid: false } };
      }
      board[action.to].push(board[action.from].pop());
      steps++;
      var wasTerminated = terminated;
      terminated = solved(board, colors, cap);
      return { observation: observe(), reward: -0.01 + (!wasTerminated && terminated ? 1 : 0), terminated: terminated, truncated: false, info: { valid: true, steps: steps } };
    }
    function snapshot() {
      return { version: VERSION, capacity: cap, colorCount: colors, seed: seed, rngState: rngState >>> 0, steps: steps, terminated: terminated, tubes: board ? copyBoard(board) : null };
    }
    function restore(snap) {
      if (!snap || snap.version !== VERSION || !Number.isInteger(snap.capacity) || !Number.isInteger(snap.colorCount) || !valid(snap.tubes, snap.colorCount, snap.capacity) || !Number.isInteger(snap.steps) || snap.steps < 0 || !Number.isInteger(snap.rngState)) return { error: 'invalid-snapshot' };
      var isDone = solved(snap.tubes, snap.colorCount, snap.capacity);
      if (!!snap.terminated !== isDone) return { error: 'invalid-terminal-state' };
      cap = snap.capacity; colors = snap.colorCount; seed = snap.seed >>> 0; rngState = snap.rngState >>> 0; steps = snap.steps; terminated = isDone; board = copyBoard(snap.tubes);
      return { observation: observe(), info: { seed: seed } };
    }
    reset({ colorCount: colors, capacity: cap, seed: options.seed, tubes: options.tubes });
    return { reset: reset, observe: observe, legalActions: function () { return board ? legal(board, cap) : []; }, step: step, snapshot: snapshot, restore: restore };
  }
  return { create: create, capacity: CAP, rules: { isSolved: solved, isValid: valid, legalActions: legal } };
});

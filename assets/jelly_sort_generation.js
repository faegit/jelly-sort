// Shared by the game and its background worker.
(function (root) {
  'use strict';

  var CAP = 10;

  var coreNow = function () {
    return typeof performance !== "undefined" && performance.now ? performance.now() : Date.now();
  };

  function fisherYates(arr, rng) {
    var rand = rng || Math.random;
    for (var i = arr.length - 1; i > 0; i--) {
      var j = Math.floor(rand() * (i + 1));
      var tmp = arr[i];
      arr[i] = arr[j];
      arr[j] = tmp;
    }
    return arr;
  }

  function mixingReport(tubes, colorCount) {
    var want = Math.min(3, colorCount);
    var out = { ok: true, reasons: [] };
    for (var i = 0; i < tubes.length; i++) {
      var t = tubes[i];
      if (!t.length) continue;
      var counts = {};
      var runs = 1;
      var maxCount = 0;
      for (var k = 0; k < t.length; k++) {
        var c = t[k].color;
        counts[c] = (counts[c] || 0) + 1;
        if (counts[c] > maxCount) maxCount = counts[c];
        if (k > 0 && c !== t[k - 1].color) runs++;
      }
      var distinct = Object.keys(counts).length;
      if (distinct < want) {
        out.ok = false;
        out.reasons.push("t" + i + ":distinct" + distinct);
      }
      if (runs < want) {
        out.ok = false;
        out.reasons.push("t" + i + ":runs" + runs);
      }
      if (maxCount > 6) {
        out.ok = false;
        out.reasons.push("t" + i + ":dominant" + maxCount);
      }
    }
    return out;
  }

  var __uid = 1;
  function makeJelly(color) {
    return { id: __uid++, color: color };
  }

  function generateTubes(colorCount, rng) {
    var rand = rng || Math.random;
    var last = null;
    for (var attempt = 0; attempt < 400; attempt++) {
      var items = [];
      for (var c = 0; c < colorCount; c++) for (var k = 0; k < CAP; k++) items.push(c);
      fisherYates(items, rand);
      var tubes = [];
      for (var i = 0; i < colorCount; i++) {
        var tube = [];
        for (var s = 0; s < CAP; s++) tube.push(makeJelly(items[i * CAP + s]));
        tubes.push(tube);
      }
      tubes.push([]);
      fisherYates(tubes, rand);
      last = tubes;
      if (mixingReport(tubes, colorCount).ok) return tubes;
    }
    return last;
  }

  function validateTubes(tubes, colorCount) {
    var errors = [];
    if (!Array.isArray(tubes) || tubes.length !== colorCount + 1) errors.push("tube-count");
    var counts = {};
    var total = 0,
      empty = 0;
    var perTube = [];
    for (var i = 0; i < tubes.length; i++) {
      var t = tubes[i];
      if (!Array.isArray(t)) {
        errors.push("tube-not-array");
        continue;
      }
      if (t.length > CAP) errors.push("overflow:" + i);
      if (t.length === 0) empty++;
      perTube.push(t.length);
      total += t.length;
      for (var k = 0; k < t.length; k++) {
        var c = t[k] && t[k].color;
        if (!(c >= 0 && c < colorCount)) {
          errors.push("bad-color");
          continue;
        }
        counts[c] = (counts[c] || 0) + 1;
      }
    }
    if (total !== colorCount * CAP) errors.push("total:" + total);
    if (empty !== 1) errors.push("empty:" + empty);
    if (tubes.length === colorCount + 1) {
      for (var pi = 0; pi < perTube.length; pi++) {
        if (perTube[pi] !== 0 && perTube[pi] !== CAP) errors.push("partial:" + pi);
      }
    }
    for (var c2 = 0; c2 < colorCount; c2++) {
      if ((counts[c2] || 0) !== CAP) errors.push("color" + c2 + ":" + (counts[c2] || 0));
    }
    var mix = mixingReport(tubes, colorCount);
    if (!mix.ok) errors.push("mixing:" + mix.reasons.slice(0, 3).join(","));
    return { ok: errors.length === 0, errors: errors };
  }

  function solveGreedy(tubes, budget, rng) {
    return JellySortSolver.solveGreedy(tubes, CAP, budget || 20000, rng);
  }

  function* verifySearch(tubes, opts, cooperative) {
    var o = opts || {};
    var attempts = o.attempts || 10;
    var budget = o.budget || 20000;
    var timeLimit = o.timeLimit || 600;
    var started = coreNow();
    var elapsed = 0;
    for (var a = 0; a < attempts; a++) {
      var search = JellySortSolver.greedySearch(tubes, CAP, budget);
      var result = search.next();
      while (!result.done) {
        if (cooperative) {
          elapsed += coreNow() - started;
          yield;
          started = coreNow();
        }
        result = search.next();
      }
      var ms = elapsed + coreNow() - started;
      if (result.value.ok) return { ok: true, attempts: a + 1, ms: ms };
      if (ms > timeLimit) break;
    }
    return { ok: false, attempts: attempts, ms: elapsed + coreNow() - started };
  }

  function* generateSearch(colorCount, opts, cooperative) {
    var o = opts || {};
    var attempts = o.attempts || 3;
    var budget = o.budget || 4000;
    var maxTries = o.maxTries || 3;
    var verify = o.verify !== false;
    var last = null,
      lastVerify = null;
    for (var i = 0; i < maxTries; i++) {
      var tubes = generateTubes(colorCount);
      last = tubes;
      if (!validateTubes(tubes, colorCount).ok) continue;
      if (!verify) return { tubes: tubes, verified: false, verify: null };
      lastVerify = yield* verifySearch(tubes, { attempts: attempts, budget: budget, timeLimit: 700 }, cooperative);
      if (lastVerify.ok) return { tubes: tubes, verified: true, verify: lastVerify };
    }
    return { tubes: last, verified: false, verify: lastVerify };
  }

  function* gameSearch(colorCount, cooperative) {
    var large = colorCount >= 7;
    var gen = yield* generateSearch(colorCount, { attempts: 3, budget: large ? 8000 : 4000, maxTries: large ? 6 : 3 }, cooperative);
    if (large && !gen.verified) {
      gen = yield* generateSearch(colorCount, { attempts: 3, budget: 20000, maxTries: 3 }, cooperative);
    }
    return gen.tubes && validateTubes(gen.tubes, colorCount).ok ? gen.tubes : generateTubes(colorCount);
  }

  root.JellySortGeneration = {
    capacity: CAP,
    makeJelly: makeJelly,
    generateTubes: generateTubes,
    validateTubes: validateTubes,
    generateVerified: function (colors, opts) { return JellySortSolver.finish(generateSearch(colors, opts)); },
    verifySolvable: function (tubes, colors, opts) { return JellySortSolver.finish(verifySearch(tubes, opts)); },
    solveGreedy: solveGreedy,
    generateGame: function (colors) { return JellySortSolver.finish(gameSearch(colors)); },
    gameSearch: gameSearch
  };
})(globalThis);

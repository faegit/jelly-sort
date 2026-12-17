// Greedy fallback solver shared by index.html (hint button + AI demo) and by
// training/verify_policies.mjs, so the browser and the acceptance script run identical code.
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.JellySortSolver = factory();
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  function toGrid(tubes) {
    return tubes.map(function (tube) {
      return tube.map(function (jelly) {
        return typeof jelly === 'number' ? jelly : jelly.color;
      });
    });
  }

  function isSolved(t, capacity) {
    var full = 0, empty = 0;
    for (var i = 0; i < t.length; i++) {
      var tube = t[i];
      if (!tube.length) { empty++; continue; }
      if (tube.length !== capacity) return false;
      for (var k = 1; k < tube.length; k++) if (tube[k] !== tube[0]) return false;
      full++;
    }
    return full > 0 && empty === 1;
  }

  function isMono(tube) {
    if (!tube.length) return false;
    for (var i = 1; i < tube.length; i++) if (tube[i] !== tube[0]) return false;
    return true;
  }

  function topRun(tube) {
    if (!tube.length) return 0;
    var color = tube[tube.length - 1], run = 0;
    for (var i = tube.length - 1; i >= 0 && tube[i] === color; i--) run++;
    return run;
  }

  function gridHash(t) {
    return t.map(function (tube) { return tube.join('.'); }).join('/');
  }

  function legalMoves(t, capacity) {
    var out = [];
    for (var i = 0; i < t.length; i++) {
      var source = t[i];
      if (!source.length) continue;
      if (source.length === capacity && isMono(source)) continue;
      for (var j = 0; j < t.length; j++) {
        if (i === j || t[j].length >= capacity) continue;
        out.push([i, j]);
      }
    }
    return out;
  }

  // Score used by solveGreedy/findHint. `capacity` matters for the "completes a tube" bonus.
  function scoreMove(t, i, j, last, rnd, capacity) {
    var source = t[i], dest = t[j], item = source[source.length - 1];
    var score = 0;
    if (dest.length && dest[dest.length - 1] === item) {
      score += 1000 + topRun(dest) * 40;
      if (dest.length + 1 === capacity) score += 500;
    } else if (!dest.length) {
      score += 340;
    } else {
      score -= 300;
    }
    if (source.length === 1) score += 260;
    if (isMono(source) && source.length < capacity) score -= 160 + source.length * 18;
    if (last && last[0] === j && last[1] === i) score -= 100000;
    if (rnd) score += rnd();
    return score;
  }

  function* greedySearch(tubes, capacity, budget, rng) {
    var rnd = rng || Math.random;
    var t = toGrid(tubes);
    var recent = Object.create(null), ring = [], last = null, path = [];
    budget = budget || 20000;
    for (var step = 0; step < budget; step++) {
      if (isSolved(t, capacity)) return { ok: true, steps: step, moves: path };
      var moves = legalMoves(t, capacity);
      if (!moves.length) return { ok: isSolved(t, capacity), steps: step, moves: path };
      var scored = [];
      var best = null;
      for (var m = 0; m < moves.length; m++) {
        var candidate = { m: moves[m], v: scoreMove(t, moves[m][0], moves[m][1], last, rnd, capacity) };
        scored.push(candidate);
        if (!best || candidate.v > best.v) best = candidate;
      }

      var move = best.m;
      t[move[1]].push(t[move[0]].pop());
      var chosen = { m: move, h: gridHash(t) };
      if (recent[chosen.h]) {
        t[move[0]].push(t[move[1]].pop());
        scored.sort(function (a, b) { return b.v - a.v; });
        for (var c = 1; c < scored.length; c++) {
          move = scored[c].m;
          t[move[1]].push(t[move[0]].pop());
          var hash = gridHash(t);
          if (!recent[hash]) {
            chosen = { m: move, h: hash };
            break;
          }
          t[move[0]].push(t[move[1]].pop());
        }
        if (chosen.m === best.m) t[best.m[1]].push(t[best.m[0]].pop());
      }
      path.push([chosen.m[0], chosen.m[1]]);
      recent[chosen.h] = 1;
      ring.push(chosen.h);
      if (ring.length > 24) delete recent[ring.shift()];
      last = chosen.m;
      if ((step & 127) === 127) yield;
    }
    return { ok: isSolved(t, capacity), steps: budget, moves: path };
  }

  function finish(search) {
    var result;
    do { result = search.next(); } while (!result.done);
    return result.value;
  }

  function solveGreedy(tubes, capacity, budget, rng) {
    return finish(greedySearch(tubes, capacity, budget, rng));
  }

  function verifySolvable(tubes, capacity, attempts, budget) {
    attempts = attempts || 10;
    budget = budget || 4000;
    for (var a = 0; a < attempts; a++) {
      if (solveGreedy(tubes, capacity, budget).ok) return { ok: true, attempts: a + 1 };
    }
    return { ok: false, attempts: attempts };
  }

  return {
    toGrid: toGrid,
    isSolved: isSolved,
    isMono: isMono,
    topRun: topRun,
    gridHash: gridHash,
    legalMoves: legalMoves,
    scoreMove: scoreMove,
    solveGreedy: solveGreedy,
    greedySearch: greedySearch,
    finish: finish,
    verifySolvable: verifySolvable
  };
});

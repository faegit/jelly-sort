'use strict';

self.window = self; // The exported policy scripts register their model on window.
importScripts('jelly_sort_solver.js');

var controller;
var capacity;

self.onmessage = function (event) {
  var request = event.data;
  if (request.type === 'generate') {
    importScripts('jelly_sort_generation.js');
    var tubes = JellySortGeneration.generateGame(request.colors);
    self.postMessage(tubes.map(function (tube) {
      return tube.map(function (jelly) { return jelly.color; });
    }));
  } else if (request.type === 'load') {
    importScripts('jelly_sort_env.js', 'jelly_sort_inference.js');
    capacity = JellySortEnv.capacity;
    var policy;
    try {
      importScripts('policies/jelly_sort_policy_universal.js');
      policy = self.JellySortPolicyUniversal;
    } catch (error) {}
    var colors = request.colors;
    if (!JellySortInference.compatible(policy, colors, capacity, colors + 1)) {
      try {
        importScripts('policies/jelly_sort_policy_' + colors + '.js');
        policy = (self.JellySortPolicies && self.JellySortPolicies[colors]) || self.JellySortPolicy;
      } catch (error) {
        policy = null;
      }
    }
    var ok = JellySortInference.compatible(policy, colors, capacity, colors + 1);
    if (ok) controller = JellySortInference.createController(policy, colors, capacity);
    self.postMessage({ type: 'ready', ok: ok });
  } else if (request.type === 'step' && controller) {
    var grid = request.grid;
    self.postMessage({
      steps: request.steps,
      move: controller.step(grid, JellySortEnv.rules.legalActions(grid, capacity))
    });
  }
};

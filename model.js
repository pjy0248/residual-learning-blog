/* Numerical engine: no DOM, no dependencies. Also runnable with Node for tests. */
(function (root) {
  "use strict";
  const WIDTH = 8, N = 64, STEPS = 600;
  const targets = {
    identity: x => x,
    near: x => x + 0.2 * Math.sin(x),
    sine: x => Math.sin(x),
    zero: () => 0
  };
  function grid(n, lo = -2, hi = 2) {
    return Array.from({length: n}, (_, i) => lo + (hi - lo) * i / (n - 1));
  }
  // Mulberry32: matching seed produces exactly matching branches.
  function rng(seed) {
    let a = seed >>> 0;
    return () => {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function initialBlocks(depth, seed, width = WIDTH) {
    const random = rng(seed), bound = Math.sqrt(6 / (width + 1));
    return Array.from({length: depth}, () => {
      // w_in, bias_hidden, w_out, bias_out. Glorot uniform, zero biases.
      const p = new Float64Array(3 * width + 1);
      for (let j = 0; j < width; j++) {
        p[j] = (random() * 2 - 1) * bound;
        p[2 * width + j] = (random() * 2 - 1) * bound;
      }
      return p;
    });
  }
  class Model {
    constructor(blocks, residual, width = WIDTH) {
      this.p = blocks.map(p => Float64Array.from(p));
      this.residual = residual;
      this.width = width;
      this.m = this.p.map(p => new Float64Array(p.length));
      this.v = this.p.map(p => new Float64Array(p.length));
      this.step = 0;
      this.failed = false;
      this.reason = "";
    }
    forward(input, cache = null) {
      const w = this.width;
      let x = input;
      for (let k = 0; k < this.p.length; k++) {
        const p = this.p[k];
        let f = p[3 * w];
        const h = cache ? new Float64Array(w) : null;
        for (let j = 0; j < w; j++) {
          const z = Math.tanh(p[j] * x + p[w + j]);
          f += p[2 * w + j] * z;
          if (h) h[j] = z;
        }
        if (cache) cache.push({x, h});
        x = f + (this.residual ? x : 0);
      }
      return x;
    }
    evaluate(xs, ys) {
      const w = this.width, depth = this.p.length;
      const g = this.p.map(p => new Float64Array(p.length));
      let loss = 0;
      for (let i = 0; i < xs.length; i++) {
        const cache = [], y = this.forward(xs[i], cache);
        const e = y - ys[i];
        loss += e * e / xs.length;
        let dy = 2 * e / xs.length;
        for (let k = depth - 1; k >= 0; k--) {
          const p = this.p[k], q = g[k], {x, h} = cache[k];
          let dx = this.residual ? dy : 0;
          q[3 * w] += dy;
          for (let j = 0; j < w; j++) {
            q[2 * w + j] += dy * h[j];
            const da = dy * p[2 * w + j] * (1 - h[j] * h[j]);
            q[j] += da * x;
            q[w + j] += da;
            dx += da * p[j];
          }
          dy = dx;
        }
      }
      const norms = g.map(q => Math.hypot(...q));
      const valid = Number.isFinite(loss) && g.every(q => q.every(Number.isFinite)) && norms.every(Number.isFinite);
      return {loss, g, norms, valid};
    }
    update(state, lr) {
      if (this.failed) return false;
      if (!state.valid) return this.fail("Non-finite loss or gradient");
      const t = this.step + 1, b1 = 0.9, b2 = 0.999;
      const c1 = 1 - b1 ** t, c2 = 1 - b2 ** t;
      // Compute proposed update atomically; never commit non-finite parameters.
      const next = this.p.map((p, k) => p.map((value, j) => {
        const g = state.g[k][j];
        const m = b1 * this.m[k][j] + (1 - b1) * g;
        const v = b2 * this.v[k][j] + (1 - b2) * g * g;
        if (!Number.isFinite(m) || !Number.isFinite(v)) return NaN;
        return value - lr * (m / c1) / (Math.sqrt(v / c2) + 1e-8);
      }));
      if (!next.every(p => p.every(Number.isFinite))) return this.fail("Non-finite Adam update");
      for (let k = 0; k < this.p.length; k++) {
        for (let j = 0; j < this.p[k].length; j++) {
          const g = state.g[k][j];
          this.m[k][j] = b1 * this.m[k][j] + (1 - b1) * g;
          this.v[k][j] = b2 * this.v[k][j] + (1 - b2) * g * g;
        }
      }
      this.p = next;
      this.step = t;
      return true;
    }
    fail(reason) { this.failed = true; this.reason = reason; return false; }
  }
  function experiment(depth, seed, target) {
    const initial = initialBlocks(depth, seed), xs = grid(N), ys = xs.map(targets[target]);
    const models = [new Model(initial.slice(0, 2), false), new Model(initial, false), new Model(initial, true)];
    return {xs, ys, models};
  }
  const api = {WIDTH, N, STEPS, targets, grid, rng, initialBlocks, Model, experiment};
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.ResidualLab = api;
})(globalThis);

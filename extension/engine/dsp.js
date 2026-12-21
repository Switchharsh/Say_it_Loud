// Say it Loud: audio core shared by the AudioWorklet (worklet.js) and the ScriptProcessor fallback (content.js).
//
// Runs at 48 kHz on two channels: mid = (L+R)/2 and side = (L−R)/2.
//   1. mid is low-pass filtered and decimated to 24 kHz (the model's rate),
//   2. every 384 samples (16 ms) one hop is sent to the model worker, which returns three stems
//      (dialogue, music, effects) for the previous hop,
//   3. delta = (gd−1)·dialogue + (gm−1)·music + (ge−1)·effects is built at 24 kHz and upsampled to 48 kHz,
//   4. out_mid = mid (delayed) + delta,  out_side = g_side · side (delayed).
// Because the model's stems add up to its input, all gains at 1 give back the input exactly, and anything the
// model cannot hear (above 12 kHz) passes through untouched. If a model result is late, delta is 0 for those
// samples (you briefly hear the original), so audio never stops.
//
// Fixed latency (48 kHz samples): 2·L24 + (TAPS − 1), with L24 = 768 (model window) + SAFETY (time for the worker).

(function (root) {
  const HOP = 384;
  const TAPS = 47; // linear-phase half-band low-pass, cut-off ~11 kHz at 48 kHz
  const SAFETY = 256; // 24 kHz samples (10.7 ms) for the worker round trip
  const L24 = 2 * HOP + SAFETY;
  const LATENCY48 = 2 * L24 + (TAPS - 1);
  const RING_HOPS = 16;

  function lowpass() {
    const h = new Float32Array(TAPS);
    const M = (TAPS - 1) / 2;
    const fc = 0.23; // cycles/sample at 48 kHz (11 kHz)
    let sum = 0;
    for (let i = 0; i < TAPS; i++) {
      const n = i - M;
      const sinc = n === 0 ? 2 * fc : Math.sin(2 * Math.PI * fc * n) / (Math.PI * n);
      const w = 0.42 - 0.5 * Math.cos((2 * Math.PI * i) / (TAPS - 1)) + 0.08 * Math.cos((4 * Math.PI * i) / (TAPS - 1)); // Blackman
      h[i] = sinc * w;
      sum += h[i];
    }
    for (let i = 0; i < TAPS; i++) h[i] /= sum;
    return h;
  }

  class SilCore {
    constructor(sendHop) {
      this.sendHop = sendHop; // (k, Float32Array(384)) => void
      this.h = lowpass();
      // input history for the decimator (48 kHz)
      this.xh = new Float32Array(TAPS);
      this.xi = 0;
      this.phase = 0;
      // hop being collected (24 kHz)
      this.hop = new Float32Array(HOP);
      this.hopFill = 0;
      this.k = 0; // index of the next hop to send
      this.n24 = 0; // 24 kHz samples produced so far
      // model results: ring of hops, each 3 × 384 (dialogue, music, effects)
      this.ring = new Float32Array(RING_HOPS * 3 * HOP);
      this.ringK = new Int32Array(RING_HOPS).fill(-1);
      // upsampler history (24 kHz delta, zero-stuffed on the fly)
      this.dh = new Float32Array(TAPS);
      this.di = 0;
      // dry delay lines (48 kHz)
      this.dlen = LATENCY48 + 1;
      this.dm = new Float32Array(this.dlen);
      this.ds = new Float32Array(this.dlen);
      this.dp = 0;
      // gains (linear) with smoothing
      this.target = { d: 1, m: 1, e: 1, s: 1 };
      this.cur = { d: 1, m: 1, e: 1, s: 1 };
      this.alpha = 1 - Math.exp(-1 / (0.03 * 24000)); // 30 ms at 24 kHz
      this.late = 0; // samples output without a model result (after start-up)
      this.ready = false; // set once the first result arrives
      this.lastDelta = 0;
    }

    setGains(g) {
      Object.assign(this.target, g);
    }

    // Model result for hop k: stems for 24 kHz samples [(k−1)·384, k·384).
    onResult(k, y) {
      const slot = k % RING_HOPS;
      this.ring.set(y, slot * 3 * HOP);
      this.ringK[slot] = k;
      this.ready = true;
    }

    reset() {
      this.ringK.fill(-1);
    }

    // one 24 kHz input sample -> one 24 kHz delta sample (for the sample L24 earlier)
    _step24(x) {
      this.hop[this.hopFill++] = x;
      if (this.hopFill === HOP) {
        this.sendHop(this.k, this.hop.slice());
        this.k++;
        this.hopFill = 0;
      }
      const r = this.n24 - L24;
      this.n24++;
      const c = this.cur, t = this.target, a = this.alpha;
      c.d += a * (t.d - c.d);
      c.m += a * (t.m - c.m);
      c.e += a * (t.e - c.e);
      c.s += a * (t.s - c.s);
      if (r < 0) return 0;
      const hk = Math.floor(r / HOP) + 1;
      const slot = hk % RING_HOPS;
      if (this.ringK[slot] !== hk) {
        if (this.ready) this.late++;
        return 0;
      }
      const base = slot * 3 * HOP + (r - (hk - 1) * HOP);
      const y = this.ring;
      return (c.d - 1) * y[base] + (c.m - 1) * y[base + HOP] + (c.e - 1) * y[base + 2 * HOP];
    }

    // Process one block. All arrays have the same length (48 kHz).
    process(mid, side, outMid, outSide) {
      const h = this.h, xh = this.xh, dh = this.dh;
      for (let n = 0; n < mid.length; n++) {
        // decimator input history
        xh[this.xi] = mid[n];
        this.xi = (this.xi + 1) % TAPS;
        let delta24 = null;
        if (this.phase === 0) {
          // FIR at this position -> one 24 kHz sample
          let acc = 0;
          for (let i = 0, j = this.xi; i < TAPS; i++) {
            j = j === 0 ? TAPS - 1 : j - 1;
            acc += h[i] * xh[j];
          }
          delta24 = this._step24(acc);
        }
        // upsampler: zero-stuffed delta through the same FIR (gain 2)
        dh[this.di] = delta24 === null ? 0 : 2 * delta24;
        this.di = (this.di + 1) % TAPS;
        let up = 0;
        for (let i = 0, j = this.di; i < TAPS; i++) {
          j = j === 0 ? TAPS - 1 : j - 1;
          up += h[i] * dh[j];
        }
        this.phase ^= 1;
        // dry delay
        const p = this.dp;
        this.dm[p] = mid[n];
        this.ds[p] = side[n];
        const q = (p + 1) % this.dlen; // oldest = LATENCY48 samples ago
        outMid[n] = this.dm[q] + up;
        outSide[n] = this.ds[q] * this.cur.s;
        this.dp = q;
      }
    }
  }

  SilCore.HOP = HOP;
  SilCore.LATENCY48 = LATENCY48;
  root.SilCore = SilCore;
})(globalThis);

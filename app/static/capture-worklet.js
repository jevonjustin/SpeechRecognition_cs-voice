// AudioWorklet: mono, resample ke 16 kHz, kirim potongan 1600 sampel (100 ms) Float32 ke thread utama.
// Bila AudioContext sudah 16 kHz (Chrome/Edge me-resample input mic sendiri) -> diteruskan apa adanya.
// Selain itu: low-pass windowed-sinc (63 tap, Blackman, cutoff 7,2 kHz) lalu interpolasi linear ke 16 kHz.
"use strict";

const OUT_RATE = 16000;
const CHUNK = 1600;
const TAPS = 63;

class CaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.inRate = sampleRate;              // global AudioWorkletGlobalScope
    this.passthrough = Math.abs(this.inRate - OUT_RATE) < 1;
    this.step = this.inRate / OUT_RATE;    // sampel input per sampel output
    this.out = new Float32Array(CHUNK);
    this.n = 0;
    if (!this.passthrough) {
      const fc = 0.45 * OUT_RATE / this.inRate;   // cutoff (siklus/sampel input), 7,2 kHz
      const M = (TAPS - 1) / 2;
      this.h = new Float32Array(TAPS);
      let sum = 0;
      for (let k = 0; k < TAPS; k++) {
        const x = k - M;
        const sinc = x === 0 ? 2 * fc : Math.sin(2 * Math.PI * fc * x) / (Math.PI * x);
        const w = 0.42 - 0.5 * Math.cos(2 * Math.PI * k / (TAPS - 1)) + 0.08 * Math.cos(4 * Math.PI * k / (TAPS - 1));
        this.h[k] = sinc * w;
        sum += this.h[k];
      }
      for (let k = 0; k < TAPS; k++) this.h[k] /= sum;
      this.hist = new Float32Array(TAPS);  // ring buffer input
      this.hpos = 0;
      this.prevY = 0;
      this.phase = 0;                      // posisi output berikutnya relatif sampel sebelumnya (satuan input)
    }
    this.port.postMessage({ type: "info", inRate: this.inRate, passthrough: this.passthrough, taps: TAPS });
  }

  emit(v) {
    this.out[this.n++] = v;
    if (this.n === CHUNK) {
      const buf = this.out;
      this.port.postMessage({ type: "chunk", data: buf }, [buf.buffer]);
      this.out = new Float32Array(CHUNK);
      this.n = 0;
    }
  }

  process(inputs) {
    const inp = inputs[0];
    if (!inp || inp.length === 0) return true;
    const ch0 = inp[0];
    const nch = inp.length;
    for (let i = 0; i < ch0.length; i++) {
      let x = ch0[i];
      if (nch > 1) { for (let c = 1; c < nch; c++) x += inp[c][i]; x /= nch; }   // downmix
      if (this.passthrough) { this.emit(x); continue; }
      this.hist[this.hpos] = x;
      let y = 0;
      let j = this.hpos;
      for (let k = 0; k < TAPS; k++) { y += this.h[k] * this.hist[j]; j = j === 0 ? TAPS - 1 : j - 1; }
      this.hpos = (this.hpos + 1) % TAPS;
      while (this.phase <= 1) {
        this.emit(this.prevY + (y - this.prevY) * this.phase);
        this.phase += this.step;
      }
      this.phase -= 1;
      this.prevY = y;
    }
    return true;
  }
}

registerProcessor("capture-processor", CaptureProcessor);

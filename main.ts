import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const EMPTY = 1, FILLED = 2, UNKNOWN = 3;
const MIN_LOG_WEIGHT = Math.log(Number.MIN_VALUE);
const clamp = (p: number) => Math.max(0.005, Math.min(0.995, p));
const odds = (yes: number, no: number) => yes / (yes + no);

function makeLine(clues: number[], cells: Int32Array) {
  const L = cells.length, K = clues.length, stride = L + 1;
  const slack = L - clues.reduce((sum, n) => sum + n, Math.max(0, K - 1));
  const minEnd = [0], maxEnd = [slack];
  for (let j = 1; j <= K; j++) {
    minEnd[j] = minEnd[j - 1] + clues[j - 1] + (j > 1 ? 1 : 0);
    maxEnd[j] = minEnd[j] + slack;
  }
  return { clues, cells, L, K, stride, slack, minEnd, maxEnd };
}

type Line = ReturnType<typeof makeLine>;
type Budget = { ops: number; limit: number };

function solvePuzzle(w: number, h: number, clues: number[][]) {
  const size = w * h;
  const lines = clues.map((clue, id) => {
    const row = id < h;
    return makeLine(clue, Int32Array.from({ length: row ? w : h }, (_, p) =>
      row ? id * w + p : p * w + id - h));
  });
  const order = lines.map((_, id) => id).sort((a, b) => lines[a].slack - lines[b].slack);
  const capacity = Math.max(...lines.map(line => (line.K + 1) * line.stride));
  const length = Math.max(w, h) + 1;
  const domain = new Uint8Array(length);
  const blocked = new Int32Array(length);
  const fwdB = new Uint8Array(capacity), bwdB = new Uint8Array(capacity);
  const fillDiffB = new Int32Array(length), outMask = new Uint8Array(length);
  const fwd = new Float64Array(capacity), bwd = new Float64Array(capacity);
  const edge = new Float64Array(capacity);
  const w0 = new Float64Array(length), w1 = new Float64Array(length);
  const logW1Pref = new Float64Array(length);
  const mass0 = new Float64Array(length), mass1 = new Float64Array(length);
  const prefix = new Float64Array(length), suffix = new Float64Array(length);
  const placement = new Float64Array(length);

  function loadLine(line: Line, grid: Uint8Array) {
    let unknowns = 0;
    for (let p = 0; p < line.L; p++) {
      const v = grid[line.cells[p]];
      domain[p] = v;
      blocked[p + 1] = blocked[p] + Number((v & FILLED) === 0);
      unknowns += Number(v === UNKNOWN);
    }
    return unknowns;
  }

  // State (j, i) consumes i cells and j blocks. A block after the first
  // consumes its mandatory empty separator in the same transition.
  function solveLineHard(line: Line, grid: Uint8Array) {
    const { L, K, stride, slack, minEnd, maxEnd, clues } = line;
    if (slack < 0) return false;
    loadLine(line, grid);
    const states = (K + 1) * stride;
    fwdB.fill(0, 0, states);
    fwdB[0] = 1;
    for (let j = 0; j <= K; j++) {
      const base = j * stride, block = clues[j - 1], sep = Number(j > 1);
      for (let i = Math.max(1, minEnd[j]); i <= maxEnd[j]; i++) {
        const s = i - block, from = base - stride + s - sep;
        if ((i > minEnd[j] && (domain[i - 1] & EMPTY) && fwdB[base + i - 1]) ||
            (j && fwdB[from] && blocked[i] === blocked[s] && (!sep || (domain[s - 1] & EMPTY)))) {
          fwdB[base + i] = 1;
        }
      }
    }
    if (!fwdB[states - 1]) return false;
    bwdB.fill(0, 0, states);
    bwdB[states - 1] = 1;
    fillDiffB.fill(0, 0, L + 1);
    outMask.fill(0, 0, L);
    for (let j = K; j >= 0; j--) {
      const base = j * stride, block = clues[j - 1], sep = Number(j > 1);
      for (let i = maxEnd[j]; i >= Math.max(1, minEnd[j]); i--) {
        if (!bwdB[base + i]) continue;
        if (i > minEnd[j] && (domain[i - 1] & EMPTY) && fwdB[base + i - 1]) {
          bwdB[base + i - 1] = 1;
          outMask[i - 1] = EMPTY;
        }
        const s = i - block, from = base - stride + s - sep;
        if (j && fwdB[from] && blocked[i] === blocked[s] && (!sep || (domain[s - 1] & EMPTY))) {
          bwdB[from] = 1;
          fillDiffB[s]++;
          fillDiffB[i]--;
          if (sep) outMask[s - 1] = EMPTY;
        }
      }
    }
    for (let p = 0, active = 0; p < L; p++) {
      active += fillDiffB[p];
      if (active) outMask[p] |= FILLED;
    }
    return true;
  }

  function incident(p: number) {
    return [Math.floor(p / w), h + p % w];
  }

  function propagate(grid: Uint8Array, dirty = order, budget?: Budget) {
    const queued = new Uint8Array(lines.length);
    const queue: number[] = [];
    function enqueue(id: number) {
      if (queued[id]) return;
      queued[id] = 1;
      queue.push(id);
    }
    for (const id of dirty) enqueue(id);
    for (let head = 0; head < queue.length; head++) {
      if (budget && ++budget.ops > budget.limit) return false;
      const id = queue[head], line = lines[id];
      queued[id] = 0;
      if (!solveLineHard(line, grid)) return false;
      for (let p = 0; p < line.L; p++) {
        const cell = line.cells[p];
        if (grid[cell] === outMask[p]) continue;
        grid[cell] = outMask[p];
        enqueue(id < h ? h + cell % w : Math.floor(cell / w));
      }
    }
    return true;
  }

  function bpLine(line: Line, grid: Uint8Array, msgIn: Float64Array,
                  msgOut: Float64Array, field: Float64Array | null, damp: number) {
    if (!loadLine(line, grid)) return;
    const { L, K, stride, minEnd, maxEnd, clues, cells } = line;
    const states = (K + 1) * stride;
    for (let p = 0; p < L; p++) {
      let empty = 1, filled = 1;
      if (domain[p] === UNKNOWN) {
        const m = msgIn[cells[p]], f = field?.[cells[p]] ?? 0.5;
        const p1 = clamp(odds(m * f, (1 - m) * (1 - f)));
        if (p1 >= 0.5) empty = (1 - p1) / p1;
        else filled = p1 / (1 - p1);
      }
      w0[p] = domain[p] & EMPTY ? empty : 0;
      w1[p] = filled;
      logW1Pref[p + 1] = logW1Pref[p] + Math.log(filled);
    }
    fwd.fill(0, 0, states);
    edge.fill(0, 0, states);
    fwd[0] = 1;
    for (let j = 0; j <= K; j++) {
      const base = j * stride, block = clues[j - 1], sep = Number(j > 1);
      for (let i = Math.max(1, minEnd[j]); i <= maxEnd[j]; i++) {
        const at = base + i, s = i - block, from = base - stride + s - sep;
        let weight = i > minEnd[j] ? fwd[at - 1] * w0[i - 1] : 0;
        if (j && fwd[from] && blocked[i] === blocked[s] && (!sep || w0[s - 1])) {
          const blockWeight = Math.exp(Math.max(MIN_LOG_WEIGHT, logW1Pref[i] - logW1Pref[s]));
          edge[at] = blockWeight * (sep ? w0[s - 1] : 1);
          weight += fwd[from] * edge[at];
        }
        fwd[at] = weight;
      }
    }
    bwd.fill(0, 0, states);
    bwd[states - 1] = 1;
    mass0.fill(0, 0, L);
    mass1.fill(0, 0, L);
    for (let j = K; j >= 0; j--) {
      const base = j * stride, block = clues[j - 1], sep = Number(j > 1);
      const lo = minEnd[j], hi = maxEnd[j];
      for (let i = hi; i >= Math.max(1, lo); i--) {
        const at = base + i, tail = bwd[at];
        if (i > lo && tail && fwd[at - 1]) {
          const step = tail * w0[i - 1];
          bwd[at - 1] += step;
          mass0[i - 1] += step * fwd[at - 1];
        }
        if (!j) continue;
        const s = i - block, from = base - stride + s - sep;
        const step = tail * edge[at];
        placement[i] = 0;
        if (step) {
          bwd[from] += step;
          placement[i] = step * fwd[from];
          if (sep) mass0[s - 1] += placement[i];
        }
      }
      if (!j) continue;
      // Each cell sees a window of at most block endpoints. Sum positive
      // masses from at most two chunks to avoid cancellation in tiny marginals.
      for (let first = lo; first <= hi; first += block) {
        const last = Math.min(hi, first + block - 1);
        for (let i = first, sum = 0; i <= last; i++) prefix[i] = sum += placement[i];
        for (let i = last, sum = 0; i >= first; i--) suffix[i] = sum += placement[i];
      }
      for (let p = lo - block; p < hi; p++) {
        const a = Math.max(lo, p + 1), b = Math.min(hi, p + block);
        const chunkEnd = a + block - 1 - (a - lo) % block;
        mass1[p] += b > chunkEnd ? suffix[a] + prefix[b]
          : a === p + 1 ? suffix[a] : prefix[b];
      }
    }
    for (let p = 0; p < L; p++) {
      if (domain[p] !== UNKNOWN) continue;
      const e1 = mass1[p] / w1[p], e0 = mass0[p] / w0[p];
      if (e0 + e1 === 0) continue;
      const cell = cells[p];
      msgOut[cell] = damp * msgOut[cell] + (1 - damp) * clamp(odds(e1, e0));
    }
  }

  function exactDFS(grid: Uint8Array, limit: number, budget?: Budget, prefer?: Uint8Array) {
    const counts = new Int32Array(lines.length);
    let nodes = 0;
    function visit(current: Uint8Array): Uint8Array | undefined {
      if (++nodes > limit || (budget && budget.ops >= budget.limit)) return;
      counts.fill(0);
      for (let p = 0; p < size; p++) {
        if (current[p] !== UNKNOWN) continue;
        counts[Math.floor(p / w)]++;
        counts[h + p % w]++;
      }
      let best = -1, tightest = Infinity;
      for (let p = 0; p < size; p++) {
        if (current[p] !== UNKNOWN) continue;
        const r = counts[Math.floor(p / w)], c = counts[h + p % w];
        const tight = Math.min(r, c) * 100 + r + c;
        if (tight < tightest) { best = p; tightest = tight; }
      }
      if (best < 0) return current;
      const first = prefer?.[best] ?? FILLED, dirty = incident(best);
      for (const value of [first, UNKNOWN ^ first]) {
        if (nodes >= limit || (budget && budget.ops >= budget.limit)) return;
        const next = current.slice();
        next[best] = value;
        if (propagate(next, dirty, budget)) {
          const solved = visit(next);
          if (solved) return solved;
        } else {
          nodes++;
        }
      }
    }
    return visit(grid);
  }

  const root = new Uint8Array(size).fill(UNKNOWN);
  if (!propagate(root)) throw new Error('Inconsistent clues');
  const countUnknown = (grid: Uint8Array) => grid.reduce((n, v) => n + Number(v === UNKNOWN), 0);
  const rootUnknown = countUnknown(root);
  if (!rootUnknown) return root;
  if (rootUnknown <= 250) {
    const solved = exactDFS(root, 2000);
    if (solved) return solved;
  }

  const neutral = () => new Float64Array(size).fill(0.5);
  function sweep(grid: Uint8Array, row: Float64Array, col: Float64Array,
                 field: Float64Array | null, damp: number, budget?: Budget) {
    for (let id = 0; id < lines.length; id++) {
      if (budget && ++budget.ops > budget.limit) return false;
      if (id < h) bpLine(lines[id], grid, col, row, field, damp);
      else bpLine(lines[id], grid, row, col, field, damp);
    }
    return true;
  }

  function runBPDecimation(damp: number, initial: number, deeper: number,
                           maxConflicts: number, limit: number) {
    const budget = { ops: 0, limit };
    let conflicts = 0;
    function visit(grid: Uint8Array, row: Float64Array, col: Float64Array, sweeps: number): Uint8Array | undefined {
      if (conflicts >= maxConflicts || budget.ops >= limit) return;
      const unk = countUnknown(grid);
      if (unk === 0) return grid;
      if (unk <= 60) {
        const solved = exactDFS(grid, 300, budget);
        if (!solved) conflicts++;
        return solved;
      }
      for (let i = 0; i < sweeps; i++) if (!sweep(grid, row, col, null, damp, budget)) return;
      let best = -1, bestVal = EMPTY, highest = -1;
      const batch: { cell: number; value: number; certainty: number }[] = [];
      for (let p = 0; p < size; p++) {
        if (grid[p] !== UNKNOWN) continue;
        const r = row[p], c = col[p], b = odds(r * c, (1 - r) * (1 - c));
        const certainty = Math.abs(b - 0.5), value = b >= 0.5 ? FILLED : EMPTY;
        if (certainty > highest) { best = p; bestVal = value; highest = certainty; }
        if (unk > 400 && certainty > 0.498 && (batch.length < 4 || certainty > batch[3].certainty)) {
          batch.push({ cell: p, value, certainty });
          batch.sort((a, b) => b.certainty - a.certainty);
          if (batch.length > 4) batch.pop();
        }
      }
      function branch(next: Uint8Array, dirty: number[]) {
        if (conflicts >= maxConflicts || budget.ops >= limit) return;
        if (!propagate(next, dirty, budget)) { conflicts++; return; }
        return visit(next, row.slice(), col.slice(), deeper);
      }
      if (batch.length > 1) {
        const next = grid.slice();
        for (const { cell, value } of batch) next[cell] = value;
        const solved = branch(next, batch.flatMap(({ cell }) => incident(cell)));
        if (solved) return solved;
      }
      for (const value of [bestVal, UNKNOWN ^ bestVal]) {
        const next = grid.slice();
        next[best] = value;
        const solved = branch(next, incident(best));
        if (solved) return solved;
      }
    }
    return visit(root, neutral(), neutral(), initial);
  }

  const fast = runBPDecimation(0.5, 25, 3, 6, 120000);
  if (fast) return fast;

  const cand = root.slice(), belief = neutral();
  const badLines = new Uint8Array(lines.length);
  function getBadLines() {
    let bad = 0;
    for (let id = 0; id < lines.length; id++) {
      const { cells, clues, L, K } = lines[id];
      let run = 0, j = 0, valid = true;
      for (let p = 0; p <= L; p++) {
        if (p < L && cand[cells[p]] === FILLED) run++;
        else if (run) {
          if (run !== clues[j++]) { valid = false; break; }
          run = 0;
        }
      }
      badLines[id] = Number(!valid || j !== K);
      bad += badLines[id];
    }
    return bad;
  }

  function tryRepair() {
    for (const certCut of [0.42, 0.48, 0.495]) {
      const next = cand.slice();
      for (let p = 0; p < size; p++) {
        if (root[p] === UNKNOWN && (badLines[Math.floor(p / w)] || badLines[h + p % w] ||
            Math.abs(belief[p] - 0.5) < certCut)) next[p] = UNKNOWN;
      }
      if (propagate(next)) {
        const solved = exactDFS(next, 400, undefined, cand);
        if (solved) return solved;
      }
    }
  }

  const damps = [0.55, 0.65, 0.5, 0.7, 0.6], gammas = [0.002, 0.001, 0.003, 0.0015];
  const maxSeeds = Math.max(w, h) >= 55 ? 20 : 10;
  for (let seed = 0; seed < maxSeeds; seed++) {
    const row = neutral(), col = neutral(), field = neutral();
    let rng = (seed * 2654435761) >>> 0;
    if (seed) {
      for (let p = 0; p < size; p++) {
        rng ^= rng << 13;
        rng ^= rng >>> 17;
        rng ^= rng << 5;
        field[p] += ((rng >>> 0) / 4294967296 - 0.5) * 0.08;
      }
    }
    const damp = damps[seed % damps.length], gamma0 = gammas[seed % gammas.length];
    const gammaStep = gamma0 * 0.12;
    let bestBad = Infinity, repairs = 0;
    for (let it = 0; it < 350; it++) {
      sweep(root, row, col, field, damp);
      const gamma = Math.min(0.25, gamma0 + it * gammaStep);
      for (let p = 0; p < size; p++) {
        if (root[p] !== UNKNOWN) continue;
        const r = row[p], c = col[p], f = field[p];
        const b = odds(r * c * f, (1 - r) * (1 - c) * (1 - f));
        belief[p] = b;
        cand[p] = b >= 0.5 ? FILLED : EMPTY;
        field[p] = (1 - gamma) * f + gamma * b;
      }
      const bad = getBadLines();
      if (!bad) return cand;
      if (bad <= 16 && bad < bestBad && repairs < 6) {
        bestBad = bad;
        repairs++;
        const solved = tryRepair();
        if (solved) return solved;
      }
    }
  }
  return runBPDecimation(0.65, 35, 4, 24, 300000) ?? root;
}

const input = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const output = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(input).sort()) {
  const [dimensions, ...entries] = readFileSync(join(input, id, 'puzzle.txt'), 'utf8').trim().split(/\r?\n/);
  const [w, h] = dimensions.trim().split(/\s+/).map(Number);
  const clues = entries.map(line => line.trim().split(/\s+/).map(Number).filter(n => n !== 0));
  const grid = solvePuzzle(w, h, clues);
  const rows = Array.from({ length: h }, (_, r) =>
    Array.from(grid.subarray(r * w, (r + 1) * w), v => v === FILLED ? '#' : '.').join(''));
  const dir = join(output, id);
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, 'solution.txt'), rows.join('\n') + '\n');
}

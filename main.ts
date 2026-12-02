// Nonogram solver: exact line DP propagation, selective probing, depth-first
// search. Deterministic: every budget is counted in line solves, never in
// wall-clock time, and every iteration order is fixed by the puzzle data.
//
// A cell is 0 unknown, 1 filled, 2 empty. A grid is one row-major Int8Array.
//
//   solveLine: exact per-line solver. Forward/backward tables over "the first
//     j blocks fit in the first i cells" decide, for every cell, whether some
//     consistent placement fills it and whether some consistent placement
//     leaves it empty; cells forced one way are written out, a line with no
//     consistent placement reports false.
//   propagate: line solving to a fixed point over dirty rows/columns only.
//   probe: single-cell trials on the shortest lines; a trial that contradicts
//     rules its value out, and cells both trials agree on are settled.
//   search: DFS branching on the first unknown cell of the shortest line,
//     filled first, with the same work budget shared by the whole set.
//
// Usage: node main.ts, reading /input/<id>/puzzle.txt (or $MAKEFUN_INPUT_DIR)
// and writing /output/<id>/solution.txt (or $MAKEFUN_OUTPUT_DIR). Every
// puzzle always gets a format-valid answer, solved or partial.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Exact line solver (scratch buffers reused across calls, no allocation in
// the hot loop beyond the tables this class owns).
// ---------------------------------------------------------------------------
class LineSolver {
  prefF: Int32Array;
  prefE: Int32Array;
  fwd: Uint8Array;
  bwd: Uint8Array;
  fillMark: Int32Array;
  maxLen: number;
  maxClue: number;
  // Weighted counting DP scratch (belief propagation marginals).
  wf: Float64Array;
  wb: Float64Array;
  preF: Float64Array;
  zeroF: Int32Array;
  diff: Float64Array;

  constructor(maxLen: number, maxClue: number) {
    this.maxLen = maxLen;
    this.maxClue = maxClue;
    this.prefF = new Int32Array(maxLen + 1);
    this.prefE = new Int32Array(maxLen + 1);
    this.fwd = new Uint8Array((maxClue + 1) * (maxLen + 1));
    this.bwd = new Uint8Array((maxClue + 1) * (maxLen + 1));
    this.fillMark = new Int32Array(maxLen + 1);
    this.wf = new Float64Array((maxClue + 1) * (maxLen + 1));
    this.wb = new Float64Array((maxClue + 1) * (maxLen + 1));
    this.preF = new Float64Array(maxLen + 1);
    this.zeroF = new Int32Array(maxLen + 1);
    this.diff = new Float64Array(maxLen + 1);
  }

  // Solve one line in place: `line` holds the known cells, `clue` its blocks,
  // `out` receives the forced cells (UNKNOWN where both values stay possible).
  // Returns false when no placement of the blocks fits the known cells.
  solve(line: Int8Array, clue: number[], out: Int8Array): boolean {
    const L = line.length;
    const k = clue.length;
    const W = L + 1;
    const { prefF, prefE, fwd, bwd, fillMark } = this;
    for (let i = 0; i < L; i++) {
      prefF[i + 1] = prefF[i] + (line[i] === FILLED ? 1 : 0);
      prefE[i + 1] = prefE[i] + (line[i] === EMPTY ? 1 : 0);
    }
    const noFilled = (a: number, b: number): boolean => prefF[b] - prefF[a] === 0;
    const noEmpty = (a: number, b: number): boolean => prefE[b] - prefE[a] === 0;

    // Zero the tables' used region: the recurrences read fwd[j][0] (j >= 1)
    // and bwd[j][L] (j < k), which they never write and must stay 0.
    fwd.fill(0, 0, (k + 1) * W);
    bwd.fill(0, 0, (k + 1) * W);

    // fwd[j * W + i]: the first j blocks fit inside cells [0, i).
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W;
      const prev = (j - 1) * W;
      for (let i = 1; i <= L; i++) {
        let ok = 0;
        if (line[i - 1] !== FILLED && fwd[base + i - 1]) {
          ok = 1; // cell i-1 is a gap after the first j blocks
        } else {
          const s = i - len;
          if (s >= 0 && noEmpty(s, i)) {
            // block j occupies [s, i)
            if (j === 1) {
              if (fwd[s]) ok = 1;
            } else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1]) {
              ok = 1;
            }
          }
        }
        fwd[base + i] = ok;
      }
    }
    if (!fwd[k * W + L]) return false;

    // bwd[j * W + i]: blocks j..k-1 fit inside cells [i, L).
    for (let i = 0; i <= L; i++) bwd[k * W + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W;
      const next = (j + 1) * W;
      for (let i = L - 1; i >= 0; i--) {
        let ok = 0;
        if (line[i] !== FILLED && bwd[base + i + 1]) {
          ok = 1; // cell i is a gap before block j
        } else {
          const e = i + len;
          if (e <= L && noEmpty(i, e)) {
            // block j occupies [i, e)
            if (j === k - 1) {
              if (bwd[k * W + e]) ok = 1;
            } else if (e < L && line[e] !== FILLED && bwd[next + e + 1]) {
              ok = 1;
            }
          }
        }
        bwd[base + i] = ok;
      }
    }

    // A cell can be filled when some feasible placement of some block covers
    // it; mark every such placement with a difference array.
    for (let i = 0; i <= L; i++) fillMark[i] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left =
          j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right =
          j === k - 1
            ? bwd[k * W + e] === 1
            : e < L && line[e] !== FILLED && bwd[(j + 1) * W + e + 1] === 1;
        if (!right) continue;
        fillMark[s]++;
        fillMark[e]--;
      }
    }

    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c];
      const canFill = run > 0;
      let canEmpty = false;
      if (line[c] !== FILLED) {
        for (let j = 0; j <= k; j++) {
          if (fwd[j * W + c] === 1 && bwd[j * W + c + 1] === 1) {
            canEmpty = true;
            break;
          }
        }
      }
      if (!canFill && !canEmpty) return false;
      out[c] = canFill ? (canEmpty ? UNKNOWN : FILLED) : EMPTY;
    }
    return true;
  }

  // Weighted placement marginals: P(cell filled) over all placements of the
  // clue, each placement weighted by the product of per-cell priors
  // (wF[c] for filled, wE[c] for empty). A zero prior is a hard constraint.
  // Writes into `out`; fills 0.5 when no placement has positive weight.
  weightedMarginals(line: Int8Array, clue: number[], wF: Float64Array, wE: Float64Array, out: Float64Array): void {
    const L = line.length;
    const k = clue.length;
    const W = L + 1;
    const { wf: fwd, wb: bwd, preF, zeroF, diff } = this;
    // Prefix products of wF with a zero count, so a zero prior stays exact.
    preF[0] = 1;
    zeroF[0] = 0;
    for (let i = 0; i < L; i++) {
      preF[i + 1] = preF[i] * (wF[i] === 0 ? 1 : wF[i]);
      zeroF[i + 1] = zeroF[i] + (wF[i] === 0 ? 1 : 0);
    }
    const prodF = (a: number, b: number): number =>
      zeroF[b]! - zeroF[a]! > 0 ? 0 : preF[b]! / preF[a]!;
    for (let i = 0; i <= L; i++) fwd[i] = i === 0 ? 1 : fwd[i - 1]! * wE[i - 1]!;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W;
      const prev = (j - 1) * W;
      for (let i = 1; i <= L; i++) {
        let v = fwd[base + i - 1]! * wE[i - 1]!;
        const sIdx = i - len;
        if (sIdx >= 0) {
          const left =
            j === 1 ? fwd[sIdx]! : sIdx >= 1 ? fwd[prev + sIdx - 1]! * wE[sIdx - 1]! : 0;
          v += left * prodF(sIdx, i);
        }
        fwd[base + i] = v;
      }
    }
    const Z = fwd[k * W + L]!;
    if (!(Z > 0)) {
      out.fill(0.5);
      return;
    }
    bwd[k * W + L] = 1;
    for (let i = L - 1; i >= 0; i--) bwd[k * W + i] = bwd[k * W + i + 1]! * wE[i]!;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W;
      const next = (j + 1) * W;
      for (let i = L - 1; i >= 0; i--) {
        let v = bwd[base + i + 1]! * wE[i]!;
        const e = i + len;
        if (e <= L) {
          const right =
            j === k - 1 ? bwd[k * W + e]! : e < L ? bwd[next + e + 1]! * wE[e]! : 0;
          v += prodF(i, e) * right;
        }
        bwd[base + i] = v;
      }
    }
    for (let i = 0; i <= L; i++) diff[i] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let sIdx = 0; sIdx + len <= L; sIdx++) {
        const left =
          j === 0 ? fwd[sIdx]! : sIdx >= 1 ? fwd[j * W + sIdx - 1]! * wE[sIdx - 1]! : 0;
        if (left === 0) continue;
        const e = sIdx + len;
        const right =
          j === k - 1 ? bwd[k * W + e]! : e < L ? bwd[(j + 1) * W + e + 1]! * wE[e]! : 0;
        if (right === 0) continue;
        const w = (left * prodF(sIdx, e) * right) / Z;
        if (w !== 0) {
          diff[sIdx]! += w;
          diff[e]! -= w;
        }
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += diff[c]!;
      out[c] = run;
    }
    void line;
  }
}

// ---------------------------------------------------------------------------
// Puzzle and propagation
// ---------------------------------------------------------------------------
interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

type Status = 'solved' | 'stuck' | 'contradiction' | 'budget';

class Solver {
  p: Puzzle;
  ls: LineSolver;
  work: number; // line solves spent by this puzzle (part of the shared budget)
  budget: number; // line solves this puzzle may still spend
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;
  rowDirty: Uint8Array;
  colDirty: Uint8Array;
  queue: number[];
  // Belief-propagation scratch.
  bq: Float64Array;
  bRowM: Float64Array;
  bColM: Float64Array;
  bWF: Float64Array;
  bWE: Float64Array;
  bColLine: Float64Array;
  bColOut: Float64Array;

  constructor(p: Puzzle, budget: number) {
    this.p = p;
    this.budget = budget;
    this.work = 0;
    let maxClue = 0;
    for (const c of p.rows) maxClue = Math.max(maxClue, c.length);
    for (const c of p.cols) maxClue = Math.max(maxClue, c.length);
    this.ls = new LineSolver(Math.max(p.width, p.height), maxClue);
    this.rowBuf = new Int8Array(p.width);
    this.rowOut = new Int8Array(p.width);
    this.colBuf = new Int8Array(p.height);
    this.colOut = new Int8Array(p.height);
    this.rowDirty = new Uint8Array(p.height);
    this.colDirty = new Uint8Array(p.width);
    this.queue = [];
    const N = p.width * p.height;
    this.bq = new Float64Array(N);
    this.bRowM = new Float64Array(N);
    this.bColM = new Float64Array(N);
    this.bWF = new Float64Array(Math.max(p.width, p.height));
    this.bWE = new Float64Array(Math.max(p.width, p.height));
    this.bColLine = new Float64Array(p.height);
    this.bColOut = new Float64Array(p.height);
  }

  // Spend one line solve of the budget; false when the budget is gone.
  charge(): boolean {
    if (this.work >= this.budget) return false;
    this.work++;
    return true;
  }

  unknownCount(grid: Int8Array): number {
    let n = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
    return n;
  }

  // Line solving to a fixed point. `grid` is changed in place. When
  // `seedRow`/`seedCol` are given, only those two lines start dirty (a trial
  // after a single cell change); otherwise every line starts dirty.
  propagate(grid: Int8Array, seedRow = -1, seedCol = -1): Status {
    const { width: W, height: H, rows, cols } = this.p;
    const rowDirty = this.rowDirty;
    const colDirty = this.colDirty;
    const queue = this.queue;
    rowDirty.fill(0);
    colDirty.fill(0);
    queue.length = 0;
    const pushRow = (y: number): void => {
      if (!rowDirty[y]) {
        rowDirty[y] = 1;
        queue.push(y);
      }
    };
    const pushCol = (x: number): void => {
      if (!colDirty[x]) {
        colDirty[x] = 1;
        queue.push(H + x);
      }
    };
    if (seedRow < 0) {
      for (let y = 0; y < H; y++) pushRow(y);
      for (let x = 0; x < W; x++) pushCol(x);
    } else {
      pushRow(seedRow);
      pushCol(seedCol);
    }
    let head = 0;
    while (head < queue.length) {
      const id = queue[head++]!;
      if (id < H) {
        const y = id;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          const v = grid[y * W + x]!;
          this.rowBuf[x] = v;
          if (v === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (!this.charge()) return 'budget';
        if (!this.ls.solve(this.rowBuf, rows[y]!, this.rowOut)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          if (this.rowOut[x] !== this.rowBuf[x]) {
            grid[y * W + x] = this.rowOut[x]!;
            pushCol(x);
          }
        }
      } else {
        const x = id - H;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          const v = grid[y * W + x]!;
          this.colBuf[y] = v;
          if (v === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (!this.charge()) return 'budget';
        if (!this.ls.solve(this.colBuf, cols[x]!, this.colOut)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          if (this.colOut[y] !== this.colBuf[y]) {
            grid[y * W + x] = this.colOut[y]!;
            pushRow(y);
          }
        }
      }
    }
    if (this.unknownCount(grid) === 0) return this.verify(grid) ? 'solved' : 'contradiction';
    return 'stuck';
  }

  // Check a full grid against every clue.
  verify(grid: Int8Array): boolean {
    const { width: W, height: H, rows, cols } = this.p;
    for (let y = 0; y < H; y++) {
      if (!lineMatches(grid, y * W, W, 1, rows[y]!)) return false;
    }
    for (let x = 0; x < W; x++) {
      if (!lineMatches(grid, x, H, W, cols[x]!)) return false;
    }
    return true;
  }

  // One trial: set one cell, propagate from its row and column on a copy.
  trial(grid: Int8Array, cell: number, value: number): { grid: Int8Array; status: Status } {
    const g = grid.slice();
    g[cell] = value;
    const status = this.propagate(g, (cell / this.p.width) | 0, cell % this.p.width);
    return { grid: g, status };
  }

  // Belief propagation over the grid: iterate row/column placement
  // marginals (weighted counting DP) until they sharpen or the round cap is
  // hit. Returns q, P(cell filled) for every cell; known cells stay 0 or 1.
  // Deterministic: a fixed round count, no clock, no randomness.
  beliefs(grid: Int8Array, rounds: number): Float64Array {
    const { width: W, height: H, rows, cols } = this.p;
    const q = this.bq;
    const rowM = this.bRowM;
    const colM = this.bColM;
    const wF = this.bWF;
    const wE = this.bWE;
    for (let i = 0; i < grid.length; i++) {
      q[i] = grid[i] === FILLED ? 1 : grid[i] === EMPTY ? 0 : 0.5;
    }
    for (let r = 0; r < rounds; r++) {
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          const v = q[y * W + x]!;
          wF[x] = v;
          wE[x] = 1 - v;
        }
        this.ls.weightedMarginals(this.rowBuf, rows[y]!, wF, wE, rowM.subarray(y * W, (y + 1) * W));
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) {
          const v = q[y * W + x]!;
          wF[y] = v;
          wE[y] = 1 - v;
        }
        this.ls.weightedMarginals(this.colBuf, cols[x]!, wF, wE, this.bColOut);
        for (let y = 0; y < H; y++) colM[y * W + x] = this.bColOut[y]!;
      }
      let maxCh = 0;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] !== UNKNOWN) continue;
        const nq = 0.5 * q[i]! + 0.25 * (rowM[i]! + colM[i]!);
        const c = Math.min(Math.max(nq, 0.001), 0.999);
        const ch = Math.abs(c - q[i]!);
        if (ch > maxCh) maxCh = ch;
        q[i] = c;
      }
      if (maxCh < 0.005) break;
    }
    return q;
  }

  // Probing: try every unknown cell both ways, in row-major order. A value
  // that contradicts is ruled out; cells both trials agree on are settled.
  // Repeats full passes until one moves nothing. Returns the status after
  // probing ('solved' when a trial finished the grid).
  probe(grid: Int8Array, maxRounds: number): Status {
    const { width: W, height: H } = this.p;
    for (let round = 0; round < maxRounds; round++) {
      let moved = false;
      for (let cell = 0; cell < W * H; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        const a = this.trial(grid, cell, FILLED);
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        if (a.status === 'budget') return 'budget';
        const b = this.trial(grid, cell, EMPTY);
        if (b.status === 'solved') {
          grid.set(b.grid);
          return 'solved';
        }
        if (b.status === 'budget') return 'budget';
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        if (a.status === 'contradiction') {
          grid.set(b.grid);
          moved = true;
        } else if (b.status === 'contradiction') {
          grid.set(a.grid);
          moved = true;
        } else {
          let changed = false;
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i]!;
              changed = true;
            }
          }
          if (changed) {
            const st = this.propagate(grid);
            if (st === 'solved') return 'solved';
            if (st === 'contradiction') return 'contradiction';
            if (st === 'budget') return 'budget';
            moved = true;
          }
        }
      }
      if (!moved) return 'stuck';
      const st = this.propagate(grid);
      if (st !== 'stuck') return st;
    }
    return 'stuck';
  }

  // Depth-first search: branch on one unknown cell, filled first (or the
  // belief-preferred value first when `order` is given). `grid` must already
  // be propagated to a fixed point. Without `order`, the branch cell is the
  // first unknown cell of the shortest line; with it, the first unknown cell
  // in the given order (scanned from `start`, which only moves forward down
  // a path, since cells only ever get set). Returns a solved grid, or null
  // when the budget ran out or the tree was exhausted without a solution.
  search(grid: Int8Array, order: Int32Array | null = null, prefer: Uint8Array | null = null, start = 0): Int8Array | null {
    const { width: W, height: H } = this.p;
    let best = -1;
    let bestPos = start;
    if (order) {
      for (let i = start; i < order.length; i++) {
        if (grid[order[i]!] === UNKNOWN) {
          best = order[i]!;
          bestPos = i;
          break;
        }
      }
      if (best < 0) return this.verify(grid) ? grid : null;
    } else {
      // Branch cell: first unknown cell of the line with fewest unknowns.
      // (The row scan also counts all unknowns: zero means the grid is full.)
      let bestN = Infinity;
      let totalUnknown = 0;
      for (let y = 0; y < H; y++) {
        let n = 0;
        let first = -1;
        for (let x = 0; x < W; x++) {
          if (grid[y * W + x] === UNKNOWN) {
            n++;
            if (first < 0) first = y * W + x;
          }
        }
        totalUnknown += n;
        if (n > 0 && n < bestN) {
          bestN = n;
          best = first;
        }
      }
      if (totalUnknown === 0) return this.verify(grid) ? grid : null;
      for (let x = 0; x < W; x++) {
        let n = 0;
        let first = -1;
        for (let y = 0; y < H; y++) {
          if (grid[y * W + x] === UNKNOWN) {
            n++;
            if (first < 0) first = y * W + x;
          }
        }
        if (n > 0 && n < bestN) {
          bestN = n;
          best = first;
        }
      }
    }
    if (best < 0) return null;
    const by = (best / W) | 0;
    const bx = best % W;
    const first = prefer ? prefer[best]! : FILLED;
    const values = first === FILLED ? [FILLED, EMPTY] : [EMPTY, FILLED];
    for (const v of values) {
      const g = grid.slice();
      g[best] = v;
      const status = this.propagate(g, by, bx);
      if (status === 'solved') return g;
      if (status === 'budget') return null;
      if (status === 'contradiction') continue;
      const found = this.search(g, order, prefer, order ? bestPos + 1 : 0);
      if (found) return found;
      if (this.work >= this.budget) return null;
    }
    return null;
  }
}

// Whether the cells at base, base+step, ... (n of them) match the clue.
function lineMatches(grid: Int8Array, base: number, n: number, step: number, clue: number[]): boolean {
  let bi = 0;
  let run = 0;
  for (let i = 0; i < n; i++) {
    if (grid[base + i * step] === FILLED) {
      run++;
    } else {
      if (run > 0) {
        if (bi >= clue.length || clue[bi] !== run) return false;
        bi++;
        run = 0;
      }
    }
  }
  if (run > 0) {
    if (bi >= clue.length || clue[bi] !== run) return false;
    bi++;
  }
  return bi === clue.length;
}

// ---------------------------------------------------------------------------
// One puzzle, end to end: propagate, probe, then DFS, within its budget.
// Always returns a grid (solved when possible, else the best partial grid
// with unknown cells left empty so the output format stays valid).
// ---------------------------------------------------------------------------
function solvePuzzle(p: Puzzle, budget: number): { grid: Int8Array; work: number } {
  const solver = new Solver(p, budget);
  const grid = new Int8Array(p.width * p.height);
  let status = solver.propagate(grid);
  if (status === 'solved') return { grid, work: solver.work };
  if (status === 'contradiction') return { grid, work: solver.work }; // cannot happen on valid input
  if (status === 'stuck') {
    status = solver.probe(grid, 40);
    if (status === 'solved') return { grid, work: solver.work };
  }
  if (status === 'stuck' || status === 'budget') {
    // Belief-guided search: rank the unknown cells by how sure the
    // propagation marginals are, and try the likely value first. This is
    // what cracks the big puzzles, where single-cell probing finds nothing.
    const q = solver.beliefs(grid, 12);
    const N = p.width * p.height;
    const cells: number[] = [];
    for (let i = 0; i < N; i++) if (grid[i] === UNKNOWN) cells.push(i);
    cells.sort((a, b) => Math.abs(q[b]! - 0.5) - Math.abs(q[a]! - 0.5) || a - b);
    const order = new Int32Array(cells);
    const prefer = new Uint8Array(N);
    for (let i = 0; i < N; i++) prefer[i] = q[i]! >= 0.5 ? FILLED : EMPTY;
    const found = solver.search(grid, order, prefer, 0);
    if (found) return { grid: found, work: solver.work };
  }
  if (solver.work < solver.budget) {
    const found = solver.search(grid);
    if (found) return { grid: found, work: solver.work };
  }
  return { grid, work: solver.work };
}

// ---------------------------------------------------------------------------
// Driver: read every puzzle, solve, write every answer.
// ---------------------------------------------------------------------------
function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (l: string | undefined): number[] => {
    const t = (l ?? '').trim();
    return t === '' || t === '0' ? [] : t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < height!; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width!; x++) cols.push(clue(lines[1 + height! + x]));
  return { width: width!, height: height!, rows, cols };
}

function gridText(grid: Int8Array, width: number, height: number): string {
  const out: string[] = [];
  for (let y = 0; y < height; y++) {
    let row = '';
    for (let x = 0; x < width; x++) row += grid[y * width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir).sort();
  const puzzles: { id: string; p: Puzzle }[] = [];
  for (const id of ids) {
    try {
      const text = readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8');
      puzzles.push({ id, p: parsePuzzle(text) });
    } catch {
      // Unreadable puzzle: still write a (degenerate) answer below.
      puzzles.push({ id, p: { width: 1, height: 1, rows: [[]], cols: [[]] } });
    }
  }
  // Small puzzles first: they are cheap and free budget for the big ones.
  // (Sorting is by cell count, then id, so the order is fully determined.)
  puzzles.sort((a, b) => a.p.width * a.p.height - b.p.width * b.p.height || (a.id < b.id ? -1 : 1));

  // Total work budget for the set, in line solves, shared across puzzles.
  // Caps by size tier, smallest first, so a medium puzzle always has enough
  // for a full probing pass while the big ones get a bounded attempt each.
  // Unspent budget flows to the later (bigger) puzzles.
  const TOTAL_BUDGET = 480000;
  const capFor = (cells: number): number =>
    cells < 1000 ? 5000 : cells < 2500 ? 130000 : 50000;
  let remaining = TOTAL_BUDGET;
  for (const { id, p } of puzzles) {
    const cells = p.width * p.height;
    const budget = Math.min(capFor(cells), remaining);
    let grid: Int8Array;
    let used = 0;
    try {
      const r = solvePuzzle(p, budget);
      grid = r.grid;
      used = r.work;
    } catch {
      grid = new Int8Array(cells);
    }
    remaining -= Math.min(used, budget);
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), gridText(grid, p.width, p.height));
  }
}

main();

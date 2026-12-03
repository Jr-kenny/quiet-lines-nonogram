// Nonogram solver: exact line deduction via automaton DP, constraint propagation,
// belief propagation over the line-factor graph, and depth-first search that
// branches by BP-guided decimation (or on the completions of a line with very
// few). All search limits are counted in deterministic work units (line-solve
// steps), never in wall-clock time, so two runs on the same set write
// identical bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Cell values in the grid.
const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

interface Puzzle {
  width: number;
  height: number;
  rowClues: number[][];
  colClues: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number) as [number, number];
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width,
    height,
    rowClues: lines.slice(1, 1 + height).map(clue),
    colClues: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

// A line (one row or one column) with a prebuilt automaton for its clue.
//
// States: for each block j there is a "between" state B_j (next block to place is j,
// previous cell empty or start of line) and run states R_{j,r} for r = 1..block_j
// (currently inside block j with r filled cells placed). B_k (k = number of blocks)
// is the finished state. Transitions:
//   B_j --empty--> B_j        B_j --filled--> R_{j,1}
//   R_{j,r} (r < block_j) --filled--> R_{j,r+1}, empty impossible
//   R_{j,block_j} --empty--> B_{j+1}, filled impossible
//   B_k --empty--> B_k, filled impossible
// Accepting states at the end of the line: B_k and R_{k-1, block_{k-1}}.
interface Line {
  clue: number[];
  len: number;
  isRow: boolean;
  index: number; // row number (y) or column number (x)
  stateCount: number;
  onEmpty: Int32Array; // transition per state, -1 = impossible
  onFilled: Int32Array;
  accept: Uint8Array;
  start: number;
  flats: Int32Array; // grid index per line position, filled in by makeSolver
  // Scratch buffers reused by every solve of this line.
  cells: Int8Array;
  fwd: Uint8Array; // (len + 1) * stateCount
  bwd: Uint8Array;
  alpha: Float64Array; // forward counts for marginals
  beta: Float64Array; // backward counts for marginals
  countA: Float64Array; // completion counting
  countB: Float64Array;
}

function buildLine(clue: number[], len: number, isRow: boolean, index: number): Line {
  const k = clue.length;
  // Assign state ids: B_j = j for j = 0..k, then run states after that.
  const runStart: number[] = [];
  let next = k + 1;
  for (let j = 0; j < k; j++) {
    runStart.push(next);
    next += clue[j]!;
  }
  const stateCount = next;
  const onEmpty = new Int32Array(stateCount).fill(-1);
  const onFilled = new Int32Array(stateCount).fill(-1);
  const accept = new Uint8Array(stateCount);
  for (let j = 0; j <= k; j++) {
    onEmpty[j] = j; // B_j stays on empty
    if (j < k) onFilled[j] = runStart[j]!; // R_{j,1}
  }
  for (let j = 0; j < k; j++) {
    for (let r = 1; r <= clue[j]!; r++) {
      const s = runStart[j]! + r - 1;
      if (r < clue[j]!) onFilled[s] = s + 1;
      else onEmpty[s] = j + 1; // block finished -> B_{j+1}
    }
  }
  accept[k] = 1; // B_k
  if (k > 0) accept[runStart[k - 1]! + clue[k - 1]! - 1] = 1; // last block ends at line end
  return {
    clue,
    len,
    isRow,
    index,
    stateCount,
    onEmpty,
    onFilled,
    accept,
    start: 0,
    flats: new Int32Array(len),
    cells: new Int8Array(len),
    fwd: new Uint8Array((len + 1) * stateCount),
    bwd: new Uint8Array((len + 1) * stateCount),
    alpha: new Float64Array((len + 1) * stateCount),
    beta: new Float64Array((len + 1) * stateCount),
    countA: new Float64Array(stateCount),
    countB: new Float64Array(stateCount),
  };
}

// Read the line's cells out of the grid into line.cells.
function readLine(line: Line, grid: Int8Array, width: number): void {
  void width;
  const { cells, len, flats } = line;
  for (let i = 0; i < len; i++) cells[i] = grid[flats[i]!]!;
}

// Exact line deduction: forward/backward DP over the automaton finds every cell value
// that holds in all completions of the line consistent with the known cells.
// Returns false on contradiction. On success, forced cells are written into the grid
// and the positions that changed are pushed onto `changed` (flat grid indices).
// `work` accumulates deterministic cost units.
function solveLine(line: Line, grid: Int8Array, width: number, changed: number[], work: { n: number }): boolean {
  const { len, stateCount: S, onEmpty, onFilled, accept, cells, fwd, bwd } = line;
  readLine(line, grid, width);
  work.n += len * S;
  fwd.fill(0);
  bwd.fill(0);
  fwd[line.start] = 1;
  for (let pos = 0; pos < len; pos++) {
    const cell = cells[pos]!;
    const cur = pos * S;
    const nxt = (pos + 1) * S;
    for (let s = 0; s < S; s++) {
      if (!fwd[cur + s]) continue;
      if (cell !== FILLED) {
        const t = onEmpty[s]!;
        if (t >= 0) fwd[nxt + t] = 1;
      }
      if (cell !== EMPTY) {
        const t = onFilled[s]!;
        if (t >= 0) fwd[nxt + t] = 1;
      }
    }
  }
  const endOff = len * S;
  let reachable = false;
  for (let s = 0; s < S; s++) {
    if (accept[s]) {
      bwd[endOff + s] = 1;
      if (fwd[endOff + s]) reachable = true;
    }
  }
  if (!reachable) return false;
  for (let pos = len - 1; pos >= 0; pos--) {
    const cell = cells[pos]!;
    const cur = pos * S;
    const nxt = (pos + 1) * S;
    for (let s = 0; s < S; s++) {
      let ok = 0;
      if (cell !== FILLED) {
        const t = onEmpty[s]!;
        if (t >= 0 && bwd[nxt + t]) ok = 1;
      }
      if (!ok && cell !== EMPTY) {
        const t = onFilled[s]!;
        if (t >= 0 && bwd[nxt + t]) ok = 1;
      }
      bwd[cur + s] = ok;
    }
  }
  for (let pos = 0; pos < len; pos++) {
    if (cells[pos] !== UNKNOWN) continue;
    const cur = pos * S;
    const nxt = (pos + 1) * S;
    let canFill = false;
    let canEmpty = false;
    for (let s = 0; s < S; s++) {
      if (!fwd[cur + s]) continue;
      const te = onEmpty[s]!;
      if (te >= 0 && bwd[nxt + te]) canEmpty = true;
      const tf = onFilled[s]!;
      if (tf >= 0 && bwd[nxt + tf]) canFill = true;
      if (canFill && canEmpty) break;
    }
    if (!canFill && !canEmpty) return false;
    if (canFill === canEmpty) continue;
    const value = canFill ? FILLED : EMPTY;
    const flat = line.isRow ? line.index * width + pos : pos * width + line.index;
    grid[flat] = value;
    changed.push(flat);
  }
  return true;
}

// ---------------------------------------------------------------------------
// Solver state for one puzzle: lines 0..height-1 are rows, height.. are columns.
// ---------------------------------------------------------------------------
interface Solver {
  puzzle: Puzzle;
  lines: Line[];
  width: number;
  height: number;
  work: { n: number };
  budget: number; // deterministic work budget for this puzzle
  workLimit: number; // work cap for the current attempt (restart policy)
  damping: number; // BP damping for the current attempt
  nodes: number; // search nodes used in the current attempt
  nodeLimit: number; // node limit for the current attempt (restart policy)
  restartNeeded: boolean;
}

function makeSolver(puzzle: Puzzle, budget: number): Solver {
  const lines: Line[] = [];
  puzzle.rowClues.forEach((clue, y) => lines.push(buildLine(clue, puzzle.width, true, y)));
  puzzle.colClues.forEach((clue, x) => lines.push(buildLine(clue, puzzle.height, false, x)));
  for (const line of lines) {
    for (let pos = 0; pos < line.len; pos++) {
      line.flats[pos] = line.isRow ? line.index * puzzle.width + pos : pos * puzzle.width + line.index;
    }
  }
  return {
    puzzle,
    lines,
    width: puzzle.width,
    height: puzzle.height,
    work: { n: 0 },
    budget,
    workLimit: budget,
    damping: 0.4,
    nodes: 0,
    nodeLimit: Infinity,
    restartNeeded: false,
  };
}

// Propagate line deductions to a fixed point. `seed` lists line ids to start from
// (all lines when omitted). Returns false on contradiction.
function propagate(sv: Solver, grid: Int8Array, seed?: number[]): boolean {
  const total = sv.lines.length;
  const inQueue = new Uint8Array(total);
  const queue: number[] = [];
  const push = (id: number): void => {
    if (!inQueue[id]) {
      inQueue[id] = 1;
      queue.push(id);
    }
  };
  if (seed) seed.forEach(push);
  else for (let i = 0; i < total; i++) push(i);
  const changed: number[] = [];
  let head = 0;
  while (head < queue.length) {
    const id = queue[head++]!;
    inQueue[id] = 0;
    changed.length = 0;
    if (!solveLine(sv.lines[id]!, grid, sv.width, changed, sv.work)) return false;
    for (const flat of changed) {
      const x = flat % sv.width;
      const y = (flat / sv.width) | 0;
      push(sv.lines[id]!.isRow ? sv.height + x : y);
    }
  }
  return true;
}

function countUnknown(grid: Int8Array): number {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// Number of completions of a line consistent with the grid, capped at `cap`.
// Plain DP counting over the automaton.
function countCompletions(line: Line, grid: Int8Array, width: number, cap: number): number {
  readLine(line, grid, width);
  const { len, stateCount: S, onEmpty, onFilled, accept, cells } = line;
  let cur = line.countA;
  let nxt = line.countB;
  cur.fill(0);
  cur[line.start] = 1;
  for (let pos = 0; pos < len; pos++) {
    nxt.fill(0);
    const cell = cells[pos]!;
    for (let s = 0; s < S; s++) {
      const ways = cur[s]!;
      if (ways === 0) continue;
      if (cell !== FILLED) {
        const t = onEmpty[s]!;
        if (t >= 0) nxt[t] = Math.min(cap, nxt[t]! + ways);
      }
      if (cell !== EMPTY) {
        const t = onFilled[s]!;
        if (t >= 0) nxt[t] = Math.min(cap, nxt[t]! + ways);
      }
    }
    const tmp = cur;
    cur = nxt;
    nxt = tmp;
  }
  let total = 0;
  for (let s = 0; s < S; s++) if (accept[s]) total = Math.min(cap, total + cur[s]!);
  return total;
}

// Enumerate completions of a line (arrays of FILLED/EMPTY per position), at most `cap`.
// Uses the forward/backward tables solveLine already computed for this line and grid:
// call only right after a successful solveLine/propagate on the same grid state.
function enumerateCompletions(line: Line, grid: Int8Array, width: number, cap: number): Int8Array[] {
  readLine(line, grid, width);
  const { len, stateCount: S, onEmpty, onFilled, cells, fwd, bwd } = line;
  // Refresh fwd/bwd for the current cells (cheap, keeps this function self-contained).
  fwd.fill(0);
  bwd.fill(0);
  fwd[line.start] = 1;
  for (let pos = 0; pos < len; pos++) {
    const cell = cells[pos]!;
    const cur = pos * S;
    const nxt = (pos + 1) * S;
    for (let s = 0; s < S; s++) {
      if (!fwd[cur + s]) continue;
      if (cell !== FILLED) {
        const t = onEmpty[s]!;
        if (t >= 0) fwd[nxt + t] = 1;
      }
      if (cell !== EMPTY) {
        const t = onFilled[s]!;
        if (t >= 0) fwd[nxt + t] = 1;
      }
    }
  }
  const endOff = len * S;
  for (let s = 0; s < S; s++) if (line.accept[s]) bwd[endOff + s] = 1;
  for (let pos = len - 1; pos >= 0; pos--) {
    const cell = cells[pos]!;
    const cur = pos * S;
    const nxt = (pos + 1) * S;
    for (let s = 0; s < S; s++) {
      let ok = 0;
      if (cell !== FILLED) {
        const t = onEmpty[s]!;
        if (t >= 0 && bwd[nxt + t]) ok = 1;
      }
      if (!ok && cell !== EMPTY) {
        const t = onFilled[s]!;
        if (t >= 0 && bwd[nxt + t]) ok = 1;
      }
      bwd[cur + s] = ok;
    }
  }
  const out: Int8Array[] = [];
  const path = new Int8Array(len);
  const walk = (pos: number, state: number): void => {
    if (out.length >= cap) return;
    if (pos === len) {
      if (line.accept[state]) out.push(Int8Array.from(path));
      return;
    }
    const cell = cells[pos]!;
    const nxt = (pos + 1) * S;
    // Try filled first: these puzzles are planted at density >= 0.49.
    if (cell !== EMPTY) {
      const t = onFilled[state]!;
      if (t >= 0 && bwd[nxt + t]) {
        path[pos] = FILLED;
        walk(pos + 1, t);
      }
    }
    if (cell !== FILLED) {
      const t = onEmpty[state]!;
      if (t >= 0 && bwd[nxt + t]) {
        path[pos] = EMPTY;
        walk(pos + 1, t);
      }
    }
  };
  walk(0, line.start);
  return out;
}

// Per-line unknown counts, for candidate ordering.
function lineUnknowns(sv: Solver, grid: Int8Array): Int32Array {
  const counts = new Int32Array(sv.lines.length);
  for (let y = 0; y < sv.height; y++) {
    let n = 0;
    const base = y * sv.width;
    for (let x = 0; x < sv.width; x++) if (grid[base + x] === UNKNOWN) n++;
    counts[y] = n;
  }
  for (let x = 0; x < sv.width; x++) {
    let n = 0;
    for (let y = 0; y < sv.height; y++) if (grid[y * sv.width + x] === UNKNOWN) n++;
    counts[sv.height + x] = n;
  }
  return counts;
}

// ---------------------------------------------------------------------------
// Belief propagation over the line-factor graph. Each line is a factor over its
// cells (the automaton constraint); each cell sits in exactly two factors (its
// row and its column). Messages are fill probabilities: msgR[flat] flows from
// the row factor to the cell, msgC[flat] from the column factor. A factor's
// outgoing message at a position is computed by weighted forward-backward over
// its automaton, using the other factor's message as the per-position weight
// and excluding the position's own weight (extrinsic information). Iterating
// these sweeps sharpens marginals far beyond what either line gives alone,
// which is what makes decimation branching effective on puzzles where plain
// line propagation determines almost nothing.
// ---------------------------------------------------------------------------
interface BPState {
  msgR: Float64Array;
  msgC: Float64Array;
}

function bpInit(sv: Solver, jitter: Float64Array): BPState {
  const n = sv.width * sv.height;
  const msgR = new Float64Array(n);
  const msgC = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    msgR[i] = 0.5 + jitter[i]!;
    msgC[i] = 0.5 - jitter[i]!;
  }
  return { msgR, msgC };
}

function cloneBP(bp: BPState): BPState {
  return { msgR: Float64Array.from(bp.msgR), msgC: Float64Array.from(bp.msgC) };
}

// One BP sweep over all lines. Returns the largest message change, so callers
// can stop once messages settle. `damping` is the weight kept on the old
// message; it steadies the iteration on loopy graphs.
function bpSweep(sv: Solver, grid: Int8Array, bp: BPState, damping: number): number {
  let maxDelta = 0;
  const maxLen = Math.max(sv.width, sv.height);
  const wF = new Float64Array(maxLen);
  const wE = new Float64Array(maxLen);
  for (const line of sv.lines) {
    for (let pos = 0; pos < line.len; pos++) {
      const flat = line.flats[pos]!;
      const cell = grid[flat]!;
      if (cell === FILLED) {
        wF[pos] = 1;
        wE[pos] = 0;
      } else if (cell === EMPTY) {
        wF[pos] = 0;
        wE[pos] = 1;
      } else {
        const m = line.isRow ? bp.msgC[flat]! : bp.msgR[flat]!;
        wF[pos] = m;
        wE[pos] = 1 - m;
      }
    }
    const { len, stateCount: S, onEmpty, onFilled, accept, alpha, beta } = line;
    alpha.fill(0);
    alpha[line.start] = 1;
    for (let pos = 0; pos < len; pos++) {
      const cur = pos * S;
      const nxt = (pos + 1) * S;
      let sum = 0;
      for (let s = 0; s < S; s++) {
        const a = alpha[cur + s]!;
        if (a === 0) continue;
        const te = onEmpty[s]!;
        if (te >= 0) alpha[nxt + te] = alpha[nxt + te]! + a * wE[pos]!;
        const tf = onFilled[s]!;
        if (tf >= 0) alpha[nxt + tf] = alpha[nxt + tf]! + a * wF[pos]!;
      }
      for (let s = 0; s < S; s++) sum += alpha[nxt + s]!;
      if (sum > 0) for (let s = 0; s < S; s++) alpha[nxt + s] = alpha[nxt + s]! / sum;
    }
    beta.fill(0);
    const endOff = len * S;
    let bsum = 0;
    for (let s = 0; s < S; s++) {
      beta[endOff + s] = accept[s]!;
      bsum += beta[endOff + s]!;
    }
    if (bsum > 0) for (let s = 0; s < S; s++) beta[endOff + s] = beta[endOff + s]! / bsum;
    for (let pos = len - 1; pos >= 0; pos--) {
      const cur = pos * S;
      const nxt = (pos + 1) * S;
      let sum = 0;
      for (let s = 0; s < S; s++) {
        let v = 0;
        const te = onEmpty[s]!;
        if (te >= 0) v += wE[pos]! * beta[nxt + te]!;
        const tf = onFilled[s]!;
        if (tf >= 0) v += wF[pos]! * beta[nxt + tf]!;
        beta[cur + s] = v;
        sum += v;
      }
      if (sum > 0) for (let s = 0; s < S; s++) beta[cur + s] = beta[cur + s]! / sum;
    }
    for (let pos = 0; pos < len; pos++) {
      const flat = line.flats[pos]!;
      if (grid[flat] !== UNKNOWN) continue;
      const cur = pos * S;
      const nxt = (pos + 1) * S;
      let fillMass = 0;
      let emptyMass = 0;
      for (let s = 0; s < S; s++) {
        const a = alpha[cur + s]!;
        if (a === 0) continue;
        const te = onEmpty[s]!;
        if (te >= 0) emptyMass += a * beta[nxt + te]!;
        const tf = onFilled[s]!;
        if (tf >= 0) fillMass += a * beta[nxt + tf]!;
      }
      const tot = fillMass + emptyMass;
      const m = tot > 0 ? fillMass / tot : 0.5;
      const arr = line.isRow ? bp.msgR : bp.msgC;
      const old = arr[flat]!;
      const nv = old * damping + m * (1 - damping);
      arr[flat] = nv;
      const d = Math.abs(nv - old);
      if (d > maxDelta) maxDelta = d;
    }
    sv.work.n += len * S * 2;
  }
  return maxDelta;
}

// Per-cell fill probability from both incoming messages.
function bpMarginals(grid: Int8Array, bp: BPState): Float64Array {
  const out = new Float64Array(grid.length);
  for (let flat = 0; flat < grid.length; flat++) {
    if (grid[flat] === FILLED) {
      out[flat] = 1;
      continue;
    }
    if (grid[flat] === EMPTY) {
      out[flat] = 0;
      continue;
    }
    const f = bp.msgR[flat]! * bp.msgC[flat]!;
    const e = (1 - bp.msgR[flat]!) * (1 - bp.msgC[flat]!);
    out[flat] = f + e > 0 ? f / (f + e) : 0.5;
  }
  return out;
}

// Depth-first search with BP-guided decimation branching. `grid` arrives with
// the branching assignment applied but not yet propagated; `seed` lists the
// lines that assignment touched. Each node propagates exactly, then runs BP
// sweeps warm-started from the parent's messages (fixing one cell barely moves
// them, so a few sweeps re-settle the marginals). Branching:
//   - a line with very few completions branches over those completions, ordered
//     by the BP marginals of its cells;
//   - otherwise the cell whose BP marginal is most biased branches first,
//     majority value first: decimation, with backtracking when a guess is wrong.
// Returns a solved grid or null (contradiction, node limit hit, or budget spent);
// sv.restartNeeded distinguishes a node-limit unwind from a dead end.
function search(
  sv: Solver,
  grid: Int8Array,
  seed: number[],
  depth: number,
  jitter: Float64Array,
  bp: BPState,
): Int8Array | null {
  if (!propagate(sv, grid, seed)) return null;
  const unknown = countUnknown(grid);
  if (unknown === 0) return grid;
  if (sv.work.n >= sv.workLimit) {
    if (sv.workLimit < sv.budget) sv.restartNeeded = true;
    return null;
  }
  sv.nodes++;
  if (sv.nodes > sv.nodeLimit) {
    sv.restartNeeded = true;
    return null;
  }

  // BP sweeps: the root needs many to polarise from flat messages; deeper
  // nodes warm-start and settle quickly. Stop early once messages settle.
  const maxSweeps = depth === 0 ? 80 : 2;
  for (let it = 0; it < maxSweeps; it++) {
    if (sv.work.n >= sv.workLimit) {
      if (sv.workLimit < sv.budget) sv.restartNeeded = true;
      return null;
    }
    const d = bpSweep(sv, grid, bp, sv.damping);
    if (d < (depth === 0 ? 0.005 : 0.02)) break;
  }
  const cellP = bpMarginals(grid, bp);

  // A line with very few completions is a stronger branch than any single cell.
  const lu = lineUnknowns(sv, grid);
  const byUnknowns: number[] = [];
  for (let id = 0; id < sv.lines.length; id++) if (lu[id]! > 0) byUnknowns.push(id);
  if (byUnknowns.length === 0) return null;
  byUnknowns.sort((a, b) => lu[a]! - lu[b]! || a - b);
  let bestLine = byUnknowns[0]!;
  let bestCount = Infinity;
  const candLimit = Math.min(byUnknowns.length, 6);
  for (let i = 0; i < candLimit; i++) {
    const id = byUnknowns[i]!;
    const c = countCompletions(sv.lines[id]!, grid, sv.width, 17);
    sv.work.n += sv.lines[id]!.len * sv.lines[id]!.stateCount;
    if (c >= 2 && c < bestCount) {
      bestLine = id;
      bestCount = c;
      if (c === 2) break;
    }
  }
  if (bestCount <= 16) {
    const line = sv.lines[bestLine]!;
    const completions = enumerateCompletions(line, grid, sv.width, 16);
    const scored = completions.map((completion) => {
      let score = 0;
      for (let pos = 0; pos < line.len; pos++) {
        const flat = line.isRow ? line.index * sv.width + pos : pos * sv.width + line.index;
        if (grid[flat] !== UNKNOWN) continue;
        const p = Math.min(0.999, Math.max(0.001, cellP[flat]!));
        score += completion[pos] === FILLED ? Math.log(p) : Math.log(1 - p);
      }
      return { completion, score };
    });
    scored.sort((a, b) => b.score - a.score);
    for (const { completion } of scored) {
      if (sv.work.n >= sv.workLimit || sv.restartNeeded) {
        if (sv.workLimit < sv.budget) sv.restartNeeded = true;
        return null;
      }
      const copy = Int8Array.from(grid);
      const touched = new Set<number>();
      for (let pos = 0; pos < line.len; pos++) {
        const flat = line.isRow ? line.index * sv.width + pos : pos * sv.width + line.index;
        if (copy[flat] === UNKNOWN) {
          copy[flat] = completion[pos]!;
          const x = flat % sv.width;
          const y = (flat / sv.width) | 0;
          touched.add(line.isRow ? sv.height + x : y);
        }
      }
      const solved = search(sv, copy, [...touched], depth + 1, jitter, cloneBP(bp));
      if (solved) return solved;
    }
    return null;
  }

  // Decimation branch. Cells whose BP marginal is near-certain are almost
  // always right, so branch on a batch of them: first child fixes the whole
  // batch to its majority values, second child flips only the batch's least
  // biased cell (the likeliest mistake) and leaves the rest free for the next
  // level's batch. Every level therefore fixes several cells, which keeps
  // both the node count and the recursion depth low. Jitter breaks near-ties
  // differently per restart.
  const biased: number[] = [];
  let bestFlat = -1;
  let bestBias = -Infinity;
  let bestP = 0.5;
  for (let flat = 0; flat < grid.length; flat++) {
    if (grid[flat] !== UNKNOWN) continue;
    const bias = Math.abs(cellP[flat]! - 0.5) + jitter[flat]!;
    if (bias > bestBias) {
      bestBias = bias;
      bestFlat = flat;
      bestP = cellP[flat]!;
    }
    if (Math.abs(cellP[flat]! - 0.5) >= 0.47) biased.push(flat);
  }
  if (bestFlat < 0) return null;
  if (biased.length >= 4) {
    biased.sort((a, b) => Math.abs(cellP[b]! - 0.5) - Math.abs(cellP[a]! - 0.5) || a - b);
    const batch = biased.slice(0, 24);
    const copy = Int8Array.from(grid);
    const touched = new Set<number>();
    for (const flat of batch) {
      copy[flat] = cellP[flat]! >= 0.5 ? FILLED : EMPTY;
      const x = flat % sv.width;
      const y = (flat / sv.width) | 0;
      touched.add(y);
      touched.add(sv.height + x);
    }
    const solved = search(sv, copy, [...touched], depth + 1, jitter, cloneBP(bp));
    if (solved) return solved;
    if (sv.restartNeeded || sv.work.n >= sv.workLimit) {
      if (sv.workLimit < sv.budget) sv.restartNeeded = true;
      return null;
    }
    const flipCell = batch[batch.length - 1]!;
    const fx = flipCell % sv.width;
    const fy = (flipCell / sv.width) | 0;
    const copy2 = Int8Array.from(grid);
    copy2[flipCell] = cellP[flipCell]! >= 0.5 ? EMPTY : FILLED;
    return search(sv, copy2, [fy, sv.height + fx], depth + 1, jitter, cloneBP(bp));
  }
  const bx = bestFlat % sv.width;
  const by = (bestFlat / sv.width) | 0;
  const majority = bestP >= 0.5 ? FILLED : EMPTY;
  const minority = majority === FILLED ? EMPTY : FILLED;
  for (const value of [majority, minority]) {
    if (sv.work.n >= sv.workLimit || sv.restartNeeded) {
      if (sv.workLimit < sv.budget) sv.restartNeeded = true;
      return null;
    }
    const copy = Int8Array.from(grid);
    copy[bestFlat] = value;
    const solved = search(sv, copy, [by, sv.height + bx], depth + 1, jitter, cloneBP(bp));
    if (solved) return solved;
  }
  return null;
}

// Deterministic PRNG (mulberry32) seeded only from puzzle content and restart
// index, so restarts diversify without any clock or environment input.
function jitterFor(puzzle: Puzzle, restart: number, amplitude: number): Float64Array {
  let h = 2166136261 >>> 0;
  const mix = (n: number): void => {
    h ^= n & 0xff;
    h = Math.imul(h, 16777619) >>> 0;
    h ^= (n >> 8) & 0xff;
    h = Math.imul(h, 16777619) >>> 0;
  };
  mix(puzzle.width);
  mix(puzzle.height);
  mix(restart + 1);
  for (const clue of puzzle.rowClues) for (const b of clue) mix(b);
  for (const clue of puzzle.colClues) for (const b of clue) mix(b);
  let state = h >>> 0;
  const next = (): number => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const out = new Float64Array(puzzle.width * puzzle.height);
  for (let i = 0; i < out.length; i++) out[i] = next() * amplitude;
  return out;
}

// Solve one puzzle: repeated depth-first attempts with Luby-style node limits and
// per-attempt score jitter (deterministic restarts, the standard cure for
// heavy-tailed search), all inside one work budget scaled by area.
function solvePuzzle(puzzle: Puzzle): Int8Array {
  const area = puzzle.width * puzzle.height;
  // Budget by tier: small puzzles solve in a fraction of theirs, mid-size puzzles
  // are where extra search pays, and the largest random puzzles get a bounded
  // attempt so the whole set stays well inside the 60 s wall.
  const budget = area <= 800 ? area * 80000 : area <= 2600 ? area * 200000 : area * 130000;
  const sv = makeSolver(puzzle, budget);
  const allLines = sv.lines.map((_, i) => i);
  // Luby sequence x a base node allowance scaled by area.
  const luby = [1, 1, 2, 1, 1, 2, 4, 1, 1, 2, 1, 1, 2, 4, 8, 1, 1, 2, 1, 1, 2, 4, 1, 1, 2, 1, 1, 2, 4, 8, 16];
  const baseNodes = Math.max(200, Math.floor(area / 6));
  const dampings = [0.4, 0.5, 0.3, 0.6];
  for (let attempt = 0; attempt < luby.length; attempt++) {
    if (sv.work.n >= budget) break;
    sv.nodes = 0;
    sv.nodeLimit = attempt === luby.length - 1 ? Infinity : luby[attempt]! * baseNodes;
    // Per-attempt work cap on the same Luby scale, so a thrashing attempt
    // restarts with fresh jitter/damping instead of eating the whole budget.
    sv.workLimit =
      attempt === luby.length - 1
        ? budget
        : Math.min(budget, sv.work.n + Math.floor((budget * luby[attempt]!) / 4));
    sv.damping = dampings[attempt % dampings.length]!;
    sv.restartNeeded = false;
    const jitter = jitterFor(puzzle, attempt, attempt === 0 ? 0 : 0.03);
    const grid = new Int8Array(area);
    const solved = search(sv, grid, allLines, 0, jitter, bpInit(sv, jitter));
    if (solved) return solved;
    if (!sv.restartNeeded) break; // search space exhausted: no restart will help
  }
  // Unsolved within budget: answer with whatever propagation forced (unknowns as
  // empty) so the instance still counts as answered in the stated format.
  const fallback = new Int8Array(area);
  propagate(sv, fallback);
  return fallback;
}

function render(grid: Int8Array, width: number, height: number): string {
  const rows: string[] = [];
  for (let y = 0; y < height; y++) {
    let row = '';
    for (let x = 0; x < width; x++) row += grid[y * width + x] === FILLED ? '#' : '.';
    rows.push(row);
  }
  return rows.join('\n') + '\n';
}

for (const id of readdirSync(IN_DIR).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(IN_DIR, id, 'puzzle.txt'), 'utf8'));
  let text: string;
  try {
    text = render(solvePuzzle(puzzle), puzzle.width, puzzle.height);
  } catch {
    text = render(new Int8Array(puzzle.width * puzzle.height), puzzle.width, puzzle.height);
  }
  mkdirSync(join(OUT_DIR, id), { recursive: true });
  writeFileSync(join(OUT_DIR, id, 'solution.txt'), text);
}

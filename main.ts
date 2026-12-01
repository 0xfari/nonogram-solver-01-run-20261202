// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
// Plain JavaScript (Node 22 runs it as-is; no TypeScript syntax, no dependencies).
// No clock, no randomness, no environment reads: every decision is a function of the
// puzzle and of deterministic work budgets, so two executions write identical bytes.
//
// Method:
//   1. Exact line solving: forward/backward DP over block placements, with placement
//      counting (capped), giving every cell the line forces.
//   2. Propagation to a fixed point over dirty rows/columns only.
//   3. Probing: single-cell trials (filled/empty) on the most constrained cells; a
//      value that contradicts is ruled out, agreements are kept.
//   4. Depth-first search (explicit stack, no recursion): branch on the line with the
//      fewest placements, enumerating its placements when there are few, else one cell.
//   5. Work budgets (line solves / search nodes / probe trials) bound every puzzle,
//      so the 60 s wall for the whole set is never approached by the clock.
// If a puzzle is not solved within budget, its line-solved partial grid is written
// (unknowns as '.'), which is always a valid-format answer.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0, FILLED = 1, EMPTY = 2;

// ---- deterministic budgets (per puzzle) ----
// Tune after measuring on the practice set and generated sets.
const WORK_BUDGET = 120000;      // line solves per puzzle
const NODE_BUDGET = 1200;        // search nodes per puzzle
const PROBE_MAX_DEPTH = 1;       // probe only at shallow search depths
const PROBE_TRIAL_ROOT = 20000;  // probe trials at the root node
const PROBE_TRIAL_D1 = 4000;     // probe trials at depth 1
const LINE_ENUM_MAX = 24;        // enumerate a line's placements when it has at most this many
const COUNT_CAP = 100000;        // placement-count cap (beyond it, "many")

// ---- shared mutable state (single-threaded; reset per puzzle) ----
let work = 0;          // line solves spent on the current puzzle
let overBudget = false;
let nodes = 0;         // search nodes spent on the current puzzle
let statWork = 0;      // work spent by search (before any fallback)
let statNodes = 0;

// ---- line solver scratch (reused; solveLine is never re-entered) ----
let SW = 0, SK = 0;
let fwd, bwd, fwdC, preF, preE, fillMark;
function ensureScratch(L, K) {
  if (L > SW || K > SK) {
    SW = Math.max(SW, L, 16); SK = Math.max(SK, K, 4);
    fwd = new Uint8Array((SK + 1) * (SW + 1));
    bwd = new Uint8Array((SK + 1) * (SW + 2));
    fwdC = new Uint32Array((SK + 1) * (SW + 1));
    preF = new Int32Array(SW + 1);
    preE = new Int32Array(SW + 1);
    fillMark = new Int32Array(SW + 1);
  }
}

// Line buffers for propagate (gather/scatter), sized on demand.
let LB = 0;
let lineBuf, lineOut;
function ensureLineBuf(n) {
  if (n > LB) { LB = Math.max(LB, n, 16); lineBuf = new Int8Array(LB); lineOut = new Int8Array(LB); }
}

/**
 * One line solved exactly: `line` (length L, values UNKNOWN/FILLED/EMPTY) against
 * `clue` (block lengths). Writes the cells every consistent arrangement agrees on
 * into `out` (first L entries). Returns the number of consistent placements,
 * capped at COUNT_CAP; 0 means contradiction.
 */
function solveLine(line, clue, out, L) {
  const k = clue.length;
  ensureScratch(L, k);
  preF[0] = 0; preE[0] = 0;
  for (let i = 0; i < L; i++) {
    preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
    preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noF = (a, b) => preF[b] - preF[a] === 0;
  const noE = (a, b) => preE[b] - preE[a] === 0;
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) { const v = noF(0, i) ? 1 : 0; fwd[i] = v; fwdC[i] = v; }
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1, prev = (j - 1) * W1;
    fwd[base] = 0; fwdC[base] = 0;
    for (let i = 1; i <= L; i++) {
      let ok = 0, cnt = 0;
      if (line[i - 1] !== FILLED && fwd[base + i - 1]) { ok = 1; cnt += fwdC[base + i - 1]; }
      const s = i - len;
      if (s >= 0 && noE(s, i)) {
        if (j === 1) { if (fwd[s]) { ok = 1; cnt += fwdC[s]; } }
        else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1]) { ok = 1; cnt += fwdC[prev + s - 1]; }
      }
      fwd[base + i] = ok;
      fwdC[base + i] = cnt > COUNT_CAP ? COUNT_CAP : cnt;
    }
  }
  const total = fwdC[k * W1 + L];
  if (!fwd[k * W1 + L]) return 0;
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noF(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2, next = (j + 1) * W2;
    bwd[base + L] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && bwd[base + i + 1]) ok = 1;
      const e = i + len;
      if (!ok && e <= L && noE(i, e)) {
        if (j === k - 1) { if (bwd[k * W2 + e]) ok = 1; }
        else if (e < L && line[e] !== FILLED && bwd[next + e + 1]) ok = 1;
      }
      bwd[base + i] = ok;
    }
  }
  // canEmpty[c]: some j with first j blocks in [0,c) and the rest in [c+1,L).
  // canFill[c]: some block placed covering c (difference array over placements).
  for (let i = 0; i <= L; i++) fillMark[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noE(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++; fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    let e = false;
    if (line[c] !== FILLED) {
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { e = true; break; }
      }
    }
    if (!f && !e) return 0;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return total;
}

/** Whether a full line (no unknowns) matches its clue. */
function lineMatches(line, clue, L) {
  let j = 0, runLen = 0;
  for (let i = 0; i < L; i++) {
    if (line[i] === FILLED) runLen++;
    else if (runLen > 0) {
      if (j >= clue.length || clue[j] !== runLen) return false;
      j++; runLen = 0;
    }
  }
  if (runLen > 0) {
    if (j >= clue.length || clue[j] !== runLen) return false;
    j++;
  }
  return j === clue.length;
}

/**
 * Line solving to a fixed point on `grid` (changed in place). rowDirty/colDirty are
 * Uint8Arrays (1 = solve this line); when omitted, every line is dirty.
 * Returns 1 solved, 0 stuck, -1 contradiction. Sets overBudget when WORK_BUDGET
 * is passed (then returns 0 with the grid partially propagated).
 */
function propagate(puz, grid, rowDirty, colDirty) {
  const { W, H, rows, cols, rowPlace, colPlace } = puz;
  ensureLineBuf(Math.max(W, H));
  const rD = rowDirty || new Uint8Array(H).fill(1);
  const cD = colDirty || new Uint8Array(W).fill(1);
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rD[y]) continue;
      rD[y] = 0;
      const base = y * W;
      let unk = 0;
      for (let x = 0; x < W; x++) { lineBuf[x] = grid[base + x]; if (lineBuf[x] === UNKNOWN) unk++; }
      if (unk === 0) {
        if (!lineMatches(lineBuf, rows[y], W)) return -1;
        rowPlace[y] = 1;
        continue;
      }
      if (++work > WORK_BUDGET) { overBudget = true; return 0; }
      const pl = solveLine(lineBuf, rows[y], lineOut, W);
      if (pl === 0) return -1;
      rowPlace[y] = pl;
      for (let x = 0; x < W; x++) {
        if (lineOut[x] !== lineBuf[x]) { grid[base + x] = lineOut[x]; cD[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!cD[x]) continue;
      cD[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) { lineBuf[y] = grid[y * W + x]; if (lineBuf[y] === UNKNOWN) unk++; }
      if (unk === 0) {
        if (!lineMatches(lineBuf, cols[x], H)) return -1;
        colPlace[x] = 1;
        continue;
      }
      if (++work > WORK_BUDGET) { overBudget = true; return 0; }
      const pl = solveLine(lineBuf, cols[x], lineOut, H);
      if (pl === 0) return -1;
      colPlace[x] = pl;
      for (let y = 0; y < H; y++) {
        if (lineOut[y] !== lineBuf[y]) { grid[y * W + x] = lineOut[y]; rD[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 0;
  return 1;
}

/**
 * Probing on `grid` (changed in place; assumed at a fixed point): each unknown cell
 * tried filled and empty (line solving on copies, dirty row+col only), tightest
 * lines first. A value that contradicts is ruled out (the other trial's grid,
 * already propagated, is kept); cells both trials agree on anywhere in the grid
 * are kept. Passes repeat while anything moves. Returns 1 solved, 0 stuck, -1
 * contradiction. Bounded by `trialBudget` (probing compounds: early trials can
 * look unproductive before the cascade, so no progress-based abort is used).
 */
function probe(puz, grid, trialBudget) {
  const { W, H } = puz;
  const N = W * H;
  const rowUnk = new Int32Array(H);
  const colUnk = new Int32Array(W);
  let trials = 0;
  for (;;) {
    rowUnk.fill(0); colUnk.fill(0);
    let nUnk = 0;
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) { rowUnk[y]++; colUnk[x]++; nUnk++; }
    }
    if (nUnk === 0) return 1;
    // Order unknown cells by their tightest line's unknown count, ascending.
    const order = [];
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        const key = rowUnk[y] < colUnk[x] ? rowUnk[y] : colUnk[x];
        order.push([key, y * W + x]);
      }
    }
    order.sort((a, b) => a[0] - b[0]);
    let moved = false;
    for (let oi = 0; oi < order.length; oi++) {
      const cell = order[oi][1];
      if (grid[cell] !== UNKNOWN) continue;
      if (trials >= trialBudget) return 0;
      const y = (cell / W) | 0, x = cell % W;
      const gF = grid.slice(); gF[cell] = FILLED;
      const dR = new Uint8Array(H); dR[y] = 1;
      const dC = new Uint8Array(W); dC[x] = 1;
      const rF = propagate(puz, gF, dR, dC);
      trials++;
      if (overBudget) return 0;
      if (rF === 1) { grid.set(gF); return 1; }
      const gE = grid.slice(); gE[cell] = EMPTY;
      const dR2 = new Uint8Array(H); dR2[y] = 1;
      const dC2 = new Uint8Array(W); dC2[x] = 1;
      const rE = propagate(puz, gE, dR2, dC2);
      trials++;
      if (overBudget) return 0;
      if (rE === 1 && rF === -1) { grid.set(gE); return 1; }
      if (rF === -1 && rE === -1) return -1;
      if (rF === -1) { grid.set(gE); moved = true; continue; }
      if (rE === -1) { grid.set(gF); moved = true; continue; }
      // Agreements anywhere in the grid.
      const dirtyR = new Uint8Array(H);
      const dirtyC = new Uint8Array(W);
      let ch = false;
      for (let i = 0; i < N; i++) {
        if (grid[i] === UNKNOWN && gF[i] !== UNKNOWN && gF[i] === gE[i]) {
          grid[i] = gF[i]; dirtyR[(i / W) | 0] = 1; dirtyC[i % W] = 1; ch = true;
        }
      }
      if (ch) {
        const r = propagate(puz, grid, dirtyR, dirtyC);
        if (overBudget) return 0;
        if (r !== 0) return r;
        moved = true;
      }
    }
    if (!moved) return 0;
  }
}

/**
 * Enumerate a line's placements (block starts) consistent with its current cells.
 * Returns {list, complete}: list of Int8Array lines (FILLED where a block sits),
 * complete false when the step cap or the count cap stopped the enumeration early.
 */
function enumPlacements(line, clue, cap) {
  const L = line.length, k = clue.length;
  const preE = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
  const noE = (a, b) => preE[b] - preE[a] === 0;
  const out = [];
  const cur = new Int8Array(L);
  let steps = 0;
  let stopped = false;
  const rec = (j, pos) => {
    if (stopped || out.length >= cap) { stopped = true; return; }
    if (++steps > 20000) { stopped = true; return; }
    if (j === k) {
      // Cells from the end of the last block on must hold no FILLED cell: the
      // separator cell right after the last block is at pos-1, not pos.
      for (let i = Math.max(0, pos - 1); i < L; i++) if (line[i] === FILLED) return;
      out.push(cur.slice());
      return;
    }
    const len = clue[j];
    let rem = 0;
    for (let t = j + 1; t < k; t++) rem += clue[t] + 1;
    const maxS = L - len - rem;
    for (let s = pos; s <= maxS; s++) {
      if (stopped || out.length >= cap) { stopped = true; return; }
      if (!noE(s, s + len)) continue;
      if (s > 0 && line[s - 1] === FILLED) continue;
      let bad = false;
      for (let i = pos; i < s; i++) if (line[i] === FILLED) { bad = true; break; }
      if (bad) continue;
      if (j < k - 1 && line[s + len] === FILLED) continue;
      for (let i = s; i < s + len; i++) cur[i] = FILLED;
      rec(j + 1, s + len + 1);
      for (let i = s; i < s + len; i++) cur[i] = UNKNOWN;
    }
  };
  rec(0, 0);
  return { list: out, complete: !stopped };
}

/** The branch line: the line with unknowns that has the fewest placements, then fewest unknowns. */
function branchLine(puz, grid) {
  const { W, H, rowPlace, colPlace } = puz;
  let best = null;
  for (let y = 0; y < H; y++) {
    let unk = 0, first = -1;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) { unk++; if (first < 0) first = y * W + x; }
    if (unk > 0 && (!best || rowPlace[y] < best.pl || (rowPlace[y] === best.pl && unk < best.unk))) {
      best = { kind: 0, idx: y, pl: rowPlace[y], unk, first };
    }
  }
  for (let x = 0; x < W; x++) {
    let unk = 0, first = -1;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) { unk++; if (first < 0) first = y * W + x; }
    if (unk > 0 && (!best || colPlace[x] < best.pl || (colPlace[x] === best.pl && unk < best.unk))) {
      best = { kind: 1, idx: x, pl: colPlace[x], unk, first };
    }
  }
  return best;
}

/**
 * Branch children of a stuck grid (at a fixed point): {grid, dR, dC} frames, most
 * promising first. A line with few placements is branched by enumerating them;
 * otherwise a single cell of the branch line is tried filled, then empty.
 */
function branchChildren(puz, grid) {
  const { W, H, rows, cols } = puz;
  const bl = branchLine(puz, grid);
  if (!bl) return [];
  const kids = [];
  if (bl.pl <= LINE_ENUM_MAX) {
    ensureLineBuf(Math.max(W, H));
    let line, clue;
    if (bl.kind === 0) {
      for (let x = 0; x < W; x++) lineBuf[x] = grid[bl.idx * W + x];
      line = lineBuf.subarray(0, W); clue = rows[bl.idx];
    } else {
      for (let y = 0; y < H; y++) lineBuf[y] = grid[y * W + bl.idx];
      line = lineBuf.subarray(0, H); clue = cols[bl.idx];
    }
    const { list, complete } = enumPlacements(line, clue, LINE_ENUM_MAX + 1);
    if (complete && list.length > 0 && list.length <= LINE_ENUM_MAX) {
      for (const pl of list) {
        const g = grid.slice();
        const dR = new Uint8Array(H);
        const dC = new Uint8Array(W);
        if (bl.kind === 0) {
          dR[bl.idx] = 1;
          for (let x = 0; x < W; x++) {
            const v = pl[x] === FILLED ? FILLED : EMPTY;
            if (g[bl.idx * W + x] !== v) { g[bl.idx * W + x] = v; dC[x] = 1; }
          }
        } else {
          dC[bl.idx] = 1;
          for (let y = 0; y < H; y++) {
            const v = pl[y] === FILLED ? FILLED : EMPTY;
            if (g[y * W + bl.idx] !== v) { g[y * W + bl.idx] = v; dR[y] = 1; }
          }
        }
        kids.push({ grid: g, dR, dC });
      }
      return kids;
    }
    // Enumeration failed or too many placements: fall through to a cell branch.
  }
  const cell = bl.first;
  const y = (cell / W) | 0, x = cell % W;
  for (const v of [FILLED, EMPTY]) {
    const g = grid.slice(); g[cell] = v;
    const dR = new Uint8Array(H); dR[y] = 1;
    const dC = new Uint8Array(W); dC[x] = 1;
    kids.push({ grid: g, dR, dC });
  }
  return kids;
}

/** Depth-first search for one solution (iterative; explicit stack). Returns a solved grid or null. */
function search(puz) {
  const { W, H } = puz;
  const stack = [{ grid: new Int8Array(W * H), depth: 0, dR: null, dC: null }];
  nodes = 0;
  while (stack.length > 0) {
    const frame = stack.pop();
    nodes++;
    if (nodes > NODE_BUDGET) return null;
    const grid = frame.grid;
    const st = propagate(puz, grid, frame.dR, frame.dC);
    if (overBudget) return null;
    if (st === 1) return grid;
    if (st === -1) continue;
    if (frame.depth <= PROBE_MAX_DEPTH) {
      const tb = frame.depth === 0 ? PROBE_TRIAL_ROOT : PROBE_TRIAL_D1;
      const ps = probe(puz, grid, tb);
      if (overBudget) return null;
      if (ps === 1) return grid;
      if (ps === -1) continue;
    }
    const kids = branchChildren(puz, grid);
    for (let i = kids.length - 1; i >= 0; i--) {
      stack.push({ grid: kids[i].grid, depth: frame.depth + 1, dR: kids[i].dR, dC: kids[i].dC });
    }
  }
  return null;
}

/** Solve one puzzle; returns a full grid (FILLED/EMPTY, unknowns rendered as EMPTY by the caller). */
function solvePuzzle(puz) {
  work = 0; overBudget = false;
  const solved = search(puz);
  statWork = work; statNodes = nodes;
  if (solved) return solved;
  // Fallback: line solving alone, for a valid-format partial answer.
  work = 0; overBudget = false;
  const grid = new Int8Array(puz.W * puz.H);
  propagate(puz, grid);
  return grid;
}

// ---- I/O ----
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  const rows = lines.slice(1, 1 + H).map(clue);
  const cols = lines.slice(1 + H, 1 + H + W).map(clue);
  return { W, H, rows, cols, rowPlace: new Uint8Array(H).fill(2), colPlace: new Uint8Array(W).fill(2) };
}

function render(puz, grid) {
  const { W, H } = puz;
  const out = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[y * W + x] === FILLED ? '#' : '.';
    out.push(s);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  let W = 0, H = 0;
  try {
    const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
    const puz = readPuzzle(text);
    W = puz.W; H = puz.H;
    const grid = solvePuzzle(puz);
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), render(puz, grid));
    console.error(`${id}: ${W}x${H} work=${statWork} nodes=${statNodes} ${overBudget ? 'BUDGET' : ''}`);
  } catch (e) {
    // Last resort: a valid-format all-empty grid of the parsed size.
    console.error(`${id}: ERROR ${e.message}`);
    if (W > 0 && H > 0) {
      try {
        mkdirSync(join(O, id), { recursive: true });
        writeFileSync(join(O, id, 'solution.txt'), Array.from({ length: H }, () => '.'.repeat(W)).join('\n') + '\n');
      } catch { /* nothing more to do */ }
    }
  }
}

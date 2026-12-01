// Nonogram solver: exact line deduction by automaton DP, queue-driven
// constraint propagation, then depth-first search that branches on the most
// constrained line (over its placements when there are few, else over one
// cell). All budgets are counted in search nodes, never in wall-clock time,
// so two runs on the same set produce byte-identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = -1;

// ---------------------------------------------------------------------------
// Line automaton
//
// A line of length n with blocks b[0..m-1] is scanned cell by cell. The
// scanner state is (k, r): k blocks are fully placed and the scanner is
// either between blocks (r = 0) or inside block k with r cells of it placed
// (1 <= r <= b[k]). From each state there is at most one filled step and one
// empty step, so the placements consistent with the known cells form a
// regular language: a forward/backward reachability pass over positions
// decides, for every cell, whether it can be filled, can be empty, both, or
// neither (a contradiction), and can also count or enumerate placements.
// ---------------------------------------------------------------------------

function buildLine(n, blocks) {
  const m = blocks.length;
  // Compact state ids: state (k, r) gets id offsets[k] + r, where offsets
  // pack only the r values that can occur (0..blocks[k] for block k, plus the
  // single terminal state). The state count is about sum(blocks) + m + 1,
  // far below (m + 1) * (maxBlock + 1) when one block is long.
  const offsets = new Int32Array(m + 1);
  for (let k = 0; k < m; k++) offsets[k + 1] = offsets[k] + blocks[k] + 1;
  const stateCount = offsets[m] + 1;
  const id = (k, r) => offsets[k] + r;
  const fillNext = new Int32Array(stateCount).fill(-1);
  const emptyNext = new Int32Array(stateCount).fill(-1);
  const accept = new Uint8Array(stateCount);
  for (let k = 0; k <= m; k++) {
    const rMax = k < m ? blocks[k] : 0;
    for (let r = 0; r <= rMax; r++) {
      const s = id(k, r);
      if (k < m && r < blocks[k]) fillNext[s] = id(k, r + 1);
      if (r === 0) emptyNext[s] = id(k, 0);
      else if (r === blocks[k]) emptyNext[s] = id(k + 1, 0);
      if ((r === 0 && k === m) || (r > 0 && k === m - 1 && r === blocks[k])) accept[s] = 1;
    }
  }
  let blockSum = 0;
  for (const b of blocks) blockSum += b;
  const slack = m === 0 ? n : n - (blockSum + m - 1);
  return {
    n, blocks, m, slack, stateCount, start: id(0, 0), fillNext, emptyNext, accept,
    fwd: new Uint8Array((n + 1) * stateCount),
    bwd: new Uint8Array((n + 1) * stateCount),
    counts: new Float64Array(stateCount),
    countsNext: new Float64Array(stateCount),
  };
}

// Fill line.fwd / line.bwd with the states reachable at each position from
// the left / from an accepting end. Returns false when no placement fits.
function computeMasks(line, cells) {
  const { n, stateCount, start, fillNext, emptyNext, accept, fwd, bwd } = line;
  fwd.fill(0);
  fwd[start] = 1;
  for (let i = 0; i < n; i++) {
    const cur = i * stateCount;
    const nxt = cur + stateCount;
    const v = cells[i];
    let any = 0;
    for (let s = 0; s < stateCount; s++) {
      if (!fwd[cur + s]) continue;
      if (v !== EMPTY) {
        const t = fillNext[s];
        if (t >= 0) { fwd[nxt + t] = 1; any = 1; }
      }
      if (v !== FILLED) {
        const t = emptyNext[s];
        if (t >= 0) { fwd[nxt + t] = 1; any = 1; }
      }
    }
    if (!any) return false;
  }
  const last = n * stateCount;
  let ok = 0;
  for (let s = 0; s < stateCount; s++) if (fwd[last + s] && accept[s]) { ok = 1; break; }
  if (!ok) return false;
  bwd.fill(0);
  for (let s = 0; s < stateCount; s++) if (accept[s]) bwd[last + s] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const cur = i * stateCount;
    const nxt = cur + stateCount;
    const v = cells[i];
    for (let s = 0; s < stateCount; s++) {
      if (v !== EMPTY) {
        const t = fillNext[s];
        if (t >= 0 && bwd[nxt + t]) { bwd[cur + s] = 1; continue; }
      }
      if (v !== FILLED) {
        const t = emptyNext[s];
        if (t >= 0 && bwd[nxt + t]) bwd[cur + s] = 1;
      }
    }
  }
  return true;
}

// Deduce one line: write every cell that has the same value in all fitting
// placements back into cells, record the changed positions in changedPos and
// return how many there are, or -1 on contradiction.
function deduceLine(line, cells, changedPos) {
  if (!computeMasks(line, cells)) return -1;
  const { n, stateCount, fillNext, emptyNext, fwd, bwd } = line;
  let changed = 0;
  for (let i = 0; i < n; i++) {
    if (cells[i] !== UNKNOWN) continue;
    const cur = i * stateCount;
    const nxt = cur + stateCount;
    let canFill = 0;
    let canEmpty = 0;
    for (let s = 0; s < stateCount; s++) {
      if (!fwd[cur + s] || !bwd[cur + s]) continue;
      if (!canFill) {
        const t = fillNext[s];
        if (t >= 0 && bwd[nxt + t]) canFill = 1;
      }
      if (!canEmpty) {
        const t = emptyNext[s];
        if (t >= 0 && bwd[nxt + t]) canEmpty = 1;
      }
      if (canFill && canEmpty) break;
    }
    if (!canFill && !canEmpty) return -1;
    if (canFill && !canEmpty) { cells[i] = FILLED; changedPos[changed++] = i; }
    else if (canEmpty && !canFill) { cells[i] = EMPTY; changedPos[changed++] = i; }
  }
  return changed;
}

// Count the placements of a line consistent with cells, capped at cap.
function countLine(line, cells, cap) {
  const { n, stateCount, start, fillNext, emptyNext, accept, counts, countsNext } = line;
  let cur = counts;
  let nxt = countsNext;
  cur.fill(0);
  cur[start] = 1;
  for (let i = 0; i < n; i++) {
    nxt.fill(0);
    const v = cells[i];
    for (let s = 0; s < stateCount; s++) {
      const c = cur[s];
      if (c === 0) continue;
      if (v !== EMPTY) {
        const t = fillNext[s];
        if (t >= 0) { nxt[t] += c; if (nxt[t] > cap) nxt[t] = cap; }
      }
      if (v !== FILLED) {
        const t = emptyNext[s];
        if (t >= 0) { nxt[t] += c; if (nxt[t] > cap) nxt[t] = cap; }
      }
    }
    const swap = cur; cur = nxt; nxt = swap;
  }
  let total = 0;
  for (let s = 0; s < stateCount; s++) if (accept[s]) {
    total += cur[s];
    if (total > cap) return cap;
  }
  return total;
}

// Enumerate up to limit placements of a line consistent with cells, in a
// fixed order (filled step before empty step at every cell).
function enumerateLine(line, cells, limit) {
  if (!computeMasks(line, cells)) return [];
  const { n, stateCount, start, fillNext, emptyNext, accept, bwd } = line;
  const out = [];
  const acc = new Int8Array(n);
  const walk = (i, s) => {
    if (out.length >= limit) return;
    if (i === n) {
      if (accept[s]) out.push(Int8Array.from(acc));
      return;
    }
    const nxt = (i + 1) * stateCount;
    const v = cells[i];
    if (v !== EMPTY) {
      const t = fillNext[s];
      if (t >= 0 && bwd[nxt + t]) {
        acc[i] = FILLED;
        walk(i + 1, t);
        if (out.length >= limit) return;
      }
    }
    if (v !== FILLED) {
      const t = emptyNext[s];
      if (t >= 0 && bwd[nxt + t]) {
        acc[i] = EMPTY;
        walk(i + 1, t);
      }
    }
  };
  walk(0, start);
  return out;
}

// ---------------------------------------------------------------------------
// Puzzle propagation
// ---------------------------------------------------------------------------

function makePuzzle(width, height, rowClues, colClues) {
  const rowLines = rowClues.map((c) => buildLine(width, c));
  const colLines = colClues.map((c) => buildLine(height, c));
  const allRows = Array.from({ length: height }, (_, i) => i);
  const allCols = Array.from({ length: width }, (_, i) => i);
  // Work charge per branching node, by area: a node on a big puzzle costs
  // proportionally more propagation than one on a small puzzle.
  const area = width * height;
  const nodeCharge = area <= 1000 ? 1 : area <= 2500 ? 2 : 3;
  const maxLen = Math.max(width, height);
  // Scratch for propagate, reused across calls: propagate never nests (the
  // search lets each call run to its fixpoint before recursing), so sharing
  // the buffers between calls is safe.
  const scratch = {
    buf: new Int8Array(maxLen),
    changedPos: new Int32Array(maxLen),
    rowQ: [],
    colQ: [],
    inRow: new Uint8Array(height),
    inCol: new Uint8Array(width),
  };
  return { width, height, rowLines, colLines, allRows, allCols, scratch, nodeCharge };
}

// Propagate from the seeded dirty lines to a fixpoint. Returns 'solved',
// 'stuck' or 'contradiction'. work.count charges one unit per deduction.
function propagate(puzzle, grid, work, seedRows, seedCols) {
  const { width, height, rowLines, colLines } = puzzle;
  const { buf, changedPos, rowQ, colQ, inRow, inCol } = puzzle.scratch;
  rowQ.length = 0;
  colQ.length = 0;
  inRow.fill(0);
  inCol.fill(0);
  for (const r of seedRows) if (!inRow[r]) { inRow[r] = 1; rowQ.push(r); }
  for (const c of seedCols) if (!inCol[c]) { inCol[c] = 1; colQ.push(c); }
  while (rowQ.length > 0 || colQ.length > 0) {
    while (rowQ.length > 0) {
      const r = rowQ.pop();
      inRow[r] = 0;
      for (let c = 0; c < width; c++) buf[c] = grid[r * width + c];
      work.count++;
      const changed = deduceLine(rowLines[r], buf, changedPos);
      if (changed < 0) return 'contradiction';
      for (let j = 0; j < changed; j++) {
        const c = changedPos[j];
        grid[r * width + c] = buf[c];
        if (!inCol[c]) { inCol[c] = 1; colQ.push(c); }
      }
    }
    while (colQ.length > 0) {
      const c = colQ.pop();
      inCol[c] = 0;
      for (let r = 0; r < height; r++) buf[r] = grid[r * width + c];
      work.count++;
      const changed = deduceLine(colLines[c], buf, changedPos);
      if (changed < 0) return 'contradiction';
      for (let j = 0; j < changed; j++) {
        const r = changedPos[j];
        grid[r * width + c] = buf[r];
        if (!inRow[r]) { inRow[r] = 1; rowQ.push(r); }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return 'solved';
}

// ---------------------------------------------------------------------------
// Search
// ---------------------------------------------------------------------------

const COUNT_CAP = 256;
const PLACEMENT_BRANCH_LIMIT = 48;

function readLineCells(puzzle, grid, isRow, index, buf) {
  if (isRow) {
    for (let c = 0; c < puzzle.width; c++) buf[c] = grid[index * puzzle.width + c];
    return puzzle.width;
  }
  for (let r = 0; r < puzzle.height; r++) buf[r] = grid[r * puzzle.width + index];
  return puzzle.height;
}

// Pick the line to branch on: the one with the least slack (free cells beyond
// the blocks and their mandatory gaps) among lines with unknown cells, ties
// broken by fewer unknowns. Slack is a static property of the clue, so this
// scan costs no placement counting; the chosen line is counted exactly once.
// opts.colFirst scans columns before rows (a portfolio variant).
function pickBranchLine(puzzle, grid, opts) {
  const { width, height, rowLines, colLines } = puzzle;
  const buf = new Int8Array(Math.max(width, height));
  let best = null;
  let bestScore = Infinity;
  const scan = (isRow) => {
    const lines = isRow ? rowLines : colLines;
    const outer = isRow ? height : width;
    const inner = isRow ? width : height;
    for (let i = 0; i < outer; i++) {
      let u = 0;
      for (let j = 0; j < inner; j++) {
        const v = isRow ? grid[i * width + j] : grid[j * width + i];
        if (v === UNKNOWN) u++;
      }
      if (u === 0) continue;
      const score = lines[i].slack * 4096 + u;
      if (score < bestScore) {
        bestScore = score;
        best = { isRow, index: i };
      }
    }
  };
  if (opts && opts.colFirst) { scan(false); scan(true); } else { scan(true); scan(false); }
  if (!best) return null;
  const len = readLineCells(puzzle, grid, best.isRow, best.index, buf);
  best.cells = Int8Array.from(buf.subarray(0, len));
  const lineObj = best.isRow ? rowLines[best.index] : colLines[best.index];
  best.count = countLine(lineObj, best.cells, COUNT_CAP);
  return best;
}

// Pick the line to branch on by exact placement counts: lines are counted
// fewest-unknowns first and the count cap tightens as better lines appear.
// Used by the probing search, which can afford the counting.
function pickCountedLine(puzzle, grid) {
  const { width, height, rowLines, colLines } = puzzle;
  const buf = new Int8Array(Math.max(width, height));
  const entries = [];
  for (let r = 0; r < height; r++) {
    let u = 0;
    for (let c = 0; c < width; c++) if (grid[r * width + c] === UNKNOWN) u++;
    if (u > 0) entries.push({ isRow: true, index: r, unknowns: u });
  }
  for (let c = 0; c < width; c++) {
    let u = 0;
    for (let r = 0; r < height; r++) if (grid[r * width + c] === UNKNOWN) u++;
    if (u > 0) entries.push({ isRow: false, index: c, unknowns: u });
  }
  entries.sort((a, b) => (a.unknowns - b.unknowns) || ((a.isRow ? 0 : 1) - (b.isRow ? 0 : 1)) || (a.index - b.index));
  let best = null;
  let bestCount = Infinity;
  let cap = COUNT_CAP;
  for (const e of entries.slice(0, 24)) {
    const len = readLineCells(puzzle, grid, e.isRow, e.index, buf);
    const lineObj = e.isRow ? rowLines[e.index] : colLines[e.index];
    const cnt = countLine(lineObj, buf, cap);
    if (cnt >= 2 && cnt < bestCount) {
      bestCount = cnt;
      cap = Math.min(cap, cnt);
      best = { isRow: e.isRow, index: e.index, cells: Int8Array.from(buf.subarray(0, len)), count: cnt };
      if (cnt === 2) break;
    }
  }
  return best;
}

function countDecided(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] !== UNKNOWN) n++;
  return n;
}

const MAX_CANDIDATES = 6;

// Probing evaluation at a propagated grid: probe a few candidate cells of
// the most constrained line (both values, with propagation) and either find
// a forced value or pick the cell whose assignment decides the most cells.
function evaluateProbe(puzzle, grid) {
  const branch = pickCountedLine(puzzle, grid);
  if (!branch) return null;
  if (branch.count <= PLACEMENT_BRANCH_LIMIT) return { type: 'placements', branch };
  const cells = branch.cells;
  const positions = [];
  for (let i = 0; i < cells.length; i++) if (cells[i] === UNKNOWN) {
    let dist = Infinity;
    for (let j = 0; j < cells.length; j++) if (cells[j] !== UNKNOWN) {
      const d = Math.abs(j - i);
      if (d < dist) dist = d;
    }
    positions.push({ pos: i, dist });
  }
  positions.sort((a, b) => (a.dist - b.dist) || (a.pos - b.pos));
  const decidedBefore = countDecided(grid);
  let best = null;
  for (const { pos } of positions.slice(0, MAX_CANDIDATES)) {
    const r = branch.isRow ? branch.index : pos;
    const c = branch.isRow ? pos : branch.index;
    const index = r * puzzle.width + c;
    const gains = {};
    let contraFill = false;
    let contraEmpty = false;
    for (const value of [FILLED, EMPTY]) {
      const trial = Int8Array.from(grid);
      trial[index] = value;
      const work = { count: 0 };
      const st = propagate(puzzle, trial, work, [r], [c]);
      if (st === 'contradiction') {
        if (value === FILLED) contraFill = true; else contraEmpty = true;
      } else {
        gains[value] = countDecided(trial) - decidedBefore;
      }
    }
    if (contraFill && contraEmpty) return { type: 'dead' };
    if (contraFill) return { type: 'forced', index, value: EMPTY };
    if (contraEmpty) return { type: 'forced', index, value: FILLED };
    const total = gains[FILLED] + gains[EMPTY];
    if (!best || total > best.total) {
      best = {
        type: 'branch', index, r, c, total,
        order: gains[FILLED] >= gains[EMPTY] ? [FILLED, EMPTY] : [EMPTY, FILLED],
      };
    }
  }
  return best;
}

// Branch over every placement of a line with few placements. Returns the
// solved grid or null.
function branchPlacements(puzzle, grid, budget, branch, opts) {
  const lineObj = branch.isRow ? puzzle.rowLines[branch.index] : puzzle.colLines[branch.index];
  const placements = enumerateLine(lineObj, branch.cells, PLACEMENT_BRANCH_LIMIT);
  for (const placement of placements) {
    const child = Int8Array.from(grid);
    if (branch.isRow) {
      const base = branch.index * puzzle.width;
      for (let c = 0; c < puzzle.width; c++) child[base + c] = placement[c];
      const solved = search(puzzle, child, budget, [branch.index], puzzle.allCols, opts);
      if (solved) return solved;
    } else {
      for (let r = 0; r < puzzle.height; r++) child[r * puzzle.width + branch.index] = placement[r];
      const solved = search(puzzle, child, budget, puzzle.allRows, [branch.index], opts);
      if (solved) return solved;
    }
    if (budget.nodes <= 0) return null;
  }
  return null;
}

// Probing search: like the plain search, but each node first probes
// candidate cells; forced values are applied without branching.
function searchProbe(puzzle, grid, budget, seedRows, seedCols) {
  const work = { count: 0 };
  let status = propagate(puzzle, grid, work, seedRows, seedCols);
  if (status === 'contradiction') return null;
  if (status === 'solved') return grid;
  while (true) {
    if (budget.nodes <= 0) return null;
    const ev = evaluateProbe(puzzle, grid);
    if (!ev || ev.type === 'dead') return null;
    if (ev.type === 'forced') {
      grid[ev.index] = ev.value;
      const r = Math.floor(ev.index / puzzle.width);
      const c = ev.index % puzzle.width;
      const w2 = { count: 0 };
      status = propagate(puzzle, grid, w2, [r], [c]);
      if (status === 'contradiction') return null;
      if (status === 'solved') return grid;
      continue;
    }
    budget.nodes -= puzzle.nodeCharge * 4;
    if (ev.type === 'placements') {
      return branchPlacements(puzzle, grid, budget, ev.branch, { probe: true });
    }
    for (const value of ev.order) {
      const child = Int8Array.from(grid);
      child[ev.index] = value;
      const solved = searchProbe(puzzle, child, budget, [ev.r], [ev.c]);
      if (solved) return solved;
      if (budget.nodes <= 0) return null;
    }
    return null;
  }
}

// Depth-first search. budget.nodes bounds the branching nodes; exhaustion
// returns null exactly as a dead end does, so the outcome depends only on
// the counted budget, never on the clock. opts selects the portfolio
// variant: {probe} for the probing search, {colFirst, reverse} for the
// plain search with flipped preferences.
function search(puzzle, grid, budget, seedRows, seedCols, opts) {
  if (opts && opts.probe) return searchProbe(puzzle, grid, budget, seedRows, seedCols);
  const work = { count: 0 };
  const status = propagate(puzzle, grid, work, seedRows, seedCols);
  if (status === 'contradiction') return null;
  if (status === 'solved') return grid;
  if (budget.nodes <= 0) return null;
  budget.nodes -= puzzle.nodeCharge;
  const branch = pickBranchLine(puzzle, grid, opts);
  if (!branch) return null;
  if (branch.count <= PLACEMENT_BRANCH_LIMIT) {
    return branchPlacements(puzzle, grid, budget, branch, opts);
  }
  // Branch on the unknown cell of the chosen line that touches the most
  // already-decided cells: growing a decided region makes wrong guesses
  // contradict early instead of deep in the tree. The variant with
  // opts.reverse scans positions backwards and tries the minority value
  // first, which walks a different tree. The value tried first is
  // otherwise the one more of the line's placements use.
  let pos = -1;
  let posScore = -1;
  const n = branch.cells.length;
  for (let t = 0; t < n; t++) {
    const i = opts && opts.reverse ? n - 1 - t : t;
    if (branch.cells[i] !== UNKNOWN) continue;
    const r = branch.isRow ? branch.index : i;
    const c = branch.isRow ? i : branch.index;
    let score = 0;
    if (r > 0 && grid[(r - 1) * puzzle.width + c] !== UNKNOWN) score++;
    if (r + 1 < puzzle.height && grid[(r + 1) * puzzle.width + c] !== UNKNOWN) score++;
    if (c > 0 && grid[r * puzzle.width + c - 1] !== UNKNOWN) score++;
    if (c + 1 < puzzle.width && grid[r * puzzle.width + c + 1] !== UNKNOWN) score++;
    if (score > posScore) { posScore = score; pos = i; }
  }
  const lineObj = branch.isRow ? puzzle.rowLines[branch.index] : puzzle.colLines[branch.index];
  const withFill = Int8Array.from(branch.cells); withFill[pos] = FILLED;
  const withEmpty = Int8Array.from(branch.cells); withEmpty[pos] = EMPTY;
  const fillCount = countLine(lineObj, withFill, COUNT_CAP);
  const emptyCount = countLine(lineObj, withEmpty, COUNT_CAP);
  let order = fillCount >= emptyCount ? [FILLED, EMPTY] : [EMPTY, FILLED];
  if (opts && opts.reverse) order = [order[1], order[0]];
  const r = branch.isRow ? branch.index : pos;
  const c = branch.isRow ? pos : branch.index;
  for (const value of order) {
    if ((value === FILLED && fillCount === 0) || (value === EMPTY && emptyCount === 0)) continue;
    const child = Int8Array.from(grid);
    child[r * puzzle.width + c] = value;
    const solved = search(puzzle, child, budget, [r], [c], opts);
    if (solved) return solved;
    if (budget.nodes <= 0) return null;
  }
  return null;
}

// Total charged work the whole set may spend, shared by every puzzle so a
// few hard puzzles cannot starve the rest or blow the set's time budget.
const SET_WORK_POOL = 6000;
const PER_PUZZLE_CAP = 1800;

function solvePuzzle(puzzle, pool) {
  const size = puzzle.width * puzzle.height;
  // A small portfolio of deterministic searches, tried in a fixed order:
  // plain DFS, probing DFS, then plain DFS with flipped preferences.
  // Random puzzles have heavy-tailed runtimes, so a fresh tree often
  // succeeds where the first one stalled. Each attempt draws charged work
  // units from the set's shared pool (a plain node costs nodeCharge units,
  // a probing node four times that).
  const attempts = [
    { opts: { probe: true }, units: 650 },
    { opts: {}, units: 550 },
    { opts: { colFirst: true, reverse: true }, units: 600 },
  ];
  let spent = 0;
  for (const attempt of attempts) {
    const allowance = Math.min(attempt.units, PER_PUZZLE_CAP - spent, pool.left);
    if (allowance <= 0) break;
    const budget = { nodes: allowance };
    const solved = search(puzzle, new Int8Array(size), budget, puzzle.allRows, puzzle.allCols, attempt.opts);
    const used = allowance - Math.max(0, budget.nodes);
    spent += used;
    pool.left -= used;
    if (solved) return solved;
  }
  // Every attempt exhausted: answer with the grid that plain propagation
  // reaches, unknowns left empty, so the instance is still answered in the
  // stated format.
  const grid = new Int8Array(size);
  const work = { count: 0 };
  propagate(puzzle, grid, work, puzzle.allRows, puzzle.allCols);
  for (let i = 0; i < size; i++) if (grid[i] === UNKNOWN) grid[i] = EMPTY;
  return grid;
}

// ---------------------------------------------------------------------------
// Input / output
// ---------------------------------------------------------------------------

function parsePuzzle(text) {
  const lines = text.split('\n').map((s) => s.trim()).filter((s) => s.length > 0);
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (s) => (s === '0' ? [] : s.split(' ').map(Number));
  const rowClues = [];
  for (let r = 0; r < height; r++) rowClues.push(clue(lines[1 + r]));
  const colClues = [];
  for (let c = 0; c < width; c++) colClues.push(clue(lines[1 + height + c]));
  return makePuzzle(width, height, rowClues, colClues);
}

function gridText(puzzle, grid) {
  const rows = [];
  for (let r = 0; r < puzzle.height; r++) {
    let row = '';
    for (let c = 0; c < puzzle.width; c++) row += grid[r * puzzle.width + c] === FILLED ? '#' : '.';
    rows.push(row);
  }
  return rows.join('\n') + '\n';
}

const pool = { left: SET_WORK_POOL };
for (const id of readdirSync(INPUT_DIR).sort()) {
  const text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
  const puzzle = parsePuzzle(text);
  const grid = solvePuzzle(puzzle, pool);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, grid));
}

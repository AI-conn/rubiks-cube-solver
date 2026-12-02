// A Kociemba two-phase solver for the 3x3x3 cube: make.fun's "Build the best
// Rubik's Cube solver, 1 December 2026" bounty.
//
// The cube is cubie-level in the ordering generator/subject/cube.mjs names:
// corners URF UFL ULB UBR DFR DLF DBL DRB, edges UR UF UL UB DR DF DL DB FR FL
// BL BR. A move is face x 3 + power, power 0 a clockwise quarter turn, 1 a half
// turn, 2 a counter-clockwise quarter turn, so 18 moves and the half-turn
// metric's units. The facelet string of cube.txt is read straight into it.
//
// Phase one searches to the subgoal where every cubie is oriented and the four
// E-slice edges (FR FL BL BR) sit in the four E-slice positions; phase two
// finishes with the ten moves that hold that subgoal (U, D, R2, L2, F2, B2 and
// their inverses). Each phase searches by iterative deepening on an admissible
// heuristic of pattern databases over coordinate pairs. Every table is built at
// start-up by breadth-first search over its pair's own coordinate space, so the
// repository ships no lookup table and a run is bounded by work rather than by
// the clock: two executions answer identically.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ------------------------------------------------------------------ the model

const FL2 = 'URFDLB';
const f = (face, n) => 9 * FL2.indexOf(face) + n - 1;

const CF = [
  [f('U', 9), f('R', 1), f('F', 3)], [f('U', 7), f('F', 1), f('L', 3)],
  [f('U', 1), f('L', 1), f('B', 3)], [f('U', 3), f('B', 1), f('R', 3)],
  [f('D', 3), f('F', 9), f('R', 7)], [f('D', 1), f('L', 9), f('F', 7)],
  [f('D', 7), f('B', 9), f('L', 7)], [f('D', 9), f('R', 9), f('B', 7)],
];
const EF = [
  [f('U', 6), f('R', 2)], [f('U', 8), f('F', 2)], [f('U', 4), f('L', 2)], [f('U', 2), f('B', 2)],
  [f('D', 6), f('R', 8)], [f('D', 2), f('F', 8)], [f('D', 4), f('L', 8)], [f('D', 8), f('B', 8)],
  [f('F', 6), f('R', 4)], [f('F', 4), f('L', 6)], [f('B', 6), f('L', 4)], [f('B', 4), f('R', 6)],
];
const CC = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EC = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

// The six face turns: where each position's cubie comes from, and the twist the
// turn adds there.
const FACE = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] },
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] },
];

/** a after b in the model's convention: out[to] = a[b.from[to]]. */
const mul = (a, b) => {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let t = 0; t < 8; t++) {
    cp[t] = a.cp[b.cp[t]];
    co[t] = (a.co[b.cp[t]] + b.co[t]) % 3;
  }
  for (let t = 0; t < 12; t++) {
    ep[t] = a.ep[b.ep[t]];
    eo[t] = (a.eo[b.ep[t]] + b.eo[t]) % 2;
  }
  return { cp, co, ep, eo };
};

// The 18 moves: move 3f + p is face f turned p + 1 times.
const MV = [];
for (let face = 0; face < 6; face++) {
  let m = FACE[face];
  for (let p = 0; p < 3; p++) {
    MV.push(m);
    m = mul(m, FACE[face]);
  }
}

const M18 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17];
const P2 = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];
const moveName = (m) => FL2[(m / 3) | 0] + ['', '2', "'"][m % 3];

// ------------------------------------------------------------------ coordinates

const TW = 2187, FL = 2048, SLN = 495, CPN = 40320, SPN = 24;

const rankPerm = (a) => {
  const n = a.length;
  let r = 0;
  for (let i = 0; i < n - 1; i++) {
    let c = 0;
    for (let j = i + 1; j < n; j++) if (a[j] < a[i]) c++;
    r = r * (n - i) + c;
  }
  return r;
};
const unrankPerm = (r, n) => {
  const a = new Array(n), pool = [];
  for (let i = 0; i < n; i++) pool.push(i);
  for (let i = 0; i < n; i++) {
    const radix = n - i;
    const c = r % radix;
    r = (r - c) / radix;
    a[i] = pool.splice(c, 1)[0];
  }
  return a;
};

const C3 = [1, 3, 9, 27, 81, 243, 729], B2 = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024];
const twistOf = (co) => {
  let t = 0;
  for (let i = 0; i < 7; i++) t += co[i] * C3[i];
  return t;
};
const flipOf = (eo) => {
  let t = 0;
  for (let i = 0; i < 11; i++) t += eo[i] * B2[i];
  return t;
};

// The four positions holding an E-slice edge, ranked as a 4-subset of 0..11 by
// the combinadic C(s0,1) + C(s1,2) + C(s2,3) + C(s3,4), and its inverse.
const SUBSETS = new Array(SLN), SUBSET_OF = new Map();
for (let a = 0; a < 12; a++) for (let b = a + 1; b < 12; b++) for (let c = b + 1; c < 12; c++) for (let d = c + 1; d < 12; d++) {
  const rank = a + (b * (b - 1)) / 2 + (c * (c - 1) * (c - 2)) / 6 + (d * (d - 1) * (d - 2) * (d - 3)) / 24;
  SUBSETS[rank] = [a, b, c, d];
  SUBSET_OF.set(a + ',' + b + ',' + c + ',' + d, rank);
}
const sliceRank = (at) => SUBSET_OF.get(at.join(','));
const usize = (ep) => {
  const out = [];
  for (let p = 0; p < 12; p++) if (ep[p] < 8) out.push(ep[p]);
  return rankPerm(out);
};
const esize = (ep) => {
  const out = [];
  for (let p = 0; p < 12; p++) if (ep[p] >= 8) out.push(ep[p] - 8);
  return rankPerm(out);
};

/** The cube a set of coordinates names, for building the transition tables. */
const cubeOf = (tw, fl, sl, cp, epU, sp) => {
  const co = new Array(8), eo = new Array(12), ep = new Array(12);
  let sum = 0;
  for (let i = 0; i < 7; i++) { co[i] = Math.floor(tw / C3[i]) % 3; sum += co[i]; }
  co[7] = (3 - (sum % 3)) % 3;
  let par = 0;
  for (let i = 0; i < 11; i++) { eo[i] = Math.floor(fl / B2[i]) % 2; par += eo[i]; }
  eo[11] = par % 2;
  const at = SUBSETS[sl], inSlice = new Set(at);
  const u = unrankPerm(epU, 8), e = unrankPerm(sp, 4);
  let k = 0;
  for (let p = 0; p < 12; p++) ep[p] = inSlice.has(p) ? 8 + e[at.indexOf(p)] : u[k++];
  return { cp: unrankPerm(cp, 8), co, ep, eo };
};

/** Read a facelet string into a cubie cube, or null when it names no cube. */
const cubeFromFacelets = (s) => {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FL2[i]) return null;
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  const seenC = new Set(), seenE = new Set();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CF[i][ori]] !== 'U' && s[CF[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const c1 = s[CF[i][(ori + 1) % 3]], c2 = s[CF[i][(ori + 2) % 3]];
    const j = CC.findIndex((cc) => cc[0] === s[CF[i][ori]] && cc[1] === c1 && cc[2] === c2);
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j);
    cp[i] = j; co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const a = s[EF[i][0]], b = s[EF[i][1]];
    let j = EC.indexOf(a + b), o = 0;
    if (j < 0) { j = EC.indexOf(b + a); o = 1; }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j);
    ep[i] = j; eo[i] = o;
  }
  return { cp, co, ep, eo };
};

const turn = (cube, m) => {
  const mv = MV[m];
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let t = 0; t < 8; t++) {
    cp[t] = cube.cp[mv.cp[t]];
    co[t] = (cube.co[mv.cp[t]] + mv.co[t]) % 3;
  }
  for (let t = 0; t < 12; t++) {
    ep[t] = cube.ep[mv.ep[t]];
    eo[t] = (cube.eo[mv.ep[t]] + mv.eo[t]) % 2;
  }
  return { cp, co, ep, eo };
};

const isSolved = (cube) => {
  for (let i = 0; i < 8; i++) if (cube.cp[i] !== i || cube.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (cube.ep[i] !== i || cube.eo[i] !== 0) return false;
  return true;
};

// ------------------------------------------------------------------ the tables

const twistNext = new Uint16Array(TW * 18), flipNext = new Uint16Array(FL * 18);
const sliceNext = new Uint16Array(SLN * 18), cpNext = new Uint16Array(CPN * 18);
const epNext = new Uint16Array(CPN * 18), spNext = new Uint8Array(SPN * 18);

function buildTransitions() {
  for (let t = 0; t < TW; t++) {
    const cube = cubeOf(t, 0, 494, 0, 0, 0);
    for (const m of M18) twistNext[t * 18 + m] = twistOf(turn(cube, m).co);
  }
  for (let v = 0; v < FL; v++) {
    const cube = cubeOf(0, v, 494, 0, 0, 0);
    for (const m of M18) flipNext[v * 18 + m] = flipOf(turn(cube, m).eo);
  }
  for (let v = 0; v < SLN; v++) {
    const cube = cubeOf(0, 0, v, 0, 0, 0);
    for (const m of M18) {
      const at = [];
      const e = turn(cube, m).ep;
      for (let p = 0; p < 12; p++) if (e[p] >= 8) at.push(p);
      sliceNext[v * 18 + m] = sliceRank(at);
    }
  }
  for (let c = 0; c < CPN; c++) {
    const cube = cubeOf(0, 0, 494, c, 0, 0);
    for (const m of M18) cpNext[c * 18 + m] = rankPerm(turn(cube, m).cp);
  }
  for (let e = 0; e < CPN; e++) {
    const cube = cubeOf(0, 0, 494, 0, e, 0);
    for (const m of P2) epNext[e * 18 + m] = usize(turn(cube, m).ep);
  }
  for (let s = 0; s < SPN; s++) {
    const cube = cubeOf(0, 0, 494, 0, 0, s);
    for (const m of P2) spNext[s * 18 + m] = esize(turn(cube, m).ep);
  }
}

/** Distances to a goal over a coordinate pair, by breadth-first search. */
const bfs = (n1, n2, next1, next2, moves, g1, g2) => {
  const dist = new Uint8Array(n1 * n2);
  const seen = new Uint8Array(n1 * n2);
  const queue = new Int32Array(n1 * n2);
  let head = 0, tail = 0;
  const goal = g1 * n2 + g2;
  seen[goal] = 1;
  queue[tail++] = goal;
  while (head < tail) {
    const at = queue[head++];
    const a = (at / n2) | 0, b = at % n2;
    const d = dist[at] + 1;
    for (const m of moves) {
      const i = next1[a * 18 + m] * n2 + next2[b * 18 + m];
      if (seen[i] === 0) {
        seen[i] = 1;
        dist[i] = d;
        queue[tail++] = i;
      }
    }
  }
  return dist;
};

const t1a = () => bfs(SLN, TW, sliceNext, twistNext, M18, 494, 0);
const t1b = () => bfs(SLN, FL, sliceNext, flipNext, M18, 494, 0);
const t1c = () => bfs(TW, FL, twistNext, flipNext, M18, 0, 0);
const t2a = () => bfs(CPN, SPN, cpNext, spNext, P2, 0, 0);
const t2b = () => bfs(CPN, SPN, epNext, spNext, P2, 0, 0);

const maxOf = (t) => {
  let m = 0, at = 0;
  for (let i = 0; i < t.length; i++) if (t[i] > m) { m = t[i]; at = i; }
  return [m, at];
};

// ------------------------------------------------------------------ the search

// ------------------------------------------------------------------ live cube state

const cpA = new Uint8Array(8), coA = new Uint8Array(8), epA = new Uint8Array(12), eoA = new Uint8Array(12);
const FC = new Uint8Array(8), FO = new Uint8Array(8), FE = new Uint8Array(12), FF = new Uint8Array(12);
const SAVE = new Uint8Array(40);

const applyMove = (m) => {
  const mv = MV[m];
  FC.set(cpA); FO.set(coA); FE.set(epA); FF.set(eoA);
  for (let t = 0; t < 8; t++) {
    cpA[t] = FC[mv.cp[t]];
    coA[t] = (FO[mv.cp[t]] + mv.co[t]) % 3;
  }
  for (let t = 0; t < 12; t++) {
    epA[t] = FE[mv.ep[t]];
    eoA[t] = (FF[mv.ep[t]] + mv.eo[t]) % 2;
  }
};
const saveState = () => { SAVE.set(cpA, 0); SAVE.set(coA, 8); SAVE.set(epA, 16); SAVE.set(eoA, 28); };
const loadState = () => { cpA.set(SAVE.subarray(0, 8)); coA.set(SAVE.subarray(8, 16)); epA.set(SAVE.subarray(16, 28)); eoA.set(SAVE.subarray(28, 40)); };

let TA, TB, TE, TC, TD;
let tw, fl, sl, cp, epU, sp;
const path1 = [], path2 = [];
let nodes = 0;
let bestTotal = 26, best = null;

/** The cubie state the phase-one path reaches, for the phase-two coordinates. */
const phaseTwoCoords = () => {
  cp = rankPerm(cpA);
  const u = [], e = [];
  for (let p = 0; p < 12; p++) {
    if (epA[p] < 8) u.push(epA[p]); else e.push(epA[p] - 8);
  }
  epU = rankPerm(u);
  sp = rankPerm(e);
};

function dfs1(d, limit) {
  if (tw === 0 && fl === 0 && sl === 494) {
    // the subgoal: phase two finishes from here, tried up to bestTotal so far
    phaseTwoCoords();
    const k = d;
    let h2 = Math.max(TC[cp * SPN + sp], TD[epU * SPN + sp]);
    if (process.env.MF_DEBUG) console.error(`  subgoal at ${k}: cp=${cp} epU=${epU} sp=${sp} h2=${h2}`);
    if (k + h2 >= bestTotal) return false;
    for (let d2 = h2; k + d2 < bestTotal; d2++) {
      path2.length = 0;
      if (dfs2(0, d2)) {
        bestTotal = k + path2.length;
        best = path1.concat(path2);
      }
    }
    return false;
  }
  if (d >= limit) return false;
  nodes++;
  const h = Math.max(TA[sl * TW + tw], TB[sl * FL + fl], TE[tw * FL + fl]);
  if (d + h > limit) return false;
  const last = d === 0 ? -1 : path1[d - 1];
  // try the moves that leave the closest state first, so the first subgoal the
  // search reaches is usually a good one for phase two
  const cand = [];
  for (let m = 0; m < 18; m++) {
    if (last >= 0 && (m / 3 | 0) === (last / 3 | 0)) continue;
    const nt = twistNext[tw * 18 + m], nf = flipNext[fl * 18 + m], ns = sliceNext[sl * 18 + m];
    cand.push([Math.max(TA[ns * TW + nt], TB[ns * FL + nf], TE[nt * FL + nf]), m, nt, nf, ns]);
  }
  cand.sort((a, b) => a[0] - b[0]);
  for (const [, m, nt, nf, ns] of cand) {
    const o1 = tw, o2 = fl, o3 = sl;
    saveState();
    tw = nt; fl = nf; sl = ns;
    applyMove(m);
    path1.push(m);
    if (dfs1(d + 1, limit)) return true;
    path1.pop();
    loadState();
    tw = o1; fl = o2; sl = o3;
  }
  return false;
}

export function dfs2(d, limit) {
  if (cp === 0 && epU === 0 && sp === 0) return true;
  if (d >= limit) return false;
  const h = Math.max(TC[cp * SPN + sp], TD[epU * SPN + sp]);
  if (d + h > limit) return false;
  const last = d === 0 ? -1 : path2[d - 1];
  const cand = [];
  for (const m of P2) {
    if (last >= 0 && (m / 3 | 0) === (last / 3 | 0)) continue;
    const nc = cpNext[cp * 18 + m], ne = epNext[epU * 18 + m], ns = spNext[sp * 18 + m];
    cand.push([Math.max(TC[nc * SPN + ns], TD[ne * SPN + ns]), m, nc, ne, ns]);
  }
  cand.sort((a, b) => a[0] - b[0]);
  for (const [, m, nc, ne, ns] of cand) {
    const o1 = cp, o2 = epU, o3 = sp;
    cp = nc; epU = ne; sp = ns;
    path2.push(m);
    if (dfs2(d + 1, limit)) return true;
    path2.pop();
    cp = o1; epU = o2; sp = o3;
  }
  return false;
}

/** Merge same-face runs and drop cancelled pairs, then replay to check it. */
const clean = (ms) => {
  let out = ms.slice();
  for (let pass = 0; pass < 4; pass++) {
    const next = [];
    for (const m of out) {
      const prev = next[next.length - 1];
      if (prev !== undefined && (prev / 3 | 0) === (m / 3 | 0)) {
        const a = (prev % 3 === 2 ? -1 : prev % 3 + 1) + (m % 3 === 2 ? -1 : m % 3 + 1);
        const r = ((a % 3) + 3) % 3;
        next.pop();
        if (r !== 0) next.push((m / 3 | 0) * 3 + (r === 1 ? 0 : 1));
      } else next.push(m);
    }
    if (next.length === out.length && next.every((v, i) => v === out[i])) return next;
    out = next;
  }
  return out;
};

let START;

export function solve(cube) {
  START = cube;
  cpA.set(cube.cp); coA.set(cube.co); epA.set(cube.ep); eoA.set(cube.eo);
  tw = twistOf(cube.co);
  fl = flipOf(cube.eo);
  const at = [];
  for (let p = 0; p < 12; p++) if (cube.ep[p] >= 8) at.push(p);
  sl = sliceRank(at);
  const o = [tw, fl, sl];
  const h0 = Math.max(TA[sl * TW + tw], TB[sl * FL + fl], TE[tw * FL + fl]);
  const dbg = process.env.MF_DEBUG;
  if (dbg) console.error(`cube ${at.join(',')} tw=${tw} fl=${fl} sl=${sl} h1=${h0}`);
  // one phase-one pass per depth: each pass is its own iterative deepening, and
  // every subgoal it reaches starts a phase-two deepening from that state's own
  // bound, capped by the best solution found so far
  bestTotal = 26;
  best = null;
  for (let length1 = h0; length1 < 20; length1++) {
    if (length1 + 1 >= bestTotal) break;
    const t0 = Date.now();
    nodes = 0;
    tw = o[0]; fl = o[1]; sl = o[2];
    path1.length = 0;
    dfs1(0, length1);
    if (dbg && best) console.error(`  length1 ${length1} done in ${Date.now() - t0}ms, ${nodes} nodes, best so far ${bestTotal}`);
  }
  if (dbg) console.error(`  best total ${bestTotal} (${best ? best.length : 0} moves)`);
  return best === null ? null : clean(best);
}

// ------------------------------------------------------------------ the run

export function buildTables() {
  buildTransitions();
  TA = t1a();
  TB = t1b();
  TE = t1c();
  TC = t2a();
  TD = t2b();
  if (process.env.MF_DEBUG) {
    const a = maxOf(TA), b = maxOf(TB), c = maxOf(TC), d = maxOf(TD);
    console.error(`tables: t1a max ${a[0]} at ${a[1] % TW},${(a[1] / TW) | 0} | t1b max ${b[0]} at ${b[1] % FL},${(b[1] / FL) | 0} | t2a max ${c[0]} | t2b max ${d[0]}`);
    console.error(`probe: TA=${TA[447 * TW + 1053]} TB=${TB[447 * FL + 360]}`);
  }
}

buildTables();
if (process.env.MF_RUN !== '1' && process.env.MF_DBG2) {
  cp = 26123; epU = 13556; sp = 7; path2.length = 0;
  console.error('dbg2 TC[cp][sp]=', TC[cp*SPN+sp], 'TD[epU][sp]=', TD[epU*SPN+sp], 'h2=', Math.max(TC[cp*SPN+sp], TD[epU*SPN+sp]));
  // verify one transition: apply U (m=0) directly vs table
  const cube0 = cubeOf(0, 0, 494, cp, epU, sp);
  const c1 = turn(cube0, 0);
  const u1=[],e1=[]; for (let p=0;p<12;p++)(c1.ep[p]<8?u1:e1).push(c1.ep[p]-(c1.ep[p]<8?0:8));
  const nc=rankPerm(c1.cp), nu=rankPerm(u1), ne=rankPerm(e1);
  console.error('dbg2 trans U: table cpNext=',cpNext[cp*18+0],'actual',nc,'| epNext=',epNext[epU*18+0],'actual',nu,'| spNext=',spNext[sp*18+0],'actual',ne);
  const r = dfs2(0, 6);
  console.error('dbg2 dfs2(0,6) cp26123 epU13556 sp7 ->', r, 'path', path2.map(moveName).join(' '));
}

if (process.env.MF_RUN === '1') {
  for (const id of readdirSync(I).sort()) {
    const cube = cubeFromFacelets(readFileSync(join(I, id, 'cube.txt'), 'utf8').trim());
    let text = '';
    if (cube !== null) {
      const moves = solve(cube);
      if (moves !== null) {
        let check = cube;
        for (const m of moves) check = turn(check, m);
        if (isSolved(check)) text = moves.map(moveName).join(' ') + '\n';
      }
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), text);
  }
}
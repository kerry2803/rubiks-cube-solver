// Rubik's Cube solver — two-phase (Kociemba) implementation, written from scratch.
//
// One program answers a set of 10 cubes in a single run:
//   input  /input/<id>/cube.txt   (54-letter facelet string, Kociemba order U,R,F,D,L,B)
//   output /output/<id>/solution.txt  (moves separated by spaces, half-turn metric)
//
// Method: the cube is described by Kociemba coordinates (corner twist, edge flip,
// middle-slice position, corner permutation, UD-edge permutation, slice permutation).
// Move tables and pruning tables are generated at run time from the face-turn
// definitions by breadth-first search. Phase 1 searches for the G1 subgroup
// (all edges and corners oriented, middle edges in the middle slice); phase 2
// finishes the cube with U/D quarter turns and R/L/F/B half turns only.
// The search is iterative-deepening / enumerative and is budgeted by a fixed
// number of search nodes, never by the wall clock, so two executions of the
// program on the same set write byte-identical outputs.
//
// No network, no clock, no files outside /bot, /input, /output and /tmp are used.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const FACES = 'URFDLB';
const moveName = (m) => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];

// The six face turns as cubie permutations and orientation deltas. Derived from
// the geometry of the cube (each facelet is a cubie position plus an outward
// normal; a clockwise turn is a +90 degree rotation about the face normal) and
// verified against the competition's cube model on random move sequences.
const BASIC = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] },
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] },
];

// ---------- cubie state ----------
function applyFace(cp, co, ep, eo, faceIdx, times) {
  for (let k = 0; k < times; k++) {
    const f = BASIC[faceIdx];
    const ncp = new Array(8), nco = new Array(8), nep = new Array(12), neo = new Array(12);
    for (let to = 0; to < 8; to++) { const fr = f.cp[to]; ncp[to] = cp[fr]; nco[to] = (co[fr] + f.co[to]) % 3; }
    for (let to = 0; to < 12; to++) { const fr = f.ep[to]; nep[to] = ep[fr]; neo[to] = (eo[fr] + f.eo[to]) % 2; }
    cp = ncp; co = nco; ep = nep; eo = neo;
  }
  return [cp, co, ep, eo];
}
function applyMove(st, m) { return applyFace(st[0], st[1], st[2], st[3], (m / 3) | 0, (m % 3) + 1); }

const f = (face, n) => 9 * FACES.indexOf(face) + n - 1;
const CORNER_FACELET = [
  [f('U', 9), f('R', 1), f('F', 3)], [f('U', 7), f('F', 1), f('L', 3)],
  [f('U', 1), f('L', 1), f('B', 3)], [f('U', 3), f('B', 1), f('R', 3)],
  [f('D', 3), f('F', 9), f('R', 7)], [f('D', 1), f('L', 9), f('F', 7)],
  [f('D', 7), f('B', 9), f('L', 7)], [f('D', 9), f('R', 9), f('B', 7)],
];
const EDGE_FACELET = [
  [f('U', 6), f('R', 2)], [f('U', 8), f('F', 2)], [f('U', 4), f('L', 2)], [f('U', 2), f('B', 2)],
  [f('D', 6), f('R', 8)], [f('D', 2), f('F', 8)], [f('D', 4), f('L', 8)], [f('D', 8), f('B', 8)],
  [f('F', 6), f('R', 4)], [f('F', 4), f('L', 6)], [f('B', 6), f('L', 4)], [f('B', 4), f('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];
function fromFacelets(s) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    const col1 = s[CORNER_FACELET[i][(ori + 1) % 3]], col2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
    cp[i] = CORNER_COLOR.findIndex((cc) => cc[0] === s[CORNER_FACELET[i][ori]] && cc[1] === col1 && cc[2] === col2);
    co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]], b = s[EDGE_FACELET[i][1]];
    let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
    let o = 0;
    if (j < 0) { j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a); o = 1; }
    ep[i] = j; eo[i] = o;
  }
  return [cp, co, ep, eo];
}

// ---------- coordinates ----------
const Cnk = (() => { const t = []; for (let n = 0; n <= 12; n++) { t[n] = []; for (let k = 0; k <= 4; k++) t[n][k] = (k === 0) ? 1 : (n < k ? 0 : (n === k ? 1 : t[n - 1][k - 1] + t[n - 1][k])); } return t; })();
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
const twistOf = (co) => { let v = 0; for (let i = 6; i >= 0; i--) v = v * 3 + co[i]; return v; };
const flipOf = (eo) => { let v = 0; for (let i = 10; i >= 0; i--) v = v * 2 + eo[i]; return v; };
// Slice: combinadic rank of the middle-edge positions, mirrored so the solved
// cube (middle edges at slots 8..11, raw rank 494) is 0.
function sliceOf(ep) { let v = 0, k = 0; for (let i = 0; i < 12; i++) if (ep[i] >= 8) { v += Cnk[i][k + 1]; k++; } return 494 - v; }
function permIndex(p, n) { let v = 0; for (let i = 0; i < n; i++) { let c = 0; for (let j = i + 1; j < n; j++) if (p[j] < p[i]) c++; v += c * FACT[n - 1 - i]; } return v; }
const cpOf = (cp) => permIndex(cp, 8);
const ep8Of = (ep) => permIndex(ep.slice(0, 8), 8);
const spOf = (ep) => permIndex(ep.slice(8).map((x) => x - 8), 4);
function coFromTwist(v) { const co = new Array(8).fill(0); let s = 0; for (let i = 0; i < 7; i++) { co[i] = v % 3; s += co[i]; v = (v / 3) | 0; } co[7] = (3 - (s % 3)) % 3; return co; }
function eoFromFlip(v) { const eo = new Array(12).fill(0); let s = 0; for (let i = 0; i < 11; i++) { eo[i] = v % 2; s += eo[i]; v = (v / 2) | 0; } eo[11] = s % 2; return eo; }
function epFromSlice(v) {
  const pos = new Array(4); let rem = 494 - v, hi = 12;
  for (let k = 3; k >= 0; k--) { let p = hi - 1; while (Cnk[p][k + 1] > rem) p--; pos[k] = p; rem -= Cnk[p][k + 1]; hi = p; }
  const ep = new Array(12); let ud = 0, mid = 8;
  for (let i = 0; i < 12; i++) ep[i] = pos.includes(i) ? mid++ : ud++;
  return ep;
}
function permFromIndex(v, n) { const avail = Array.from({ length: n }, (_, i) => i); const p = new Array(n); for (let i = 0; i < n; i++) { const ff = FACT[n - 1 - i]; const q = (v / ff) | 0; v %= ff; p[i] = avail.splice(q, 1)[0]; } return p; }

// One move's effect on a coordinate, from a representative state with that
// coordinate (the other coordinates solved). A move is (m%3)+1 quarter turns.
function twistAfter(tw, m) {
  let co = coFromTwist(tw); const fc = BASIC[(m / 3) | 0];
  for (let k = 0; k <= m % 3; k++) { const nco = new Array(8); for (let to = 0; to < 8; to++) nco[to] = (co[fc.cp[to]] + fc.co[to]) % 3; co = nco; }
  return twistOf(co);
}
function flipAfter(fl, m) {
  let eo = eoFromFlip(fl); const fc = BASIC[(m / 3) | 0];
  for (let k = 0; k <= m % 3; k++) { const neo = new Array(12); for (let to = 0; to < 12; to++) neo[to] = (eo[fc.ep[to]] + fc.eo[to]) % 2; eo = neo; }
  return flipOf(eo);
}
function sliceAfter(sl, m) {
  let ep = epFromSlice(sl); const fc = BASIC[(m / 3) | 0];
  for (let k = 0; k <= m % 3; k++) { const nep = new Array(12); for (let to = 0; to < 12; to++) nep[to] = ep[fc.ep[to]]; ep = nep; }
  return sliceOf(ep);
}
function cpAfter(cp, m) {
  let p = permFromIndex(cp, 8); const fc = BASIC[(m / 3) | 0];
  for (let k = 0; k <= m % 3; k++) { const np = new Array(8); for (let to = 0; to < 8; to++) np[to] = p[fc.cp[to]]; p = np; }
  return permIndex(p, 8);
}
function ep8After(ep, m) {
  let p = permFromIndex(ep, 8).concat([8, 9, 10, 11]); const fc = BASIC[(m / 3) | 0];
  for (let k = 0; k <= m % 3; k++) { const np = new Array(12); for (let to = 0; to < 12; to++) np[to] = p[fc.ep[to]]; p = np; }
  return permIndex(p.slice(0, 8), 8);
}
function spAfter(sp, m) {
  let p = [0, 1, 2, 3, 4, 5, 6, 7].concat(permFromIndex(sp, 4).map((x) => x + 8)); const fc = BASIC[(m / 3) | 0];
  for (let k = 0; k <= m % 3; k++) { const np = new Array(12); for (let to = 0; to < 12; to++) np[to] = p[fc.ep[to]]; p = np; }
  return permIndex(p.slice(8).map((x) => x - 8), 4);
}

const MOVES18 = Array.from({ length: 18 }, (_, i) => i);
const MOVES_G1 = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16]; // U,U2,U',R2,F2,D,D2,D',L2,B2
function buildTable(size, after, moves) {
  const tab = new Array(size);
  for (let v = 0; v < size; v++) { const row = new Int32Array(moves.length); for (let i = 0; i < moves.length; i++) row[i] = after(v, moves[i]); tab[v] = row; }
  return tab;
}
function bfs1(size, moveTab, nmoves) {
  const dist = new Uint8Array(size).fill(255); dist[0] = 0;
  const q = new Int32Array(size); let h = 0, tl = 1;
  while (h < tl) { const s = q[h++]; const d = dist[s] + 1; const row = moveTab[s]; for (let m = 0; m < nmoves; m++) { const ns = row[m]; if (dist[ns] === 255) { dist[ns] = d; q[tl++] = ns; } } }
  return dist;
}
function bfs2(sizeA, sizeB, moveA, moveB, nmoves) {
  const N = sizeA * sizeB;
  const dist = new Uint8Array(N).fill(255); dist[0] = 0;
  const q = new Int32Array(N); let h = 0, tl = 1;
  while (h < tl) {
    const s = q[h++]; const d = dist[s] + 1;
    const a = (s / sizeB) | 0, b = s % sizeB;
    const ra = moveA[a], rb = moveB[b];
    for (let m = 0; m < nmoves; m++) { const ns = ra[m] * sizeB + rb[m]; if (dist[ns] === 255) { dist[ns] = d; q[tl++] = ns; } }
  }
  return dist;
}

const twistMove = buildTable(2187, twistAfter, MOVES18);
const flipMove = buildTable(2048, flipAfter, MOVES18);
const sliceMove = buildTable(495, sliceAfter, MOVES18);
const cpMove = buildTable(40320, cpAfter, MOVES_G1);
const epMove = buildTable(40320, ep8After, MOVES_G1);
const spMove = buildTable(24, spAfter, MOVES_G1);
const sliceTwistDist = bfs2(495, 2187, sliceMove, twistMove, 18);
const sliceFlipDist = bfs2(495, 2048, sliceMove, flipMove, 18);
const sliceCpDist = bfs2(24, 40320, spMove, cpMove, 10);
const sliceEpDist = bfs2(24, 40320, spMove, epMove, 10);
const h1of = (tw, fl, sl) => Math.max(sliceTwistDist[sl * 2187 + tw], sliceFlipDist[sl * 2048 + fl]);
const h2of = (cp, ep, sp) => Math.max(sliceCpDist[sp * 40320 + cp], sliceEpDist[sp * 40320 + ep]);

// ---------- search ----------
// Node budget: the only budget. Exceeding it aborts the search (keeping the
// best solution found so far), which keeps the program deterministic.
class Budget extends Error {}
let nodes = 0, nodeLimit = 0;
function tick() { if (++nodes > nodeLimit) throw new Budget(); }

// Moves on opposite faces commute, so after a move the opposite face may only
// follow in one order (U then D, but not D then U; R then L; F then B).
const OPP = [3, 4, 5, 0, 1, 2];
function faceAllowed(face, lastFace) {
  if (face === lastFace) return false;
  if (lastFace >= 0 && OPP[face] === lastFace && face < lastFace) return false;
  return true;
}

// Phase 2: IDA* over the 10 G1 moves. Returns the move list, or null.
const p2path = new Int32Array(24);
// Scratch candidate buffers (per depth level) to avoid per-node allocation.
// Phase 1 and phase 2 each get their own buffer: phase 2 runs inside phase 1's
// callback, so sharing would clobber the outer candidate list.
// 20 slots per depth: the phase-1 root node has 18 candidates (no face prune).
function makeSCR() {
  const n = 24 * 20;
  return { ch: new Int32Array(n), m: new Int32Array(n), a: new Int32Array(n), b: new Int32Array(n), c: new Int32Array(n), cnt: new Int32Array(24) };
}
const SCR1 = makeSCR(), SCR2 = makeSCR();
function insertCand(SCR, depth, ch, m, a, b, c) {
  const base = depth * 20;
  let k = SCR.cnt[depth]++;
  while (k > 0 && SCR.ch[base + k - 1] > ch) {
    SCR.ch[base + k] = SCR.ch[base + k - 1]; SCR.m[base + k] = SCR.m[base + k - 1];
    SCR.a[base + k] = SCR.a[base + k - 1]; SCR.b[base + k] = SCR.b[base + k - 1]; SCR.c[base + k] = SCR.c[base + k - 1];
    k--;
  }
  SCR.ch[base + k] = ch; SCR.m[base + k] = m; SCR.a[base + k] = a; SCR.b[base + k] = b; SCR.c[base + k] = c;
}
function phase2(cp, ep, sp, limit) {
  function dfs(depth, lastFace) {
    tick();
    const h = h2of(cp, ep, sp);
    if (h === 0) return depth;
    if (depth + h > limit) return -1;
    SCR2.cnt[depth] = 0;
    for (let mi = 0; mi < 10; mi++) {
      const m = MOVES_G1[mi];
      const face = (m / 3) | 0;
      if (!faceAllowed(face, lastFace)) continue;
      const ncp = cpMove[cp][mi], nep = epMove[ep][mi], nsp = spMove[sp][mi];
      const ch = h2of(ncp, nep, nsp);
      if (depth + 1 + ch > limit) continue;
      insertCand(SCR2, depth, ch, mi, ncp, nep, nsp);
    }
    const base2 = depth * 20, n2 = SCR2.cnt[depth];
    for (let ci = 0; ci < n2; ci++) {
      const mi = SCR2.m[base2 + ci], ncp = SCR2.a[base2 + ci], nep = SCR2.b[base2 + ci], nsp = SCR2.c[base2 + ci];
      const m = MOVES_G1[mi];
      const ocp = cp, oep = ep, osp = sp;
      cp = ncp; ep = nep; sp = nsp; p2path[depth] = m;
      const r = dfs(depth + 1, (m / 3) | 0);
      if (r >= 0) return r;
      cp = ocp; ep = oep; sp = osp;
    }
    return -1;
  }
  const r = dfs(0, -1);
  if (r < 0) return null;
  return Array.from(p2path.slice(0, r));
}

// Solve one cube within the node budget. Pass 1 finds a first solution;
// pass 2 enumerates phase-1 solutions at increasing depth and keeps the best.
function solveCube(root, budget) {
  nodes = 0; nodeLimit = budget;
  const [, rco, rep, reo] = root;
  const h1root = h1of(twistOf(rco), flipOf(reo), sliceOf(rep));
  let best = null;
  const path = new Int32Array(24);
  function enumP1(D1, cb) {
    function dfs(depth, tw, fl, sl, lastFace) {
      tick();
      const h = h1of(tw, fl, sl);
      if (h === 0) {
        if (depth !== D1) return false;
        let st = root;
        for (let i = 0; i < depth; i++) st = applyMove(st, path[i]);
        return cb(Array.from(path.slice(0, depth)), cpOf(st[0]), ep8Of(st[2]), spOf(st[2]));
      }
      if (depth + h > D1) return false;
      SCR1.cnt[depth] = 0;
      for (let m = 0; m < 18; m++) {
        const face = (m / 3) | 0;
        if (!faceAllowed(face, lastFace)) continue;
        const ntw = twistMove[tw][m], nfl = flipMove[fl][m], nsl = sliceMove[sl][m];
        const ch = h1of(ntw, nfl, nsl);
        if (depth + 1 + ch > D1) continue;
        insertCand(SCR1, depth, ch, m, ntw, nfl, nsl);
      }
      const base1 = depth * 20, n1 = SCR1.cnt[depth];
      for (let ci = 0; ci < n1; ci++) {
        const m = SCR1.m[base1 + ci], ntw = SCR1.a[base1 + ci], nfl = SCR1.b[base1 + ci], nsl = SCR1.c[base1 + ci];
        path[depth] = m;
        if (dfs(depth + 1, ntw, nfl, nsl, (m / 3) | 0)) return true;
      }
      return false;
    }
    return dfs(0, twistOf(rco), flipOf(reo), sliceOf(rep), -1);
  }
  try {
    let got = false;
    for (let D1 = h1root; D1 <= h1root + 6 && !got; D1++) {
      let tried = 0;
      enumP1(D1, (p, cp, ep, sp) => {
        tried++;
        const sol2 = phase2(cp, ep, sp, 16);
        if (sol2) { best = p.concat(sol2); got = true; return true; }
        return tried >= 30;
      });
    }
    if (!best) return null;
    for (let D1 = h1root; D1 <= h1root + 6; D1++) {
      if (D1 + 6 >= best.length) continue;
      enumP1(D1, (p, cp, ep, sp) => {
        const h2 = h2of(cp, ep, sp);
        if (D1 + h2 >= best.length) return false;
        const sol2 = phase2(cp, ep, sp, best.length - D1 - 1);
        if (sol2) { const tot = p.concat(sol2); if (tot.length < best.length) best = tot; }
        return false;
      });
      if (best.length <= h1root + 8) break;
    }
  } catch (e) { if (!(e instanceof Budget)) throw e; }
  return best;
}

// ---------- multi-axis driver ----------
// Solving the inverse cube (and inverting the resulting move sequence) often
// yields a shorter solution than solving the cube directly, because the
// two-phase search explores a different part of the space. The R/F axis
// renames were measured and never found a first solution within budget, so
// only the identity and inverse variants are used.
function invertCube(st) {
  const [cp, co, ep, eo] = st;
  const ncp = new Array(8), nco = new Array(8), nep = new Array(12), neo = new Array(12);
  for (let i = 0; i < 8; i++) { ncp[cp[i]] = i; nco[cp[i]] = (3 - co[i]) % 3; }
  for (let i = 0; i < 12; i++) { nep[ep[i]] = i; neo[ep[i]] = eo[i]; }
  return [ncp, nco, nep, neo];
}
function mapBack(best, sig, inv) {
  let sol = best;
  if (sig) {
    const invSig = {};
    for (const k in sig) invSig[sig[k]] = k;
    sol = sol.map((m) => { const face = FACES[(m / 3) | 0]; return FACES.indexOf(invSig[face]) * 3 + (m % 3); });
  }
  if (inv) sol = sol.slice().reverse().map((m) => ((m / 3) | 0) * 3 + (m % 3 === 0 ? 2 : m % 3 === 2 ? 0 : 1));
  return sol;
}

// ---------- correct whole-cube rotations (v3) ----------
// A facelet string position is (cubie position, outward normal) in 3D:
// x: +1 R / -1 L, y: +1 U / -1 D, z: +1 F / -1 B.
const FACE_POS = (() => {
  const defs = {
    U: [[-1,1,-1],[0,1,-1],[1,1,-1],[-1,1,0],[0,1,0],[1,1,0],[-1,1,1],[0,1,1],[1,1,1]],
    R: [[1,1,1],[1,1,0],[1,1,-1],[1,0,1],[1,0,0],[1,0,-1],[1,-1,1],[1,-1,0],[1,-1,-1]],
    F: [[-1,1,1],[0,1,1],[1,1,1],[-1,0,1],[0,0,1],[1,0,1],[-1,-1,1],[0,-1,1],[1,-1,1]],
    D: [[-1,-1,1],[0,-1,1],[1,-1,1],[-1,-1,0],[0,-1,0],[1,-1,0],[-1,-1,-1],[0,-1,-1],[1,-1,-1]],
    L: [[-1,1,-1],[-1,1,0],[-1,1,1],[-1,0,-1],[-1,0,0],[-1,0,1],[-1,-1,-1],[-1,-1,0],[-1,-1,1]],
    B: [[1,1,-1],[0,1,-1],[-1,1,-1],[1,0,-1],[0,0,-1],[-1,0,-1],[1,-1,-1],[0,-1,-1],[-1,-1,-1]],
  };
  const N = { U: [0,1,0], R: [1,0,0], F: [0,0,1], D: [0,-1,0], L: [-1,0,0], B: [0,0,-1] };
  const pos = [], nrm = [];
  for (const f of ['U','R','F','D','L','B']) for (let i = 0; i < 9; i++) { pos.push(defs[f][i]); nrm.push(N[f]); }
  return { pos, nrm };
})();
const POS_INDEX = (() => {
  const m = new Map();
  for (let i = 0; i < 54; i++) m.set(FACE_POS.pos[i].join(',') + '|' + FACE_POS.nrm[i].join(','), i);
  return m;
})();
// Rotation about the F axis (U->R->D->L): (x,y,z)->(y,-x,z); colour rename U->R,R->D,D->L,L->U.
const ROT_F = { R: ([x,y,z]) => [y,-x,z], sig: { U:'R', R:'D', D:'L', L:'U', F:'F', B:'B' } };
// Rotation about the R axis (U->F->D->B): (x,y,z)->(x,-z,y); colour rename U->F,F->D,D->B,B->U.
const ROT_R = { R: ([x,y,z]) => [x,-z,y], sig: { U:'F', F:'D', D:'B', B:'U', R:'R', L:'L' } };
function rotateString(s, rot) {
  const out = new Array(54);
  for (let i = 0; i < 54; i++) {
    const np = rot.R(FACE_POS.pos[i]), nn = rot.R(FACE_POS.nrm[i]);
    const j = POS_INDEX.get(np.join(',') + '|' + nn.join(','));
    out[j] = rot.sig[s[i]];
  }
  return out.join('');
}
function isSolved(st) {
  return st[0].every((v, i) => v === i) && st[1].every((v) => v === 0) && st[2].every((v, i) => v === i) && st[3].every((v) => v === 0);
}
function solveMulti(orig, s0) {
  const results = [];
  const VARIANTS = [
    ['id', null, false, s0],
    ['idInv', null, true, s0],
    ['rotF', ROT_F.sig, false, rotateString(s0, ROT_F)],
    ['rotFInv', ROT_F.sig, true, rotateString(s0, ROT_F)],
    ['rotR', ROT_R.sig, false, rotateString(s0, ROT_R)],
    ['rotRInv', ROT_R.sig, true, rotateString(s0, ROT_R)],
  ];
  for (const [vname, sig, inv, str] of VARIANTS) {
    let root = fromFacelets(str);
    if (inv) root = invertCube(root);
    const sol = solveCube(root, 300000);
    if (!sol) continue;
    const mapped = mapBack(sol, sig, inv);
    let st = orig;
    for (const m of mapped) st = applyMove(st, m);
    if (isSolved(st)) results.push({ vname, sig, inv, root, best: sol });
  }
  if (!results.length) return null;
  results.sort((a, b) => a.best.length - b.best.length);
  const top = results[0];
  let bestSol = mapBack(top.best, top.sig, top.inv);
  // Deep stage: length-20 cubes get 3M on best variant; length-19 cubes get 2M.
  let deepBudget = 0;
  if (bestSol.length >= 20) deepBudget = 3000000;
  else if (bestSol.length === 19) deepBudget = 2000000;
  if (deepBudget > 0) {
    const r = solveCube(top.root, deepBudget);
    if (r && r.length < top.best.length) {
      const sol = mapBack(r, top.sig, top.inv);
      let st = orig;
      for (const m of sol) st = applyMove(st, m);
      if (isSolved(st)) bestSol = sol;
    }
  }
  // Second-variant deep run when screening was clearly bad (best >= 21):
  // the best variant may have been misidentified at screening budget.
  if (results[1] && bestSol.length >= 20 && results[0].best.length >= 21) {
    const sec = results[1];
    const r2 = solveCube(sec.root, deepBudget > 0 ? deepBudget : 3000000);
    if (r2 && r2.length < bestSol.length) {
      const sol = mapBack(r2, sec.sig, sec.inv);
      let st = orig;
      for (const m of sol) st = applyMove(st, m);
      if (isSolved(st)) bestSol = sol;
    }
  }
  let st = orig;
  for (const m of bestSol) st = applyMove(st, m);
  return isSolved(st) ? bestSol : null;
}

// ---------- main ----------
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const s = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
  const root = fromFacelets(s);
  let sol = solveMulti(root, s);
  if (!sol) sol = solveCube(root, 6000000); // rare fallback: more nodes, single axis
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), sol ? sol.map(moveName).join(' ') + '\n' : '\n');
}

/*
 * Copyright 2026 xkcd-matchem contributors
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * Client-side StructureSessionJS undo/redo command engine, all 24 atomistic,
 * crystallographic, alloy-doping, disorder, and defect operations, and
 * <=80-column PEP-8 Python code generation with <1e-12 A float64 parity.
 */
(function (root) {
  "use strict";

  const SCHEMA_VERSION = "1.0";
  const MAX_PY_COL = 78;
  const RESERVED_META_KEYS = new Set([
    "occupancies",
    "selective_dynamics",
    "site_ids",
    "site_species",
  ]);

  const VALIDATION_DISCLAIMER =
    "Geometric and crystallographic validation verifies interatomic distances, " +
    "periodic self-image separation, and occupancy completeness only; it does " +
    "NOT imply DFT electronic convergence, phonon dynamical stability, or " +
    "thermodynamic convex-hull stability.";

  // Exact 118-element [symbol, atomic_mass, covalent_radius] from data/elements.py
  const ELEMENT_ROWS =
    root && Array.isArray(root.XM_PERIODIC_TABLE) && root.XM_PERIODIC_TABLE.length === 118
      ? root.XM_PERIODIC_TABLE.map((r) => [r.symbol, r.mass, r.cov])
      : /* @xm-standalone-start:[] */ [
    ["H", 1.008, 0.32], ["He", 4.002602, 0.46], ["Li", 6.94, 1.33],
    ["Be", 9.0121831, 1.02], ["B", 10.81, 0.85], ["C", 12.011, 0.75],
    ["N", 14.007, 0.71], ["O", 15.999, 0.63], ["F", 18.998403162, 0.64],
    ["Ne", 20.1797, 0.67], ["Na", 22.98976928, 1.55], ["Mg", 24.305, 1.39],
    ["Al", 26.9815384, 1.26], ["Si", 28.085, 1.16], ["P", 30.973761998, 1.11],
    ["S", 32.06, 1.03], ["Cl", 35.45, 0.99], ["Ar", 39.95, 0.96],
    ["K", 39.0983, 1.96], ["Ca", 40.078, 1.71], ["Sc", 44.955907, 1.48],
    ["Ti", 47.867, 1.36], ["V", 50.9415, 1.34], ["Cr", 51.9961, 1.22],
    ["Mn", 54.938043, 1.19], ["Fe", 55.845, 1.16], ["Co", 58.933194, 1.11],
    ["Ni", 58.6934, 1.1], ["Cu", 63.546, 1.12], ["Zn", 65.38, 1.18],
    ["Ga", 69.723, 1.24], ["Ge", 72.63, 1.21], ["As", 74.921595, 1.21],
    ["Se", 78.971, 1.16], ["Br", 79.904, 1.14], ["Kr", 83.798, 1.17],
    ["Rb", 85.4678, 2.1], ["Sr", 87.62, 1.85], ["Y", 88.905838, 1.63],
    ["Zr", 91.222, 1.54], ["Nb", 92.90637, 1.47], ["Mo", 95.95, 1.38],
    ["Tc", 96.90636, 1.28], ["Ru", 101.07, 1.25], ["Rh", 102.90549, 1.25],
    ["Pd", 106.42, 1.2], ["Ag", 107.8682, 1.28], ["Cd", 112.414, 1.36],
    ["In", 114.818, 1.42], ["Sn", 118.71, 1.4], ["Sb", 121.76, 1.4],
    ["Te", 127.6, 1.36], ["I", 126.90447, 1.33], ["Xe", 131.293, 1.31],
    ["Cs", 132.90545196, 2.32], ["Ba", 137.327, 1.96], ["La", 138.90547, 1.8],
    ["Ce", 140.116, 1.63], ["Pr", 140.90766, 1.76], ["Nd", 144.242, 1.74],
    ["Pm", 144.91276, 1.73], ["Sm", 150.36, 1.72], ["Eu", 151.964, 1.68],
    ["Gd", 157.249, 1.69], ["Tb", 158.925354, 1.68], ["Dy", 162.5, 1.67],
    ["Ho", 164.930329, 1.66], ["Er", 167.259, 1.65], ["Tm", 168.934219, 1.64],
    ["Yb", 173.045, 1.7], ["Lu", 174.96669, 1.62], ["Hf", 178.486, 1.52],
    ["Ta", 180.94788, 1.46], ["W", 183.84, 1.37], ["Re", 186.207, 1.31],
    ["Os", 190.23, 1.29], ["Ir", 192.217, 1.22], ["Pt", 195.084, 1.23],
    ["Au", 196.96657, 1.24], ["Hg", 200.592, 1.33], ["Tl", 204.38, 1.44],
    ["Pb", 207.2, 1.44], ["Bi", 208.9804, 1.51], ["Po", 208.98243, 1.45],
    ["At", 209.98715, 1.47], ["Rn", 222.01758, 1.42], ["Fr", 223.01973, 2.23],
    ["Ra", 226.02541, 2.01], ["Ac", 227.02775, 1.86], ["Th", 232.0377, 1.75],
    ["Pa", 231.03588, 1.69], ["U", 238.02891, 1.7], ["Np", 237.048172, 1.71],
    ["Pu", 244.0642, 1.72], ["Am", 243.06138, 1.66], ["Cm", 247.07035, 1.66],
    ["Bk", 247.07031, 1.68], ["Cf", 251.07959, 1.68], ["Es", 252.083, 1.65],
    ["Fm", 257.09511, 1.67], ["Md", 258.09843, 1.73], ["No", 259.101, 1.76],
    ["Lr", 266.12, 1.61], ["Rf", 267.122, 1.57], ["Db", 268.126, 1.49],
    ["Sg", 269.128, 1.43], ["Bh", 270.133, 1.41], ["Hs", 269.1336, 1.34],
    ["Mt", 277.154, 1.29], ["Ds", 282.166, 1.28], ["Rg", 282.169, 1.21],
    ["Cn", 286.179, 1.22], ["Nh", 286.182, 1.36], ["Fl", 290.192, 1.43],
    ["Mc", 290.196, 1.62], ["Lv", 293.205, 1.75], ["Ts", 294.211, 1.65],
    ["Og", 295.216, 1.57],
  ] /* @xm-standalone-end */;

  const ELEMENTS_BY_LOWER = new Map();
  const ELEMENTS_BY_Z = new Map();
  for (let idx = 0; idx < ELEMENT_ROWS.length; idx++) {
    const row = ELEMENT_ROWS[idx];
    const rec = {
      z: idx + 1,
      symbol: row[0],
      mass: row[1],
      cov: row[2],
    };
    ELEMENTS_BY_LOWER.set(row[0].toLowerCase(), rec);
    ELEMENTS_BY_Z.set(idx + 1, rec);
  }

  function getElementRecordJS(identifier) {
    if (typeof identifier === "number" && Number.isInteger(identifier)) {
      const rec = ELEMENTS_BY_Z.get(identifier);
      if (rec) return rec;
    } else if (typeof identifier === "string") {
      const key = identifier.trim().toLowerCase();
      const rec = ELEMENTS_BY_LOWER.get(key);
      if (rec) return rec;
    }
    throw new Error(`Unknown chemical element identifier: ${String(identifier)}`);
  }

  function canonicalSymbolJS(identifier) {
    return getElementRecordJS(identifier).symbol;
  }

  function getAtomicMassJS(identifier) {
    return getElementRecordJS(identifier).mass;
  }

  function getCovalentRadiusJS(identifier) {
    return getElementRecordJS(identifier).cov;
  }

  // -------------------------------------------------------------------------
  // Python-Exact Rounding, Modular Arithmetic & NumPy PCG64 Seeded PRNG
  // -------------------------------------------------------------------------

  function pyRound(val) {
    const x = Number(val);
    if (!Number.isFinite(x)) throw new Error("Cannot round non-finite value.");
    const fl = Math.floor(x);
    const diff = x - fl;
    if (diff < 0.5) return fl;
    if (diff > 0.5) return fl + 1;
    return fl % 2 === 0 ? fl : fl + 1;
  }

  function pyFloorDiv(a, b) {
    return Math.floor(a / b);
  }

  function pyMod(a, b) {
    const r = a - Math.floor(a / b) * b;
    return Object.is(r, -0) ? 0 : r;
  }

  function pyMod1(x) {
    const r = x - Math.floor(x);
    if (r >= 1.0 || r < 0.0 || Object.is(r, -0)) return 0.0;
    return r;
  }

  function cleanFracScalar(val, tol = 1e-9) {
    let w = pyMod1(val);
    if (Math.abs(w - 1.0) <= tol || Math.abs(w) <= tol) w = 0.0;
    return w;
  }

  function cleanFracVec(vec, tol = 1e-9) {
    return [
      cleanFracScalar(vec[0], tol),
      cleanFracScalar(vec[1], tol),
      cleanFracScalar(vec[2], tol),
    ];
  }

  function gcdInt(a, b) {
    let x = Math.abs(Math.trunc(a));
    let y = Math.abs(Math.trunc(b));
    while (y !== 0) {
      const t = x % y;
      x = y;
      y = t;
    }
    return x;
  }

  function gcd3Int(a, b, c) {
    return gcdInt(gcdInt(a, b), c);
  }

  function extGcdPy(aVal, bVal) {
    let oldR = Math.trunc(aVal);
    let rCur = Math.trunc(bVal);
    let oldS = 1;
    let sCur = 0;
    let oldT = 0;
    let tCur = 1;
    while (rCur !== 0) {
      const quo = pyFloorDiv(oldR, rCur);
      const nextR = oldR - quo * rCur;
      oldR = rCur;
      rCur = nextR;
      const nextS = oldS - quo * sCur;
      oldS = sCur;
      sCur = nextS;
      const nextT = oldT - quo * tCur;
      oldT = tCur;
      tCur = nextT;
    }
    return oldR < 0 ? [-oldR, -oldS, -oldT] : [oldR, oldS, oldT];
  }

  const MASK32_BI = 0xFFFFFFFFn;
  const MASK64_BI = 0xFFFFFFFFFFFFFFFFn;
  const MASK128_BI = (1n << 128n) - 1n;
  const PCG_MULT_BI = (2549297995355413924n << 64n) | 4865540595714422341n;

  function createNumpyPCG64(seedInput) {
    const sNum = seedInput === null || seedInput === undefined ? 0 : Number(seedInput);
    if (!Number.isFinite(sNum) || !Number.isInteger(sNum)) {
      throw new Error(`RNG seed must be an integer, got ${String(seedInput)}.`);
    }
    let sBi = BigInt(Math.abs(Math.trunc(sNum)));
    const words = [];
    if (sBi === 0n) {
      words.push(0n);
    } else {
      while (sBi > 0n) {
        words.push(sBi & MASK32_BI);
        sBi >>= 32n;
      }
    }
    let hashConst = 0x43b0d7e5n;
    function hashmix(vIn) {
      let v = (vIn ^ hashConst) & MASK32_BI;
      hashConst = (hashConst * 0x931e8875n) & MASK32_BI;
      v = (v * hashConst) & MASK32_BI;
      v = (v ^ (v >> 16n)) & MASK32_BI;
      return v;
    }
    function mix(x, y) {
      const lx = (0xca01f9ddn * x) & MASK32_BI;
      const ry = (0x4973f715n * y) & MASK32_BI;
      let res = (lx - ry) & MASK32_BI;
      res = (res ^ (res >> 16n)) & MASK32_BI;
      return res;
    }
    const pool = [0n, 0n, 0n, 0n];
    for (let i = 0; i < 4; i++) {
      pool[i] = hashmix(i < words.length ? words[i] : 0n);
    }
    for (let iSrc = 0; iSrc < 4; iSrc++) {
      for (let iDst = 0; iDst < 4; iDst++) {
        if (iSrc !== iDst) {
          pool[iDst] = mix(pool[iDst], hashmix(pool[iSrc]));
        }
      }
    }
    for (let iSrc = 4; iSrc < words.length; iSrc++) {
      for (let iDst = 0; iDst < 4; iDst++) {
        pool[iDst] = mix(pool[iDst], hashmix(words[iSrc]));
      }
    }
    const out32 = [];
    let hashConstB = 0x8b51f9ddn;
    for (let i = 0; i < 8; i++) {
      let dv = (pool[i % 4] ^ hashConstB) & MASK32_BI;
      hashConstB = (hashConstB * 0x58f38dedn) & MASK32_BI;
      dv = (dv * hashConstB) & MASK32_BI;
      dv = (dv ^ (dv >> 16n)) & MASK32_BI;
      out32.push(dv);
    }
    const u64 = [];
    for (let k = 0; k < 4; k++) {
      u64.push(out32[2 * k] | (out32[2 * k + 1] << 32n));
    }
    const initState = (u64[0] << 64n) | u64[1];
    const initSeq = (u64[2] << 64n) | u64[3];
    const inc = ((initSeq << 1n) | 1n) & MASK128_BI;
    let state = 0n;
    state = (state * PCG_MULT_BI + inc) & MASK128_BI;
    state = (state + initState) & MASK128_BI;
    state = (state * PCG_MULT_BI + inc) & MASK128_BI;
    let hasUint32 = false;
    let cachedUint32 = 0n;

    function nextUint64() {
      state = (state * PCG_MULT_BI + inc) & MASK128_BI;
      const xored = ((state >> 64n) ^ state) & MASK64_BI;
      const rot = state >> 122n;
      const negRot = (64n - rot) & 63n;
      return ((xored >> rot) | ((xored << negRot) & MASK64_BI)) & MASK64_BI;
    }

    function nextUint32() {
      if (hasUint32) {
        hasUint32 = false;
        return cachedUint32;
      }
      const nxt = nextUint64();
      hasUint32 = true;
      cachedUint32 = (nxt >> 32n) & MASK32_BI;
      return nxt & MASK32_BI;
    }

    function randomBoundedInclusive(maxIncl) {
      if (maxIncl <= 0) return 0;
      const maxBi = BigInt(maxIncl);
      let mask = maxBi;
      mask |= mask >> 1n;
      mask |= mask >> 2n;
      mask |= mask >> 4n;
      mask |= mask >> 8n;
      mask |= mask >> 16n;
      if (maxBi <= MASK32_BI) {
        for (;;) {
          const val = nextUint32() & mask;
          if (val <= maxBi) return Number(val);
        }
      }
      mask |= mask >> 32n;
      for (;;) {
        const val = nextUint64() & mask;
        if (val <= maxBi) return Number(val);
      }
    }

    function permutation(arr) {
      const out = Array.from(arr);
      for (let i = out.length - 1; i > 0; i--) {
        const j = randomBoundedInclusive(i);
        const tmp = out[i];
        out[i] = out[j];
        out[j] = tmp;
      }
      return out;
    }

    function choiceWithoutReplacement(nTotal, kPick) {
      if (kPick <= 0) return [];
      if (kPick >= nTotal) {
        return Array.from({ length: nTotal }, (_, idx) => idx);
      }
      const pop = Array.from({ length: nTotal }, (_, idx) => idx);
      for (let i = nTotal - 1; i >= nTotal - kPick; i--) {
        const j = randomBoundedInclusive(i);
        const tmp = pop[i];
        pop[i] = pop[j];
        pop[j] = tmp;
      }
      return pop.slice(nTotal - kPick);
    }

    return {
      nextUint64,
      nextUint32,
      randomBoundedInclusive,
      permutation,
      choiceWithoutReplacement,
    };
  }

  // -------------------------------------------------------------------------
  // Self-Contained Float64 3x3 Matrix, LLL Reduction & MIC Geometry Math
  // -------------------------------------------------------------------------

  function dot3(a, b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  }

  function cross3(a, b) {
    return [
      a[1] * b[2] - a[2] * b[1],
      a[2] * b[0] - a[0] * b[2],
      a[0] * b[1] - a[1] * b[0],
    ];
  }

  function norm3(a) {
    return Math.hypot(a[0], a[1], a[2]);
  }

  function det3x3(m) {
    return (
      m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
      m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
      m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    );
  }

  function transpose3x3(m) {
    return [
      [m[0][0], m[1][0], m[2][0]],
      [m[0][1], m[1][1], m[2][1]],
      [m[0][2], m[1][2], m[2][2]],
    ];
  }

  function matMul3x3(a, b) {
    const out = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) {
        out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
      }
    }
    return out;
  }

  function matMul3x3T(a, b) {
    // Computes A @ B.T
    const out = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) {
        out[i][j] = a[i][0] * b[j][0] + a[i][1] * b[j][1] + a[i][2] * b[j][2];
      }
    }
    return out;
  }

  function vecMat3x3(v, m) {
    // Row vector v @ M
    return [
      v[0] * m[0][0] + v[1] * m[1][0] + v[2] * m[2][0],
      v[0] * m[0][1] + v[1] * m[1][1] + v[2] * m[2][1],
      v[0] * m[0][2] + v[1] * m[1][2] + v[2] * m[2][2],
    ];
  }

  function matVec3x3(m, v) {
    // Column vector M @ v
    return [
      m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
      m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
      m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ];
  }

  function inv3x3(m) {
    if (!m || m.length !== 3) return null;
    const a = [
      [Number(m[0][0]), Number(m[0][1]), Number(m[0][2]), 1, 0, 0],
      [Number(m[1][0]), Number(m[1][1]), Number(m[1][2]), 0, 1, 0],
      [Number(m[2][0]), Number(m[2][1]), Number(m[2][2]), 0, 0, 1],
    ];
    for (let col = 0; col < 3; col++) {
      let piv = col;
      let maxAbs = Math.abs(a[col][col]);
      for (let r = col + 1; r < 3; r++) {
        const v = Math.abs(a[r][col]);
        if (v > maxAbs) {
          maxAbs = v;
          piv = r;
        }
      }
      if (maxAbs < 1e-13 || !Number.isFinite(maxAbs)) return null;
      if (piv !== col) {
        const tmp = a[col];
        a[col] = a[piv];
        a[piv] = tmp;
      }
      for (let r = col + 1; r < 3; r++) {
        const f = a[r][col] / a[col][col];
        a[r][col] = 0;
        for (let c = col + 1; c < 6; c++) {
          a[r][c] -= f * a[col][c];
        }
      }
    }
    const inv = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (let rhs = 0; rhs < 3; rhs++) {
      for (let r = 2; r >= 0; r--) {
        let s = a[r][3 + rhs];
        for (let c = r + 1; c < 3; c++) {
          s -= a[r][c] * inv[c][rhs];
        }
        inv[r][rhs] = s / a[r][r];
      }
    }
    return inv;
  }

  function inv2x2(m) {
    const det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    if (Math.abs(det) < 1e-15) return null;
    const invD = 1.0 / det;
    return [
      [m[1][1] * invD, -m[0][1] * invD],
      [-m[1][0] * invD, m[0][0] * invD],
    ];
  }

  function invSmallSquare(m) {
    const n = m.length;
    if (n === 1) {
      if (Math.abs(m[0][0]) <= 1e-18) return null;
      return [[1.0 / m[0][0]]];
    }
    if (n === 2) return inv2x2(m);
    if (n === 3) return inv3x3(m);
    return null;
  }

  function solve3x3(mat, rhs) {
    const inv = inv3x3(mat);
    if (!inv) return null;
    return matVec3x3(inv, rhs);
  }

  function jacobiEigenSymmetric3x3(symMat) {
    const a = [
      [symMat[0][0], symMat[0][1], symMat[0][2]],
      [symMat[1][0], symMat[1][1], symMat[1][2]],
      [symMat[2][0], symMat[2][1], symMat[2][2]],
    ];
    const v = [
      [1.0, 0.0, 0.0],
      [0.0, 1.0, 0.0],
      [0.0, 0.0, 1.0],
    ];
    for (let iter = 0; iter < 64; iter++) {
      let p = 0;
      let q = 1;
      let maxOff = Math.abs(a[0][1]);
      if (Math.abs(a[0][2]) > maxOff) {
        maxOff = Math.abs(a[0][2]);
        p = 0;
        q = 2;
      }
      if (Math.abs(a[1][2]) > maxOff) {
        maxOff = Math.abs(a[1][2]);
        p = 1;
        q = 2;
      }
      if (maxOff < 1e-16) break;
      const app = a[p][p];
      const aqq = a[q][q];
      const apq = a[p][q];
      const tau = (aqq - app) / (2.0 * apq);
      const t = tau >= 0.0
        ? 1.0 / (tau + Math.hypot(1.0, tau))
        : -1.0 / (-tau + Math.hypot(1.0, tau));
      const c = 1.0 / Math.hypot(1.0, t);
      const s = t * c;
      a[p][p] = app - t * apq;
      a[q][q] = aqq + t * apq;
      a[p][q] = 0.0;
      a[q][p] = 0.0;
      for (let r = 0; r < 3; r++) {
        if (r !== p && r !== q) {
          const arp = a[r][p];
          const arq = a[r][q];
          a[r][p] = c * arp - s * arq;
          a[p][r] = a[r][p];
          a[r][q] = s * arp + c * arq;
          a[q][r] = a[r][q];
        }
        const vrp = v[r][p];
        const vrq = v[r][q];
        v[r][p] = c * vrp - s * vrq;
        v[r][q] = s * vrp + c * vrq;
      }
    }
    return {
      eigvals: [a[0][0], a[1][1], a[2][2]],
      eigvecs: v, // columns are eigenvectors, matching np.linalg.eigh
    };
  }

  function cellparToCellJS(a, b, c, alpha = 90.0, beta = 90.0, gamma = 90.0) {
    if (
      root.XMCrystIO &&
      typeof root.XMCrystIO.cellparToCell === "function" &&
      typeof a === "object"
    ) {
      return root.XMCrystIO.cellparToCell(a);
    }
    let aL = a;
    let bL = b;
    let cL = c;
    let alDeg = alpha;
    let beDeg = beta;
    let gaDeg = gamma;
    if (Array.isArray(a)) {
      [aL, bL, cL, alDeg = 90.0, beDeg = 90.0, gaDeg = 90.0] = a;
    } else if (a && typeof a === "object") {
      aL = a.a;
      bL = a.b;
      cL = a.c;
      alDeg = a.alpha ?? 90.0;
      beDeg = a.beta ?? 90.0;
      gaDeg = a.gamma ?? 90.0;
    }
    aL = Number(aL);
    bL = Number(bL);
    cL = Number(cL);
    alDeg = Number(alDeg);
    beDeg = Number(beDeg);
    gaDeg = Number(gaDeg);
    if (
      !(aL > 0.0 && bL > 0.0 && cL > 0.0) ||
      !(alDeg > 0.0 && alDeg < 180.0 &&
        beDeg > 0.0 && beDeg < 180.0 &&
        gaDeg > 0.0 && gaDeg < 180.0)
    ) {
      throw new Error(
        "Cell lengths must be > 0 and angles strictly within (0, 180) deg."
      );
    }
    const al = (alDeg * Math.PI) / 180.0;
    const be = (beDeg * Math.PI) / 180.0;
    const ga = (gaDeg * Math.PI) / 180.0;
    const cosAl = Math.abs(Math.cos(al)) < 1e-14 ? 0.0 : Math.cos(al);
    const cosBe = Math.abs(Math.cos(be)) < 1e-14 ? 0.0 : Math.cos(be);
    const cosGa = Math.abs(Math.cos(ga)) < 1e-14 ? 0.0 : Math.cos(ga);
    const volFactor =
      1.0 -
      cosAl * cosAl -
      cosBe * cosBe -
      cosGa * cosGa +
      2.0 * cosAl * cosBe * cosGa;
    if (!(volFactor > 1e-12)) {
      throw new Error(
        "Cell angles do not form a valid 3D parallelepiped (zero volume)."
      );
    }
    const sinGa = Math.sin(ga);
    const va = [aL, 0.0, 0.0];
    const vb = [bL * cosGa, bL * sinGa, 0.0];
    const cx = cL * cosBe;
    let cy = (cL * (cosAl - cosBe * cosGa)) / sinGa;
    if (Math.abs(cy) < 1e-14) cy = 0.0;
    const cz = (cL * Math.sqrt(volFactor)) / sinGa;
    return [va, vb, [cx, cy, cz]];
  }

  function cellToCellparJS(cell) {
    if (root.XMCrystIO && typeof root.XMCrystIO.cellToCellpar === "function") {
      return root.XMCrystIO.cellToCellpar(cell);
    }
    if (!cell || cell.length !== 3) {
      throw new Error("cellToCellparJS requires a (3, 3) cell matrix.");
    }
    const aL = norm3(cell[0]);
    const bL = norm3(cell[1]);
    const cL = norm3(cell[2]);
    const clamp = (x) => Math.max(-1.0, Math.min(1.0, x));
    const alpha = (Math.acos(clamp(dot3(cell[1], cell[2]) / Math.max(bL * cL, 1e-12))) * 180.0) / Math.PI;
    const beta = (Math.acos(clamp(dot3(cell[0], cell[2]) / Math.max(aL * cL, 1e-12))) * 180.0) / Math.PI;
    const gamma = (Math.acos(clamp(dot3(cell[0], cell[1]) / Math.max(aL * bL, 1e-12))) * 180.0) / Math.PI;
    return [aL, bL, cL, alpha, beta, gamma];
  }

  function coerceCellMatrixJS(cell) {
    if (!Array.isArray(cell)) {
      throw new Error("Expected cell array of shape (3, 3), (3,), or (6,).");
    }
    if (cell.length === 3 && Array.isArray(cell[0])) {
      const mat = cell.map((row) => {
        if (!Array.isArray(row) || row.length !== 3) {
          throw new Error("Expected cell shape (3, 3).");
        }
        return row.map((v) => {
          const num = Number(v);
          if (!Number.isFinite(num)) throw new Error("Cell matrix must be finite.");
          return num;
        });
      });
      if (Math.abs(det3x3(mat)) < 1e-12) {
        throw new Error("Cell matrix is singular.");
      }
      return mat;
    }
    if (cell.length === 3 && !Array.isArray(cell[0])) {
      return cellparToCellJS(
        Number(cell[0]),
        Number(cell[1]),
        Number(cell[2]),
        90.0,
        90.0,
        90.0
      );
    }
    if (cell.length === 6 && !Array.isArray(cell[0])) {
      return cellparToCellJS(
        Number(cell[0]),
        Number(cell[1]),
        Number(cell[2]),
        Number(cell[3]),
        Number(cell[4]),
        Number(cell[5])
      );
    }
    throw new Error("Expected cell shape (3, 3), (3,), or (6,).");
  }

  function gramSchmidtRows(mat) {
    const nVec = mat.length;
    const ortho = Array.from({ length: nVec }, () => [0.0, 0.0, 0.0]);
    const mu = Array.from({ length: nVec }, (_, i) =>
      Array.from({ length: nVec }, (__, j) => (i === j ? 1.0 : 0.0))
    );
    for (let i = 0; i < nVec; i++) {
      const vec = [mat[i][0], mat[i][1], mat[i][2]];
      for (let j = 0; j < i; j++) {
        const denom = dot3(ortho[j], ortho[j]);
        if (denom > 1e-18) {
          mu[i][j] = dot3(mat[i], ortho[j]) / denom;
          vec[0] -= mu[i][j] * ortho[j][0];
          vec[1] -= mu[i][j] * ortho[j][1];
          vec[2] -= mu[i][j] * ortho[j][2];
        }
      }
      ortho[i] = vec;
    }
    return { ortho, mu };
  }

  function lllReduceWithTransformJS(basis, delta = 0.75) {
    if (!(Number.isFinite(delta) && delta > 0.25 && delta < 1.0)) {
      throw new Error("LLL delta parameter must lie strictly within (0.25, 1.0).");
    }
    if (!Array.isArray(basis) || basis.length < 1 || basis.length > 3) {
      throw new Error("Expected (M, 3) lattice basis with 1 <= M <= 3.");
    }
    const nVec = basis.length;
    const red = basis.map((row) => {
      if (!Array.isArray(row) || row.length !== 3) {
        throw new Error("Expected (M, 3) lattice basis.");
      }
      return row.map((v) => {
        const num = Number(v);
        if (!Number.isFinite(num)) throw new Error("Lattice basis must be finite.");
        return num;
      });
    });
    const uMat = Array.from({ length: nVec }, (_, i) =>
      Array.from({ length: nVec }, (__, j) => (i === j ? 1 : 0))
    );
    if (nVec <= 1) return { reducedBasis: red, uMatrix: uMat };

    let k = 1;
    let iters = 0;
    while (k < nVec && iters < 1000) {
      iters += 1;
      let gs = gramSchmidtRows(red);
      for (let j = k - 1; j >= 0; j--) {
        const q = pyRound(gs.mu[k][j]);
        if (q !== 0) {
          red[k][0] -= q * red[j][0];
          red[k][1] -= q * red[j][1];
          red[k][2] -= q * red[j][2];
          for (let c = 0; c < nVec; c++) {
            uMat[k][c] -= q * uMat[j][c];
          }
          gs = gramSchmidtRows(red);
        }
      }
      const lhs = dot3(gs.ortho[k], gs.ortho[k]);
      const rhs = (delta - gs.mu[k][k - 1] * gs.mu[k][k - 1]) *
        dot3(gs.ortho[k - 1], gs.ortho[k - 1]);
      if (lhs < rhs) {
        const tmpR = red[k];
        red[k] = red[k - 1];
        red[k - 1] = tmpR;
        const tmpU = uMat[k];
        uMat[k] = uMat[k - 1];
        uMat[k - 1] = tmpU;
        k = Math.max(k - 1, 1);
      } else {
        k += 1;
      }
    }
    return { reducedBasis: red, uMatrix: uMat };
  }

  function lllReduceCellJS(cell, delta = 0.75) {
    return lllReduceWithTransformJS(cell, delta).reducedBasis;
  }

  function integerShiftGridJS(bounds) {
    const dims = bounds.length;
    if (dims === 1) {
      const out = [];
      for (let i = -bounds[0]; i <= bounds[0]; i++) out.push([i]);
      return out;
    }
    if (dims === 2) {
      const out = [];
      for (let i = -bounds[0]; i <= bounds[0]; i++) {
        for (let j = -bounds[1]; j <= bounds[1]; j++) out.push([i, j]);
      }
      return out;
    }
    const out = [];
    for (let i = -bounds[0]; i <= bounds[0]; i++) {
      for (let j = -bounds[1]; j <= bounds[1]; j++) {
        for (let k = -bounds[2]; k <= bounds[2]; k++) out.push([i, j, k]);
      }
    }
    return out;
  }

  function minimumImageVectorJS(vec, cell, pbc) {
    const isSingle = Array.isArray(vec) && vec.length === 3 && !Array.isArray(vec[0]);
    if (
      isSingle &&
      root.XMCrystIO &&
      typeof root.XMCrystIO.minimumImageVectorJS === "function" &&
      cell &&
      pbc
    ) {
      return root.XMCrystIO.minimumImageVectorJS(cell, pbc, vec);
    }
    const active = [];
    if (cell && pbc) {
      for (let ax = 0; ax < 3; ax++) {
        if (pbc[ax]) active.push(ax);
      }
    }
    if (!active.length) {
      return isSingle ? vec.slice() : vec.map((r) => r.slice());
    }
    const basisP = lllReduceCellJS(active.map((ax) => cell[ax]));
    const mDim = basisP.length;
    const gram = Array.from({ length: mDim }, (_, i) =>
      Array.from({ length: mDim }, (__, j) => dot3(basisP[i], basisP[j]))
    );
    const gInv = invSmallSquare(gram);
    if (!gInv) {
      throw new Error("Periodic lattice vectors are linearly dependent.");
    }

    const rows = isSingle ? [vec] : vec;
    if (!rows.length) return [];

    const w0List = [];
    const vPerpList = [];
    const w0SqList = [];
    let rSqMax = 0.0;

    for (let r = 0; r < rows.length; r++) {
      const v = rows[r];
      const vDotB = basisP.map((bRow) => dot3(v, bRow));
      const fracP = Array.from({ length: mDim }, (_, i) => {
        let s = 0.0;
        for (let j = 0; j < mDim; j++) s += vDotB[j] * gInv[j][i];
        return s;
      });
      const rFrac = fracP.map((fp) => fp - pyRound(fp));
      const proj = [0.0, 0.0, 0.0];
      const w0 = [0.0, 0.0, 0.0];
      for (let k = 0; k < mDim; k++) {
        proj[0] += fracP[k] * basisP[k][0];
        proj[1] += fracP[k] * basisP[k][1];
        proj[2] += fracP[k] * basisP[k][2];
        w0[0] += rFrac[k] * basisP[k][0];
        w0[1] += rFrac[k] * basisP[k][1];
        w0[2] += rFrac[k] * basisP[k][2];
      }
      const vPerp = [v[0] - proj[0], v[1] - proj[1], v[2] - proj[2]];
      const w0Sq = dot3(w0, w0);
      if (w0Sq > rSqMax) rSqMax = w0Sq;
      w0List.push(w0);
      vPerpList.push(vPerp);
      w0SqList.push(w0Sq);
    }

    const bounds = Array.from({ length: mDim }, (_, k) =>
      Math.ceil(0.5 + Math.sqrt(Math.max(gInv[k][k], 0.0) * rSqMax) + 1e-9)
    );
    const shifts = integerShiftGridJS(bounds);
    const shiftCart = shifts.map((sh) => {
      const sc = [0.0, 0.0, 0.0];
      for (let k = 0; k < mDim; k++) {
        sc[0] += sh[k] * basisP[k][0];
        sc[1] += sh[k] * basisP[k][1];
        sc[2] += sh[k] * basisP[k][2];
      }
      return sc;
    });
    const shiftSq = shiftCart.map((sc) => dot3(sc, sc));

    const out = [];
    for (let r = 0; r < rows.length; r++) {
      const w0 = w0List[r];
      const wSq = w0SqList[r];
      let bestIdx = 0;
      let bestDSq = Infinity;
      for (let s = 0; s < shiftCart.length; s++) {
        const dSq = wSq + 2.0 * dot3(w0, shiftCart[s]) + shiftSq[s];
        if (dSq < bestDSq) {
          bestDSq = dSq;
          bestIdx = s;
        }
      }
      const vp = vPerpList[r];
      const sc = shiftCart[bestIdx];
      out.push([
        vp[0] + w0[0] + sc[0],
        vp[1] + w0[1] + sc[1],
        vp[2] + w0[2] + sc[2],
      ]);
    }
    return isSingle ? out[0] : out;
  }

  function maxMinImageRadiusJS(cell, pbc = [true, true, true]) {
    const active = [];
    if (cell && pbc) {
      for (let ax = 0; ax < 3; ax++) {
        if (pbc[ax]) active.push(ax);
      }
    }
    if (!active.length) return Infinity;
    const basisP = lllReduceCellJS(active.map((ax) => cell[ax]));
    const mDim = basisP.length;
    const gram = Array.from({ length: mDim }, (_, i) =>
      Array.from({ length: mDim }, (__, j) => dot3(basisP[i], basisP[j]))
    );
    const gInv = invSmallSquare(gram);
    if (!gInv) {
      throw new Error("Periodic lattice vectors are linearly dependent.");
    }
    let rGuess = Infinity;
    for (let k = 0; k < mDim; k++) {
      rGuess = Math.min(rGuess, norm3(basisP[k]));
    }
    const bounds = Array.from({ length: mDim }, (_, k) =>
      Math.ceil(Math.sqrt(Math.max(gInv[k][k], 0.0)) * rGuess + 1.0)
    );
    const shifts = integerShiftGridJS(bounds);
    let minLen = Infinity;
    for (const sh of shifts) {
      if (sh.every((v) => v === 0)) continue;
      const sc = [0.0, 0.0, 0.0];
      for (let k = 0; k < mDim; k++) {
        sc[0] += sh[k] * basisP[k][0];
        sc[1] += sh[k] * basisP[k][1];
        sc[2] += sh[k] * basisP[k][2];
      }
      const len = norm3(sc);
      if (len < minLen) minLen = len;
    }
    return 0.5 * minLen;
  }

  function wignerSeitzDiameterJS(cell, pbc = [true, true, true]) {
    if (
      root.XMCrystIO &&
      typeof root.XMCrystIO.wignerSeitzDiameterJS === "function"
    ) {
      return root.XMCrystIO.wignerSeitzDiameterJS(cell, pbc);
    }
    const rad = maxMinImageRadiusJS(cell, pbc);
    return Number.isFinite(rad) ? 2.0 * rad : null;
  }

  function bestFractionalShiftJS(fracCoords, axes = [0, 1]) {
    const shift = [0.0, 0.0, 0.0];
    if (!fracCoords || !fracCoords.length) return shift;
    for (const ax of axes) {
      const fs = fracCoords.map((f) => pyMod1(f[ax])).sort((u, v) => u - v);
      let widestIdx = 0;
      let widestGap = -Infinity;
      for (let k = 0; k < fs.length; k++) {
        const nextVal = k + 1 < fs.length ? fs[k + 1] : fs[0] + 1.0;
        const gap = nextVal - fs[k];
        if (gap > widestGap) {
          widestGap = gap;
          widestIdx = k;
        }
      }
      shift[ax] = -pyMod1(fs[widestIdx] + 0.5 * widestGap);
      if (Object.is(shift[ax], -0)) shift[ax] = 0.0;
    }
    return shift;
  }

  // -------------------------------------------------------------------------
  // Structure Representation, Lineage, Hill Formula & JSON Serialization
  // -------------------------------------------------------------------------

  function deepCloneJSON(val) {
    if (val === null || val === undefined || typeof val !== "object") return val;
    if (Array.isArray(val)) return val.map(deepCloneJSON);
    const out = {};
    for (const k of Object.keys(val)) {
      if (val[k] !== undefined) out[k] = deepCloneJSON(val[k]);
    }
    return out;
  }

  function computeCompositionCounts(symbols) {
    const counts = {};
    for (const sym of symbols) {
      counts[sym] = (counts[sym] || 0) + 1;
    }
    return counts;
  }

  function formatHillFormulaJS(symbols, opts = {}) {
    if (!symbols || !symbols.length) return "";
    const reduceFormula = Boolean(opts.reduceFormula ?? opts.reduce_formula ?? false);
    const useOccupancies = Boolean(opts.useOccupancies ?? opts.use_occupancies ?? false);
    const siteSpecies = opts.siteSpecies ?? opts.site_species ?? null;
    const occupancies = opts.occupancies ?? null;

    if (useOccupancies && (siteSpecies || occupancies)) {
      const fCounts = {};
      if (siteSpecies) {
        for (const sp of siteSpecies) {
          for (const [sym, occ] of Object.entries(sp)) {
            fCounts[sym] = (fCounts[sym] || 0.0) + Number(occ);
          }
        }
      } else if (occupancies) {
        for (let i = 0; i < symbols.length; i++) {
          fCounts[symbols[i]] = (fCounts[symbols[i]] || 0.0) + Number(occupancies[i]);
        }
      }
      const keys = Object.keys(fCounts);
      let ordered;
      if (Object.prototype.hasOwnProperty.call(fCounts, "C")) {
        ordered = ["C"];
        if (Object.prototype.hasOwnProperty.call(fCounts, "H")) ordered.push("H");
        ordered.push(...keys.filter((k) => k !== "C" && k !== "H").sort());
      } else {
        ordered = keys.sort();
      }
      return ordered
        .map((sym) => {
          const val = fCounts[sym];
          if (Math.abs(val - Math.round(val)) < 1e-2) {
            const iv = Math.round(val);
            return iv > 1 ? `${sym}${iv}` : sym;
          }
          return `${sym}${ Number(val.toPrecision(3)) }`;
        })
        .join("");
    }

    const counts = computeCompositionCounts(symbols);
    const keys = Object.keys(counts);
    let div = 1;
    if (reduceFormula && keys.length > 0) {
      div = counts[keys[0]];
      for (let i = 1; i < keys.length; i++) div = gcdInt(div, counts[keys[i]]);
      if (div < 1) div = 1;
    }
    let ordered;
    if (Object.prototype.hasOwnProperty.call(counts, "C")) {
      ordered = ["C"];
      if (Object.prototype.hasOwnProperty.call(counts, "H")) ordered.push("H");
      ordered.push(...keys.filter((k) => k !== "C" && k !== "H").sort());
    } else {
      ordered = keys.sort();
    }
    return ordered
      .map((sym) => {
        const c = Math.trunc(counts[sym] / div);
        return c > 1 ? `${sym}${c}` : sym;
      })
      .join("");
  }

  function validateSiteSpeciesJS(rawSpecies, nAtoms) {
    if (!Array.isArray(rawSpecies) || rawSpecies.length !== nAtoms) {
      throw new Error(`Expected site_species of length ${nAtoms}.`);
    }
    const normalized = [];
    const majoritySymbols = [];
    const totalOccs = [];
    for (let idx = 0; idx < nAtoms; idx++) {
      const entry = rawSpecies[idx];
      if (!entry || typeof entry !== "object" || Array.isArray(entry)) {
        throw new Error(`site_species[${idx}] must be a non-empty mapping.`);
      }
      const merged = {};
      const entries = Object.entries(entry);
      if (!entries.length) {
        throw new Error(`site_species[${idx}] must be non-empty.`);
      }
      for (const [rawSym, rawW] of entries) {
        const canonSym = canonicalSymbolJS(rawSym);
        const w = Number(rawW);
        if (!Number.isFinite(w) || w <= 0.0) {
          throw new Error(`Invalid occupancy weight at site ${idx}.`);
        }
        merged[canonSym] = (merged[canonSym] || 0.0) + w;
      }
      let tot = 0.0;
      for (const w of Object.values(merged)) tot += w;
      if (tot > 1.0 + 1e-6) {
        throw new Error(`Total site occupancy at site ${idx} exceeds 1.0.`);
      }
      const orderedPairs = Object.entries(merged).sort((a, b) => {
        const wa = Math.round(a[1] * 1e12);
        const wb = Math.round(b[1] * 1e12);
        if (wb !== wa) return wb - wa;
        return a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0;
      });
      const spObj = {};
      for (const [k, v] of orderedPairs) spObj[k] = v;
      normalized.push(spObj);
      majoritySymbols.push(orderedPairs[0][0]);
      totalOccs.push(Math.min(tot, 1.0));
    }
    return { normalized, majoritySymbols, totalOccs };
  }

  function normalizeBondEntryToObject(b) {
    if (Array.isArray(b)) {
      const sh = Array.isArray(b[3]) ? b[3] : [0, 0, 0];
      return {
        i: Math.trunc(Number(b[0])),
        j: Math.trunc(Number(b[1])),
        order: b[2] !== undefined ? Number(b[2]) : 1.0,
        shift: [Math.trunc(sh[0]), Math.trunc(sh[1]), Math.trunc(sh[2])],
        stereo: b[4] !== undefined ? String(b[4]) : "none",
      };
    }
    if (b && typeof b === "object") {
      const sh = Array.isArray(b.shift) ? b.shift : [0, 0, 0];
      return {
        i: Math.trunc(Number(b.i)),
        j: Math.trunc(Number(b.j)),
        order: b.order !== undefined ? Number(b.order) : 1.0,
        shift: [Math.trunc(sh[0]), Math.trunc(sh[1]), Math.trunc(sh[2])],
        stereo: b.stereo !== undefined ? String(b.stereo) : "none",
      };
    }
    throw new Error("Invalid bond entry.");
  }

  function bondObjectToViewerRow(bObj) {
    return [
      bObj.i,
      bObj.j,
      bObj.order,
      [bObj.shift[0], bObj.shift[1], bObj.shift[2]],
    ];
  }

  function normalizeStructureJS(raw) {
    if (!raw || typeof raw !== "object") {
      throw new Error("Structure must be a non-null object.");
    }
    if (!Array.isArray(raw.symbols) || !Array.isArray(raw.positions)) {
      throw new Error("Structure requires 'symbols' and 'positions' arrays.");
    }
    let symbols = raw.symbols.map((s) => canonicalSymbolJS(s));
    const nAtoms = symbols.length;
    if (raw.positions.length !== nAtoms) {
      throw new Error(
        `Expected positions length ${nAtoms}, got ${raw.positions.length}.`
      );
    }
    const positions = raw.positions.map((row) => {
      if (!Array.isArray(row) || row.length !== 3) {
        throw new Error("Each position must be a 3-element coordinate vector.");
      }
      const r0 = Number(row[0]);
      const r1 = Number(row[1]);
      const r2 = Number(row[2]);
      if (!Number.isFinite(r0) || !Number.isFinite(r1) || !Number.isFinite(r2)) {
        throw new Error("Atomic positions contain NaN or infinite values.");
      }
      return [r0, r1, r2];
    });

    const rawPbc = Array.isArray(raw.pbc) && raw.pbc.length === 3
      ? raw.pbc
      : [false, false, false];
    const pbc = [Boolean(rawPbc[0]), Boolean(rawPbc[1]), Boolean(rawPbc[2])];

    let cell = null;
    if (raw.cell !== null && raw.cell !== undefined) {
      if (!Array.isArray(raw.cell) || raw.cell.length !== 3) {
        throw new Error("Expected cell shape (3, 3).");
      }
      cell = raw.cell.map((row) => {
        if (!Array.isArray(row) || row.length !== 3) {
          throw new Error("Expected cell shape (3, 3).");
        }
        const c0 = Number(row[0]);
        const c1 = Number(row[1]);
        const c2 = Number(row[2]);
        if (!Number.isFinite(c0) || !Number.isFinite(c1) || !Number.isFinite(c2)) {
          throw new Error("Cell matrix contains NaN or infinite values.");
        }
        return [c0, c1, c2];
      });
      if ((pbc[0] || pbc[1] || pbc[2]) && Math.abs(det3x3(cell)) < 1e-12) {
        throw new Error("Periodic unit cell matrix is singular (zero volume).");
      }
    }

    const metadata = raw.metadata && typeof raw.metadata === "object"
      ? deepCloneJSON(raw.metadata)
      : {};

    // Persistent site_ids
    let siteIds = null;
    const rawSids = raw.site_ids !== undefined && raw.site_ids !== null
      ? raw.site_ids
      : (Array.isArray(metadata.site_ids) && metadata.site_ids.length === nAtoms
        ? metadata.site_ids
        : null);
    if (rawSids !== null) {
      if (!Array.isArray(rawSids) || rawSids.length !== nAtoms) {
        throw new Error(`Expected site_ids of length ${nAtoms}.`);
      }
      const seen = new Set();
      siteIds = rawSids.map((v) => {
        if (typeof v === "boolean") {
          throw new Error("site_ids must be integers, not booleans.");
        }
        const num = Number(v);
        if (!Number.isInteger(num) || num < 0) {
          throw new Error(`Invalid site_id ${String(v)}: must be integer >= 0.`);
        }
        if (seen.has(num)) {
          throw new Error(`Duplicate site_id ${num} in structure.`);
        }
        seen.add(num);
        return num;
      });
    } else {
      siteIds = Array.from({ length: nAtoms }, (_, i) => i);
    }
    metadata.site_ids = siteIds.slice();

    // Optional occupancies & site_species
    let occupancies = null;
    const rawOcc = raw.occupancies !== undefined && raw.occupancies !== null
      ? raw.occupancies
      : (Array.isArray(metadata.occupancies) && metadata.occupancies.length === nAtoms
        ? metadata.occupancies
        : null);
    if (rawOcc !== null) {
      if (!Array.isArray(rawOcc) || rawOcc.length !== nAtoms) {
        throw new Error(`Expected occupancies of length ${nAtoms}.`);
      }
      occupancies = rawOcc.map((v) => {
        const fv = Number(v);
        if (!Number.isFinite(fv) || fv < -1e-6 || fv > 1.0 + 1e-6) {
          throw new Error("Site occupancies must lie within [0.0, 1.0].");
        }
        return fv;
      });
      metadata.occupancies = occupancies.slice();
    } else {
      delete metadata.occupancies;
    }

    let siteSpecies = null;
    const rawSp = raw.site_species !== undefined
      ? raw.site_species
      : (metadata.site_species !== undefined ? metadata.site_species : null);
    if (rawSp !== null && rawSp !== undefined) {
      const spRes = validateSiteSpeciesJS(rawSp, nAtoms);
      siteSpecies = spRes.normalized;
      symbols = spRes.majoritySymbols;
      occupancies = spRes.totalOccs;
      metadata.site_species = deepCloneJSON(siteSpecies);
      metadata.occupancies = occupancies.slice();
    } else {
      delete metadata.site_species;
    }

    // Selective dynamics
    let selectiveDynamics = null;
    const rawSd = raw.selective_dynamics !== undefined && raw.selective_dynamics !== null
      ? raw.selective_dynamics
      : (Array.isArray(metadata.selective_dynamics) &&
        metadata.selective_dynamics.length === nAtoms
        ? metadata.selective_dynamics
        : null);
    if (rawSd !== null) {
      if (!Array.isArray(rawSd) || rawSd.length !== nAtoms) {
        throw new Error(`Expected selective_dynamics shape (${nAtoms}, 3).`);
      }
      selectiveDynamics = rawSd.map((row) => {
        if (!Array.isArray(row) || row.length !== 3) {
          throw new Error(`Expected selective_dynamics shape (${nAtoms}, 3).`);
        }
        return [Boolean(row[0]), Boolean(row[1]), Boolean(row[2])];
      });
      metadata.selective_dynamics = selectiveDynamics.map((r) => r.slice());
    } else {
      delete metadata.selective_dynamics;
    }

    const charges = raw.charges !== null && raw.charges !== undefined
      ? raw.charges.map((v) => Number(v))
      : null;
    if (charges && charges.length !== nAtoms) {
      throw new Error(`Expected charges length ${nAtoms}.`);
    }

    const velocities = raw.velocities !== null && raw.velocities !== undefined
      ? raw.velocities.map((r) => [Number(r[0]), Number(r[1]), Number(r[2])])
      : null;
    if (velocities && velocities.length !== nAtoms) {
      throw new Error(`Expected velocities shape (${nAtoms}, 3).`);
    }

    const forces = raw.forces !== null && raw.forces !== undefined
      ? raw.forces.map((r) => [Number(r[0]), Number(r[1]), Number(r[2])])
      : null;
    if (forces && forces.length !== nAtoms) {
      throw new Error(`Expected forces shape (${nAtoms}, 3).`);
    }

    let magneticMoments = null;
    if (raw.magnetic_moments !== null && raw.magnetic_moments !== undefined) {
      if (!Array.isArray(raw.magnetic_moments) || raw.magnetic_moments.length !== nAtoms) {
        throw new Error(`Expected magnetic_moments length ${nAtoms}.`);
      }
      if (nAtoms > 0 && Array.isArray(raw.magnetic_moments[0])) {
        magneticMoments = raw.magnetic_moments.map((r) => [
          Number(r[0]),
          Number(r[1]),
          Number(r[2]),
        ]);
      } else {
        magneticMoments = raw.magnetic_moments.map((v) => Number(v));
      }
    }

    const atomLabels = raw.atom_labels !== null && raw.atom_labels !== undefined
      ? raw.atom_labels.map((s) => String(s))
      : null;
    if (atomLabels && atomLabels.length !== nAtoms) {
      throw new Error(`Expected atom_labels length ${nAtoms}.`);
    }

    const energies = {};
    if (raw.energies && typeof raw.energies === "object") {
      for (const [k, v] of Object.entries(raw.energies)) {
        energies[String(k)] = Number(v);
      }
    }

    const rawBondSrc = Array.isArray(raw._bondObjects)
      ? raw._bondObjects
      : (Array.isArray(raw.bonds) ? raw.bonds : []);
    const bondObjects = rawBondSrc.map(normalizeBondEntryToObject);
    const viewerBonds = bondObjects.map(bondObjectToViewerRow);

    const out = {
      name: raw.name !== undefined ? String(raw.name) : undefined,
      source_sample: raw.source_sample !== undefined ? raw.source_sample : undefined,
      symbols,
      positions,
      cell,
      pbc,
      bonds: viewerBonds,
      charges,
      velocities,
      forces,
      energies,
      atom_labels: atomLabels,
      occupancies,
      magnetic_moments: magneticMoments,
      site_ids: siteIds,
      selective_dynamics: selectiveDynamics,
      site_species: siteSpecies,
      metadata,
      formula: formatHillFormulaJS(symbols),
      composition: computeCompositionCounts(symbols),
    };
    if (Array.isArray(raw.polyhedra)) {
      out.polyhedra = deepCloneJSON(raw.polyhedra);
    }
    Object.defineProperty(out, "_bondObjects", {
      value: bondObjects,
      enumerable: false,
      writable: true,
      configurable: true,
    });
    return out;
  }

  function cloneStructureJS(struct) {
    return normalizeStructureJS(struct);
  }

  function invalidateEditedStructureJS(struct) {
    // Invalidate stale cached bonds and polyhedra and refresh composition/formula
    struct.bonds = [];
    struct.polyhedra = [];
    if (struct.frames) delete struct.frames;
    Object.defineProperty(struct, "_bondObjects", {
      value: [],
      enumerable: false,
      writable: true,
      configurable: true,
    });
    struct.formula = formatHillFormulaJS(struct.symbols);
    struct.composition = computeCompositionCounts(struct.symbols);
    if (struct.metadata && Array.isArray(struct.site_ids)) {
      struct.metadata.site_ids = struct.site_ids.slice();
    }
    return struct;
  }

  function atomsToDictJS(struct) {
    const norm = normalizeStructureJS(struct);
    const cleanMeta = {};
    for (const [k, v] of Object.entries(norm.metadata || {})) {
      if (!RESERVED_META_KEYS.has(k)) {
        cleanMeta[String(k)] = deepCloneJSON(v);
      }
    }
    const bondObjs = Array.isArray(norm._bondObjects)
      ? norm._bondObjects
      : norm.bonds.map(normalizeBondEntryToObject);
    return {
      symbols: norm.symbols.slice(),
      positions: norm.positions.map((r) => [Number(r[0]), Number(r[1]), Number(r[2])]),
      cell: norm.cell
        ? norm.cell.map((r) => [Number(r[0]), Number(r[1]), Number(r[2])])
        : null,
      pbc: [Boolean(norm.pbc[0]), Boolean(norm.pbc[1]), Boolean(norm.pbc[2])],
      bonds: bondObjs.map((b) => ({
        i: b.i,
        j: b.j,
        order: Number(b.order),
        shift: [b.shift[0], b.shift[1], b.shift[2]],
        stereo: String(b.stereo || "none"),
      })),
      charges: norm.charges ? norm.charges.slice() : null,
      velocities: norm.velocities ? norm.velocities.map((r) => r.slice()) : null,
      forces: norm.forces ? norm.forces.map((r) => r.slice()) : null,
      energies: deepCloneJSON(norm.energies || {}),
      atom_labels: norm.atom_labels ? norm.atom_labels.slice() : null,
      occupancies: norm.occupancies ? norm.occupancies.slice() : null,
      magnetic_moments: norm.magnetic_moments
        ? deepCloneJSON(norm.magnetic_moments)
        : null,
      site_ids: norm.site_ids ? norm.site_ids.slice() : null,
      selective_dynamics: norm.selective_dynamics
        ? norm.selective_dynamics.map((r) => [Boolean(r[0]), Boolean(r[1]), Boolean(r[2])])
        : null,
      site_species: norm.site_species ? deepCloneJSON(norm.site_species) : null,
      metadata: cleanMeta,
    };
  }

  function atomsFromDictJS(payload) {
    if (!payload || typeof payload !== "object") {
      throw new Error("Serialized AtomsData must be an object.");
    }
    if (!Array.isArray(payload.symbols) || !Array.isArray(payload.positions)) {
      throw new Error("Serialized AtomsData requires 'symbols' and 'positions'.");
    }
    return normalizeStructureJS(payload);
  }

  // -------------------------------------------------------------------------
  // Per-Site Helpers & Cloning Utilities
  // -------------------------------------------------------------------------

  function getSiteIdsJS(struct) {
    if (Array.isArray(struct.site_ids) && struct.site_ids.length === struct.symbols.length) {
      return struct.site_ids.slice();
    }
    return Array.from({ length: struct.symbols.length }, (_, i) => i);
  }

  function nextAvailableSiteIdJS(struct) {
    const sids = getSiteIdsJS(struct);
    if (!sids.length) return 0;
    let mx = sids[0];
    for (let i = 1; i < sids.length; i++) {
      if (sids[i] > mx) mx = sids[i];
    }
    return mx + 1;
  }

  function resolveSiteIndexJS(struct, identifier, byIndex = false) {
    if (typeof identifier === "boolean") {
      throw new Error("Site identifier must be an integer, not boolean.");
    }
    const target = Number(identifier);
    if (!Number.isInteger(target)) {
      throw new Error(`Site identifier must be an integer, got ${String(identifier)}.`);
    }
    const nAtoms = struct.symbols.length;
    if (byIndex) {
      if (target < 0 || target >= nAtoms) {
        throw new Error(`Atom index ${target} out of range for ${nAtoms} atoms.`);
      }
      return target;
    }
    const sids = getSiteIdsJS(struct);
    const idx = sids.indexOf(target);
    if (idx < 0) {
      throw new Error(`site_id ${target} not found in structure.`);
    }
    return idx;
  }

  function hasPartialOccupancyJS(struct) {
    if (Array.isArray(struct.site_species)) {
      for (const sp of struct.site_species) {
        const vals = Object.values(sp);
        const tot = vals.reduce((a, b) => a + Number(b), 0.0);
        if (vals.length > 1 || tot < 1.0 - 1e-6) return true;
      }
    }
    if (Array.isArray(struct.occupancies)) {
      for (const occ of struct.occupancies) {
        if (Number(occ) < 1.0 - 1e-6) return true;
      }
    }
    return false;
  }

  function fractionalPositionsJS(struct) {
    if (!struct.cell) {
      throw new Error("Cannot compute fractional positions without a unit cell.");
    }
    const inv = inv3x3(struct.cell);
    if (!inv) {
      throw new Error("Unit cell matrix is singular (zero volume).");
    }
    return struct.positions.map((pos) => vecMat3x3(pos, inv));
  }

  function volumeJS(struct) {
    if (!struct.cell) return 0.0;
    return Math.abs(det3x3(struct.cell));
  }

  function subsetPerAtomFieldsJS(struct, indices, rotMatrix = null) {
    let vel = struct.velocities ? indices.map((i) => struct.velocities[i].slice()) : null;
    let frc = struct.forces ? indices.map((i) => struct.forces[i].slice()) : null;
    let mag = null;
    if (struct.magnetic_moments) {
      if (struct.magnetic_moments.length > 0 && Array.isArray(struct.magnetic_moments[0])) {
        mag = indices.map((i) => struct.magnetic_moments[i].slice());
      } else {
        mag = indices.map((i) => struct.magnetic_moments[i]);
      }
    }
    if (rotMatrix) {
      if (vel) vel = vel.map((v) => matVec3x3(rotMatrix, v));
      if (frc) frc = frc.map((v) => matVec3x3(rotMatrix, v));
      if (mag && mag.length > 0 && Array.isArray(mag[0])) {
        mag = mag.map((v) => matVec3x3(rotMatrix, v));
      }
    }
    return {
      charges: struct.charges ? indices.map((i) => struct.charges[i]) : null,
      velocities: vel,
      forces: frc,
      occupancies: struct.occupancies ? indices.map((i) => struct.occupancies[i]) : null,
      magnetic_moments: mag,
      atom_labels: struct.atom_labels ? indices.map((i) => struct.atom_labels[i]) : null,
      selective_dynamics: struct.selective_dynamics
        ? indices.map((i) => struct.selective_dynamics[i].slice())
        : null,
      site_species: struct.site_species
        ? indices.map((i) => deepCloneJSON(struct.site_species[i]))
        : null,
    };
  }

  function buildDerivedStructureJS(base, overrides) {
    const outSyms = overrides.symbols !== undefined
      ? overrides.symbols.slice()
      : base.symbols.slice();
    const sameLen = outSyms.length === base.symbols.length;
    const raw = {
      name: base.name,
      source_sample: base.source_sample,
      symbols: outSyms,
      positions: overrides.positions !== undefined
        ? overrides.positions
        : base.positions.map((r) => r.slice()),
      cell: overrides.cell !== undefined
        ? overrides.cell
        : (base.cell ? base.cell.map((r) => r.slice()) : null),
      pbc: overrides.pbc !== undefined ? overrides.pbc : base.pbc.slice(),
      bonds: [],
      charges: overrides.charges !== undefined
        ? overrides.charges
        : (sameLen && base.charges ? base.charges.slice() : null),
      velocities: overrides.velocities !== undefined
        ? overrides.velocities
        : (sameLen && base.velocities ? base.velocities.map((r) => r.slice()) : null),
      forces: overrides.forces !== undefined
        ? overrides.forces
        : (sameLen && base.forces ? base.forces.map((r) => r.slice()) : null),
      energies: overrides.energies !== undefined
        ? overrides.energies
        : deepCloneJSON(base.energies || {}),
      atom_labels: overrides.atom_labels !== undefined
        ? overrides.atom_labels
        : (sameLen && base.atom_labels ? base.atom_labels.slice() : null),
      metadata: overrides.metadata !== undefined
        ? deepCloneJSON(overrides.metadata)
        : deepCloneJSON(base.metadata || {}),
      occupancies: overrides.occupancies !== undefined
        ? overrides.occupancies
        : (sameLen && base.occupancies ? base.occupancies.slice() : null),
      magnetic_moments: overrides.magnetic_moments !== undefined
        ? overrides.magnetic_moments
        : (sameLen && base.magnetic_moments ? deepCloneJSON(base.magnetic_moments) : null),
      site_ids: overrides.site_ids !== undefined
        ? overrides.site_ids
        : (sameLen ? getSiteIdsJS(base) : Array.from({ length: outSyms.length }, (_, i) => i)),
      selective_dynamics: overrides.selective_dynamics !== undefined
        ? overrides.selective_dynamics
        : (sameLen && base.selective_dynamics
          ? base.selective_dynamics.map((r) => r.slice())
          : null),
      site_species: overrides.site_species !== undefined
        ? overrides.site_species
        : (sameLen && base.site_species ? deepCloneJSON(base.site_species) : null),
    };
    if (raw.occupancies === null && raw.metadata) {
      delete raw.metadata.occupancies;
    }
    if (raw.selective_dynamics === null && raw.metadata) {
      delete raw.metadata.selective_dynamics;
    }
    if (raw.site_species === null && raw.metadata) {
      delete raw.metadata.site_species;
    }
    const built = normalizeStructureJS(raw);
    return invalidateEditedStructureJS(built);
  }

  // -------------------------------------------------------------------------
  // 1. Site Manipulation Operations
  // -------------------------------------------------------------------------

  function appendOptional1D(existing, nOld, newVal, defaultFill) {
    if (existing === null && (newVal === null || newVal === undefined)) {
      return null;
    }
    const base = existing === null
      ? Array.from({ length: nOld }, () => defaultFill)
      : existing.slice();
    base.push(newVal === null || newVal === undefined ? defaultFill : Number(newVal));
    return base;
  }

  function appendMagmom(existing, nOld, newMag) {
    if (existing === null && (newMag === null || newMag === undefined)) {
      return null;
    }
    const existingIsVec = Array.isArray(existing) && existing.length > 0 && Array.isArray(existing[0]);
    const isVec = existingIsVec || Array.isArray(newMag);
    if (!isVec) {
      const scalarVal = newMag === null || newMag === undefined ? 0.0 : Number(newMag);
      const base = existing === null
        ? Array.from({ length: nOld }, () => 0.0)
        : existing.slice();
      base.push(scalarVal);
      return base;
    }
    let baseV;
    if (existing === null) {
      baseV = Array.from({ length: nOld }, () => [0.0, 0.0, 0.0]);
    } else if (!existingIsVec) {
      baseV = existing.map((mz) => [0.0, 0.0, Number(mz)]);
    } else {
      baseV = existing.map((r) => r.slice());
    }
    let vec;
    if (newMag === null || newMag === undefined) {
      vec = [0.0, 0.0, 0.0];
    } else if (typeof newMag === "number") {
      vec = [0.0, 0.0, Number(newMag)];
    } else if (Array.isArray(newMag) && newMag.length === 3) {
      vec = [Number(newMag[0]), Number(newMag[1]), Number(newMag[2])];
    } else {
      throw new Error("Vector magnetic_moment must have length 3.");
    }
    baseV.push(vec);
    return baseV;
  }

  function addAtomJS(structInput, opts = {}) {
    const struct = normalizeStructureJS(structInput);
    const canonSym = canonicalSymbolJS(opts.symbol);
    if (!Array.isArray(opts.position) || opts.position.length !== 3) {
      throw new Error("Atom position must be a finite 3-element vector.");
    }
    const vec = [
      Number(opts.position[0]),
      Number(opts.position[1]),
      Number(opts.position[2]),
    ];
    if (!vec.every(Number.isFinite)) {
      throw new Error("Atom position must be a finite 3-element vector.");
    }
    const fractional = Boolean(opts.fractional ?? false);
    let cartVec;
    if (fractional) {
      if (!struct.cell) {
        throw new Error("Cannot add atom in fractional coordinates without a cell.");
      }
      cartVec = vecMat3x3(vec, struct.cell);
    } else {
      cartVec = vec;
    }
    const oldSids = getSiteIdsJS(struct);
    const resolvedId = opts.site_id === null || opts.site_id === undefined
      ? nextAvailableSiteIdJS(struct)
      : Math.trunc(Number(opts.site_id));
    if (resolvedId < 0 || oldSids.includes(resolvedId)) {
      throw new Error(`site_id ${resolvedId} is negative or already in use.`);
    }
    const nOld = struct.symbols.length;
    const occupancy = opts.occupancy !== undefined && opts.occupancy !== null
      ? Number(opts.occupancy)
      : 1.0;
    const newOcc = struct.occupancies === null && Math.abs(occupancy - 1.0) < 1e-12
      ? null
      : appendOptional1D(struct.occupancies, nOld, occupancy, 1.0);

    let newSd = null;
    const sdIn = opts.selective_dynamics ?? opts.selectiveDynamics ?? null;
    if (struct.selective_dynamics !== null || sdIn !== null) {
      const baseSd = struct.selective_dynamics === null
        ? Array.from({ length: nOld }, () => [true, true, true])
        : struct.selective_dynamics.map((r) => r.slice());
      const rowSd = sdIn === null
        ? [true, true, true]
        : (Array.isArray(sdIn) && sdIn.length === 3
          ? [Boolean(sdIn[0]), Boolean(sdIn[1]), Boolean(sdIn[2])]
          : null);
      if (!rowSd) {
        throw new Error("selective_dynamics for add_atom must have 3 booleans.");
      }
      baseSd.push(rowSd);
      newSd = baseSd;
    }

    let newLabels = null;
    const labelIn = opts.label ?? null;
    if (struct.atom_labels !== null || labelIn !== null) {
      const baseLbl = struct.atom_labels === null
        ? struct.symbols.slice()
        : struct.atom_labels.slice();
      baseLbl.push(labelIn === null ? canonSym : String(labelIn));
      newLabels = baseLbl;
    }

    let newSp = null;
    if (struct.site_species !== null) {
      newSp = struct.site_species.map((sp) => deepCloneJSON(sp));
      newSp.push({ [canonSym]: occupancy });
    }

    return buildDerivedStructureJS(struct, {
      symbols: [...struct.symbols, canonSym],
      positions: [...struct.positions.map((r) => r.slice()), cartVec],
      charges: appendOptional1D(struct.charges, nOld, opts.charge ?? null, 0.0),
      velocities: struct.velocities
        ? [...struct.velocities.map((r) => r.slice()), [0.0, 0.0, 0.0]]
        : null,
      forces: struct.forces
        ? [...struct.forces.map((r) => r.slice()), [0.0, 0.0, 0.0]]
        : null,
      energies: {},
      atom_labels: newLabels,
      occupancies: newOcc,
      magnetic_moments: appendMagmom(
        struct.magnetic_moments,
        nOld,
        opts.magnetic_moment ?? opts.magneticMoment ?? null
      ),
      site_ids: [...oldSids, resolvedId],
      selective_dynamics: newSd,
      site_species: newSp,
    });
  }

  function removeSitesJS(structInput, opts = {}) {
    const struct = normalizeStructureJS(structInput);
    const rawTargets = opts.targets ?? opts.site_ids ?? opts.siteIds;
    const list = Array.isArray(rawTargets)
      ? rawTargets
      : (rawTargets !== undefined && rawTargets !== null ? [rawTargets] : []);
    if (!list.length) {
      throw new Error("remove_sites requires >= 1 target.");
    }
    const byIndex = Boolean(opts.by_index ?? opts.byIndex ?? false);
    const dropSet = new Set(
      list.map((t) => resolveSiteIndexJS(struct, t, byIndex))
    );
    const keep = [];
    for (let i = 0; i < struct.symbols.length; i++) {
      if (!dropSet.has(i)) keep.push(i);
    }
    const sub = subsetPerAtomFieldsJS(struct, keep);
    return buildDerivedStructureJS(struct, {
      symbols: keep.map((i) => struct.symbols[i]),
      positions: keep.map((i) => struct.positions[i].slice()),
      energies: {},
      site_ids: Array.from({ length: keep.length }, (_, i) => i),
      ...sub,
    });
  }

  function resolveDuplicateSiteToAddAtomParamsJS(structInput, opts = {}) {
    const struct = normalizeStructureJS(structInput);
    const siteIdRaw = opts.site_id ?? opts.siteId;
    if (siteIdRaw === undefined || siteIdRaw === null) {
      throw new Error("duplicate_site requires 'site_id'.");
    }
    const byIndex = Boolean(opts.by_index ?? opts.byIndex ?? false);
    const srcIdx = resolveSiteIndexJS(struct, siteIdRaw, byIndex);
    const fractional = Boolean(opts.fractional ?? false);
    const rawOffset = opts.offset ?? (fractional ? [0.05, 0.05, 0.05] : [0.5, 0.0, 0.0]);
    if (!Array.isArray(rawOffset) || rawOffset.length !== 3) {
      throw new Error("duplicate_site offset must be a 3-element vector.");
    }
    const off = [Number(rawOffset[0]), Number(rawOffset[1]), Number(rawOffset[2])];
    if (!off.every(Number.isFinite)) {
      throw new Error("duplicate_site offset must be finite.");
    }
    let deltaCart;
    if (fractional) {
      if (!struct.cell) {
        throw new Error("Cannot duplicate site with fractional offset without a cell.");
      }
      deltaCart = vecMat3x3(off, struct.cell);
    } else {
      deltaCart = off;
    }
    const srcPos = struct.positions[srcIdx];
    const newPos = [
      srcPos[0] + deltaCart[0],
      srcPos[1] + deltaCart[1],
      srcPos[2] + deltaCart[2],
    ];
    const resolvedId = opts.new_site_id !== undefined && opts.new_site_id !== null
      ? Math.trunc(Number(opts.new_site_id))
      : nextAvailableSiteIdJS(struct);
    return {
      symbol: struct.symbols[srcIdx],
      position: newPos,
      fractional: false,
      site_id: resolvedId,
      charge: struct.charges ? struct.charges[srcIdx] : null,
      magnetic_moment: struct.magnetic_moments
        ? deepCloneJSON(struct.magnetic_moments[srcIdx])
        : null,
      occupancy: struct.occupancies ? struct.occupancies[srcIdx] : 1.0,
      label: opts.label !== undefined
        ? opts.label
        : (struct.atom_labels ? struct.atom_labels[srcIdx] : null),
      selective_dynamics: struct.selective_dynamics
        ? struct.selective_dynamics[srcIdx].slice()
        : null,
    };
  }

  function duplicateSiteJS(structInput, opts = {}) {
    const addParams = resolveDuplicateSiteToAddAtomParamsJS(structInput, opts);
    return addAtomJS(structInput, addParams);
  }

  function setPositionsJS(structInput, opts = {}) {
    const struct = normalizeStructureJS(structInput);
    const siteIds = opts.site_ids ?? opts.siteIds ?? (
      opts.site_id !== undefined && opts.site_id !== null ? [opts.site_id] : null
    );
    const indices = opts.indices ?? null;
    if (siteIds !== null && indices !== null) {
      throw new Error("Pass at most one of 'site_ids' or 'indices' to set_positions.");
    }
    let rawPos = opts.positions;
    if (!rawPos && Array.isArray(opts.position) && opts.position.length === 3) {
      rawPos = [opts.position];
    }
    if (!Array.isArray(rawPos) || (rawPos.length > 0 && !Array.isArray(rawPos[0]))) {
      throw new Error("positions must be a finite array of shape (M, 3).");
    }
    const arr = rawPos.map((row) => {
      if (!Array.isArray(row) || row.length !== 3) {
        throw new Error("positions must be a finite array of shape (M, 3).");
      }
      const p = [Number(row[0]), Number(row[1]), Number(row[2])];
      if (!p.every(Number.isFinite)) {
        throw new Error("positions must be a finite array of shape (M, 3).");
      }
      return p;
    });
    const fractional = Boolean(opts.fractional ?? false);
    let cartIn;
    if (fractional) {
      if (!struct.cell) {
        throw new Error("Cannot set fractional positions without a unit cell.");
      }
      cartIn = arr.map((f) => vecMat3x3(f, struct.cell));
    } else {
      cartIn = arr;
    }
    let sel;
    if (siteIds !== null) {
      sel = siteIds.map((sid) => resolveSiteIndexJS(struct, sid, false));
    } else if (indices !== null) {
      sel = indices.map((idx) => resolveSiteIndexJS(struct, idx, true));
    } else {
      if (cartIn.length !== struct.symbols.length) {
        throw new Error(
          `Expected (${struct.symbols.length}, 3) positions, got (${cartIn.length}, 3).`
        );
      }
      sel = Array.from({ length: struct.symbols.length }, (_, i) => i);
    }
    if (cartIn.length !== sel.length) {
      throw new Error(
        `Target selection has ${sel.length} sites, got ${cartIn.length} rows.`
      );
    }
    const newPos = struct.positions.map((r) => r.slice());
    for (let k = 0; k < sel.length; k++) {
      newPos[sel[k]] = cartIn[k].slice();
    }
    return buildDerivedStructureJS(struct, {
      positions: newPos,
      energies: {},
    });
  }

  function setSelectiveDynamicsJS(structInput, opts = {}) {
    const struct = normalizeStructureJS(structInput);
    const nAtoms = struct.symbols.length;
    const rawSiteIds = opts.site_ids ?? opts.siteIds ?? (
      opts.site_id !== undefined && opts.site_id !== null ? [opts.site_id] : null
    );
    const mask = opts.mask ?? opts.selective_dynamics ?? opts.selectiveDynamics;
    if (!Array.isArray(mask)) {
      throw new Error("set_selective_dynamics requires a boolean 'mask'.");
    }
    const sdOut = struct.selective_dynamics
      ? struct.selective_dynamics.map((r) => r.slice())
      : Array.from({ length: nAtoms }, () => [true, true, true]);

    if (rawSiteIds !== null && rawSiteIds !== undefined) {
      const sel = rawSiteIds.map((sid) => resolveSiteIndexJS(struct, sid, false));
      if (mask.length === 3 && !Array.isArray(mask[0])) {
        const row = [Boolean(mask[0]), Boolean(mask[1]), Boolean(mask[2])];
        for (const idx of sel) sdOut[idx] = row.slice();
      } else if (mask.length === sel.length && Array.isArray(mask[0])) {
        for (let k = 0; k < sel.length; k++) {
          if (!Array.isArray(mask[k]) || mask[k].length !== 3) {
            throw new Error("Each selective_dynamics row must have 3 booleans.");
          }
          sdOut[sel[k]] = [Boolean(mask[k][0]), Boolean(mask[k][1]), Boolean(mask[k][2])];
        }
      } else {
        throw new Error("Selective dynamics mask shape does not match site_ids.");
      }
    } else if (mask.length === 3 && !Array.isArray(mask[0]) && nAtoms !== 3) {
      const row = [Boolean(mask[0]), Boolean(mask[1]), Boolean(mask[2])];
      for (let i = 0; i < nAtoms; i++) sdOut[i] = row.slice();
    } else if (mask.length === 3 && !Array.isArray(mask[0]) && nAtoms === 3) {
      const row = [Boolean(mask[0]), Boolean(mask[1]), Boolean(mask[2])];
      for (let i = 0; i < nAtoms; i++) sdOut[i] = row.slice();
    } else if (mask.length === nAtoms && (nAtoms === 0 || Array.isArray(mask[0]))) {
      for (let i = 0; i < nAtoms; i++) {
        if (!Array.isArray(mask[i]) || mask[i].length !== 3) {
          throw new Error("Each selective_dynamics row must have 3 booleans.");
        }
        sdOut[i] = [Boolean(mask[i][0]), Boolean(mask[i][1]), Boolean(mask[i][2])];
      }
    } else {
      throw new Error("Invalid selective_dynamics mask dimensions.");
    }

    return buildDerivedStructureJS(struct, {
      selective_dynamics: sdOut,
    });
  }

  // -------------------------------------------------------------------------
  // 2. Lattice & Crystallographic Transform Operations
  // -------------------------------------------------------------------------

  function setCellJS(structInput, opts = {}) {
    const struct = normalizeStructureJS(structInput);
    const newCell = coerceCellMatrixJS(opts.cell);
    const scaleAtoms = Boolean(opts.scale_atoms ?? opts.scaleAtoms ?? true);
    let newPos;
    if (scaleAtoms) {
      if (!struct.cell) {
        throw new Error(
          "Cannot scale_atoms=True when the structure has no unit cell."
        );
      }
      const frac = fractionalPositionsJS(struct);
      newPos = frac.map((f) => vecMat3x3(f, newCell));
    } else {
      newPos = struct.positions.map((r) => r.slice());
    }
    return buildDerivedStructureJS(struct, {
      positions: newPos,
      cell: newCell,
    });
  }

  function setCellParametersJS(structInput, opts = {}) {
    const mat = cellparToCellJS(
      opts.a,
      opts.b,
      opts.c,
      opts.alpha ?? 90.0,
      opts.beta ?? 90.0,
      opts.gamma ?? 90.0
    );
    const scaleAtoms = Boolean(opts.scale_atoms ?? opts.scaleAtoms ?? true);
    return setCellJS(structInput, { cell: mat, scale_atoms: scaleAtoms });
  }

  function coerceSupercellMatrixJS(matrix) {
    if (typeof matrix === "boolean") {
      throw new Error("Boolean is not a supercell matrix.");
    }
    let arr;
    if (typeof matrix === "number") {
      arr = [
        [matrix, 0, 0],
        [0, matrix, 0],
        [0, 0, matrix],
      ];
    } else if (Array.isArray(matrix) && matrix.length === 3 && !Array.isArray(matrix[0])) {
      arr = [
        [Number(matrix[0]), 0, 0],
        [0, Number(matrix[1]), 0],
        [0, 0, Number(matrix[2])],
      ];
    } else if (Array.isArray(matrix) && matrix.length === 3 && Array.isArray(matrix[0])) {
      arr = matrix.map((row) => {
        if (!Array.isArray(row) || row.length !== 3) {
          throw new Error("Invalid supercell matrix shape.");
        }
        return [Number(row[0]), Number(row[1]), Number(row[2])];
      });
    } else {
      throw new Error("Invalid supercell matrix shape.");
    }

    const pMat = arr.map((row) =>
      row.map((v) => {
        if (!Number.isFinite(v) || Math.abs(v - Math.round(v)) > 1e-8) {
          throw new Error(
            "Supercell transformation matrix entries must be finite integers."
          );
        }
        return Math.round(v);
      })
    );
    const detVal = Math.round(det3x3(pMat));
    if (detVal === 0) {
      throw new Error("Supercell transformation matrix is singular (det == 0).");
    }
    if (detVal < 0) {
      pMat[2] = [-pMat[2][0], -pMat[2][1], -pMat[2][2]];
    }
    return pMat;
  }

  function integerAdjugate3x3JS(m) {
    const cof = [
      [
        m[1][1] * m[2][2] - m[1][2] * m[2][1],
        -(m[1][0] * m[2][2] - m[1][2] * m[2][0]),
        m[1][0] * m[2][1] - m[1][1] * m[2][0],
      ],
      [
        -(m[0][1] * m[2][2] - m[0][2] * m[2][1]),
        m[0][0] * m[2][2] - m[0][2] * m[2][0],
        -(m[0][0] * m[2][1] - m[0][1] * m[2][0]),
      ],
      [
        m[0][1] * m[1][2] - m[0][2] * m[1][1],
        -(m[0][0] * m[1][2] - m[0][2] * m[1][0]),
        m[0][0] * m[1][1] - m[0][1] * m[1][0],
      ],
    ];
    return transpose3x3(cof);
  }

  function hermiteNormalForm3x3JS(mat) {
    const hMat = mat.map((r) => [Math.trunc(r[0]), Math.trunc(r[1]), Math.trunc(r[2])]);
    for (let col = 0; col < 3; col++) {
      for (;;) {
        const nzRows = [];
        for (let r = col; r < 3; r++) {
          if (hMat[r][col] !== 0) nzRows.push(r);
        }
        if (!nzRows.length) throw new Error("Singular matrix in HNF.");
        let piv = nzRows[0];
        let bestAbs = Math.abs(hMat[piv][col]);
        for (let idx = 1; idx < nzRows.length; idx++) {
          const r = nzRows[idx];
          const aVal = Math.abs(hMat[r][col]);
          if (aVal < bestAbs || (aVal === bestAbs && r < piv)) {
            bestAbs = aVal;
            piv = r;
          }
        }
        if (piv !== col) {
          const tmp = hMat[col];
          hMat[col] = hMat[piv];
          hMat[piv] = tmp;
        }
        if (hMat[col][col] < 0) {
          hMat[col] = [-hMat[col][0], -hMat[col][1], -hMat[col][2]];
        }
        const others = [];
        for (let r = col + 1; r < 3; r++) {
          if (hMat[r][col] !== 0) others.push(r);
        }
        if (!others.length) break;
        for (const row of others) {
          const quo = pyFloorDiv(hMat[row][col], hMat[col][col]);
          for (let c = 0; c < 3; c++) {
            hMat[row][c] -= quo * hMat[col][c];
          }
        }
      }
      for (let above = 0; above < col; above++) {
        const quo = pyFloorDiv(hMat[above][col], hMat[col][col]);
        for (let c = 0; c < 3; c++) {
          hMat[above][c] -= quo * hMat[col][c];
        }
      }
    }
    return hMat;
  }

  function enumerateSupercellCosetsJS(pMat) {
    const hnf = hermiteNormalForm3x3JS(pMat);
    const cosets = [];
    for (let g0 = 0; g0 < hnf[0][0]; g0++) {
      for (let g1 = 0; g1 < hnf[1][1]; g1++) {
        for (let g2 = 0; g2 < hnf[2][2]; g2++) {
          cosets.push([g0, g1, g2]);
        }
      }
    }
    return cosets;
  }

  function makeSupercellJS(structInput, opts = {}) {
    const struct = normalizeStructureJS(structInput);
    if (!struct.cell || Math.abs(det3x3(struct.cell)) < 1e-12) {
      throw new Error(
        "Supercell construction requires a non-singular unit cell."
      );
    }
    const rawMat = opts.matrix !== undefined ? opts.matrix : opts;
    const pMat = coerceSupercellMatrixJS(rawMat);
    const detP = Math.round(det3x3(pMat));
    const cosets = enumerateSupercellCosetsJS(pMat);
    const nBase = struct.symbols.length;
    const parentSids = getSiteIdsJS(struct);
    const adjP = integerAdjugate3x3JS(pMat);
    const adjScaled = adjP.map((r) => [r[0] / detP, r[1] / detP, r[2] / detP]);

    const pureIdAxis = [0, 1, 2].map((ax) => {
      let rowNz = 0;
      let colNz = 0;
      for (let k = 0; k < 3; k++) {
        if (pMat[ax][k] !== 0) rowNz += 1;
        if (pMat[k][ax] !== 0) colNz += 1;
      }
      return pMat[ax][ax] === 1 && rowNz === 1 && colNz === 1;
    });

    const newPos = [];
    const tFlat = [];
    const srcIdx = [];

    if (nBase > 0) {
      const fracBase = fractionalPositionsJS(struct);
      const eps = Math.min(1e-9, 0.01 / detP);
      for (let cIdx = 0; cIdx < detP; cIdx++) {
        const coset = cosets[cIdx];
        for (let i = 0; i < nBase; i++) {
          const fPlusC = [
            fracBase[i][0] + coset[0],
            fracBase[i][1] + coset[1],
            fracBase[i][2] + coset[2],
          ];
          const uVec = vecMat3x3(fPlusC, adjScaled);
          const mVec = [0, 0, 0];
          for (let ax = 0; ax < 3; ax++) {
            if (struct.pbc[ax] || !pureIdAxis[ax]) {
              mVec[ax] = Math.floor(uVec[ax] + eps);
            }
          }
          const mTimesP = vecMat3x3(mVec, pMat);
          const tEff = [
            coset[0] - mTimesP[0],
            coset[1] - mTimesP[1],
            coset[2] - mTimesP[2],
          ];
          const shiftCart = vecMat3x3(tEff, struct.cell);
          newPos.push([
            struct.positions[i][0] + shiftCart[0],
            struct.positions[i][1] + shiftCart[1],
            struct.positions[i][2] + shiftCart[2],
          ]);
          tFlat.push(tEff);
          srcIdx.push(i);
        }
      }
    }

    const meta = deepCloneJSON(struct.metadata || {});
    meta.parent_site_ids = srcIdx.map((i) => parentSids[i]);
    meta.supercell_ijk = tFlat.map((r) => [r[0], r[1], r[2]]);
    meta.supercell_matrix = pMat.map((r) => [r[0], r[1], r[2]]);

    const sub = subsetPerAtomFieldsJS(struct, srcIdx);
    return buildDerivedStructureJS(struct, {
      symbols: srcIdx.map((i) => struct.symbols[i]),
      positions: newPos,
      cell: matMul3x3(pMat, struct.cell),
      pbc: struct.pbc.slice(),
      energies: {},
      metadata: meta,
      site_ids: Array.from({ length: detP * nBase }, (_, i) => i),
      ...sub,
    });
  }

  function orthogonalizeInplane2dJS(p1, p2, cell) {
    const v1 = vecMat3x3(p1, cell);
    const v2 = vecMat3x3(p2, cell);
    const cosCur = Math.abs(dot3(v1, v2) / Math.max(norm3(v1) * norm3(v2), 1e-12));
    if (cosCur < 1e-3) return [p1, p2];
    let bestPair = [p1, p2];
    let bestKey = [100, cosCur, norm3(v1) + norm3(v2)];
    const cmpKey = (a, b) => {
      for (let i = 0; i < 3; i++) {
        if (a[i] < b[i]) return -1;
        if (a[i] > b[i]) return 1;
      }
      return 0;
    };
    for (let u00 = -3; u00 <= 3; u00++) {
      for (let u01 = -3; u01 <= 3; u01++) {
        if (u00 === 0 && u01 === 0) continue;
        const c1 = [u00 * p1[0] + u01 * p2[0], u00 * p1[1] + u01 * p2[1], u00 * p1[2] + u01 * p2[2]];
        const w1 = vecMat3x3(c1, cell);
        const n1 = norm3(w1);
        if (n1 < 1e-9) continue;
        for (let u10 = -3; u10 <= 3; u10++) {
          for (let u11 = -3; u11 <= 3; u11++) {
            const det2 = u00 * u11 - u01 * u10;
            if (det2 < 1 || det2 > 6) continue;
            const c2 = [u10 * p1[0] + u11 * p2[0], u10 * p1[1] + u11 * p2[1], u10 * p1[2] + u11 * p2[2]];
            const w2 = vecMat3x3(c2, cell);
            const n2 = norm3(w2);
            if (n2 < 1e-9) continue;
            const cosW = Math.abs(dot3(w1, w2) / (n1 * n2));
            const cand = [det2, Number(cosW.toFixed(6)), n1 + n2];
            if (cosW < 1e-2 && cmpKey(cand, bestKey) < 0) {
              bestKey = cand;
              bestPair = [c1, c2];
            }
          }
        }
      }
    }
    return bestPair;
  }

  function orientedHklMatrixJS(cell, hkl, orthogonalize = false) {
    if (!Array.isArray(hkl) || hkl.length !== 3 || hkl.some((v) => typeof v === "boolean")) {
      throw new Error(`Invalid Miller indices: ${JSON.stringify(hkl)}.`);
    }
    const hIn = Math.trunc(Number(hkl[0]));
    const kIn = Math.trunc(Number(hkl[1]));
    const lIn = Math.trunc(Number(hkl[2]));
    if (hIn === 0 && kIn === 0 && lIn === 0) {
      throw new Error("Miller indices cannot all be zero.");
    }
    const div = gcd3Int(Math.abs(hIn), Math.abs(kIn), Math.abs(lIn));
    const h0 = Math.trunc(hIn / div);
    const k0 = Math.trunc(kIn / div);
    const l0 = Math.trunc(lIn / div);

    let p1;
    let p2;
    let p3;
    if (h0 === 0 && k0 === 0) {
      p1 = l0 > 0 ? [1, 0, 0] : [0, 1, 0];
      p2 = l0 > 0 ? [0, 1, 0] : [1, 0, 0];
      p3 = [0, 0, l0 > 0 ? 1 : -1];
    } else {
      const [dHk, uHk, vHk] = extGcdPy(h0, k0);
      const [, wDl, zDl] = extGcdPy(dHk, l0);
      p1 = [-pyFloorDiv(k0, dHk), pyFloorDiv(h0, dHk), 0];
      p2 = [-l0 * uHk, -l0 * vHk, dHk];
      p3 = [wDl * uHk, wDl * vHk, zDl];
    }

    const { uMatrix: uRed } = lllReduceWithTransformJS([
      vecMat3x3(p1, cell),
      vecMat3x3(p2, cell),
    ]);
    let q1 = [
      uRed[0][0] * p1[0] + uRed[0][1] * p2[0],
      uRed[0][0] * p1[1] + uRed[0][1] * p2[1],
      uRed[0][0] * p1[2] + uRed[0][1] * p2[2],
    ];
    let q2 = [
      uRed[1][0] * p1[0] + uRed[1][1] * p2[0],
      uRed[1][0] * p1[1] + uRed[1][1] * p2[1],
      uRed[1][0] * p1[2] + uRed[1][1] * p2[2],
    ];
    const detU = Math.round(uRed[0][0] * uRed[1][1] - uRed[0][1] * uRed[1][0]);
    if (detU < 0) {
      const tmp = q1;
      q1 = q2;
      q2 = tmp;
    }
    p1 = q1;
    p2 = q2;
    if (orthogonalize) {
      [p1, p2] = orthogonalizeInplane2dJS(p1, p2, cell);
    }

    const v1 = vecMat3x3(p1, cell);
    const v2 = vecMat3x3(p2, cell);
    const v3 = vecMat3x3(p3, cell);
    const g2 = [
      [dot3(v1, v1), dot3(v1, v2)],
      [dot3(v2, v1), dot3(v2, v2)],
    ];
    const g2Inv = inv2x2(g2);
    if (!g2Inv) throw new Error("Degenerate in-plane slab lattice.");
    const rhs0 = dot3(v3, v1);
    const rhs1 = dot3(v3, v2);
    const proj0 = pyRound(rhs0 * g2Inv[0][0] + rhs1 * g2Inv[1][0]);
    const proj1 = pyRound(rhs0 * g2Inv[0][1] + rhs1 * g2Inv[1][1]);
    p3 = [
      p3[0] - proj0 * p1[0] - proj1 * p2[0],
      p3[1] - proj0 * p1[1] - proj1 * p2[1],
      p3[2] - proj0 * p1[2] - proj1 * p2[2],
    ];
    const pMat = [p1, p2, p3];
    if (det3x3(matMul3x3(pMat, cell)) < 0.0) {
      const tmp = pMat[0];
      pMat[0] = pMat[1];
      pMat[1] = tmp;
    }
    return pMat;
  }

  function surfaceRotationFrameJS(orientedCell) {
    const [v1, v2, v3] = orientedCell;
    const n1 = norm3(v1);
    const cross12 = cross3(v1, v2);
    const nc = norm3(cross12);
    if (n1 < 1e-12 || nc < 1e-12) {
      throw new Error("Degenerate in-plane slab vectors.");
    }
    const eX = [v1[0] / n1, v1[1] / n1, v1[2] / n1];
    let eZ = [cross12[0] / nc, cross12[1] / nc, cross12[2] / nc];
    if (dot3(eZ, v3) < 0.0) {
      eZ = [-eZ[0], -eZ[1], -eZ[2]];
    }
    const rawEy = cross3(eZ, eX);
    const ny = norm3(rawEy);
    const eY = [rawEy[0] / ny, rawEy[1] / ny, rawEy[2] / ny];
    return [eX, eY, eZ];
  }

  function orientedBulkForSlabJS(struct, hkl, orthogonalize = false) {
    if (!struct.cell || Math.abs(det3x3(struct.cell)) < 1e-12) {
      throw new Error("Slab construction requires a non-singular 3D bulk unit cell.");
    }
    const pMat = orientedHklMatrixJS(struct.cell, hkl, orthogonalize);
    const oriented = makeSupercellJS(struct, { matrix: pMat });
    const rotFrame = surfaceRotationFrameJS(oriented.cell);
    const rotCell = matMul3x3T(oriented.cell, rotFrame);
    const dPeriod = rotCell[2][2];
    if (!(dPeriod > 1e-8)) {
      throw new Error("Degenerate out-of-plane slab period.");
    }
    return { oriented, rotFrame, rotCell, dPeriod };
  }

  function clusterOrientedLayersJS(orientedAtoms, dPeriod, tol) {
    const n = orientedAtoms.symbols.length;
    if (n === 0) return [];
    const frac = fractionalPositionsJS(orientedAtoms);
    const s3 = frac.map((f) => {
      let w = pyMod1(f[2]);
      if (Math.abs(w - 1.0) <= 1e-9 || Math.abs(w) <= 1e-9) w = 0.0;
      return w;
    });
    const fracTol = Math.max(Number(tol) / Math.max(dPeriod, 1e-6), 1e-5);
    const order = Array.from({ length: n }, (_, i) => i).sort((i, j) => {
      const qi = Math.floor(s3[i] * 1e9 + 0.5);
      const qj = Math.floor(s3[j] * 1e9 + 0.5);
      return (qi - qj) || (i - j);
    });
    const groups = [];
    for (const idx of order) {
      const val = s3[idx];
      if (!groups.length || val - groups[groups.length - 1][groups[groups.length - 1].length - 1][1] > fracTol) {
        groups.push([[idx, val]]);
      } else {
        groups[groups.length - 1].push([idx, val]);
      }
    }
    if (
      groups.length > 1 &&
      groups[0][0][1] + 1.0 - groups[groups.length - 1][groups[groups.length - 1].length - 1][1] <= fracTol
    ) {
      const lastGrp = groups[groups.length - 1];
      for (const [idx, val] of groups[0]) {
        lastGrp.push([idx, val + 1.0]);
      }
      groups.shift();
    }

    const planes = groups.map((grp) => {
      const indices = grp.map((it) => it[0]);
      const vals = grp.map((it) => it[1]);
      const meanVal = vals.reduce((a, b) => a + b, 0.0) / vals.length;
      let meanW = pyMod1(meanVal);
      if (Math.abs(meanW - 1.0) < 1e-9) meanW = 0.0;
      const deltas = vals.map((v) => v - meanVal);
      return { meanW, indices, deltas };
    });
    planes.sort((a, b) => a.meanW - b.meanW);
    return planes;
  }

  function enumerateSlabTerminationsJS(structInput, hkl, opts = {}) {
    const struct = normalizeStructureJS(structInput);
    const tol = Number(opts.tol ?? 0.15);
    if (!(tol > 0.0 && Number.isFinite(tol))) {
      throw new Error("Layer clustering tol must be > 0.");
    }
    const hklTup = [Math.trunc(hkl[0]), Math.trunc(hkl[1]), Math.trunc(hkl[2])];
    const { oriented, dPeriod } = orientedBulkForSlabJS(struct, hklTup, false);
    const planes = clusterOrientedLayersJS(oriented, dPeriod, tol);
    const bulkReduced = formatHillFormulaJS(struct.symbols, { reduceFormula: true });
    const nPlanes = planes.length;

    return planes.map((pl, mIdx) => {
      const prevS = planes[pyMod(mIdx - 1, nPlanes)].meanW;
      let gapFrac = nPlanes > 1 ? pyMod1(pl.meanW - prevS) : 1.0;
      if (gapFrac <= 1e-9) gapFrac = 1.0;
      let shiftVal = nPlanes === 1 ? 0.0 : pyMod1(pl.meanW - 0.5 * gapFrac);
      if (Math.abs(shiftVal - 1.0) < 1e-9 || Math.abs(shiftVal) < 1e-9) {
        shiftVal = 0.0;
      }
      const pSyms = pl.indices.map((i) => oriented.symbols[i]);
      let qPol = false;
      if (oriented.charges) {
        const qSum = pl.indices.reduce((acc, i) => acc + oriented.charges[i], 0.0);
        qPol = Math.abs(qSum) > 1e-3;
      }
      const isPol = qPol ||
        formatHillFormulaJS(pSyms, { reduceFormula: true }) !== bulkReduced;
      const layerSymbols = Array.from(new Set(pSyms)).sort();
      return {
        index: mIdx,
        hkl: hklTup,
        shift: shiftVal,
        layer_symbols: layerSymbols,
        layerSymbols,
        formula: formatHillFormulaJS(pSyms, { reduceFormula: false }),
        interplanar_gap: gapFrac * dPeriod,
        interplanarGap: gapFrac * dPeriod,
        is_polar_layer: Boolean(isPol),
        isPolarLayer: Boolean(isPol),
      };
    });
  }

  function diagnoseSlabPolarityJS(slabSyms, slabCharges, slabZ, layerIds, bulkReducedFormula) {
    if (!slabSyms.length) return false;
    if (slabCharges && slabCharges.length > 0) {
      let zMin = slabZ[0];
      let zMax = slabZ[0];
      for (let i = 1; i < slabZ.length; i++) {
        if (slabZ[i] < zMin) zMin = slabZ[i];
        if (slabZ[i] > zMax) zMax = slabZ[i];
      }
      const zMid = 0.5 * (zMin + zMax);
      let qSum = 0.0;
      let dipSum = 0.0;
      for (let i = 0; i < slabCharges.length; i++) {
        qSum += slabCharges[i];
        dipSum += slabCharges[i] * (slabZ[i] - zMid);
      }
      if (Math.abs(qSum) > 1e-3 || Math.abs(dipSum) > 1e-2) return true;
    }
    const uniq = new Set(slabSyms);
    if (uniq.size <= 1) return false;
    if (formatHillFormulaJS(slabSyms, { reduceFormula: true }) !== bulkReducedFormula) {
      return true;
    }
    let minL = layerIds[0];
    let maxL = layerIds[0];
    for (let i = 1; i < layerIds.length; i++) {
      if (layerIds[i] < minL) minL = layerIds[i];
      if (layerIds[i] > maxL) maxL = layerIds[i];
    }
    const bot = [];
    const top = [];
    for (let i = 0; i < slabSyms.length; i++) {
      if (layerIds[i] === minL) bot.push(slabSyms[i]);
      if (layerIds[i] === maxL) top.push(slabSyms[i]);
    }
    return (
      formatHillFormulaJS(bot, { reduceFormula: true }) !==
      formatHillFormulaJS(top, { reduceFormula: true })
    );
  }

  function buildSlabJS(structInput, opts = {}) {
    const struct = normalizeStructureJS(structInput);
    const hklRaw = opts.hkl;
    if (!Array.isArray(hklRaw) || hklRaw.length !== 3) {
      throw new Error("build_slab requires a 3-element 'hkl' Miller index.");
    }
    const nLayers = Math.trunc(Number(opts.layers ?? 4));
    if (typeof opts.layers === "boolean" || !Number.isFinite(nLayers) || nLayers < 1) {
      throw new Error("Slab layers count must be >= 1.");
    }
    const vacuum = Number(opts.vacuum ?? 12.0);
    if (!Number.isFinite(vacuum) || vacuum < 0.0) {
      throw new Error("Slab vacuum must be >= 0.0 Angstrom.");
    }
    const shift = Number(opts.shift ?? 0.0);
    const minInplane = Number(opts.min_inplane_length ?? opts.minInplaneLength ?? 0.0);
    if (!Number.isFinite(shift) || !Number.isFinite(minInplane) || minInplane < 0.0) {
      throw new Error("Invalid shift or min_inplane_length.");
    }
    const orthogonalize = Boolean(opts.orthogonalize ?? false);
    const center = Boolean(opts.center ?? true);
    const hklTup = [Math.trunc(hklRaw[0]), Math.trunc(hklRaw[1]), Math.trunc(hklRaw[2])];

    const { oriented, rotFrame, rotCell, dPeriod } = orientedBulkForSlabJS(
      struct,
      hklTup,
      orthogonalize
    );
    const planes = clusterOrientedLayersJS(oriented, dPeriod, 0.15);
    const cut = pyMod1(shift);

    if (!planes.length) {
      const emptyCell = [
        [rotCell[0][0], 0.0, 0.0],
        [rotCell[1][0], rotCell[1][1], 0.0],
        [0.0, 0.0, Math.max(vacuum, 1.0)],
      ];
      const meta = deepCloneJSON(struct.metadata || {});
      Object.assign(meta, {
        hkl: hklTup,
        layers: nLayers,
        vacuum,
        polar_surface_warning: false,
      });
      return buildDerivedStructureJS(struct, {
        symbols: [],
        positions: [],
        cell: emptyCell,
        pbc: [true, true, false],
        metadata: meta,
        site_ids: [],
      });
    }

    const aSlab = [rotCell[0][0], 0.0, 0.0];
    const bSlab = [rotCell[1][0], rotCell[1][1], 0.0];
    const maxRep = Math.floor(nLayers / planes.length) + 4;
    const cands = [];
    for (let nRep = -1; nRep < maxRep; nRep++) {
      for (const pl of planes) {
        const sTilde = nRep + pl.meanW;
        if (sTilde >= cut - 1e-7) {
          cands.push({ sTilde, indices: pl.indices, deltas: pl.deltas });
        }
      }
    }
    cands.sort((a, b) => a.sTilde - b.sTilde);

    const fracOr = fractionalPositionsJS(oriented).map((f) => [
      pyMod1(f[0]),
      pyMod1(f[1]),
      pyMod1(f[2]),
    ]);
    const ab2d = [
      [aSlab[0], aSlab[1]],
      [bSlab[0], bSlab[1]],
    ];
    const ab2dInv = inv2x2(ab2d);
    if (!ab2dInv) throw new Error("Singular in-plane slab vectors.");

    const srcIndices = [];
    const posList = [];
    const layerIds = [];
    for (let lid = 0; lid < nLayers; lid++) {
      const cand = cands[lid];
      for (let k = 0; k < cand.indices.length; k++) {
        const atomI = cand.indices[k];
        const dS = cand.deltas[k];
        const sTot = cand.sTilde + dS;
        const r3d = [
          fracOr[atomI][0] * aSlab[0] + fracOr[atomI][1] * bSlab[0] + sTot * rotCell[2][0],
          fracOr[atomI][0] * aSlab[1] + fracOr[atomI][1] * bSlab[1] + sTot * rotCell[2][1],
          fracOr[atomI][0] * aSlab[2] + fracOr[atomI][1] * bSlab[2] + sTot * rotCell[2][2],
        ];
        let u0 = pyMod1(r3d[0] * ab2dInv[0][0] + r3d[1] * ab2dInv[1][0]);
        let u1 = pyMod1(r3d[0] * ab2dInv[0][1] + r3d[1] * ab2dInv[1][1]);
        if (Math.abs(u0 - 1.0) <= 1e-9 || Math.abs(u0) <= 1e-9) u0 = 0.0;
        if (Math.abs(u1 - 1.0) <= 1e-9 || Math.abs(u1) <= 1e-9) u1 = 0.0;
        const xyW0 = u0 * ab2d[0][0] + u1 * ab2d[1][0];
        const xyW1 = u0 * ab2d[0][1] + u1 * ab2d[1][1];
        posList.push([xyW0, xyW1, r3d[2]]);
        srcIndices.push(atomI);
        layerIds.push(lid);
      }
    }

    let zMin = posList[0][2];
    let zMax = posList[0][2];
    for (let i = 1; i < posList.length; i++) {
      if (posList[i][2] < zMin) zMin = posList[i][2];
      if (posList[i][2] > zMax) zMax = posList[i][2];
    }
    const cLen = Math.max((zMax - zMin) + vacuum, 1.0);
    const zShift = center ? 0.5 * cLen - 0.5 * (zMin + zMax) : -zMin;
    for (let i = 0; i < posList.length; i++) {
      posList[i][2] += zShift;
    }
    const slabCell = [aSlab, bSlab, [0.0, 0.0, cLen]];

    const perAtom = subsetPerAtomFieldsJS(oriented, srcIndices, rotFrame);
    const slabSyms = srcIndices.map((i) => oriented.symbols[i]);
    const polarWarn = diagnoseSlabPolarityJS(
      slabSyms,
      perAtom.charges,
      posList.map((p) => p[2]),
      layerIds,
      formatHillFormulaJS(struct.symbols, { reduceFormula: true })
    );
    const orParents = Array.isArray(oriented.metadata.parent_site_ids)
      ? oriented.metadata.parent_site_ids
      : getSiteIdsJS(oriented);

    const slabMeta = {
      hkl: hklTup,
      layers: nLayers,
      vacuum,
      polar_surface_warning: Boolean(polarWarn),
    };
    const meta = deepCloneJSON(struct.metadata || {});
    delete meta.supercell_ijk;
    delete meta.supercell_matrix;
    Object.assign(meta, {
      ...slabMeta,
      parent_site_ids: srcIndices.map((i) => orParents[i]),
      slab_shift: cut,
      slab_layer_indices: layerIds,
    });

    let slab = buildDerivedStructureJS(oriented, {
      symbols: slabSyms,
      positions: posList,
      cell: slabCell,
      pbc: [true, true, false],
      energies: {},
      metadata: meta,
      site_ids: Array.from({ length: slabSyms.length }, (_, i) => i),
      ...perAtom,
    });

    if (minInplane > 0.0 && slab.cell) {
      const lenA = Math.max(norm3(slab.cell[0]), 1e-9);
      const lenB = Math.max(norm3(slab.cell[1]), 1e-9);
      const repA = Math.max(1, Math.ceil(minInplane / lenA));
      const repB = Math.max(1, Math.ceil(minInplane / lenB));
      if (repA > 1 || repB > 1) {
        slab = makeSupercellJS(slab, { matrix: [repA, repB, 1] });
        Object.assign(slab.metadata, slabMeta);
      }
    }
    return slab;
  }

  function coerceStrainTensorJS(strain) {
    if (!Array.isArray(strain)) {
      throw new Error("Expected (3, 3) or (6,) Voigt strain.");
    }
    if (strain.length === 3 && Array.isArray(strain[0])) {
      return strain.map((row) => {
        if (!Array.isArray(row) || row.length !== 3) {
          throw new Error("Expected (3, 3) strain tensor.");
        }
        return row.map((v) => {
          const num = Number(v);
          if (!Number.isFinite(num)) throw new Error("Strain tensor must be finite.");
          return num;
        });
      });
    }
    if (strain.length === 6 && !Array.isArray(strain[0])) {
      const vals = strain.map((v) => {
        const num = Number(v);
        if (!Number.isFinite(num)) throw new Error("Strain tensor must be finite.");
        return num;
      });
      const [exx, eyy, ezz, gyz, gxz, gxy] = vals;
      return [
        [exx, 0.5 * gxy, 0.5 * gxz],
        [0.5 * gxy, eyy, 0.5 * gyz],
        [0.5 * gxz, 0.5 * gyz, ezz],
      ];
    }
    throw new Error("Expected (3, 3) or (6,) Voigt strain.");
  }

  function applyStrainJS(structInput, opts = {}) {
    const struct = normalizeStructureJS(structInput);
    if (!struct.cell) {
      throw new Error("Cannot apply_strain without a cell.");
    }
    const eps = coerceStrainTensorJS(opts.strain);
    const modeKey = String(opts.mode ?? "engineering").trim().toLowerCase();
    let defGrad;
    if (modeKey === "engineering") {
      defGrad = [
        [1.0 + eps[0][0], eps[0][1], eps[0][2]],
        [eps[1][0], 1.0 + eps[1][1], eps[1][2]],
        [eps[2][0], eps[2][1], 1.0 + eps[2][2]],
      ];
    } else if (modeKey === "lagrangian") {
      const rightCg = [
        [1.0 + 2.0 * eps[0][0], eps[0][1] + eps[1][0], eps[0][2] + eps[2][0]],
        [eps[1][0] + eps[0][1], 1.0 + 2.0 * eps[1][1], eps[1][2] + eps[2][1]],
        [eps[2][0] + eps[0][2], eps[2][1] + eps[1][2], 1.0 + 2.0 * eps[2][2]],
      ];
      const { eigvals, eigvecs } = jacobiEigenSymmetric3x3(rightCg);
      if (Math.min(...eigvals) <= 1e-12) {
        throw new Error("Lagrangian strain exceeds compression limit.");
      }
      const sqrtVals = eigvals.map((v) => Math.sqrt(v));
      const scaledV = eigvecs.map((row) => [
        row[0] * sqrtVals[0],
        row[1] * sqrtVals[1],
        row[2] * sqrtVals[2],
      ]);
      defGrad = matMul3x3T(scaledV, eigvecs);
    } else {
      throw new Error(
        `Unknown strain mode ${String(opts.mode)}; use 'engineering' or 'lagrangian'.`
      );
    }
    if (det3x3(defGrad) <= 1e-12) {
      throw new Error("Applied strain collapses cell volume.");
    }
    const strained = setCellJS(struct, {
      cell: matMul3x3T(struct.cell, defGrad),
      scale_atoms: true,
    });
    strained.metadata.applied_strain_mode = modeKey;
    return strained;
  }

  function rodriguesRotationJS(axis, angleDeg) {
    const nrm = norm3(axis);
    if (!(nrm >= 1e-12 && axis.every(Number.isFinite))) {
      throw new Error("Rotation axis must be non-zero.");
    }
    const uX = axis[0] / nrm;
    const uY = axis[1] / nrm;
    const uZ = axis[2] / nrm;
    const theta = (Number(angleDeg) * Math.PI) / 180.0;
    const cosT = Math.cos(theta);
    const sinT = Math.sin(theta);
    const oneM = 1.0 - cosT;
    return [
      [
        cosT + uX * uX * oneM,
        uX * uY * oneM - uZ * sinT,
        uX * uZ * oneM + uY * sinT,
      ],
      [
        uY * uX * oneM + uZ * sinT,
        cosT + uY * uY * oneM,
        uY * uZ * oneM - uX * sinT,
      ],
      [
        uZ * uX * oneM - uY * sinT,
        uZ * uY * oneM + uX * sinT,
        cosT + uZ * uZ * oneM,
      ],
    ];
  }

  function resolvePivotPointJS(struct, selIndices, pivot) {
    if (typeof pivot === "string") {
      const key = pivot.trim().toLowerCase();
      if (key === "origin" || selIndices.length === 0) {
        if (!["origin", "centroid", "center", "com"].includes(key)) {
          throw new Error(`Unknown pivot ${pivot}.`);
        }
        return [0.0, 0.0, 0.0];
      }
      if (key === "centroid" || key === "center") {
        const sum = [0.0, 0.0, 0.0];
        for (const idx of selIndices) {
          sum[0] += struct.positions[idx][0];
          sum[1] += struct.positions[idx][1];
          sum[2] += struct.positions[idx][2];
        }
        return [
          sum[0] / selIndices.length,
          sum[1] / selIndices.length,
          sum[2] / selIndices.length,
        ];
      }
      if (key === "com") {
        let totM = 0.0;
        const wSum = [0.0, 0.0, 0.0];
        for (const idx of selIndices) {
          const m = getAtomicMassJS(struct.symbols[idx]);
          totM += m;
          wSum[0] += m * struct.positions[idx][0];
          wSum[1] += m * struct.positions[idx][1];
          wSum[2] += m * struct.positions[idx][2];
        }
        if (totM <= 0.0) {
          return resolvePivotPointJS(struct, selIndices, "centroid");
        }
        return [wSum[0] / totM, wSum[1] / totM, wSum[2] / totM];
      }
      throw new Error(`Unknown pivot preset ${pivot}.`);
    }
    if (!Array.isArray(pivot) || pivot.length !== 3) {
      throw new Error("Pivot must be a finite 3-vector.");
    }
    const pivArr = [Number(pivot[0]), Number(pivot[1]), Number(pivot[2])];
    if (!pivArr.every(Number.isFinite)) {
      throw new Error("Pivot must be a finite 3-vector.");
    }
    return pivArr;
  }

  function transformSitesJS(structInput, opts = {}) {
    const struct = normalizeStructureJS(structInput);
    const siteIds = opts.site_ids ?? opts.siteIds ?? null;
    const indices = opts.indices ?? null;
    if (siteIds !== null && indices !== null) {
      throw new Error("Specify at most one of 'site_ids' or 'indices'.");
    }
    const nAtoms = struct.symbols.length;
    let sel;
    if (siteIds !== null) {
      sel = Array.from(
        new Set(siteIds.map((s) => resolveSiteIndexJS(struct, s, false)))
      ).sort((a, b) => a - b);
    } else if (indices !== null) {
      sel = Array.from(
        new Set(indices.map((i) => resolveSiteIndexJS(struct, i, true)))
      ).sort((a, b) => a - b);
    } else {
      sel = Array.from({ length: nAtoms }, (_, i) => i);
    }

    const newPos = struct.positions.map((r) => r.slice());
    const rotDeg = Number(opts.rotation_deg ?? opts.rotationDeg ?? 0.0);
    if (!Number.isFinite(rotDeg)) {
      throw new Error("rotation_deg must be finite.");
    }
    if (Math.abs(rotDeg) > 0.0) {
      const rawAxis = opts.axis ?? [0.0, 0.0, 1.0];
      if (!Array.isArray(rawAxis) || rawAxis.length !== 3) {
        throw new Error("Axis must have shape (3,).");
      }
      const rotMat = rodriguesRotationJS(
        [Number(rawAxis[0]), Number(rawAxis[1]), Number(rawAxis[2])],
        rotDeg
      );
      const pivVec = resolvePivotPointJS(struct, sel, opts.pivot ?? "com");
      for (const idx of sel) {
        const rel = [
          newPos[idx][0] - pivVec[0],
          newPos[idx][1] - pivVec[1],
          newPos[idx][2] - pivVec[2],
        ];
        const rotRel = matVec3x3(rotMat, rel);
        newPos[idx] = [
          pivVec[0] + rotRel[0],
          pivVec[1] + rotRel[1],
          pivVec[2] + rotRel[2],
        ];
      }
    }

    const translation = opts.translation ?? null;
    if (translation !== null) {
      if (!Array.isArray(translation) || translation.length !== 3) {
        throw new Error("Translation must be finite (3,).");
      }
      const tArr = [Number(translation[0]), Number(translation[1]), Number(translation[2])];
      if (!tArr.every(Number.isFinite)) {
        throw new Error("Translation must be finite (3,).");
      }
      if (sel.length > 0 && norm3(tArr) > 0.0) {
        for (const idx of sel) {
          newPos[idx] = [
            newPos[idx][0] + tArr[0],
            newPos[idx][1] + tArr[1],
            newPos[idx][2] + tArr[2],
          ];
        }
      }
    }

    return buildDerivedStructureJS(struct, {
      positions: newPos,
    });
  }

  function wrapPositionsJS(structInput, opts = {}) {
    const struct = normalizeStructureJS(structInput);
    const tol = Number(opts.tol ?? 1e-9);
    if (!struct.cell || !(struct.pbc[0] || struct.pbc[1] || struct.pbc[2])) {
      return invalidateEditedStructureJS(cloneStructureJS(struct));
    }
    const frac = fractionalPositionsJS(struct);
    for (let ax = 0; ax < 3; ax++) {
      if (struct.pbc[ax]) {
        for (let i = 0; i < frac.length; i++) {
          let w = pyMod1(frac[i][ax]);
          if (Math.abs(w - 1.0) <= tol || Math.abs(w) <= tol) w = 0.0;
          frac[i][ax] = w;
        }
      }
    }
    return buildDerivedStructureJS(struct, {
      positions: frac.map((f) => vecMat3x3(f, struct.cell)),
    });
  }

  function centerInCellJS(structInput, opts = {}) {
    const struct = normalizeStructureJS(structInput);
    const axes = Array.isArray(opts.axes)
      ? opts.axes.map((a) => Math.trunc(Number(a)))
      : [0, 1, 2];
    if (
      !struct.cell ||
      !(struct.pbc[0] || struct.pbc[1] || struct.pbc[2]) ||
      struct.symbols.length === 0
    ) {
      return invalidateEditedStructureJS(cloneStructureJS(struct));
    }
    const activeAxes = axes.filter((ax) => ax >= 0 && ax < 3 && struct.pbc[ax]);
    if (!activeAxes.length) {
      return wrapPositionsJS(struct);
    }
    const wrapped = wrapPositionsJS(struct);
    const frac = fractionalPositionsJS(wrapped);
    const shift = bestFractionalShiftJS(frac, activeAxes);
    for (const ax of activeAxes) {
      for (let i = 0; i < frac.length; i++) {
        let shifted = pyMod1(frac[i][ax] + shift[ax]);
        if (Math.abs(shifted - 1.0) <= 1e-9) shifted = 0.0;
        frac[i][ax] = shifted;
      }
    }
    return buildDerivedStructureJS(struct, {
      positions: frac.map((f) => vecMat3x3(f, struct.cell)),
    });
  }

  // -------------------------------------------------------------------------
  // Self-Contained Niggli / Primitive / Standardize Fallbacks + XMCrystIO Hook
  // -------------------------------------------------------------------------

  /* @xm-standalone-start */
  const POINT_GROUP_SIG_TABLE = {
    "-1,-3:1;1,3:1": ["-1", "triclinic"],
    "-1,-3:1;-1,0:2;1,0:2;1,3:1": ["-3", "trigonal"],
    "-1,-3:1;-1,0:2;-1,1:3;1,-1:3;1,0:2;1,3:1": ["-3m", "trigonal"],
    "-1,-1:2;1,-1:1;1,3:1": ["-4", "tetragonal"],
    "-1,-1:2;-1,1:2;1,-1:3;1,3:1": ["-42m", "tetragonal"],
    "-1,-1:6;-1,1:6;1,-1:3;1,0:8;1,3:1": ["-43m", "cubic"],
    "-1,-2:2;-1,1:1;1,0:2;1,3:1": ["-6", "hexagonal"],
    "-1,-2:2;-1,1:4;1,-1:3;1,0:2;1,3:1": ["-6m2", "hexagonal"],
    "1,3:1": ["1", "triclinic"],
    "1,-1:1;1,3:1": ["2", "monoclinic"],
    "-1,-3:1;-1,1:1;1,-1:1;1,3:1": ["2/m", "monoclinic"],
    "1,-1:3;1,3:1": ["222", "orthorhombic"],
    "1,-1:3;1,0:8;1,3:1": ["23", "cubic"],
    "1,0:2;1,3:1": ["3", "trigonal"],
    "1,-1:3;1,0:2;1,3:1": ["32", "trigonal"],
    "-1,1:3;1,0:2;1,3:1": ["3m", "trigonal"],
    "1,-1:1;1,1:2;1,3:1": ["4", "tetragonal"],
    "-1,-3:1;-1,-1:2;-1,1:1;1,-1:1;1,1:2;1,3:1": ["4/m", "tetragonal"],
    "-1,-3:1;-1,-1:2;-1,1:5;1,-1:5;1,1:2;1,3:1": ["4/mmm", "tetragonal"],
    "1,-1:5;1,1:2;1,3:1": ["422", "tetragonal"],
    "1,-1:9;1,0:8;1,1:6;1,3:1": ["432", "cubic"],
    "-1,1:4;1,-1:1;1,1:2;1,3:1": ["4mm", "tetragonal"],
    "1,-1:1;1,0:2;1,2:2;1,3:1": ["6", "hexagonal"],
    "-1,-3:1;-1,-2:2;-1,0:2;-1,1:1;1,-1:1;1,0:2;1,2:2;1,3:1": ["6/m", "hexagonal"],
    "-1,-3:1;-1,-2:2;-1,0:2;-1,1:7;1,-1:7;1,0:2;1,2:2;1,3:1": ["6/mmm", "hexagonal"],
    "1,-1:7;1,0:2;1,2:2;1,3:1": ["622", "hexagonal"],
    "-1,1:6;1,-1:1;1,0:2;1,2:2;1,3:1": ["6mm", "hexagonal"],
    "-1,1:1;1,3:1": ["m", "monoclinic"],
    "-1,-3:1;-1,0:8;-1,1:3;1,-1:3;1,0:8;1,3:1": ["m-3", "cubic"],
    "-1,-3:1;-1,-1:6;-1,0:8;-1,1:9;1,-1:9;1,0:8;1,1:6;1,3:1": ["m-3m", "cubic"],
    "-1,1:2;1,-1:1;1,3:1": ["mm2", "orthorhombic"],
    "-1,-3:1;-1,1:3;1,-1:3;1,3:1": ["mmm", "orthorhombic"],
  };

  const CENTERING_VECTORS = {
    P: [[0, 0, 0]],
    A: [[0, 0, 0], [0, 0.5, 0.5]],
    B: [[0, 0, 0], [0.5, 0, 0.5]],
    C: [[0, 0, 0], [0.5, 0.5, 0]],
    I: [[0, 0, 0], [0.5, 0.5, 0.5]],
    F: [[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]],
    R: [[0, 0, 0], [2 / 3, 1 / 3, 1 / 3], [1 / 3, 2 / 3, 2 / 3]],
  };

  function niggliMetricsJS(cell) {
    return [
      dot3(cell[0], cell[0]),
      dot3(cell[1], cell[1]),
      dot3(cell[2], cell[2]),
      2.0 * dot3(cell[1], cell[2]),
      2.0 * dot3(cell[0], cell[2]),
      2.0 * dot3(cell[0], cell[1]),
    ];
  }

  function niggliSignStepJS(xi, eta, zeta, epsG) {
    const signs = [xi, eta, zeta].map((v) => (v > epsG ? 1 : v < -epsG ? -1 : 0));
    const [lS, mS, nS] = signs;
    if (lS * mS * nS === 1) {
      return [lS === -1 ? -1 : 1, mS === -1 ? -1 : 1, nS === -1 ? -1 : 1];
    }
    const mult = [1, 1, 1];
    let zeroIdx = null;
    for (let i = 0; i < 3; i++) {
      if (signs[i] === 1) mult[i] = -1;
      else if (signs[i] === 0) zeroIdx = i;
    }
    if (mult[0] * mult[1] * mult[2] === -1 && zeroIdx !== null) {
      mult[zeroIdx] = -1;
    }
    return mult;
  }

  function niggliMatrixWithTransformJS(cell, eps = 1e-5) {
    const { reducedBasis: redLll, uMatrix: uInit } = lllReduceWithTransformJS(cell);
    let uMat = uInit.map((r) => r.slice());
    if (det3x3(redLll) < 0.0) {
      uMat[0] = [-uMat[0][0], -uMat[0][1], -uMat[0][2]];
    }
    const vol = Math.abs(det3x3(cell));
    const epsG = Number(eps) * Math.pow(vol, 2.0 / 3.0);
    const lt = (x, y) => x < y - epsG;
    const gt = (x, y) => x > y + epsG;
    const eq = (x, y) => Math.abs(x - y) <= epsG;

    for (let iter = 0; iter < 250; iter++) {
      let cur = matMul3x3(uMat, cell);
      let [aM, bM, cM, xi, eta, zeta] = niggliMetricsJS(cur);
      if (gt(aM, bM) || (eq(aM, bM) && gt(Math.abs(xi), Math.abs(eta)))) {
        uMat = matMul3x3([[0, -1, 0], [-1, 0, 0], [0, 0, -1]], uMat);
        continue;
      }
      if (gt(bM, cM) || (eq(bM, cM) && gt(Math.abs(eta), Math.abs(zeta)))) {
        uMat = matMul3x3([[-1, 0, 0], [0, 0, -1], [0, -1, 0]], uMat);
        continue;
      }
      const [s0, s1, s2] = niggliSignStepJS(xi, eta, zeta, epsG);
      if (s0 !== 1 || s1 !== 1 || s2 !== 1) {
        uMat = matMul3x3([[s0, 0, 0], [0, s1, 0], [0, 0, s2]], uMat);
        cur = matMul3x3(uMat, cell);
        [aM, bM, cM, xi, eta, zeta] = niggliMetricsJS(cur);
      }
      if (
        gt(Math.abs(xi), bM) ||
        (eq(xi, bM) && lt(2.0 * eta, zeta)) ||
        (eq(xi, -bM) && lt(zeta, 0.0))
      ) {
        const sgn = xi >= 0.0 ? 1 : -1;
        uMat[2] = [
          uMat[2][0] - sgn * uMat[1][0],
          uMat[2][1] - sgn * uMat[1][1],
          uMat[2][2] - sgn * uMat[1][2],
        ];
        continue;
      }
      if (
        gt(Math.abs(eta), aM) ||
        (eq(eta, aM) && lt(2.0 * xi, zeta)) ||
        (eq(eta, -aM) && lt(zeta, 0.0))
      ) {
        const sgn = eta >= 0.0 ? 1 : -1;
        uMat[2] = [
          uMat[2][0] - sgn * uMat[0][0],
          uMat[2][1] - sgn * uMat[0][1],
          uMat[2][2] - sgn * uMat[0][2],
        ];
        continue;
      }
      if (
        gt(Math.abs(zeta), aM) ||
        (eq(zeta, aM) && lt(2.0 * xi, eta)) ||
        (eq(zeta, -aM) && lt(eta, 0.0))
      ) {
        const sgn = zeta >= 0.0 ? 1 : -1;
        uMat[1] = [
          uMat[1][0] - sgn * uMat[0][0],
          uMat[1][1] - sgn * uMat[0][1],
          uMat[1][2] - sgn * uMat[0][2],
        ];
        continue;
      }
      const sumAll = xi + eta + zeta + aM + bM;
      if (
        lt(sumAll, 0.0) ||
        (eq(sumAll, 0.0) && gt(2.0 * (aM + eta) + zeta, 0.0))
      ) {
        uMat[2] = [
          uMat[2][0] + uMat[0][0] + uMat[1][0],
          uMat[2][1] + uMat[0][1] + uMat[1][1],
          uMat[2][2] + uMat[0][2] + uMat[1][2],
        ];
        continue;
      }
      break;
    }
    return { niggliCell: matMul3x3(uMat, cell), uMat };
  }

  function niggliReduceFallbackJS(struct, eps = 1e-5) {
    if (!(Number.isFinite(eps) && eps > 0.0)) {
      throw new Error(`Symmetry tolerance must be > 0, got ${String(eps)}.`);
    }
    if (!struct.cell || Math.abs(det3x3(struct.cell)) < 1e-12) {
      throw new Error("Crystallographic symmetry analysis requires a 3D unit cell.");
    }
    const { niggliCell } = niggliMatrixWithTransformJS(struct.cell, eps);
    const inv = inv3x3(niggliCell);
    const newPos = struct.positions.map((pos) => {
      const f = cleanFracVec(vecMat3x3(pos, inv));
      return vecMat3x3(f, niggliCell);
    });
    return buildDerivedStructureJS(struct, {
      cell: niggliCell,
      positions: newPos,
    });
  }

  function siteSignaturesJS(struct) {
    if (struct.site_species) {
      return struct.site_species.map((sp) =>
        Object.entries(sp)
          .map(([s, w]) => `${s}:${Number(w).toFixed(4)}`)
          .sort()
          .join("|")
      );
    }
    if (struct.occupancies) {
      return struct.symbols.map(
        (sym, i) => `${sym}:${Number(struct.occupancies[i]).toFixed(4)}`
      );
    }
    return struct.symbols.map((sym) => `${sym}:1.0000`);
  }

  function matchPeriodicMappingJS(fracN, cellN, sigs, rotMat, transVec, symprec) {
    const n = sigs.length;
    if (n === 0) return [];
    const symSq = symprec * symprec;
    const perm = new Array(n).fill(-1);
    const used = new Uint8Array(n);
    for (let i = 0; i < n; i++) {
      const rf = matVec3x3(rotMat, fracN[i]);
      const mapped = cleanFracVec([
        rf[0] + transVec[0],
        rf[1] + transVec[1],
        rf[2] + transVec[2],
      ]);
      let bestJ = -1;
      let bestD2 = symSq;
      for (let j = 0; j < n; j++) {
        if (used[j] || sigs[j] !== sigs[i]) continue;
        const df0 = mapped[0] - fracN[j][0] - Math.round(mapped[0] - fracN[j][0]);
        const df1 = mapped[1] - fracN[j][1] - Math.round(mapped[1] - fracN[j][1]);
        const df2 = mapped[2] - fracN[j][2] - Math.round(mapped[2] - fracN[j][2]);
        const dv = vecMat3x3([df0, df1, df2], cellN);
        const d2 = dot3(dv, dv);
        if (d2 <= bestD2) {
          bestD2 = d2;
          bestJ = j;
        }
      }
      if (bestJ < 0) return null;
      used[bestJ] = 1;
      perm[i] = bestJ;
    }
    return perm;
  }

  function findPureTranslationsFallbackJS(fracN, cellN, sigs, symprec) {
    const n = sigs.length;
    if (n <= 1) {
      return {
        trans: [[0.0, 0.0, 0.0]],
        perms: [Array.from({ length: n }, (_, i) => i)],
      };
    }
    const bySig = new Map();
    for (let i = 0; i < n; i++) {
      if (!bySig.has(sigs[i])) bySig.set(sigs[i], []);
      bySig.get(sigs[i]).push(i);
    }
    let rarest = null;
    for (const grp of bySig.values()) {
      if (!rarest || grp.length < rarest.length) rarest = grp;
    }
    const anchor = rarest[0];
    const ident = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    const transOut = [[0.0, 0.0, 0.0]];
    const permsOut = [Array.from({ length: n }, (_, i) => i)];
    for (let k = 1; k < rarest.length; k++) {
      const candJ = rarest[k];
      const tCand = cleanFracVec([
        fracN[candJ][0] - fracN[anchor][0],
        fracN[candJ][1] - fracN[anchor][1],
        fracN[candJ][2] - fracN[anchor][2],
      ]);
      const perm = matchPeriodicMappingJS(fracN, cellN, sigs, ident, tCand, symprec);
      if (perm) {
        const meanDf = [0.0, 0.0, 0.0];
        for (let i = 0; i < n; i++) {
          const pIdx = perm[i];
          for (let ax = 0; ax < 3; ax++) {
            const df = fracN[pIdx][ax] - fracN[i][ax] - tCand[ax];
            meanDf[ax] += df - Math.round(df);
          }
        }
        transOut.push(
          cleanFracVec([
            tCand[0] + meanDf[0] / n,
            tCand[1] + meanDf[1] / n,
            tCand[2] + meanDf[2] / n,
          ])
        );
        permsOut.push(perm);
      }
    }
    return { trans: transOut, perms: permsOut };
  }

  function findPrimitiveCellFallbackJS(struct, symprec = 1e-3) {
    if (!(Number.isFinite(symprec) && symprec > 0.0)) {
      throw new Error(`Symmetry tolerance must be > 0, got ${String(symprec)}.`);
    }
    if (!struct.cell || Math.abs(det3x3(struct.cell)) < 1e-12) {
      throw new Error("Crystallographic symmetry analysis requires a 3D unit cell.");
    }
    const { niggliCell } = niggliMatrixWithTransformJS(struct.cell);
    const nAtoms = struct.symbols.length;
    if (nAtoms <= 1) return niggliReduceFallbackJS(struct);
    const invN = inv3x3(niggliCell);
    const fracN = struct.positions.map((p) => cleanFracVec(vecMat3x3(p, invN)));
    const sigs = siteSignaturesJS(struct);
    const { trans: pureTrans } = findPureTranslationsFallbackJS(
      fracN,
      niggliCell,
      sigs,
      symprec
    );
    const kMult = pureTrans.length;
    if (kMult <= 1 || nAtoms % kMult !== 0) {
      return niggliReduceFallbackJS(struct);
    }

    const volTarget = Math.abs(det3x3(niggliCell)) / kMult;
    const candVecs = [];
    for (const tVec of pureTrans) {
      for (let sx = -1; sx <= 1; sx++) {
        for (let sy = -1; sy <= 1; sy++) {
          for (let sz = -1; sz <= 1; sz++) {
            const pt = vecMat3x3([tVec[0] + sx, tVec[1] + sy, tVec[2] + sz], niggliCell);
            const nrm = norm3(pt);
            if (nrm > Math.max(symprec * 2.0, 1e-4)) {
              candVecs.push(pt);
            }
          }
        }
      }
    }
    candVecs.sort((a, b) => dot3(a, a) - dot3(b, b));
    const uniq = [];
    for (const vec of candVecs) {
      if (
        !uniq.some(
          (u) => Math.hypot(vec[0] - u[0], vec[1] - u[1], vec[2] - u[2]) <= symprec * 2.0
        )
      ) {
        uniq.push(vec);
        if (uniq.length >= 48) break;
      }
    }
    if (uniq.length < 3) return niggliReduceFallbackJS(struct);

    const p0 = uniq[0];
    let p1 = null;
    let p1Idx = 0;
    for (let idx = 1; idx < uniq.length; idx++) {
      if (norm3(cross3(p0, uniq[idx])) > 1e-4) {
        p1 = uniq[idx];
        p1Idx = idx;
        break;
      }
    }
    if (!p1) return niggliReduceFallbackJS(struct);
    const cross01 = cross3(p0, p1);
    let primCell = null;
    for (let idx = p1Idx + 1; idx < uniq.length; idx++) {
      const detVal = dot3(cross01, uniq[idx]);
      if (Math.abs(Math.abs(detVal) - volTarget) <= 0.02 * volTarget) {
        const p2 = detVal > 0.0
          ? uniq[idx]
          : [-uniq[idx][0], -uniq[idx][1], -uniq[idx][2]];
        primCell = [p0, p1, p2];
        break;
      }
    }
    if (!primCell) return niggliReduceFallbackJS(struct);
    primCell = niggliMatrixWithTransformJS(primCell).niggliCell;

    const invP = inv3x3(primCell);
    const fracP = struct.positions.map((p) => cleanFracVec(vecMat3x3(p, invP)));
    const assigned = new Uint8Array(nAtoms);
    const clusters = [];
    const tolSq = (2.5 * symprec) * (2.5 * symprec);
    for (let i = 0; i < nAtoms; i++) {
      if (assigned[i]) continue;
      const grp = [i];
      assigned[i] = 1;
      for (let j = i + 1; j < nAtoms; j++) {
        if (assigned[j] || sigs[j] !== sigs[i]) continue;
        const df0 = fracP[j][0] - fracP[i][0] - Math.round(fracP[j][0] - fracP[i][0]);
        const df1 = fracP[j][1] - fracP[i][1] - Math.round(fracP[j][1] - fracP[i][1]);
        const df2 = fracP[j][2] - fracP[i][2] - Math.round(fracP[j][2] - fracP[i][2]);
        const dv = vecMat3x3([df0, df1, df2], primCell);
        if (dot3(dv, dv) <= tolSq) {
          assigned[j] = 1;
          grp.push(j);
        }
      }
      clusters.push(grp);
    }
    if (clusters.length * kMult !== nAtoms) {
      return niggliReduceFallbackJS(struct);
    }

    const baseSids = getSiteIdsJS(struct);
    const repItems = clusters.map((grp) => {
      let rep = grp[0];
      for (const idx of grp) {
        if (baseSids[idx] < baseSids[rep]) rep = idx;
      }
      const f0 = fracP[rep];
      const meanRel = [0.0, 0.0, 0.0];
      for (const idx of grp) {
        for (let ax = 0; ax < 3; ax++) {
          const d = fracP[idx][ax] - f0[ax];
          meanRel[ax] += d - Math.round(d);
        }
      }
      const avgF = cleanFracVec([
        f0[0] + meanRel[0] / grp.length,
        f0[1] + meanRel[1] / grp.length,
        f0[2] + meanRel[2] / grp.length,
      ]);
      return { rep, sid: baseSids[rep], avgF };
    });
    repItems.sort((a, b) => a.sid - b.sid);
    const reps = repItems.map((it) => it.rep);
    const sub = subsetPerAtomFieldsJS(struct, reps);
    return buildDerivedStructureJS(struct, {
      symbols: reps.map((i) => struct.symbols[i]),
      positions: repItems.map((it) => vecMat3x3(it.avgF, primCell)),
      cell: primCell,
      site_ids: repItems.map((it) => it.sid),
      ...sub,
    });
  }

  function rotationalOrderJS(rotInt) {
    const det = Math.round(det3x3(rotInt));
    if (det !== -1 && det !== 1) return 0;
    const rProp = det === 1
      ? rotInt
      : rotInt.map((r) => [-r[0], -r[1], -r[2]]);
    let cur = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    for (let ord = 1; ord <= 6; ord++) {
      cur = matMul3x3(cur, rProp);
      if (
        cur[0][0] === 1 && cur[0][1] === 0 && cur[0][2] === 0 &&
        cur[1][0] === 0 && cur[1][1] === 1 && cur[1][2] === 0 &&
        cur[2][0] === 0 && cur[2][1] === 0 && cur[2][2] === 1
      ) {
        return [1, 2, 3, 4, 6].includes(ord) ? ord : 0;
      }
    }
    return 0;
  }

  function candidateLatticeRotationsJS(niggliCell, symprec) {
    const gram = matMul3x3T(niggliCell, niggliCell);
    const gInv = inv3x3(gram);
    if (!gInv) return [[[1, 0, 0], [0, 1, 0], [0, 0, 1]]];
    const lengths = [
      Math.sqrt(gram[0][0]),
      Math.sqrt(gram[1][1]),
      Math.sqrt(gram[2][2]),
    ];
    const lMax = Math.max(...lengths) + 2.0 * symprec;
    const bounds = [0, 1, 2].map((i) =>
      Math.min(3, Math.ceil(lMax * Math.sqrt(Math.max(gInv[i][i], 0.0)) + 1e-6))
    );
    const grid = [];
    for (let i = -bounds[0]; i <= bounds[0]; i++) {
      for (let j = -bounds[1]; j <= bounds[1]; j++) {
        for (let k = -bounds[2]; k <= bounds[2]; k++) grid.push([i, j, k]);
      }
    }
    const lenTol = Math.max(2.0 * symprec, 1e-3 * Math.min(...lengths));
    const colPools = [[], [], []];
    for (const g of grid) {
      const cv = vecMat3x3(g, niggliCell);
      const nrm = norm3(cv);
      for (let c = 0; c < 3; c++) {
        if (Math.abs(nrm - lengths[c]) <= lenTol) {
          colPools[c].push({ g, cv });
        }
      }
    }
    const cands = [];
    for (const p0 of colPools[0]) {
      for (const p1 of colPools[1]) {
        if (Math.abs(dot3(p0.cv, p1.cv) - gram[0][1]) > lenTol * (lengths[0] + lengths[1])) {
          continue;
        }
        for (const p2 of colPools[2]) {
          if (
            Math.abs(dot3(p0.cv, p2.cv) - gram[0][2]) > lenTol * (lengths[0] + lengths[2]) ||
            Math.abs(dot3(p1.cv, p2.cv) - gram[1][2]) > lenTol * (lengths[1] + lengths[2])
          ) {
            continue;
          }
          const rmat = [
            [p0.g[0], p1.g[0], p2.g[0]],
            [p0.g[1], p1.g[1], p2.g[1]],
            [p0.g[2], p1.g[2], p2.g[2]],
          ];
          if (rotationalOrderJS(rmat) > 0) cands.push(rmat);
        }
      }
    }
    return cands;
  }

  function classifyPointGroupJS(rotations) {
    const distinct = new Map();
    for (const r of rotations) {
      const key = `${r[0][0]},${r[0][1]},${r[0][2]},${r[1][0]},${r[1][1]},${r[1][2]},${r[2][0]},${r[2][1]},${r[2][2]}`;
      distinct.set(key, r);
    }
    const counts = new Map();
    for (const r of distinct.values()) {
      const d = Math.round(det3x3(r));
      const tr = Math.round(r[0][0] + r[1][1] + r[2][2]);
      const pairKey = `${d},${tr}`;
      counts.set(pairKey, (counts.get(pairKey) || 0) + 1);
    }
    const sorted = Array.from(counts.entries()).sort((a, b) => {
      const [da, ta] = a[0].split(",").map(Number);
      const [db, tb] = b[0].split(",").map(Number);
      return (da - db) || (ta - tb);
    });
    const sigStr = sorted.map(([k, c]) => `${k}:${c}`).join(";");
    return POINT_GROUP_SIG_TABLE[sigStr] || ["1", "triclinic"];
  }

  function primitiveAxisVectorJS(rotInt, order) {
    const det = Math.round(det3x3(rotInt));
    const rProp = det === 1 ? rotInt : rotInt.map((r) => [-r[0], -r[1], -r[2]]);
    const acc = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    let cur = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    for (let step = 0; step < order; step++) {
      for (let i = 0; i < 3; i++) {
        for (let j = 0; j < 3; j++) acc[i][j] += cur[i][j];
      }
      cur = matMul3x3(cur, rProp);
    }
    for (let col = 0; col < 3; col++) {
      const vec = [acc[0][col], acc[1][col], acc[2][col]];
      if (vec[0] !== 0 || vec[1] !== 0 || vec[2] !== 0) {
        const div = Math.max(1, gcd3Int(vec[0], vec[1], vec[2]));
        let out = [Math.trunc(vec[0] / div), Math.trunc(vec[1] / div), Math.trunc(vec[2] / div)];
        for (const v of out) {
          if (v !== 0) {
            if (v < 0) out = [-out[0], -out[1], -out[2]];
            break;
          }
        }
        return out;
      }
    }
    return null;
  }

  function shortPerpVectorsJS(primCell, axisM, bound = 2) {
    const axisCart = vecMat3x3(axisM, primCell);
    const axisNorm = Math.max(norm3(axisCart), 1e-12);
    const out = [];
    for (let i = -bound; i <= bound; i++) {
      for (let j = -bound; j <= bound; j++) {
        for (let k = -bound; k <= bound; k++) {
          if (i === 0 && j === 0 && k === 0) continue;
          if (gcd3Int(i, j, k) !== 1) continue;
          const mArr = [i, j, k];
          const vCart = vecMat3x3(mArr, primCell);
          const vNorm = norm3(vCart);
          if (Math.abs(dot3(vCart, axisCart)) <= 1e-2 * vNorm * axisNorm) {
            out.push({ vNorm, mArr });
          }
        }
      }
    }
    out.sort((a, b) => a.vNorm - b.vNorm);
    return out.map((it) => it.mArr);
  }

  function orientPositiveJS(pMat) {
    const out = pMat.map((r) => r.slice());
    if (det3x3(out) < 0.0) {
      out[2] = [-out[2][0], -out[2][1], -out[2][2]];
    }
    return out;
  }

  function detectCenteringLetterJS(cVecs) {
    const got = new Set(
      cVecs.map((t) => {
        const cf = cleanFracVec(t);
        return cf.map((v) => pyMod(Math.round(v * 12.0), 12)).join(",");
      })
    );
    for (const [letter, vecs] of Object.entries(CENTERING_VECTORS)) {
      if (vecs.length !== got.size) continue;
      const ref = vecs.map((t) =>
        t.map((v) => pyMod(Math.round(v * 12.0), 12)).join(",")
      );
      if (ref.every((r) => got.has(r))) return letter;
    }
    return null;
  }

  function idealizedCellFromMatrixJS(cell, crystalSystem = null) {
    let [aL, bL, cL, alpha, beta, gamma] = cellToCellparJS(cell);
    if (crystalSystem === "cubic") {
      const avg = (aL + bL + cL) / 3.0;
      aL = avg;
      bL = avg;
      cL = avg;
      alpha = 90.0;
      beta = 90.0;
      gamma = 90.0;
    } else if (crystalSystem === "tetragonal") {
      aL = 0.5 * (aL + bL);
      bL = aL;
      alpha = 90.0;
      beta = 90.0;
      gamma = 90.0;
    } else if (crystalSystem === "orthorhombic") {
      alpha = 90.0;
      beta = 90.0;
      gamma = 90.0;
    } else if (crystalSystem === "hexagonal" || crystalSystem === "trigonal") {
      aL = 0.5 * (aL + bL);
      bL = aL;
      alpha = 90.0;
      beta = 90.0;
      gamma = 120.0;
    } else if (crystalSystem === "monoclinic") {
      alpha = 90.0;
      gamma = 90.0;
    }
    return cellparToCellJS(aL, bL, cL, alpha, beta, gamma);
  }

  function standardizeCellFallbackJS(struct, opts = {}) {
    const toPrimitive = Boolean(opts.to_primitive ?? opts.toPrimitive ?? false);
    const symprec = Number(opts.symprec ?? 1e-3);
    const prim = findPrimitiveCellFallbackJS(struct, symprec);
    const primCell = prim.cell;
    const invPrim = inv3x3(primCell);
    const pFrac = prim.positions.map((p) => cleanFracVec(vecMat3x3(p, invPrim)));
    if (toPrimitive) {
      const stdPrim = idealizedCellFromMatrixJS(primCell, null);
      return buildDerivedStructureJS(prim, {
        cell: stdPrim,
        positions: pFrac.map((f) => vecMat3x3(f, stdPrim)),
      });
    }

    const sigs = siteSignaturesJS(prim);
    const candRots = candidateLatticeRotationsJS(primCell, symprec);
    const primRots = [];
    if (pFrac.length === 0) {
      primRots.push(...candRots);
    } else {
      const { trans: pureT } = findPureTranslationsFallbackJS(pFrac, primCell, sigs, symprec);
      const bySig = new Map();
      for (let i = 0; i < sigs.length; i++) {
        if (!bySig.has(sigs[i])) bySig.set(sigs[i], []);
        bySig.get(sigs[i]).push(i);
      }
      let rarest = null;
      for (const grp of bySig.values()) {
        if (!rarest || grp.length < rarest.length) rarest = grp;
      }
      const anchor = rarest[0];
      for (const rMat of candRots) {
        const rotAnchor = matVec3x3(rMat, pFrac[anchor]);
        for (const candJ of rarest) {
          const tTry = cleanFracVec([
            pFrac[candJ][0] - rotAnchor[0],
            pFrac[candJ][1] - rotAnchor[1],
            pFrac[candJ][2] - rotAnchor[2],
          ]);
          if (matchPeriodicMappingJS(pFrac, primCell, sigs, rMat, tTry, symprec)) {
            primRots.push(rMat);
            break;
          }
        }
      }
      void pureT;
    }

    const [, crystalSystem] = classifyPointGroupJS(primRots);
    const axesByOrder = { 2: [], 3: [], 4: [], 6: [] };
    for (const rMat of primRots) {
      const ord = rotationalOrderJS(rMat);
      if (axesByOrder[ord]) {
        const axV = primitiveAxisVectorJS(rMat, ord);
        if (
          axV &&
          !axesByOrder[ord].some(
            (prev) =>
              (prev[0] === axV[0] && prev[1] === axV[1] && prev[2] === axV[2]) ||
              (prev[0] === -axV[0] && prev[1] === -axV[1] && prev[2] === -axV[2])
          )
        ) {
          axesByOrder[ord].push(axV);
        }
      }
    }

    const pCands = [];
    if (crystalSystem === "cubic") {
      let ax3 = axesByOrder[4].length === 3 ? axesByOrder[4] : [];
      if (ax3.length !== 3) {
        ax3 = axesByOrder[2]
          .filter((ax) => {
            const cA = vecMat3x3(ax, primCell);
            let cnt = 0;
            for (const other of axesByOrder[2]) {
              if (Math.abs(dot3(cA, vecMat3x3(other, primCell))) < 1e-2) cnt += 1;
            }
            return cnt >= 2;
          })
          .slice(0, 3);
      }
      if (ax3.length === 3) pCands.push(orientPositiveJS(ax3));
    } else if (crystalSystem === "tetragonal" && axesByOrder[4].length) {
      const mc = axesByOrder[4][0];
      const perp = shortPerpVectorsJS(primCell, mc);
      for (let i = 0; i < Math.min(8, perp.length); i++) {
        const va = vecMat3x3(perp[i], primCell);
        const na = norm3(va);
        for (let j = i + 1; j < Math.min(16, perp.length); j++) {
          const vb = vecMat3x3(perp[j], primCell);
          if (Math.abs(norm3(vb) - na) <= 1e-2 * na && Math.abs(dot3(va, vb)) <= 1e-2 * na * na) {
            const pc = orientPositiveJS([perp[i], perp[j], mc]);
            if ([1, 2].includes(Math.round(Math.abs(det3x3(pc))))) pCands.push(pc);
          }
        }
      }
    } else if ((crystalSystem === "hexagonal" || crystalSystem === "trigonal")) {
      const cList = axesByOrder[6].length ? axesByOrder[6] : axesByOrder[3];
      const r3List = primRots.filter((r) => rotationalOrderJS(r) === 3 && Math.round(det3x3(r)) === 1);
      if (cList.length && r3List.length) {
        const mc = cList[0];
        const perp = shortPerpVectorsJS(primCell, mc);
        if (perp.length) {
          const ma = perp[0];
          let mb = matVec3x3(r3List[0], ma);
          if (dot3(vecMat3x3(ma, primCell), vecMat3x3(mb, primCell)) > 0.0) {
            mb = [-mb[0], -mb[1], -mb[2]];
          }
          const pc = orientPositiveJS([ma, mb, mc]);
          if ([1, 3].includes(Math.round(Math.abs(det3x3(pc))))) pCands.push(pc);
        }
      }
    } else if (crystalSystem === "orthorhombic" && axesByOrder[2].length >= 3) {
      pCands.push(orientPositiveJS(axesByOrder[2].slice(0, 3)));
    } else if (crystalSystem === "monoclinic" && axesByOrder[2].length) {
      const mb = axesByOrder[2][0];
      const perp = shortPerpVectorsJS(primCell, mb);
      const lim = Math.min(6, perp.length);
      for (let ia = 0; ia < lim; ia++) {
        for (let ic = 0; ic < lim; ic++) {
          if (ia === ic) continue;
          let pc = [perp[ia], mb, perp[ic]];
          const d = Math.round(det3x3(pc));
          if ([1, 2].includes(Math.abs(d))) {
            if (d < 0) pc = [perp[ia], [-mb[0], -mb[1], -mb[2]], perp[ic]];
            if (dot3(vecMat3x3(pc[0], primCell), vecMat3x3(pc[2], primCell)) <= 1e-4) {
              pCands.push(pc);
            }
          }
        }
      }
    }
    if (!pCands.length) pCands.push([[1, 0, 0], [0, 1, 0], [0, 0, 1]]);

    let chosenP = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    let chosenCenterVecs = [[0, 0, 0]];
    for (const pMat of pCands) {
      const detP = Math.round(Math.abs(det3x3(pMat)));
      if (![1, 2, 3, 4].includes(detP)) continue;
      const pInv = inv3x3(pMat);
      if (!pInv) continue;
      const pInvT = transpose3x3(pInv);
      const cVecs = [[0.0, 0.0, 0.0]];
      if (detP > 1) {
        for (let mx = -detP; mx <= detP && cVecs.length < detP; mx++) {
          for (let my = -detP; my <= detP && cVecs.length < detP; my++) {
            for (let mz = -detP; mz <= detP && cVecs.length < detP; mz++) {
              const fc = cleanFracVec(matVec3x3(pInvT, [mx, my, mz]));
              const dup = cVecs.some((prev) =>
                Math.max(
                  Math.abs(fc[0] - prev[0] - Math.round(fc[0] - prev[0])),
                  Math.abs(fc[1] - prev[1] - Math.round(fc[1] - prev[1])),
                  Math.abs(fc[2] - prev[2] - Math.round(fc[2] - prev[2]))
                ) < 1e-5
              );
              if (!dup) cVecs.push(fc);
            }
          }
        }
      }
      const cent = detectCenteringLetterJS(cVecs);
      if (cent) {
        chosenP = pMat;
        chosenCenterVecs = CENTERING_VECTORS[cent].length === detP
          ? CENTERING_VECTORS[cent]
          : cVecs;
        break;
      }
    }

    const rawConvCell = matMul3x3(chosenP, primCell);
    const stdConvCell = idealizedCellFromMatrixJS(rawConvCell, crystalSystem);
    if (pFrac.length === 0) {
      return buildDerivedStructureJS(prim, {
        symbols: [],
        positions: [],
        cell: stdConvCell,
        site_ids: [],
      });
    }
    const pInvT = transpose3x3(inv3x3(chosenP));
    const srcIdx = [];
    const convFracs = [];
    for (let idx = 0; idx < pFrac.length; idx++) {
      const fBase = matVec3x3(pInvT, pFrac[idx]);
      for (const cShift of chosenCenterVecs) {
        srcIdx.push(idx);
        convFracs.push(
          cleanFracVec([
            fBase[0] + cShift[0],
            fBase[1] + cShift[1],
            fBase[2] + cShift[2],
          ])
        );
      }
    }
    const sub = subsetPerAtomFieldsJS(prim, srcIdx);
    const baseSids = getSiteIdsJS(prim);
    const outSids = chosenCenterVecs.length > 1
      ? Array.from({ length: srcIdx.length }, (_, i) => i)
      : srcIdx.map((i) => baseSids[i]);
    return buildDerivedStructureJS(prim, {
      symbols: srcIdx.map((i) => prim.symbols[i]),
      positions: convFracs.map((f) => vecMat3x3(f, stdConvCell)),
      cell: stdConvCell,
      site_ids: outSids,
      ...sub,
    });
  }
  /* @xm-standalone-end */

  function niggliReduceJS(structInput, opts = {}) {
    const struct = normalizeStructureJS(structInput);
    const eps = Number(opts.eps ?? 1e-5);
    if (root.XMCrystIO && typeof root.XMCrystIO.niggliReduceJS === "function") {
      return invalidateEditedStructureJS(
        normalizeStructureJS(root.XMCrystIO.niggliReduceJS(struct, eps))
      );
    }
    return niggliReduceFallbackJS(struct, eps);
  }

  function findPrimitiveCellJS(structInput, opts = {}) {
    const struct = normalizeStructureJS(structInput);
    const symprec = Number(opts.symprec ?? 1e-3);
    if (
      root.XMCrystIO &&
      typeof root.XMCrystIO.findPrimitiveCellJS === "function"
    ) {
      return invalidateEditedStructureJS(
        normalizeStructureJS(root.XMCrystIO.findPrimitiveCellJS(struct, symprec))
      );
    }
    return findPrimitiveCellFallbackJS(struct, symprec);
  }

  function standardizeCellJS(structInput, opts = {}) {
    const struct = normalizeStructureJS(structInput);
    const toPrimitive = Boolean(opts.to_primitive ?? opts.toPrimitive ?? false);
    const symprec = Number(opts.symprec ?? 1e-3);
    if (
      root.XMCrystIO &&
      typeof root.XMCrystIO.standardizeCellJS === "function"
    ) {
      return invalidateEditedStructureJS(
        normalizeStructureJS(
          root.XMCrystIO.standardizeCellJS(struct, {
            toPrimitive,
            to_primitive: toPrimitive,
            symprec,
          })
        )
      );
    }
    return standardizeCellFallbackJS(struct, { to_primitive: toPrimitive, symprec });
  }

  // -------------------------------------------------------------------------
  // 3. Substitution, Seeded Alloy Doping & Disorder Realization
  // -------------------------------------------------------------------------

  function resolveSubstitutionsJS(struct, targets, newSymbol, byIndex) {
    const edits = [];
    if (
      targets &&
      typeof targets === "object" &&
      !Array.isArray(targets)
    ) {
      if (newSymbol !== null && newSymbol !== undefined) {
        throw new Error("Do not pass 'new_symbol' when 'targets' is a mapping.");
      }
      for (const [key, valSym] of Object.entries(targets)) {
        const canonNew = canonicalSymbolJS(valSym);
        if (/^\d+$/.test(key)) {
          const idx = resolveSiteIndexJS(struct, Number(key), byIndex);
          edits.push([idx, canonNew]);
        } else {
          const canonOld = canonicalSymbolJS(key);
          for (let i = 0; i < struct.symbols.length; i++) {
            if (struct.symbols[i] === canonOld) edits.push([i, canonNew]);
          }
        }
      }
      return edits;
    }
    if (newSymbol === null || newSymbol === undefined) {
      throw new Error("'new_symbol' is required.");
    }
    const canonNew = canonicalSymbolJS(newSymbol);
    if (typeof targets === "string") {
      const canonOld = canonicalSymbolJS(targets);
      for (let i = 0; i < struct.symbols.length; i++) {
        if (struct.symbols[i] === canonOld) edits.push([i, canonNew]);
      }
      return edits;
    }
    const items = typeof targets === "number"
      ? [targets]
      : (Array.isArray(targets) ? targets : null);
    if (!items) {
      throw new Error(`Invalid targets: ${JSON.stringify(targets)}.`);
    }
    for (const item of items) {
      edits.push([resolveSiteIndexJS(struct, item, byIndex), canonNew]);
    }
    return edits;
  }

  function substituteSitesJS(structInput, opts = {}) {
    const struct = normalizeStructureJS(structInput);
    const targets = opts.targets ?? opts.site_ids ?? opts.siteIds;
    const newSymbol = opts.new_symbol ?? opts.newSymbol ?? null;
    const byIndex = Boolean(opts.by_index ?? opts.byIndex ?? false);
    const edits = resolveSubstitutionsJS(struct, targets, newSymbol, byIndex);
    const newSyms = struct.symbols.slice();
    const spCur = struct.site_species
      ? struct.site_species.map((sp) => deepCloneJSON(sp))
      : null;
    const occCur = struct.occupancies ? struct.occupancies.slice() : null;
    for (const [idx, symNew] of edits) {
      newSyms[idx] = symNew;
      if (spCur) spCur[idx] = { [symNew]: 1.0 };
      if (occCur) occCur[idx] = 1.0;
    }
    return buildDerivedStructureJS(struct, {
      symbols: newSyms,
      occupancies: occCur,
      site_species: spCur,
    });
  }

  function attachReportHelpers(reportObj, dopedOrRealizedStruct) {
    Object.defineProperties(reportObj, {
      atoms: {
        value: dopedOrRealizedStruct,
        enumerable: false,
        configurable: true,
      },
      structure: {
        value: dopedOrRealizedStruct,
        enumerable: false,
        configurable: true,
      },
      report: {
        value: reportObj,
        enumerable: false,
        configurable: true,
      },
      [Symbol.iterator]: {
        value: function* () {
          yield dopedOrRealizedStruct;
          yield reportObj;
        },
        enumerable: false,
        configurable: true,
      },
    });
    return reportObj;
  }

  function dopeSublatticeJS(structInput, opts = {}) {
    const struct = normalizeStructureJS(structInput);
    const target = canonicalSymbolJS(opts.target_symbol ?? opts.targetSymbol);
    const dopant = canonicalSymbolJS(opts.dopant_symbol ?? opts.dopantSymbol);
    const fraction = Number(opts.fraction);
    if (!Number.isFinite(fraction) || fraction < 0.0 || fraction > 1.0) {
      throw new Error("Doping fraction must be in [0, 1].");
    }
    const subIdx = [];
    for (let i = 0; i < struct.symbols.length; i++) {
      if (struct.symbols[i] === target) subIdx.push(i);
    }
    if (!subIdx.length) {
      throw new Error(`Sublattice '${target}' not found.`);
    }
    const nSub = subIdx.length;
    const seed = opts.seed === undefined || opts.seed === null ? 0 : Math.trunc(Number(opts.seed));

    let chosenSids;
    const explicitIds = opts.substituted_site_ids ?? opts.substitutedSiteIds ?? null;
    if (Array.isArray(explicitIds)) {
      chosenSids = explicitIds.map((x) => Math.trunc(Number(x)));
    } else {
      const kSub = Math.min(nSub, Math.max(0, Math.round(fraction * nSub)));
      const sids = getSiteIdsJS(struct);
      if (kSub === 0) {
        chosenSids = [];
      } else if (kSub === nSub) {
        chosenSids = subIdx.map((idx) => sids[idx]);
      } else {
        const rng = createNumpyPCG64(seed);
        const picked = rng.choiceWithoutReplacement(nSub, kSub).sort((a, b) => a - b);
        chosenSids = picked.map((p) => sids[subIdx[p]]);
      }
    }

    const kCount = chosenSids.length;
    const doped = kCount > 0
      ? substituteSitesJS(struct, { targets: chosenSids, new_symbol: dopant })
      : buildDerivedStructureJS(struct, {});

    const achieved = nSub > 0 ? kCount / nSub : 0.0;
    let recMult = null;
    if (Math.abs(achieved - fraction) > 0.01) {
      recMult = 128;
      for (let mult = 2; mult <= 128; mult++) {
        const cand = pyRound(fraction * mult * nSub) / (mult * nSub);
        if (Math.abs(cand - fraction) <= 0.01) {
          recMult = mult;
          break;
        }
      }
    }

    const pythonReportDict = {
      target_symbol: target,
      dopant_symbol: dopant,
      requested_fraction: fraction,
      achieved_fraction: achieved,
      substituted_count: kCount,
      sublattice_size: nSub,
      substituted_site_ids: chosenSids.slice(),
      formula: doped.formula,
      recommended_supercell_factor: recMult,
    };
    doped.metadata.doping_report = deepCloneJSON(pythonReportDict);

    const report = {
      ...pythonReportDict,
      concentration_denominator: `${kCount}/${nSub}`,
      targetSymbol: target,
      dopantSymbol: dopant,
      requestedFraction: fraction,
      achievedFraction: achieved,
      substitutedCount: kCount,
      sublatticeSize: nSub,
      concentrationDenominator: `${kCount}/${nSub}`,
      substitutedSiteIds: chosenSids.slice(),
      recommendedSupercellFactor: recMult,
    };
    attachReportHelpers(report, doped);
    return { atoms: doped, report, pythonReportDict };
  }

  function largestRemainderCountsJS(weights, totalSites) {
    const expected = weights.map((w) => w * totalSites);
    const floors = expected.map((val) => Math.floor(val + 1e-12));
    const sumFloors = floors.reduce((a, b) => a + b, 0);
    const deficit = totalSites - sumFloors;
    if (deficit > 0) {
      const order = Array.from({ length: weights.length }, (_, idx) => idx).sort(
        (a, b) => ((expected[b] - floors[b]) - (expected[a] - floors[a])) || (a - b)
      );
      for (let k = 0; k < deficit; k++) floors[order[k]] += 1;
    } else if (deficit < 0) {
      const order = Array.from({ length: weights.length }, (_, idx) => idx).sort(
        (a, b) => ((expected[a] - floors[a]) - (expected[b] - floors[b])) || (a - b)
      );
      for (let k = 0; k < Math.abs(deficit); k++) {
        floors[order[k]] = Math.max(0, floors[order[k]] - 1);
      }
    }
    return floors;
  }

  function assignDisorderedSublatticesJS(siteDists, seed) {
    const groups = new Map();
    const sigItemsByKey = new Map();
    for (let idx = 0; idx < siteDists.length; idx++) {
      const dist = siteDists[idx];
      const items = Object.entries(dist)
        .map(([sym, w]) => [sym, Number(Number(w).toFixed(8))])
        .sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : a[1] - b[1]));
      const key = JSON.stringify(items);
      if (!groups.has(key)) {
        groups.set(key, []);
        sigItemsByKey.set(key, items);
      }
      groups.get(key).push(idx);
    }

    // Sort group signatures lexicographically just like Python sorted(groups)
    const sortedKeys = Array.from(groups.keys()).sort((ka, kb) => {
      const ia = sigItemsByKey.get(ka);
      const ib = sigItemsByKey.get(kb);
      const len = Math.min(ia.length, ib.length);
      for (let k = 0; k < len; k++) {
        if (ia[k][0] !== ib[k][0]) return ia[k][0] < ib[k][0] ? -1 : 1;
        if (ia[k][1] !== ib[k][1]) return ia[k][1] - ib[k][1];
      }
      return ia.length - ib.length;
    });

    const rng = createNumpyPCG64(seed);
    const assigned = new Array(siteDists.length).fill(null);
    let denomErr = 0.0;
    const notes = [];

    for (const key of sortedKeys) {
      const sig = sigItemsByKey.get(key);
      const gIdx = groups.get(key);
      const nGrp = gIdx.length;
      const names = sig.map((it) => it[0]);
      const weights = names.map((nm) => siteDists[gIdx[0]][nm]);
      const wSum = weights.reduce((a, b) => a + b, 0.0);
      const vacW = Math.max(0.0, 1.0 - Math.min(1.0, wSum));
      if (names.length === 1 && vacW <= 1e-8) {
        for (const pos of gIdx) assigned[pos] = names[0];
        continue;
      }
      let labels = [...names, ...(vacW > 1e-8 ? [null] : [])];
      let probs = [...weights, ...(vacW > 1e-8 ? [vacW] : [])];
      const pSum = probs.reduce((a, b) => a + b, 0.0);
      if (pSum > 0.0) {
        probs = probs.map((p) => p / pSum);
      } else {
        probs = [1.0];
        labels = [null];
      }
      const counts = largestRemainderCountsJS(probs, nGrp);
      for (let k = 0; k < probs.length; k++) {
        denomErr = Math.max(denomErr, Math.abs(counts[k] / nGrp - probs[k]));
      }
      const perm = rng.permutation(gIdx);
      let cur = 0;
      for (let k = 0; k < labels.length; k++) {
        const lbl = labels[k];
        const cnt = counts[k];
        for (let m = cur; m < cur + cnt; m++) {
          assigned[perm[m]] = lbl;
        }
        cur += cnt;
      }
      const desc = labels
        .map((lS, k) => `${lS || "Vac"}:${counts[k]}/${nGrp}`)
        .join("+");
      notes.push(`Realized sublattice (${nGrp} sites) -> ${desc}.`);
    }
    return { assigned, denomErr, notes };
  }

  function realizeDisorderedSupercellJS(structInput, opts = {}) {
    const struct = normalizeStructureJS(structInput);
    const supercell = opts.supercell ?? [2, 2, 2];
    const seed = Math.trunc(Number(opts.seed ?? 0));
    const pMat = coerceSupercellMatrixJS(supercell);
    const detP = Math.round(det3x3(pMat));
    const expanded = makeSupercellJS(struct, { matrix: pMat });
    const nInit = expanded.symbols.length;

    const siteDists = [];
    const targetCounts = {};
    for (let idx = 0; idx < nInit; idx++) {
      let dist = {};
      if (expanded.site_species) {
        for (const [k, v] of Object.entries(expanded.site_species[idx])) {
          if (Number(v) > 1e-12) dist[k] = Number(v);
        }
      } else if (expanded.occupancies) {
        const wVal = Number(expanded.occupancies[idx]);
        if (wVal > 1e-12) dist[expanded.symbols[idx]] = wVal;
      } else {
        dist[expanded.symbols[idx]] = 1.0;
      }
      const dSum = Object.values(dist).reduce((a, b) => a + b, 0.0);
      if (dSum > 1.0 + 1e-5) {
        throw new Error(`Site ${idx} occupancy > 1.0.`);
      }
      siteDists.push(dist);
      for (const [spSym, wVal] of Object.entries(dist)) {
        targetCounts[spSym] = (targetCounts[spSym] || 0.0) + wVal;
      }
    }

    const { assigned, denomErr, notes } = assignDisorderedSublatticesJS(
      siteDists,
      seed
    );
    const keep = [];
    const keptSyms = [];
    for (let i = 0; i < assigned.length; i++) {
      if (assigned[i] !== null) {
        keep.push(i);
        keptSyms.push(String(assigned[i]));
      }
    }
    const nFinal = keep.length;
    const perAtom = subsetPerAtomFieldsJS(expanded, keep);
    perAtom.occupancies = Array.from({ length: nFinal }, () => 1.0);
    perAtom.site_species = null;

    const meta = deepCloneJSON(expanded.metadata || {});
    const expSids = getSiteIdsJS(expanded);
    meta.realized_from_site_ids = keep.map((i) => expSids[i]);
    for (const key of ["parent_site_ids", "supercell_ijk"]) {
      if (Array.isArray(meta[key]) && meta[key].length === nInit) {
        meta[key] = keep.map((i) => meta[key][i]);
      }
    }

    const realized = buildDerivedStructureJS(expanded, {
      symbols: keptSyms,
      positions: keep.map((i) => expanded.positions[i].slice()),
      metadata: meta,
      site_ids: Array.from({ length: nFinal }, (_, i) => i),
      ...perAtom,
    });

    const allSyms = Array.from(
      new Set([...Object.keys(targetCounts), ...keptSyms])
    ).sort();
    const achCounts = {};
    for (const s of allSyms) {
      achCounts[s] = keptSyms.filter((x) => x === s).length;
    }
    const sortedTargetKeys = Object.keys(targetCounts).sort();
    const sortedTargets = {};
    let totT = 0.0;
    for (const k of sortedTargetKeys) {
      sortedTargets[k] = targetCounts[k];
      totT += targetCounts[k];
    }
    const targetComp = {};
    if (totT > 0.0) {
      for (const k of sortedTargetKeys) targetComp[k] = sortedTargets[k] / totT;
    }
    const achComp = {};
    if (nFinal > 0) {
      for (const k of allSyms) achComp[k] = achCounts[k] / nFinal;
    }
    const outNotes = notes.length ? notes : ["No fractional disorder present."];

    const pythonReportDict = {
      supercell_matrix: pMat.map((r) => [r[0], r[1], r[2]]),
      supercell_factor: detP,
      initial_site_count: nInit,
      final_atom_count: nFinal,
      removed_vacancy_count: nInit - nFinal,
      target_counts: sortedTargets,
      achieved_counts: achCounts,
      target_composition: targetComp,
      achieved_composition: achComp,
      denominator_error: denomErr,
      formula: realized.formula,
      notes: outNotes.slice(),
    };
    realized.metadata.disorder_realization = deepCloneJSON(pythonReportDict);

    const report = {
      ...pythonReportDict,
      achieved_formula: realized.formula,
      supercell_sites: nInit,
      vacancies_created: nInit - nFinal,
      max_composition_error: denomErr,
      targetComposition: deepCloneJSON(targetComp),
      achievedComposition: deepCloneJSON(achComp),
      achievedFormula: realized.formula,
      supercellSites: nInit,
      vacanciesCreated: nInit - nFinal,
      maxCompositionError: denomErr,
    };
    attachReportHelpers(report, realized);
    return { atoms: realized, report, pythonReportDict };
  }

  // -------------------------------------------------------------------------
  // 4. Point, Planar & Extended Defect Builders + MIC Validation
  // -------------------------------------------------------------------------

  function validateDefectModeJS(mode) {
    const key = String(mode ?? "atomistic").trim().toLowerCase();
    if (key !== "atomistic" && key !== "schematic") {
      throw new Error(
        `Unknown representation mode ${String(mode)}; expected 'atomistic' or 'schematic'.`
      );
    }
    return key;
  }

  function recordDefectMetaJS(meta, info) {
    const history = Array.isArray(meta.defect_history)
      ? meta.defect_history.slice()
      : [];
    history.push(info);
    meta.defect_history = history;
    meta.defect_info = info;
  }

  function createVacancyJS(structInput, opts = {}) {
    const struct = normalizeStructureJS(structInput);
    const siteIdRaw = opts.site_id ?? opts.siteId;
    const byIndex = Boolean(opts.by_index ?? opts.byIndex ?? false);
    const idx = resolveSiteIndexJS(struct, siteIdRaw, byIndex);
    const sids = getSiteIdsJS(struct);
    const removedSid = sids[idx];
    const removedSym = struct.symbols[idx];
    const removedPos = struct.positions[idx].slice();

    const keep = [];
    for (let i = 0; i < struct.symbols.length; i++) {
      if (i !== idx) keep.push(i);
    }
    const perAtom = subsetPerAtomFieldsJS(struct, keep);
    const meta = deepCloneJSON(struct.metadata || {});
    recordDefectMetaJS(meta, {
      kind: "vacancy",
      site_id: removedSid,
      removed_symbol: removedSym,
      removed_position: removedPos,
    });
    return buildDerivedStructureJS(struct, {
      symbols: keep.map((i) => struct.symbols[i]),
      positions: keep.map((i) => struct.positions[i].slice()),
      metadata: meta,
      site_ids: keep.map((i) => sids[i]),
      ...perAtom,
    });
  }

  function createAntisiteJS(structInput, opts = {}) {
    const struct = normalizeStructureJS(structInput);
    const siteIdRaw = opts.site_id ?? opts.siteId;
    const newSymbol = opts.new_symbol ?? opts.newSymbol ?? null;
    const swapSiteId = opts.swap_site_id ?? opts.swapSiteId ?? null;
    const byIndex = Boolean(opts.by_index ?? opts.byIndex ?? false);
    if ((newSymbol === null) === (swapSiteId === null)) {
      throw new Error("Specify exactly one of 'new_symbol' or 'swap_site_id'.");
    }
    const idxA = resolveSiteIndexJS(struct, siteIdRaw, byIndex);
    const sids = getSiteIdsJS(struct);
    const sidA = sids[idxA];
    const newSyms = struct.symbols.slice();
    const spCur = struct.site_species
      ? struct.site_species.map((sp) => deepCloneJSON(sp))
      : null;
    const occCur = struct.occupancies ? struct.occupancies.slice() : null;
    const meta = deepCloneJSON(struct.metadata || {});

    if (newSymbol !== null) {
      const canon = canonicalSymbolJS(newSymbol);
      const oldSym = newSyms[idxA];
      newSyms[idxA] = canon;
      if (spCur) spCur[idxA] = { [canon]: 1.0 };
      if (occCur) occCur[idxA] = 1.0;
      recordDefectMetaJS(meta, {
        kind: "antisite",
        site_id: sidA,
        old_symbol: oldSym,
        new_symbol: canon,
      });
    } else if (swapSiteId !== null) {
      const idxB = resolveSiteIndexJS(struct, swapSiteId, byIndex);
      if (idxA === idxB) {
        throw new Error("Antisite exchange requires two distinct sites.");
      }
      const sidB = sids[idxB];
      const symA = newSyms[idxA];
      const symB = newSyms[idxB];
      newSyms[idxA] = symB;
      newSyms[idxB] = symA;
      if (spCur) {
        const tmpSp = spCur[idxA];
        spCur[idxA] = spCur[idxB];
        spCur[idxB] = tmpSp;
      }
      if (occCur) {
        const tmpOcc = occCur[idxA];
        occCur[idxA] = occCur[idxB];
        occCur[idxB] = tmpOcc;
      }
      recordDefectMetaJS(meta, {
        kind: "antisite_pair",
        site_ids: [sidA, sidB],
        swapped_symbols: [symA, symB],
      });
    }

    return buildDerivedStructureJS(struct, {
      symbols: newSyms,
      metadata: meta,
      occupancies: occCur,
      site_ids: sids,
      site_species: spCur,
    });
  }

  function classifyVoidCoordinationJS(unitVecs) {
    const cn = unitVecs.length;
    if (cn === 4) {
      const sum = [0.0, 0.0, 0.0];
      for (const u of unitVecs) {
        sum[0] += u[0];
        sum[1] += u[1];
        sum[2] += u[2];
      }
      if (norm3(sum) > 0.35) return "general";
      let maxErr = 0.0;
      for (let i = 0; i < 4; i++) {
        for (let j = i + 1; j < 4; j++) {
          maxErr = Math.max(maxErr, Math.abs(dot3(unitVecs[i], unitVecs[j]) - (-1.0 / 3.0)));
        }
      }
      if (maxErr < 0.22) return "tetrahedral";
    } else if (cn === 6) {
      const sum = [0.0, 0.0, 0.0];
      for (const u of unitVecs) {
        sum[0] += u[0];
        sum[1] += u[1];
        sum[2] += u[2];
      }
      if (norm3(sum) > 0.40) return "general";
      const off = [];
      for (let i = 0; i < 6; i++) {
        for (let j = i + 1; j < 6; j++) {
          off.push(dot3(unitVecs[i], unitVecs[j]));
        }
      }
      off.sort((a, b) => a - b);
      const maxFirst3 = Math.max(off[0], off[1], off[2]);
      let maxRestAbs = 0.0;
      for (let k = 3; k < off.length; k++) {
        maxRestAbs = Math.max(maxRestAbs, Math.abs(off[k]));
      }
      if (maxFirst3 < -0.85 && maxRestAbs < 0.35) return "octahedral";
    }
    return "general";
  }

  function tiledHostCloudJS(struct) {
    const radii = struct.symbols.map((s) => getCovalentRadiusJS(s));
    if (!struct.cell || !(struct.pbc[0] || struct.pbc[1] || struct.pbc[2])) {
      return {
        cloudPts: struct.positions.map((r) => r.slice()),
        cloudRadii: radii,
        anchorIndices: Array.from({ length: struct.positions.length }, (_, i) => i),
      };
    }
    const wrapped = wrapPositionsJS(struct);
    const ranges = [0, 1, 2].map((ax) => (struct.pbc[ax] ? [-1, 0, 1, 2] : [0]));
    const cloudPts = [];
    const cloudRadii = [];
    const anchorIndices = [];
    for (const gx of ranges[0]) {
      for (const gy of ranges[1]) {
        for (const gz of ranges[2]) {
          const shift = vecMat3x3([gx, gy, gz], struct.cell);
          const isAnchor = gx === 0 && gy === 0 && gz === 0;
          for (let i = 0; i < wrapped.positions.length; i++) {
            if (isAnchor) anchorIndices.push(cloudPts.length);
            cloudPts.push([
              wrapped.positions[i][0] + shift[0],
              wrapped.positions[i][1] + shift[1],
              wrapped.positions[i][2] + shift[2],
            ]);
            cloudRadii.push(radii[i]);
          }
        }
      }
    }
    return { cloudPts, cloudRadii, anchorIndices };
  }

  function filterVoidCandidatesJS(struct, rawCands) {
    if (!rawCands.length) return [];
    if (struct.cell) {
      const inv = inv3x3(struct.cell);
      const wrappedHost = wrapPositionsJS(struct);
      const fracHost = fractionalPositionsJS(wrappedHost);
      const loH = [0, 1, 2].map((ax) => Math.min(...fracHost.map((f) => f[ax])) - 0.02);
      const hiH = [0, 1, 2].map((ax) => Math.max(...fracHost.map((f) => f[ax])) + 0.02);
      const out = [];
      for (const pt of rawCands) {
        const f = vecMat3x3(pt, inv);
        let ok = true;
        for (let ax = 0; ax < 3; ax++) {
          if (struct.pbc[ax]) {
            if (f[ax] < -0.15 || f[ax] > 1.15) {
              ok = false;
              break;
            }
            f[ax] = cleanFracScalar(f[ax], 1e-9);
          } else if (f[ax] < loH[ax] || f[ax] > hiH[ax]) {
            ok = false;
            break;
          }
        }
        if (ok) out.push(vecMat3x3(f, struct.cell));
      }
      return out;
    }
    const loB = [0, 1, 2].map((ax) => Math.min(...struct.positions.map((p) => p[ax])) - 0.2);
    const hiB = [0, 1, 2].map((ax) => Math.max(...struct.positions.map((p) => p[ax])) + 0.2);
    return rawCands.filter(
      (pt) =>
        pt[0] >= loB[0] && pt[0] <= hiB[0] &&
        pt[1] >= loB[1] && pt[1] <= hiB[1] &&
        pt[2] >= loB[2] && pt[2] <= hiB[2]
    );
  }

  function computeVoronoiCircumcentersJS(cloudPts, anchorIndices) {
    if (cloudPts.length < 4 || !anchorIndices.length) return [];
    const kPool = anchorIndices.length <= 32 ? 16 : (anchorIndices.length <= 96 ? 13 : 10);
    const verts = [];
    for (const aIdx of anchorIndices) {
      const p0 = cloudPts[aIdx];
      const nbs = [];
      for (let j = 0; j < cloudPts.length; j++) {
        if (j === aIdx) continue;
        const dx = cloudPts[j][0] - p0[0];
        const dy = cloudPts[j][1] - p0[1];
        const dz = cloudPts[j][2] - p0[2];
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 > 1e-8) nbs.push({ j, d2, dx, dy, dz });
      }
      nbs.sort((u, v) => u.d2 - v.d2);
      const pool = nbs.slice(0, Math.min(kPool, nbs.length));
      const checkPool = nbs.slice(0, Math.min(48, nbs.length));
      for (let a = 0; a < pool.length - 2; a++) {
        const na = pool[a];
        for (let b = a + 1; b < pool.length - 1; b++) {
          const nb = pool[b];
          for (let c = b + 1; c < pool.length; c++) {
            const nc = pool[c];
            const sol = solve3x3(
              [
                [2.0 * na.dx, 2.0 * na.dy, 2.0 * na.dz],
                [2.0 * nb.dx, 2.0 * nb.dy, 2.0 * nb.dz],
                [2.0 * nc.dx, 2.0 * nc.dy, 2.0 * nc.dz],
              ],
              [na.d2, nb.d2, nc.d2]
            );
            if (!sol) continue;
            const r2 = dot3(sol, sol);
            if (r2 < 0.40 || r2 > 36.5) continue;
            const cx = p0[0] + sol[0];
            const cy = p0[1] + sol[1];
            const cz = p0[2] + sol[2];
            const maxCheckD2 = 4.0 * r2 + 1e-3;
            let isEmpty = true;
            for (let m = 0; m < checkPool.length; m++) {
              if (checkPool[m].d2 > maxCheckD2) break;
              const q = cloudPts[checkPool[m].j];
              const qx = q[0] - cx;
              const qy = q[1] - cy;
              const qz = q[2] - cz;
              if (qx * qx + qy * qy + qz * qz < r2 - 1e-6) {
                isEmpty = false;
                break;
              }
            }
            if (isEmpty) verts.push([cx, cy, cz]);
          }
        }
      }
    }
    return verts;
  }

  function linspaceJS(start, stop, count, endpoint = true) {
    if (count <= 0) return [];
    if (count === 1) return [start];
    const div = endpoint ? count - 1 : count;
    const step = (stop - start) / div;
    return Array.from({ length: count }, (_, i) => start + i * step);
  }

  function findInterstitialSitesJS(structInput, opts = {}) {
    const struct = normalizeStructureJS(structInput);
    if (struct.symbols.length === 0) {
      throw new Error("Cannot locate interstitial voids in an empty structure.");
    }
    const maxSites = Math.trunc(Number(opts.max_sites ?? opts.maxSites ?? 8));
    const gridSpacing = Number(opts.grid_spacing ?? opts.gridSpacing ?? 0.45);
    if (maxSites < 1) {
      throw new Error("max_sites must be >= 1.");
    }
    if (!Number.isFinite(gridSpacing) || gridSpacing <= 0.05) {
      throw new Error("grid_spacing must be > 0.05 Angstrom.");
    }

    const { cloudPts, cloudRadii, anchorIndices } = tiledHostCloudJS(struct);
    const rawCands = computeVoronoiCircumcentersJS(cloudPts, anchorIndices);

    if (struct.cell) {
      const lengths = [norm3(struct.cell[0]), norm3(struct.cell[1]), norm3(struct.cell[2])];
      const counts = lengths.map((L) =>
        Math.max(4, Math.min(28, Math.ceil(L / gridSpacing)))
      );
      const fracAt = fractionalPositionsJS(wrapPositionsJS(struct));
      const fAxes = [0, 1, 2].map((ax) => {
        if (struct.pbc[ax]) {
          return linspaceJS(0.0, 1.0, counts[ax], false);
        }
        const vals = fracAt.map((f) => f[ax]);
        return linspaceJS(
          Math.min(...vals),
          Math.max(...vals),
          Math.max(3, Math.floor(counts[ax] / 2)),
          true
        );
      });
      for (const u of fAxes[0]) {
        for (const v of fAxes[1]) {
          for (const w of fAxes[2]) {
            rawCands.push(vecMat3x3([u, v, w], struct.cell));
          }
        }
      }
    } else {
      const loV = [0, 1, 2].map((ax) => Math.min(...struct.positions.map((p) => p[ax])));
      const hiV = [0, 1, 2].map((ax) => Math.max(...struct.positions.map((p) => p[ax])));
      const axes = [0, 1, 2].map((ax) =>
        linspaceJS(
          loV[ax],
          hiV[ax],
          Math.max(3, Math.min(24, Math.ceil((hiV[ax] - loV[ax]) / gridSpacing))),
          true
        )
      );
      for (const x of axes[0]) {
        for (const y of axes[1]) {
          for (const z of axes[2]) rawCands.push([x, y, z]);
        }
      }
    }

    const candPts = filterVoidCandidatesJS(struct, rawCands);
    if (!candPts.length) return [];

    const kQuery = Math.min(cloudPts.length, 24);
    const scored = [];
    for (let cIdx = 0; cIdx < candPts.length; cIdx++) {
      const pt = candPts[cIdx];
      // Maintain top kQuery nearest cloud points
      const best = [];
      for (let j = 0; j < cloudPts.length; j++) {
        const dx = cloudPts[j][0] - pt[0];
        const dy = cloudPts[j][1] - pt[1];
        const dz = cloudPts[j][2] - pt[2];
        const d2 = dx * dx + dy * dy + dz * dz;
        if (best.length < kQuery) {
          best.push({ d2, j });
          if (best.length === kQuery) best.sort((a, b) => a.d2 - b.d2);
        } else if (d2 < best[kQuery - 1].d2) {
          best[kQuery - 1] = { d2, j };
          let pos = kQuery - 1;
          while (pos > 0 && best[pos].d2 < best[pos - 1].d2) {
            const tmp = best[pos];
            best[pos] = best[pos - 1];
            best[pos - 1] = tmp;
            pos -= 1;
          }
        }
      }
      if (best.length < kQuery) best.sort((a, b) => a.d2 - b.d2);
      const d0 = Math.sqrt(best[0].d2);
      if (d0 < 0.65 || d0 > 6.0) continue;
      let clearance = Infinity;
      const dRow = [];
      const iRow = [];
      for (const item of best) {
        const d = Math.sqrt(item.d2);
        dRow.push(d);
        iRow.push(item.j);
        const clr = d - cloudRadii[item.j];
        if (clr < clearance) clearance = clr;
      }
      scored.push({ pt, d0, clearance, dRow, iRow });
    }
    if (!scored.length) return [];

    // Match np.lexsort((-dists[:, 0], -clearances)): primary -clearance, secondary -d0
    scored.sort((a, b) => {
      const dc = b.clearance - a.clearance;
      if (Math.abs(dc) > 1e-12) return dc;
      return b.d0 - a.d0;
    });

    const cellInv = struct.cell ? inv3x3(struct.cell) : null;
    const isPeriodic = Boolean(struct.cell && (struct.pbc[0] || struct.pbc[1] || struct.pbc[2]));
    const selectedPts = [];
    const results = [];

    for (const cand of scored) {
      const minSep = Math.max(0.25, 0.42 * cand.d0);
      if (selectedPts.length > 0) {
        const diffs = selectedPts.map((sp) => [
          sp[0] - cand.pt[0],
          sp[1] - cand.pt[1],
          sp[2] - cand.pt[2],
        ]);
        const micDiffs = isPeriodic
          ? minimumImageVectorJS(diffs, struct.cell, struct.pbc)
          : diffs;
        let minD = Infinity;
        for (const dv of micDiffs) {
          const d = norm3(dv);
          if (d < minD) minD = d;
        }
        if (minD < minSep) continue;
      }
      selectedPts.push(cand.pt);
      const dMin = cand.d0;
      const shellUnit = [];
      for (let k = 0; k < cand.dRow.length; k++) {
        if (cand.dRow[k] <= dMin * 1.12) {
          const q = cloudPts[cand.iRow[k]];
          const sv = [q[0] - cand.pt[0], q[1] - cand.pt[1], q[2] - cand.pt[2]];
          const nrm = Math.max(norm3(sv), 1e-12);
          shellUnit.push([sv[0] / nrm, sv[1] / nrm, sv[2] / nrm]);
        }
      }
      const geomTag = classifyVoidCoordinationJS(shellUnit);
      const fPt = cellInv ? vecMat3x3(cand.pt, cellInv) : null;
      results.push({
        rank: results.length,
        position: [cand.pt[0], cand.pt[1], cand.pt[2]],
        fractional_position: fPt ? [fPt[0], fPt[1], fPt[2]] : null,
        fractionalPosition: fPt ? [fPt[0], fPt[1], fPt[2]] : null,
        void_radius: Number(cand.clearance.toFixed(10)),
        voidRadius: Number(cand.clearance.toFixed(10)),
        nearest_distance: Number(dMin.toFixed(10)),
        nearestDistance: Number(dMin.toFixed(10)),
        coordination_number: shellUnit.length,
        coordinationNumber: shellUnit.length,
        geometry: geomTag,
        local_geometry: geomTag,
      });
      if (results.length >= maxSites) break;
    }
    return results;
  }

  function resolveInterstitialPositionJS(struct, opts = {}) {
    const position = opts.position ?? "voronoi";
    const rank = Math.trunc(Number(opts.rank ?? 0));
    if (rank < 0) throw new Error("Interstitial rank must be >= 0.");
    if (typeof position === "string") {
      const key = position.trim().toLowerCase();
      let cands = findInterstitialSitesJS(struct, { max_sites: Math.max(16, rank + 8) });
      if (key === "octahedral" || key === "tetrahedral") {
        cands = cands.filter((c) => c.geometry === key);
      } else if (key !== "voronoi" && key !== "auto") {
        throw new Error(`Unknown interstitial position mode '${position}'.`);
      }
      if (rank >= cands.length) {
        throw new Error(
          `Requested interstitial rank ${rank} unavailable (found ${cands.length} candidate(s)).`
        );
      }
      return {
        cartPt: cands[rank].position.slice(),
        geomInfo: cands[rank].geometry,
        wasStringMode: true,
      };
    }
    if (!Array.isArray(position) || position.length !== 3) {
      throw new Error("Interstitial position must be a finite 3-vector.");
    }
    const rawPt = [Number(position[0]), Number(position[1]), Number(position[2])];
    if (!rawPt.every(Number.isFinite)) {
      throw new Error("Interstitial position must be a finite 3-vector.");
    }
    const fractional = Boolean(opts.fractional ?? true);
    let cartPt;
    if (fractional) {
      if (!struct.cell) {
        throw new Error("fractional=True requires a unit cell.");
      }
      cartPt = vecMat3x3(rawPt, struct.cell);
    } else {
      cartPt = rawPt;
    }
    return { cartPt, geomInfo: "manual", wasStringMode: false };
  }

  function createInterstitialJS(structInput, opts = {}) {
    const struct = normalizeStructureJS(structInput);
    const canonSym = canonicalSymbolJS(opts.symbol);
    const { cartPt, geomInfo } = resolveInterstitialPositionJS(struct, opts);
    const sids = getSiteIdsJS(struct);
    const nextSid = nextAvailableSiteIdJS(struct);
    const nOld = struct.symbols.length;

    let magOut = null;
    if (struct.magnetic_moments) {
      if (nOld > 0 && Array.isArray(struct.magnetic_moments[0])) {
        magOut = [...struct.magnetic_moments.map((r) => r.slice()), [0.0, 0.0, 0.0]];
      } else {
        magOut = [...struct.magnetic_moments, 0.0];
      }
    }

    const meta = deepCloneJSON(struct.metadata || {});
    recordDefectMetaJS(meta, {
      kind: "interstitial",
      site_id: nextSid,
      symbol: canonSym,
      position: [cartPt[0], cartPt[1], cartPt[2]],
      geometry: geomInfo,
    });

    const out = buildDerivedStructureJS(struct, {
      symbols: [...struct.symbols, canonSym],
      positions: [...struct.positions.map((r) => r.slice()), cartPt],
      charges: struct.charges ? [...struct.charges, 0.0] : null,
      velocities: struct.velocities
        ? [...struct.velocities.map((r) => r.slice()), [0.0, 0.0, 0.0]]
        : null,
      forces: struct.forces
        ? [...struct.forces.map((r) => r.slice()), [0.0, 0.0, 0.0]]
        : null,
      occupancies: struct.occupancies ? [...struct.occupancies, 1.0] : null,
      magnetic_moments: magOut,
      atom_labels: struct.atom_labels ? [...struct.atom_labels, canonSym] : null,
      selective_dynamics: struct.selective_dynamics
        ? [...struct.selective_dynamics.map((r) => r.slice()), [true, true, true]]
        : null,
      site_species: struct.site_species
        ? [...struct.site_species.map((sp) => deepCloneJSON(sp)), { [canonSym]: 1.0 }]
        : null,
      metadata: meta,
      site_ids: [...sids, nextSid],
    });
    return { atoms: out, cartPt, geomInfo };
  }

  function createDefectComplexJS(structInput, opts = {}) {
    let cur = normalizeStructureJS(structInput);
    const steps = opts.steps;
    if (!Array.isArray(steps) || !steps.length) {
      throw new Error("Defect complex steps cannot be empty.");
    }
    const stepRecords = [];
    const resolvedSteps = [];
    for (const step of steps) {
      const kind = String(step.kind ?? step.type ?? "").trim().toLowerCase();
      const byIdx = Boolean(step.by_index ?? step.byIndex ?? false);
      if (kind === "vacancy") {
        const sidRaw = step.site_id ?? step.siteId;
        if (sidRaw === undefined || sidRaw === null) {
          throw new Error("Vacancy step requires 'site_id'.");
        }
        const idx = resolveSiteIndexJS(cur, sidRaw, byIdx);
        const canonSid = getSiteIdsJS(cur)[idx];
        cur = createVacancyJS(cur, { site_id: canonSid, by_index: false });
        resolvedSteps.push({ kind: "vacancy", site_id: canonSid });
      } else if (kind === "antisite") {
        const sidRaw = step.site_id ?? step.siteId;
        if (sidRaw === undefined || sidRaw === null) {
          throw new Error("Antisite step requires 'site_id'.");
        }
        const sids = getSiteIdsJS(cur);
        const canonSid = sids[resolveSiteIndexJS(cur, sidRaw, byIdx)];
        const newSym = step.new_symbol ?? step.newSymbol ?? step.symbol ?? null;
        const swapRaw = step.swap_site_id ?? step.swapSiteId ?? null;
        const canonSwap = swapRaw === null
          ? null
          : sids[resolveSiteIndexJS(cur, swapRaw, byIdx)];
        cur = createAntisiteJS(cur, {
          site_id: canonSid,
          new_symbol: newSym,
          swap_site_id: canonSwap,
          by_index: false,
        });
        const normStep = { kind: "antisite", site_id: canonSid };
        if (newSym !== null) normStep.new_symbol = canonicalSymbolJS(newSym);
        if (canonSwap !== null) normStep.swap_site_id = canonSwap;
        resolvedSteps.push(normStep);
      } else if (kind === "interstitial") {
        if (!step.symbol) {
          throw new Error("Interstitial step requires 'symbol'.");
        }
        const canonSym = canonicalSymbolJS(step.symbol);
        const res = createInterstitialJS(cur, {
          symbol: canonSym,
          position: step.position ?? "voronoi",
          fractional: Boolean(step.fractional ?? true),
          rank: Math.trunc(Number(step.rank ?? 0)),
        });
        cur = res.atoms;
        resolvedSteps.push({
          kind: "interstitial",
          symbol: canonSym,
          position: res.cartPt.slice(),
          fractional: false,
          rank: 0,
        });
      } else {
        throw new Error(
          `Unknown defect step kind '${kind}'; expected 'vacancy', 'antisite', or 'interstitial'.`
        );
      }
      stepRecords.push(deepCloneJSON(cur.metadata.defect_info || {}));
    }
    cur.metadata.defect_info = { kind: "complex", steps: stepRecords };
    return { atoms: cur, resolvedSteps };
  }

  function medianJS(values) {
    const sorted = values.slice().sort((a, b) => a - b);
    const mid = Math.floor(sorted.length / 2);
    if (sorted.length % 2 === 1) return sorted[mid];
    return 0.5 * (sorted[mid - 1] + sorted[mid]);
  }

  function createStackingFaultJS(structInput, opts = {}) {
    const struct = normalizeStructureJS(structInput);
    const repMode = validateDefectModeJS(opts.mode ?? "atomistic");
    const layers = Math.trunc(Number(opts.layers ?? 6));
    if (layers < 2) {
      throw new Error("Stacking fault requires layers >= 2.");
    }
    const faultShift = opts.fault_shift ?? opts.faultShift;
    if (!Array.isArray(faultShift) || faultShift.length !== 2) {
      throw new Error("fault_shift must be a finite 2-tuple (du, dv).");
    }
    const du = Number(faultShift[0]);
    const dv = Number(faultShift[1]);
    if (!Number.isFinite(du) || !Number.isFinite(dv)) {
      throw new Error("fault_shift must be a finite 2-tuple (du, dv).");
    }
    const vacuum = Number(opts.vacuum ?? 12.0);
    const hkl = [Math.trunc(opts.hkl[0]), Math.trunc(opts.hkl[1]), Math.trunc(opts.hkl[2])];

    const slab = buildSlabJS(struct, { hkl, layers, vacuum, center: true });
    if (!slab.cell || slab.symbols.length === 0) {
      slab.metadata.representation_mode = repMode;
      return slab;
    }

    const layerIds = slab.metadata.slab_layer_indices;
    let zCut;
    let upperMask;
    if (Array.isArray(layerIds) && layerIds.length === slab.symbols.length) {
      const splitLid = Math.floor(layers / 2);
      const lowerZ = [];
      const upperZ = [];
      for (let i = 0; i < layerIds.length; i++) {
        if (layerIds[i] < splitLid) lowerZ.push(slab.positions[i][2]);
        else upperZ.push(slab.positions[i][2]);
      }
      zCut = lowerZ.length && upperZ.length
        ? 0.5 * (Math.max(...lowerZ) + Math.min(...upperZ))
        : medianJS(slab.positions.map((p) => p[2]));
      upperMask = layerIds.map((lid) => lid >= splitLid);
    } else {
      zCut = medianJS(slab.positions.map((p) => p[2]));
      upperMask = slab.positions.map((p) => p[2] > zCut);
    }

    const deltaXy = [
      du * slab.cell[0][0] + dv * slab.cell[1][0],
      du * slab.cell[0][1] + dv * slab.cell[1][1],
      du * slab.cell[0][2] + dv * slab.cell[1][2],
    ];
    const newPos = slab.positions.map((p, i) => {
      if (!upperMask[i]) return p.slice();
      return [
        p[0] + deltaXy[0],
        p[1] + deltaXy[1],
        p[2] + deltaXy[2] + (repMode === "schematic" ? 0.35 : 0.0),
      ];
    });

    const faulted = wrapPositionsJS(
      buildDerivedStructureJS(slab, { positions: newPos })
    );
    faulted.metadata.representation_mode = repMode;
    recordDefectMetaJS(faulted.metadata, {
      kind: "stacking_fault",
      hkl,
      fault_shift: [du, dv],
      fault_plane_z: zCut,
      layers,
    });
    return faulted;
  }

  function orientSlabXyJS(slab) {
    if (!slab.cell || Math.abs(det3x3(slab.cell)) < 1e-12) {
      throw new Error("Interface slab requires a valid cell.");
    }
    if (
      Math.abs(slab.cell[0][1]) < 1e-9 &&
      Math.abs(slab.cell[0][2]) < 1e-9 &&
      Math.abs(slab.cell[1][2]) < 1e-9 &&
      slab.cell[0][0] > 0.0 &&
      slab.cell[1][1] > 0.0
    ) {
      return slab;
    }
    const rot = surfaceRotationFrameJS(slab.cell);
    const idx = Array.from({ length: slab.symbols.length }, (_, i) => i);
    const sub = subsetPerAtomFieldsJS(slab, idx, rot);
    return buildDerivedStructureJS(slab, {
      positions: slab.positions.map((p) => matVec3x3(rot, p)),
      cell: matMul3x3T(slab.cell, rot),
      ...sub,
    });
  }

  function buildCoherentInterfaceJS(bottomSlabInput, opts = {}) {
    const bottomSlab = normalizeStructureJS(bottomSlabInput);
    const rawTop = opts.top_slab ?? opts.topSlab;
    if (!rawTop) {
      throw new Error("build_coherent_interface requires 'top_slab'.");
    }
    const topSlab = normalizeStructureJS(rawTop);
    const repMode = validateDefectModeJS(opts.mode ?? "atomistic");
    const interfaceGap = Number(opts.interface_gap ?? opts.interfaceGap ?? 2.2);
    const vacuum = Number(opts.vacuum ?? 12.0);
    const strainTop = Boolean(opts.strain_top ?? opts.strainTop ?? true);
    if (!(Number.isFinite(interfaceGap) && interfaceGap > 0.0)) {
      throw new Error("interface_gap must be > 0 Angstrom.");
    }
    if (!(Number.isFinite(vacuum) && vacuum >= 0.0)) {
      throw new Error("vacuum must be >= 0 Angstrom.");
    }

    const bot = orientSlabXyJS(bottomSlab);
    const top = orientSlabXyJS(topSlab);
    const abBot = [
      [bot.cell[0][0], bot.cell[0][1]],
      [bot.cell[1][0], bot.cell[1][1]],
    ];
    const abTop = [
      [top.cell[0][0], top.cell[0][1]],
      [top.cell[1][0], top.cell[1][1]],
    ];
    const abTopInv = inv2x2(abTop);
    if (!abTopInv) throw new Error("Singular top_slab in-plane cell.");

    // M = abTopInv @ abBot; f2d = M.T
    const m00 = abTopInv[0][0] * abBot[0][0] + abTopInv[0][1] * abBot[1][0];
    const m01 = abTopInv[0][0] * abBot[0][1] + abTopInv[0][1] * abBot[1][1];
    const m10 = abTopInv[1][0] * abBot[0][0] + abTopInv[1][1] * abBot[1][0];
    const m11 = abTopInv[1][0] * abBot[0][1] + abTopInv[1][1] * abBot[1][1];
    const f2d = [
      [m00, m10],
      [m01, m11],
    ];
    const mismatch = [
      f2d[0][0] - 1.0,
      f2d[1][1] - 1.0,
      0.5 * (f2d[0][1] + f2d[1][0]),
    ];

    const topPositions = top.positions.map((p) => {
      if (!strainTop) return p.slice();
      const u = p[0] * abTopInv[0][0] + p[1] * abTopInv[1][0];
      const v = p[0] * abTopInv[0][1] + p[1] * abTopInv[1][1];
      return [
        u * abBot[0][0] + v * abBot[1][0],
        u * abBot[0][1] + v * abBot[1][1],
        p[2],
      ];
    });

    const gapEff = interfaceGap + (repMode === "schematic" ? 0.6 : 0.0);
    const bOut = bot.positions.map((p) => p.slice());
    const tOut = topPositions.map((p) => p.slice());
    const zbLo = bOut.length ? Math.min(...bOut.map((p) => p[2])) : 0.0;
    const zbHi = bOut.length ? Math.max(...bOut.map((p) => p[2])) : 0.0;
    const ztLo = tOut.length ? Math.min(...tOut.map((p) => p[2])) : 0.0;
    const ztHi = tOut.length ? Math.max(...tOut.map((p) => p[2])) : 0.0;
    const tBot = zbHi - zbLo;
    for (const p of bOut) p[2] -= zbLo;
    for (const p of tOut) p[2] += (tBot + gapEff) - ztLo;
    const tTot = tBot + gapEff + (ztHi - ztLo);
    const cLen = Math.max(tTot + vacuum, 1.0);
    const zShift = 0.5 * (cLen - tTot);
    for (const p of bOut) p[2] += zShift;
    for (const p of tOut) p[2] += zShift;
    const allPos = [...bOut, ...tOut];
    const ifaceZ = zShift + tBot + 0.5 * gapEff;

    const outCell = [
      [abBot[0][0], abBot[0][1], 0.0],
      [abBot[1][0], abBot[1][1], 0.0],
      [0.0, 0.0, cLen],
    ];
    const meta = {
      representation_mode: repMode,
      epitaxial_mismatch: mismatch,
      interface_plane_z: ifaceZ,
      vacuum,
    };
    const maxMis = Math.max(
      Math.abs(mismatch[0]),
      Math.abs(mismatch[1]),
      Math.abs(mismatch[2])
    );
    if (maxMis > 0.05) {
      meta.defect_warnings = [
        `Coherent epitaxial mismatch (${(maxMis * 100.0).toFixed(1)}%) exceeds 5.0%; ` +
          "consider a commensurate supercell match.",
      ];
    }
    recordDefectMetaJS(meta, {
      kind: "coherent_interface",
      epitaxial_mismatch: mismatch,
      strain_top: strainTop,
      interface_gap: interfaceGap,
    });
    const lbls = repMode === "schematic"
      ? [
          ...Array.from({ length: bot.symbols.length }, () => "substrate"),
          ...Array.from({ length: top.symbols.length }, () => "film"),
        ]
      : null;

    const stacked = wrapPositionsJS(
      buildDerivedStructureJS(bot, {
        symbols: [...bot.symbols, ...top.symbols],
        positions: allPos,
        cell: outCell,
        pbc: [true, true, false],
        charges: null,
        velocities: null,
        forces: null,
        energies: {},
        atom_labels: lbls,
        metadata: meta,
        occupancies: null,
        magnetic_moments: null,
        site_ids: Array.from(
          { length: bot.symbols.length + top.symbols.length },
          (_, i) => i
        ),
        selective_dynamics: null,
        site_species: null,
      })
    );
    const report = {
      epitaxial_mismatch: mismatch.slice(),
      epitaxialMismatch: mismatch.slice(),
      exx: mismatch[0],
      eyy: mismatch[1],
      exy: mismatch[2],
      max_mismatch: maxMis,
      maxMismatch: maxMis,
      interface_plane_z: ifaceZ,
      interfacePlaneZ: ifaceZ,
      strain_top: strainTop,
      warnings: meta.defect_warnings ? meta.defect_warnings.slice() : [],
    };
    attachReportHelpers(report, stacked);
    return { atoms: stacked, report };
  }

  function buildMirrorTwinBoundaryJS(structInput, opts = {}) {
    const struct = normalizeStructureJS(structInput);
    const repMode = validateDefectModeJS(opts.mode ?? "atomistic");
    const layersPerGrain = Math.trunc(
      Number(opts.layers_per_grain ?? opts.layersPerGrain ?? 4)
    );
    const mergeTol = Number(opts.merge_tol ?? opts.mergeTol ?? 0.5);
    if (layersPerGrain < 2) {
      throw new Error("layers_per_grain must be >= 2.");
    }
    if (!Number.isFinite(mergeTol) || mergeTol < 0.0) {
      throw new Error("merge_tol must be >= 0.0 Angstrom.");
    }
    const hkl = [Math.trunc(opts.hkl[0]), Math.trunc(opts.hkl[1]), Math.trunc(opts.hkl[2])];

    const grainA = buildSlabJS(struct, {
      hkl,
      layers: layersPerGrain,
      vacuum: 0.0,
      center: false,
    });
    if (!grainA.cell || grainA.symbols.length === 0) {
      grainA.metadata.representation_mode = repMode;
      return grainA;
    }

    const posA = grainA.positions.map((p) => p.slice());
    const zTwin = Math.max(...posA.map((p) => p[2]));
    const posB = posA.map((p) => [p[0], p[1], 2.0 * zTwin - p[2]]);

    const keepB = [];
    for (let j = 0; j < grainA.symbols.length; j++) {
      const diffs = posA.map((pa) => [
        pa[0] - posB[j][0],
        pa[1] - posB[j][1],
        pa[2] - posB[j][2],
      ]);
      const diffsMic = minimumImageVectorJS(diffs, grainA.cell, [true, true, false]);
      let minD = Infinity;
      for (const dv of diffsMic) {
        const d = norm3(dv);
        if (d < minD) minD = d;
      }
      if (minD > mergeTol) keepB.push(j);
    }

    const combPos = [...posA, ...keepB.map((j) => posB[j])];
    const combSyms = [...grainA.symbols, ...keepB.map((j) => grainA.symbols[j])];
    const zMin = Math.min(...combPos.map((p) => p[2]));
    const zMax = Math.max(...combPos.map((p) => p[2]));
    const vac = 12.0;
    const cLen = Math.max((zMax - zMin) + vac, 1.0);
    const zOff = 0.5 * cLen - 0.5 * (zMin + zMax);
    for (const p of combPos) p[2] += zOff;

    const outCell = [
      grainA.cell[0].slice(),
      grainA.cell[1].slice(),
      [0.0, 0.0, cLen],
    ];
    const srcAll = [
      ...Array.from({ length: grainA.symbols.length }, (_, i) => i),
      ...keepB,
    ];
    const perAtom = subsetPerAtomFieldsJS(grainA, srcAll);
    if (repMode === "schematic") {
      const twinZ = zTwin + zOff;
      const tolZ = Math.max(mergeTol, 0.15);
      perAtom.atom_labels = combPos.map((p) =>
        Math.abs(p[2] - twinZ) <= tolZ
          ? "twin_plane"
          : (p[2] < twinZ ? "grain_A" : "grain_B")
      );
    }

    const meta = deepCloneJSON(grainA.metadata || {});
    meta.representation_mode = repMode;
    meta.vacuum = vac;
    meta.twin_plane_z = zTwin + zOff;
    recordDefectMetaJS(meta, {
      kind: "mirror_twin_boundary",
      hkl,
      layers_per_grain: layersPerGrain,
      merged_twin_sites: grainA.symbols.length - keepB.length,
    });

    return buildDerivedStructureJS(grainA, {
      symbols: combSyms,
      positions: combPos,
      cell: outCell,
      pbc: [true, true, false],
      metadata: meta,
      site_ids: Array.from({ length: combSyms.length }, (_, i) => i),
      ...perAtom,
    });
  }

  function applyDislocationFieldJS(structInput, opts = {}) {
    const struct = normalizeStructureJS(structInput);
    const repMode = validateDefectModeJS(opts.mode ?? "atomistic");
    const kindKey = String(opts.kind ?? "screw").trim().toLowerCase();
    if (!["screw", "edge", "mixed"].includes(kindKey)) {
      throw new Error(
        `Unknown dislocation kind '${kindKey}'; expected 'screw', 'edge', or 'mixed'.`
      );
    }
    const nuVal = Number(opts.poisson_ratio ?? opts.poissonRatio ?? 0.30);
    if (!Number.isFinite(nuVal) || nuVal <= -1.0 || nuVal >= 0.5) {
      throw new Error("Isotropic poisson_ratio must lie strictly within (-1.0, 0.5).");
    }
    const rawB = opts.burgers_vector ?? opts.burgersVector;
    const rawL = opts.line_direction ?? opts.lineDirection ?? [0.0, 0.0, 1.0];
    if (!Array.isArray(rawB) || rawB.length !== 3 || !Array.isArray(rawL) || rawL.length !== 3) {
      throw new Error("burgers_vector and line_direction must be finite 3-vectors.");
    }
    const bVec = [Number(rawB[0]), Number(rawB[1]), Number(rawB[2])];
    const lVec = [Number(rawL[0]), Number(rawL[1]), Number(rawL[2])];
    if (!bVec.every(Number.isFinite) || !lVec.every(Number.isFinite)) {
      throw new Error("burgers_vector and line_direction must be finite 3-vectors.");
    }
    const bNorm = norm3(bVec);
    const lNorm = norm3(lVec);
    if (bNorm < 1e-12 || lNorm < 1e-12) {
      throw new Error("burgers_vector and line_direction must be non-zero.");
    }
    const tHat = [lVec[0] / lNorm, lVec[1] / lNorm, lVec[2] / lNorm];
    const bScrew = dot3(bVec, tHat);
    const bEdgeVec = [
      bVec[0] - bScrew * tHat[0],
      bVec[1] - bScrew * tHat[1],
      bVec[2] - bScrew * tHat[2],
    ];
    const bEdge = norm3(bEdgeVec);
    if (kindKey === "screw" && Math.abs(bScrew) < 1e-8) {
      throw new Error("Screw dislocation burgers_vector cannot be orthogonal to line.");
    }
    if (kindKey === "edge" && bEdge < 1e-8) {
      throw new Error("Edge dislocation burgers_vector cannot be parallel to line.");
    }
    let e1;
    if (bEdge > 1e-10) {
      e1 = [bEdgeVec[0] / bEdge, bEdgeVec[1] / bEdge, bEdgeVec[2] / bEdge];
    } else {
      const trial = Math.abs(tHat[0]) < 0.85 ? [1.0, 0.0, 0.0] : [0.0, 1.0, 0.0];
      const dt = dot3(trial, tHat);
      const rawE1 = [trial[0] - dt * tHat[0], trial[1] - dt * tHat[1], trial[2] - dt * tHat[2]];
      const nE1 = norm3(rawE1);
      e1 = [rawE1[0] / nE1, rawE1[1] / nE1, rawE1[2] / nE1];
    }
    const e2 = cross3(tHat, e1);

    const rawCore = opts.core_point ?? opts.corePoint ?? null;
    let r0;
    if (rawCore === null || rawCore === undefined) {
      const n = struct.positions.length;
      if (n === 0) {
        r0 = [0.0, 0.0, 0.0];
      } else {
        const s = [0.0, 0.0, 0.0];
        for (const p of struct.positions) {
          s[0] += p[0];
          s[1] += p[1];
          s[2] += p[2];
        }
        r0 = [s[0] / n, s[1] / n, s[2] / n];
      }
    } else {
      if (!Array.isArray(rawCore) || rawCore.length !== 3) {
        throw new Error("core_point must be finite (3,).");
      }
      r0 = [Number(rawCore[0]), Number(rawCore[1]), Number(rawCore[2])];
      if (!r0.every(Number.isFinite)) throw new Error("core_point must be finite (3,).");
    }

    const amp = repMode === "schematic" ? 1.6 : 1.0;
    let x1Arr = struct.positions.map((p) => {
      const rel = [p[0] - r0[0], p[1] - r0[1], p[2] - r0[2]];
      return dot3(rel, e1);
    });
    let x2Arr = struct.positions.map((p) => {
      const rel = [p[0] - r0[0], p[1] - r0[1], p[2] - r0[2]];
      return dot3(rel, e2);
    });
    let nearCore = false;
    for (let i = 0; i < x1Arr.length; i++) {
      if (x1Arr[i] * x1Arr[i] + x2Arr[i] * x2Arr[i] < 1e-12) {
        nearCore = true;
        break;
      }
    }
    if (nearCore) {
      x1Arr = x1Arr.map((v) => v + 1e-4);
      x2Arr = x2Arr.map((v) => v + 1e-4);
    }

    const newPos = struct.positions.map((p, i) => {
      const x1 = x1Arr[i];
      const x2 = x2Arr[i];
      const rSq = Math.max(x1 * x1 + x2 * x2, 1e-8);
      const theta = Math.atan2(x2, x1);
      const u3 = kindKey === "screw" || kindKey === "mixed"
        ? ((amp * bScrew) / (2.0 * Math.PI)) * theta
        : 0.0;
      let u1 = 0.0;
      let u2 = 0.0;
      if (kindKey === "edge" || kindKey === "mixed") {
        const pref = (amp * bEdge) / (2.0 * Math.PI);
        u1 = pref * (theta + (x1 * x2) / (2.0 * (1.0 - nuVal) * rSq));
        u2 = -pref * (
          ((1.0 - 2.0 * nuVal) / (4.0 * (1.0 - nuVal))) * Math.log(rSq) +
          (x1 * x1 - x2 * x2) / (4.0 * (1.0 - nuVal) * rSq)
        );
      }
      return [
        p[0] + u1 * e1[0] + u2 * e2[0] + u3 * tHat[0],
        p[1] + u1 * e1[1] + u2 * e2[1] + u3 * tHat[1],
        p[2] + u1 * e1[2] + u2 * e2[2] + u3 * tHat[2],
      ];
    });

    const newPbc = struct.pbc.slice();
    const defWarns = Array.isArray(struct.metadata.defect_warnings)
      ? struct.metadata.defect_warnings.slice()
      : [];
    if (struct.cell && (struct.pbc[0] || struct.pbc[1] || struct.pbc[2])) {
      const disabled = [];
      for (let ax = 0; ax < 3; ax++) {
        if (!struct.pbc[ax]) continue;
        const cVec = struct.cell[ax];
        const dt = dot3(cVec, tHat);
        const perp = [cVec[0] - dt * tHat[0], cVec[1] - dt * tHat[1], cVec[2] - dt * tHat[2]];
        if (norm3(perp) > 1e-6) {
          disabled.push(ax);
          newPbc[ax] = false;
        }
      }
      if (disabled.length) {
        const tupStr = disabled.length === 1
          ? `(${disabled[0]},)`
          : `(${disabled.join(", ")})`;
        defWarns.push(
          `Disabled lateral PBC along axes ${tupStr} due to single-dislocation ` +
            "Volterra branch-cut discontinuity."
        );
      }
    }

    const meta = deepCloneJSON(struct.metadata || {});
    meta.representation_mode = repMode;
    if (defWarns.length) meta.defect_warnings = defWarns;
    recordDefectMetaJS(meta, {
      kind: `${kindKey}_dislocation`,
      burgers_vector: bVec,
      line_direction: tHat,
      poisson_ratio: nuVal,
    });

    return buildDerivedStructureJS(struct, {
      positions: newPos,
      pbc: newPbc,
      metadata: meta,
    });
  }

  /* @xm-standalone-start */
  function validateStructureFallbackJS(structInput, opts = {}) {
    const struct = normalizeStructureJS(structInput);
    const clashScale = Number(opts.clash_scale ?? opts.clashScale ?? 0.70);
    const minSelfDist = Number(
      opts.min_self_image_distance ?? opts.minSelfImageDistance ?? 8.0
    );
    if (!(Number.isFinite(clashScale) && clashScale > 0.0)) {
      throw new Error("clash_scale must be positive.");
    }
    if (!(Number.isFinite(minSelfDist) && minSelfDist > 0.0)) {
      throw new Error("min_self_image_distance must be positive.");
    }

    const nAtoms = struct.symbols.length;
    const isPeriodic = Boolean(
      struct.cell && (struct.pbc[0] || struct.pbc[1] || struct.pbc[2])
    );
    const radii = struct.symbols.map((s) => getCovalentRadiusJS(s));
    let minDist = null;
    const clashes = [];
    const dups = [];

    if (nAtoms > 0) {
      let bestD = isPeriodic
        ? 2.0 * maxMinImageRadiusJS(struct.cell, struct.pbc)
        : Infinity;
      for (let i = 0; i < nAtoms - 1; i++) {
        const diffs = [];
        for (let j = i + 1; j < nAtoms; j++) {
          diffs.push([
            struct.positions[j][0] - struct.positions[i][0],
            struct.positions[j][1] - struct.positions[i][1],
            struct.positions[j][2] - struct.positions[i][2],
          ]);
        }
        const micDiffs = isPeriodic
          ? minimumImageVectorJS(diffs, struct.cell, struct.pbc)
          : diffs;
        for (let k = 0; k < micDiffs.length; k++) {
          const j = i + 1 + k;
          const dist = norm3(micDiffs[k]);
          if (dist < bestD) bestD = dist;
          const thresh = clashScale * (radii[i] + radii[j]);
          if (dist < 1e-3) {
            dups.push([i, j, dist]);
            clashes.push([i, j, dist]);
          } else if (dist < thresh) {
            clashes.push([i, j, dist]);
          }
        }
      }
      minDist = Number.isFinite(bestD) ? bestD : null;
    }

    const vol = struct.cell ? volumeJS(struct) : null;
    let wsDiam = null;
    let pbcWarn = false;
    if (isPeriodic) {
      wsDiam = 2.0 * maxMinImageRadiusJS(struct.cell, struct.pbc);
      pbcWarn = wsDiam < minSelfDist;
    }
    const partialOcc = hasPartialOccupancyJS(struct);
    const repMode = String(struct.metadata.representation_mode || "atomistic");

    let stoichDelta = null;
    if (opts.reference) {
      const ref = normalizeStructureJS(opts.reference);
      const cCur = computeCompositionCounts(struct.symbols);
      const cRef = computeCompositionCounts(ref.symbols);
      const allSyms = Array.from(
        new Set([...Object.keys(cCur), ...Object.keys(cRef)])
      ).sort();
      stoichDelta = {};
      for (const s of allSyms) {
        const d = (cCur[s] || 0) - (cRef[s] || 0);
        if (d !== 0) stoichDelta[s] = d;
      }
    }

    const warnings = [];
    if (dups.length) {
      warnings.push(
        `Detected ${dups.length} duplicate/overlapping site pair(s) (< 1e-3 A).`
      );
    }
    if (clashes.length) {
      warnings.push(
        `Detected ${clashes.length} covalent clash pair(s) below ` +
          `${clashScale.toFixed(2)} * (r_cov_i + r_cov_j).`
      );
    }
    if (pbcWarn && wsDiam !== null) {
      warnings.push(
        `Wigner-Seitz self-image diameter (${wsDiam.toFixed(2)} A) is below ` +
          `${minSelfDist.toFixed(2)} A.`
      );
    }
    if (partialOcc) {
      warnings.push(
        "Structure has unresolved partial occupancies or site disorder; " +
          "run realize_disordered_supercell() before DFT/MD export."
      );
    }
    if (struct.metadata.polar_surface_warning) {
      warnings.push(
        "Slab carries an out-of-plane Tasker dipole or polar termination."
      );
    }
    if (repMode === "schematic") {
      warnings.push(
        "Structure is in 'schematic' mode and should not be used directly " +
          "as physical DFT/MD coordinates."
      );
    }
    if (Array.isArray(struct.metadata.defect_warnings)) {
      for (const ew of struct.metadata.defect_warnings) warnings.push(String(ew));
    }

    const isValid = clashes.length === 0 && dups.length === 0;
    return {
      is_geometrically_valid: isValid,
      isGeometricallyValid: isValid,
      atom_count: nAtoms,
      atomCount: nAtoms,
      formula: struct.formula,
      volume: vol,
      min_distance: minDist,
      minDistance: minDist,
      clashing_pairs: clashes,
      clashingPairs: clashes,
      duplicate_pairs: dups,
      duplicatePairs: dups,
      wigner_seitz_diameter: wsDiam,
      wignerSeitzDiameter: wsDiam,
      periodic_image_warning: pbcWarn,
      periodicImageWarning: pbcWarn,
      has_partial_occupancy: partialOcc,
      hasPartialOccupancy: partialOcc,
      representation_mode: repMode,
      representationMode: repMode,
      stoichiometry_delta: stoichDelta,
      stoichiometryDelta: stoichDelta,
      warnings,
      disclaimer: VALIDATION_DISCLAIMER,
    };
  }
  /* @xm-standalone-end */

  function validateStructureJS(structInput, opts = {}) {
    if (
      root.XMCrystIO &&
      typeof root.XMCrystIO.validateStructureJS === "function"
    ) {
      return root.XMCrystIO.validateStructureJS(structInput, opts);
    }
    return validateStructureFallbackJS(structInput, opts);
  }

  // -------------------------------------------------------------------------
  // EditOperation Dispatcher & Parameter Normalizer
  // -------------------------------------------------------------------------

  class EditOperationJS {
    constructor(op, params = {}, summary = "") {
      if (!op || typeof op !== "string") {
        throw new Error("EditOperation requires a non-empty string 'op'.");
      }
      this.op = String(op);
      this.params = deepCloneJSON(params || {});
      this.summary = String(summary || "");
      Object.freeze(this);
    }

    toDict() {
      return {
        op: this.op,
        params: deepCloneJSON(this.params),
        summary: this.summary,
      };
    }

    to_dict() {
      return this.toDict();
    }

    static fromDict(payload) {
      if (!payload || typeof payload !== "object" || !("op" in payload) || !("params" in payload)) {
        throw new Error("Serialized EditOperation requires 'op' and 'params'.");
      }
      return new EditOperationJS(
        String(payload.op),
        payload.params,
        payload.summary !== undefined ? String(payload.summary) : ""
      );
    }

    static from_dict(payload) {
      return EditOperationJS.fromDict(payload);
    }
  }

  function applyEditOperationJS(structInput, operation) {
    const struct = normalizeStructureJS(structInput);
    const opName = String(operation.op || "").trim();
    const p = operation.params || {};

    switch (opName) {
      case "add_atom": {
        const resolvedId = p.site_id === null || p.site_id === undefined
          ? nextAvailableSiteIdJS(struct)
          : Math.trunc(Number(p.site_id));
        const canonSym = canonicalSymbolJS(p.symbol);
        const normP = {
          symbol: canonSym,
          position: [Number(p.position[0]), Number(p.position[1]), Number(p.position[2])],
          fractional: Boolean(p.fractional ?? false),
          site_id: resolvedId,
          charge: p.charge === null || p.charge === undefined ? null : Number(p.charge),
          magnetic_moment: p.magnetic_moment ?? p.magneticMoment ?? null,
          occupancy: p.occupancy !== undefined && p.occupancy !== null ? Number(p.occupancy) : 1.0,
          label: p.label === null || p.label === undefined ? null : String(p.label),
          selective_dynamics: p.selective_dynamics ?? p.selectiveDynamics
            ? (p.selective_dynamics ?? p.selectiveDynamics).map(Boolean)
            : null,
        };
        return {
          atoms: addAtomJS(struct, normP),
          report: null,
          normalizedOp: new EditOperationJS(
            "add_atom",
            normP,
            operation.summary || `Add ${canonSym} (site_id=${resolvedId})`
          ),
        };
      }
      case "duplicate_site": {
        const addP = resolveDuplicateSiteToAddAtomParamsJS(struct, p);
        return {
          atoms: addAtomJS(struct, addP),
          report: null,
          normalizedOp: new EditOperationJS(
            "add_atom",
            addP,
            operation.summary || `Duplicate site -> ${addP.symbol} (site_id=${addP.site_id})`
          ),
        };
      }
      case "remove_sites": {
        const rawT = p.targets ?? p.site_ids ?? p.siteIds;
        const list = Array.isArray(rawT) ? rawT : [rawT];
        const byIdx = Boolean(p.by_index ?? p.byIndex ?? false);
        const sids = getSiteIdsJS(struct);
        const canonIds = list.map((t) => sids[resolveSiteIndexJS(struct, t, byIdx)]);
        const normP = { targets: canonIds, by_index: false };
        return {
          atoms: removeSitesJS(struct, normP),
          report: null,
          normalizedOp: new EditOperationJS(
            "remove_sites",
            normP,
            operation.summary || `Remove sites [${canonIds.join(", ")}]`
          ),
        };
      }
      case "set_positions": {
        let rawPos = p.positions;
        if (!rawPos && Array.isArray(p.position)) rawPos = [p.position];
        const rawSids = p.site_ids ?? p.siteIds ?? (
          p.site_id !== undefined && p.site_id !== null ? [p.site_id] : null
        );
        const normP = {
          positions: rawPos.map((r) => [Number(r[0]), Number(r[1]), Number(r[2])]),
          site_ids: rawSids ? rawSids.map((x) => Math.trunc(Number(x))) : null,
          indices: p.indices ? p.indices.map((x) => Math.trunc(Number(x))) : null,
          fractional: Boolean(p.fractional ?? false),
        };
        return {
          atoms: setPositionsJS(struct, normP),
          report: null,
          normalizedOp: new EditOperationJS(
            "set_positions",
            normP,
            operation.summary || "Update atomic positions"
          ),
        };
      }
      case "set_selective_dynamics": {
        const rawSids = p.site_ids ?? p.siteIds ?? (
          p.site_id !== undefined && p.site_id !== null ? [p.site_id] : null
        );
        const mask = p.mask ?? p.selective_dynamics ?? p.selectiveDynamics;
        const normMask = Array.isArray(mask[0])
          ? mask.map((r) => [Boolean(r[0]), Boolean(r[1]), Boolean(r[2])])
          : [Boolean(mask[0]), Boolean(mask[1]), Boolean(mask[2])];
        const normP = {
          site_ids: rawSids ? rawSids.map((x) => Math.trunc(Number(x))) : null,
          mask: normMask,
        };
        return {
          atoms: setSelectiveDynamicsJS(struct, normP),
          report: null,
          normalizedOp: new EditOperationJS(
            "set_selective_dynamics",
            normP,
            operation.summary || "Update selective dynamics"
          ),
        };
      }
      case "substitute_sites": {
        const rawT = p.targets ?? p.site_ids ?? p.siteIds;
        const newSym = p.new_symbol ?? p.newSymbol ?? null;
        const normP = {
          targets: deepCloneJSON(rawT),
          new_symbol: newSym === null ? null : canonicalSymbolJS(newSym),
          by_index: Boolean(p.by_index ?? p.byIndex ?? false),
        };
        return {
          atoms: substituteSitesJS(struct, normP),
          report: null,
          normalizedOp: new EditOperationJS(
            "substitute_sites",
            normP,
            operation.summary || `Substitute sites -> ${normP.new_symbol || "mapping"}`
          ),
        };
      }
      case "dope_sublattice": {
        const res = dopeSublatticeJS(struct, p);
        const seedVal = p.seed === undefined || p.seed === null ? 0 : Math.trunc(Number(p.seed));
        const normP = {
          target_symbol: res.report.target_symbol,
          dopant_symbol: res.report.dopant_symbol,
          fraction: Number(p.fraction),
          seed: seedVal,
          substituted_site_ids: res.report.substituted_site_ids.slice(),
          deterministic_python_seed: false,
          doping_report: res.pythonReportDict,
        };
        return {
          atoms: res.atoms,
          report: res.report,
          normalizedOp: new EditOperationJS(
            "dope_sublattice",
            normP,
            operation.summary ||
              `Dope ${res.report.target_symbol}->${res.report.dopant_symbol} (${res.report.concentration_denominator})`
          ),
        };
      }
      case "realize_disordered_supercell": {
        const sc = p.supercell ?? [2, 2, 2];
        const seed = Math.trunc(Number(p.seed ?? 0));
        const res = realizeDisorderedSupercellJS(struct, { supercell: sc, seed });
        const normP = {
          supercell: deepCloneJSON(sc),
          seed,
          disorder_report: res.pythonReportDict,
        };
        return {
          atoms: res.atoms,
          report: res.report,
          normalizedOp: new EditOperationJS(
            "realize_disordered_supercell",
            normP,
            operation.summary || `Realize disordered supercell (${res.report.formula})`
          ),
        };
      }
      case "set_cell": {
        const cellMat = coerceCellMatrixJS(p.cell);
        const scaleAtoms = Boolean(p.scale_atoms ?? p.scaleAtoms ?? true);
        const normP = { cell: cellMat, scale_atoms: scaleAtoms };
        return {
          atoms: setCellJS(struct, normP),
          report: null,
          normalizedOp: new EditOperationJS(
            "set_cell",
            normP,
            operation.summary || `Set cell (scale_atoms=${scaleAtoms})`
          ),
        };
      }
      case "set_cell_parameters": {
        const cellMat = cellparToCellJS(
          p.a,
          p.b,
          p.c,
          p.alpha ?? 90.0,
          p.beta ?? 90.0,
          p.gamma ?? 90.0
        );
        const scaleAtoms = Boolean(p.scale_atoms ?? p.scaleAtoms ?? true);
        const normP = { cell: cellMat, scale_atoms: scaleAtoms };
        return {
          atoms: setCellJS(struct, normP),
          report: null,
          normalizedOp: new EditOperationJS(
            "set_cell",
            normP,
            operation.summary || `Set cell parameters (scale_atoms=${scaleAtoms})`
          ),
        };
      }
      case "make_supercell": {
        const normP = { matrix: deepCloneJSON(p.matrix) };
        return {
          atoms: makeSupercellJS(struct, normP),
          report: null,
          normalizedOp: new EditOperationJS(
            "make_supercell",
            normP,
            operation.summary || `Make supercell ${JSON.stringify(normP.matrix)}`
          ),
        };
      }
      case "build_slab": {
        const hkl = [Math.trunc(p.hkl[0]), Math.trunc(p.hkl[1]), Math.trunc(p.hkl[2])];
        const normP = {
          hkl,
          layers: Math.trunc(Number(p.layers ?? 4)),
          vacuum: Number(p.vacuum ?? 12.0),
          shift: Number(p.shift ?? 0.0),
          min_inplane_length: Number(p.min_inplane_length ?? p.minInplaneLength ?? 0.0),
          orthogonalize: Boolean(p.orthogonalize ?? false),
          center: Boolean(p.center ?? true),
        };
        return {
          atoms: buildSlabJS(struct, normP),
          report: null,
          normalizedOp: new EditOperationJS(
            "build_slab",
            normP,
            operation.summary || `Build (${hkl[0]} ${hkl[1]} ${hkl[2]}) slab`
          ),
        };
      }
      case "apply_strain": {
        const normP = {
          strain: deepCloneJSON(p.strain),
          mode: String(p.mode ?? "engineering"),
        };
        return {
          atoms: applyStrainJS(struct, normP),
          report: null,
          normalizedOp: new EditOperationJS(
            "apply_strain",
            normP,
            operation.summary || `Apply ${normP.mode} strain`
          ),
        };
      }
      case "transform_sites": {
        const rawSids = p.site_ids ?? p.siteIds ?? null;
        const rawTrans = p.translation ?? null;
        const rawAxis = p.axis ?? [0.0, 0.0, 1.0];
        const rawPivot = p.pivot ?? "com";
        const normP = {
          site_ids: rawSids ? rawSids.map((x) => Math.trunc(Number(x))) : null,
          indices: p.indices ? p.indices.map((x) => Math.trunc(Number(x))) : null,
          translation: rawTrans ? [Number(rawTrans[0]), Number(rawTrans[1]), Number(rawTrans[2])] : null,
          rotation_deg: Number(p.rotation_deg ?? p.rotationDeg ?? 0.0),
          axis: [Number(rawAxis[0]), Number(rawAxis[1]), Number(rawAxis[2])],
          pivot: typeof rawPivot === "string"
            ? rawPivot
            : [Number(rawPivot[0]), Number(rawPivot[1]), Number(rawPivot[2])],
        };
        return {
          atoms: transformSitesJS(struct, normP),
          report: null,
          normalizedOp: new EditOperationJS(
            "transform_sites",
            normP,
            operation.summary || "Rigid site transform"
          ),
        };
      }
      case "create_vacancy": {
        const sidRaw = p.site_id ?? p.siteId;
        const byIdx = Boolean(p.by_index ?? p.byIndex ?? false);
        const canonId = getSiteIdsJS(struct)[resolveSiteIndexJS(struct, sidRaw, byIdx)];
        const normP = { site_id: canonId, by_index: false };
        return {
          atoms: createVacancyJS(struct, normP),
          report: null,
          normalizedOp: new EditOperationJS(
            "create_vacancy",
            normP,
            operation.summary || `Create vacancy (site_id=${canonId})`
          ),
        };
      }
      case "create_antisite": {
        const sids = getSiteIdsJS(struct);
        const byIdx = Boolean(p.by_index ?? p.byIndex ?? false);
        const sidRaw = p.site_id ?? p.siteId;
        const cid = sids[resolveSiteIndexJS(struct, sidRaw, byIdx)];
        const swapRaw = p.swap_site_id ?? p.swapSiteId ?? null;
        const cswap = swapRaw === null || swapRaw === undefined
          ? null
          : sids[resolveSiteIndexJS(struct, swapRaw, byIdx)];
        const newSym = p.new_symbol ?? p.newSymbol ?? null;
        const normP = {
          site_id: cid,
          new_symbol: newSym === null ? null : canonicalSymbolJS(newSym),
          swap_site_id: cswap,
          by_index: false,
        };
        return {
          atoms: createAntisiteJS(struct, normP),
          report: null,
          normalizedOp: new EditOperationJS(
            "create_antisite",
            normP,
            operation.summary || `Create antisite at site_id=${cid}`
          ),
        };
      }
      case "create_interstitial": {
        const canonSym = canonicalSymbolJS(p.symbol);
        const res = createInterstitialJS(struct, p);
        // Resolve Voronoi/octahedral/tetrahedral string mode to exact float64
        // Cartesian coordinates so Python from_json & codegen replay to 0.0 A!
        const wasStringPos = typeof (p.position ?? "voronoi") === "string";
        const normP = wasStringPos
          ? {
              symbol: canonSym,
              position: res.cartPt.slice(),
              fractional: false,
              rank: 0,
            }
          : {
              symbol: canonSym,
              position: [Number(p.position[0]), Number(p.position[1]), Number(p.position[2])],
              fractional: Boolean(p.fractional ?? true),
              rank: Math.trunc(Number(p.rank ?? 0)),
            };
        return {
          atoms: res.atoms,
          report: null,
          normalizedOp: new EditOperationJS(
            "create_interstitial",
            normP,
            operation.summary || `Insert ${canonSym} interstitial`
          ),
        };
      }
      case "create_defect_complex": {
        const res = createDefectComplexJS(struct, p);
        const normP = { steps: res.resolvedSteps };
        return {
          atoms: res.atoms,
          report: null,
          normalizedOp: new EditOperationJS(
            "create_defect_complex",
            normP,
            operation.summary || `Create defect complex (${res.resolvedSteps.length} steps)`
          ),
        };
      }
      case "create_stacking_fault": {
        const hkl = [Math.trunc(p.hkl[0]), Math.trunc(p.hkl[1]), Math.trunc(p.hkl[2])];
        const fs = p.fault_shift ?? p.faultShift;
        const normP = {
          hkl,
          fault_shift: [Number(fs[0]), Number(fs[1])],
          layers: Math.trunc(Number(p.layers ?? 6)),
          vacuum: Number(p.vacuum ?? 12.0),
          mode: validateDefectModeJS(p.mode ?? "atomistic"),
        };
        return {
          atoms: createStackingFaultJS(struct, normP),
          report: null,
          normalizedOp: new EditOperationJS(
            "create_stacking_fault",
            normP,
            operation.summary || `Create (${hkl.join(" ")}) stacking fault (${normP.mode})`
          ),
        };
      }
      case "build_coherent_interface": {
        const topRaw = p.top_slab ?? p.topSlab;
        const topDict = atomsToDictJS(topRaw);
        const normP = {
          top_slab: topDict,
          interface_gap: Number(p.interface_gap ?? p.interfaceGap ?? 2.2),
          vacuum: Number(p.vacuum ?? 12.0),
          strain_top: Boolean(p.strain_top ?? p.strainTop ?? true),
          mode: validateDefectModeJS(p.mode ?? "atomistic"),
        };
        const res = buildCoherentInterfaceJS(struct, normP);
        return {
          atoms: res.atoms,
          report: res.report,
          normalizedOp: new EditOperationJS(
            "build_coherent_interface",
            normP,
            operation.summary || `Build coherent interface with ${formatHillFormulaJS(topDict.symbols)}`
          ),
        };
      }
      case "build_mirror_twin_boundary": {
        const hkl = [Math.trunc(p.hkl[0]), Math.trunc(p.hkl[1]), Math.trunc(p.hkl[2])];
        const normP = {
          hkl,
          layers_per_grain: Math.trunc(Number(p.layers_per_grain ?? p.layersPerGrain ?? 4)),
          merge_tol: Number(p.merge_tol ?? p.mergeTol ?? 0.5),
          mode: validateDefectModeJS(p.mode ?? "atomistic"),
        };
        return {
          atoms: buildMirrorTwinBoundaryJS(struct, normP),
          report: null,
          normalizedOp: new EditOperationJS(
            "build_mirror_twin_boundary",
            normP,
            operation.summary || `Build (${hkl.join(" ")}) mirror twin boundary`
          ),
        };
      }
      case "apply_dislocation_field": {
        const bv = p.burgers_vector ?? p.burgersVector;
        const ld = p.line_direction ?? p.lineDirection ?? [0.0, 0.0, 1.0];
        const cp = p.core_point ?? p.corePoint ?? null;
        const normP = {
          burgers_vector: [Number(bv[0]), Number(bv[1]), Number(bv[2])],
          line_direction: [Number(ld[0]), Number(ld[1]), Number(ld[2])],
          core_point: cp === null || cp === undefined
            ? null
            : [Number(cp[0]), Number(cp[1]), Number(cp[2])],
          kind: String(p.kind ?? "screw").trim().toLowerCase(),
          poisson_ratio: Number(p.poisson_ratio ?? p.poissonRatio ?? 0.30),
          mode: validateDefectModeJS(p.mode ?? "atomistic"),
        };
        return {
          atoms: applyDislocationFieldJS(struct, normP),
          report: null,
          normalizedOp: new EditOperationJS(
            "apply_dislocation_field",
            normP,
            operation.summary || `Apply ${normP.kind} dislocation field (${normP.mode})`
          ),
        };
      }
      case "niggli_reduce": {
        const normP = { eps: Number(p.eps ?? 1e-5) };
        return {
          atoms: niggliReduceJS(struct, normP),
          report: null,
          normalizedOp: new EditOperationJS(
            "niggli_reduce",
            normP,
            operation.summary || "Niggli cell reduction"
          ),
        };
      }
      case "find_primitive_cell": {
        const normP = { symprec: Number(p.symprec ?? 1e-3) };
        return {
          atoms: findPrimitiveCellJS(struct, normP),
          report: null,
          normalizedOp: new EditOperationJS(
            "find_primitive_cell",
            normP,
            operation.summary || "Find primitive cell"
          ),
        };
      }
      case "standardize_cell": {
        const normP = {
          to_primitive: Boolean(p.to_primitive ?? p.toPrimitive ?? false),
          symprec: Number(p.symprec ?? 1e-3),
        };
        return {
          atoms: standardizeCellJS(struct, normP),
          report: null,
          normalizedOp: new EditOperationJS(
            "standardize_cell",
            normP,
            operation.summary || `Standardize cell (to_primitive=${normP.to_primitive})`
          ),
        };
      }
      case "wrap_positions": {
        const normP = { tol: Number(p.tol ?? 1e-9) };
        return {
          atoms: wrapPositionsJS(struct, normP),
          report: null,
          normalizedOp: new EditOperationJS(
            "wrap_positions",
            normP,
            operation.summary || "Wrap periodic positions"
          ),
        };
      }
      case "center_in_cell": {
        const axes = Array.isArray(p.axes)
          ? p.axes.map((a) => Math.trunc(Number(a)))
          : [0, 1, 2];
        const normP = { axes };
        return {
          atoms: centerInCellJS(struct, normP),
          report: null,
          normalizedOp: new EditOperationJS(
            "center_in_cell",
            normP,
            operation.summary || "Center in cell"
          ),
        };
      }
      default:
        throw new Error(`Unsupported EditOperation '${opName}'.`);
    }
  }

  // -------------------------------------------------------------------------
  // 5. PEP-8 (<= 80 col) Reproducible Python Codegen & Opt-In Relaxation Recipe
  // -------------------------------------------------------------------------

  class PyTuple {
    constructor(items) {
      this.items = Array.from(items);
    }
  }

  function pyTuple(items) {
    return new PyTuple(items);
  }

  function pyReprString(str) {
    const s = String(str);
    const useDouble = s.includes("'") && !s.includes('"');
    const q = useDouble ? '"' : "'";
    let out = q;
    for (let i = 0; i < s.length; i++) {
      const ch = s[i];
      const code = s.charCodeAt(i);
      if (ch === "\\") out += "\\\\";
      else if (ch === q) out += `\\${q}`;
      else if (ch === "\n") out += "\\n";
      else if (ch === "\r") out += "\\r";
      else if (ch === "\t") out += "\\t";
      else if (code < 0x20 || code === 0x7f) {
        out += `\\x${code.toString(16).padStart(2, "0")}`;
      } else {
        out += ch;
      }
    }
    out += q;
    return out;
  }

  function pyReprNumber(val, forceFloat = false) {
    const num = Number(val);
    if (!Number.isFinite(num)) {
      throw new Error(`Non-finite numeric value in Python codegen: ${String(val)}`);
    }
    if (Object.is(num, -0)) return forceFloat ? "0.0" : "0";
    if (!forceFloat && Number.isInteger(num) && Math.abs(num) <= Number.MAX_SAFE_INTEGER) {
      return String(num);
    }
    const s = num.toString();
    return /^[+-]?\d+$/.test(s) ? `${s}.0` : s;
  }

  class PyFloat {
    constructor(val) {
      this.val = Number(val);
    }
  }

  function pyFloat(val) {
    return new PyFloat(val);
  }

  function wrapFloatDeep(val) {
    if (typeof val === "number") return pyFloat(val);
    if (Array.isArray(val)) return val.map(wrapFloatDeep);
    return val;
  }

  function pyInlineScalar(value) {
    if (value === null || value === undefined) return "None";
    if (typeof value === "boolean") return value ? "True" : "False";
    if (value instanceof PyFloat) return pyReprNumber(value.val, true);
    if (typeof value === "number") return pyReprNumber(value, !Number.isInteger(value));
    if (typeof value === "string" && value.length <= 32 && !value.includes("\n")) {
      const lit = pyReprString(value);
      return lit.length <= 36 ? lit : "UNSUPPORTED";
    }
    if (value instanceof PyTuple && value.items.length <= 4) {
      const subs = value.items.map(pyInlineScalar);
      if (subs.every((s) => !s.includes("UNSUPPORTED"))) {
        const comma = subs.length === 1 ? "," : "";
        return `(${subs.join(", ")}${comma})`;
      }
      return "UNSUPPORTED";
    }
    if (Array.isArray(value) && value.length <= 4) {
      const subs = value.map(pyInlineScalar);
      if (subs.every((s) => !s.includes("UNSUPPORTED"))) {
        return `[${subs.join(", ")}]`;
      }
      return "UNSUPPORTED";
    }
    return "UNSUPPORTED";
  }

  function wrapPyStringLines(val, indent, prefix, suffix) {
    const pad = " ".repeat(indent);
    const single = `${pad}${prefix}${pyReprString(val)}${suffix}`;
    if (single.length <= MAX_PY_COL) return [single];
    const innerPad = " ".repeat(indent + 4);
    const maxChunkLit = Math.max(12, MAX_PY_COL - innerPad.length);
    const lines = [`${pad}${prefix}(`];
    let pos = 0;
    while (pos < val.length || pos === 0) {
      let end = Math.min(val.length, pos + Math.max(8, maxChunkLit - 4));
      while (end > pos + 1 && pyReprString(val.slice(pos, end)).length > maxChunkLit) {
        end -= 1;
      }
      lines.push(`${innerPad}${pyReprString(val.slice(pos, end))}`);
      if (end >= val.length) break;
      pos = end;
    }
    lines.push(`${pad})${suffix}`);
    return lines;
  }

  function formatPyMappingLines(obj, indent, prefix, suffix) {
    const pad = " ".repeat(indent);
    const entries = Object.entries(obj);
    const inlineParts = entries.map(
      ([k, v]) => `${pyReprString(k)}: ${pyInlineScalar(v)}`
    );
    if (
      inlineParts.every((p) => !p.includes("\n") && !p.includes("UNSUPPORTED"))
    ) {
      const cand = `${pad}${prefix}{${inlineParts.join(", ")}}${suffix}`;
      if (cand.length <= MAX_PY_COL) return [cand];
    }
    const lines = [`${pad}${prefix}{`];
    for (const [k, v] of entries) {
      lines.push(
        ...formatPyExprLines(v, indent + 4, `${pyReprString(k)}: `, ",")
      );
    }
    lines.push(`${pad}}${suffix}`);
    return lines;
  }

  function formatPyExprLines(value, indent = 0, prefix = "", suffix = "") {
    const pad = " ".repeat(indent);
    if (value === null || value === undefined) {
      return [`${pad}${prefix}None${suffix}`];
    }
    if (typeof value === "boolean") {
      return [`${pad}${prefix}${value ? "True" : "False"}${suffix}`];
    }
    if (value instanceof PyFloat) {
      return [`${pad}${prefix}${pyReprNumber(value.val, true)}${suffix}`];
    }
    if (typeof value === "number") {
      return [`${pad}${prefix}${pyReprNumber(value, !Number.isInteger(value))}${suffix}`];
    }
    if (typeof value === "string") {
      return wrapPyStringLines(value, indent, prefix, suffix);
    }
    const isTup = value instanceof PyTuple;
    if (!isTup && !Array.isArray(value)) {
      if (typeof value === "object") {
        return formatPyMappingLines(value, indent, prefix, suffix);
      }
      return wrapPyStringLines(String(value), indent, prefix, suffix);
    }

    const items = isTup ? value.items : value;
    const [openCh, closeCh] = isTup ? ["(", ")"] : ["[", "]"];
    const trailingComma = isTup && items.length === 1;
    const inlineItems = items.map(pyInlineScalar);
    if (inlineItems.every((s) => !s.includes("UNSUPPORTED"))) {
      const comma = trailingComma ? "," : "";
      const cand = `${pad}${prefix}${openCh}${inlineItems.join(", ")}${comma}${closeCh}${suffix}`;
      if (cand.length <= MAX_PY_COL) return [cand];
    }
    const lines = [`${pad}${prefix}${openCh}`];
    for (const it of items) {
      lines.push(...formatPyExprLines(it, indent + 4, "", ","));
    }
    lines.push(`${pad}${closeCh}${suffix}`);
    return lines;
  }

  function formatPyCallStmt(lhs, funcName, posArgs, kwArgs, rawFirstArg = null, baseIndent = 0) {
    const pad = " ".repeat(baseIndent);
    const argStrs = [];
    if (rawFirstArg !== null) argStrs.push(rawFirstArg);
    let canInline = true;
    for (const arg of posArgs) {
      const s = pyInlineScalar(arg);
      if (s.includes("UNSUPPORTED")) canInline = false;
      argStrs.push(s);
    }
    for (const [key, val] of kwArgs) {
      const s = pyInlineScalar(val);
      if (s.includes("UNSUPPORTED")) canInline = false;
      argStrs.push(`${key}=${s}`);
    }
    const prefixAssign = lhs ? `${lhs} = ` : "";
    if (canInline) {
      const oneLine = `${pad}${prefixAssign}${funcName}(${argStrs.join(", ")})`;
      if (oneLine.length <= MAX_PY_COL) return [oneLine];
    }
    const lines = [`${pad}${prefixAssign}${funcName}(`];
    if (rawFirstArg !== null) {
      lines.push(`${pad}    ${rawFirstArg},`);
    }
    for (const arg of posArgs) {
      lines.push(...formatPyExprLines(arg, baseIndent + 4, "", ","));
    }
    for (const [key, val] of kwArgs) {
      lines.push(...formatPyExprLines(val, baseIndent + 4, `${key}=`, ","));
    }
    lines.push(`${pad})`);
    return lines;
  }

  function formatAtomsInitJS(structInput, varName) {
    const d = atomsToDictJS(structInput);
    const lines = [`${varName} = xm.AtomsData(`];
    lines.push(...formatPyExprLines(d.symbols, 4, "symbols=", ","));
    lines.push("    positions=np.array(");
    lines.push(...formatPyExprLines(wrapFloatDeep(d.positions), 8, "", ","));
    lines.push("        dtype=np.float64,");
    lines.push("    ),");
    if (d.cell !== null) {
      lines.push("    cell=np.array(");
      lines.push(...formatPyExprLines(wrapFloatDeep(d.cell), 8, "", ","));
      lines.push("        dtype=np.float64,");
      lines.push("    ),");
    }
    if (d.pbc.some(Boolean)) {
      lines.push(
        ...formatPyExprLines(
          pyTuple([Boolean(d.pbc[0]), Boolean(d.pbc[1]), Boolean(d.pbc[2])]),
          4,
          "pbc=",
          ","
        )
      );
    }
    if (d.bonds && d.bonds.length) {
      lines.push("    bonds=[");
      for (const b of d.bonds) {
        lines.push("        xm.Bond(");
        lines.push(`            i=${b.i},`);
        lines.push(`            j=${b.j},`);
        lines.push(`            order=${pyReprNumber(b.order, true)},`);
        lines.push(`            shift=(${b.shift[0]}, ${b.shift[1]}, ${b.shift[2]}),`);
        lines.push(`            stereo=${pyReprString(b.stereo)},`);
        lines.push("        ),");
      }
      lines.push("    ],");
    }
    const arrSpecs = [
      ["charges", "np.float64", true],
      ["velocities", "np.float64", true],
      ["forces", "np.float64", true],
      ["occupancies", "np.float64", true],
      ["magnetic_moments", "np.float64", true],
      ["site_ids", "np.int64", false],
      ["selective_dynamics", "bool", false],
    ];
    for (const [arrKey, dtypeStr, isFlt] of arrSpecs) {
      if (d[arrKey] !== null && d[arrKey] !== undefined) {
        const val = isFlt ? wrapFloatDeep(d[arrKey]) : d[arrKey];
        lines.push(`    ${arrKey}=np.array(`);
        lines.push(...formatPyExprLines(val, 8, "", ","));
        lines.push(`        dtype=${dtypeStr},`);
        lines.push("    ),");
      }
    }
    if (d.energies && Object.keys(d.energies).length) {
      const fltE = {};
      for (const [k, v] of Object.entries(d.energies)) fltE[k] = pyFloat(v);
      lines.push(...formatPyExprLines(fltE, 4, "energies=", ","));
    }
    if (d.atom_labels !== null) {
      lines.push(...formatPyExprLines(d.atom_labels, 4, "atom_labels=", ","));
    }
    const metaOut = deepCloneJSON(d.metadata || {});
    if (d.site_species !== null) {
      metaOut.site_species = d.site_species.map((sp) => {
        const outSp = {};
        for (const [sym, w] of Object.entries(sp)) outSp[sym] = pyFloat(w);
        return outSp;
      });
    }
    if (Object.keys(metaOut).length) {
      lines.push(...formatPyExprLines(metaOut, 4, "metadata=", ","));
    }
    lines.push(")");
    return lines;
  }

  function valuesEqualDeep(a, b) {
    if (a === b) return true;
    if (Array.isArray(a) && Array.isArray(b) && a.length === b.length) {
      for (let i = 0; i < a.length; i++) {
        if (!valuesEqualDeep(a[i], b[i])) return false;
      }
      return true;
    }
    return false;
  }

  const FLOAT_PARAM_KEYS = new Set([
    "position",
    "positions",
    "cell",
    "charge",
    "occupancy",
    "vacuum",
    "shift",
    "min_inplane_length",
    "strain",
    "translation",
    "rotation_deg",
    "axis",
    "fault_shift",
    "interface_gap",
    "merge_tol",
    "burgers_vector",
    "line_direction",
    "core_point",
    "poisson_ratio",
    "eps",
    "symprec",
    "tol",
  ]);

  function coercePyParamVal(key, val) {
    if (val === null || val === undefined) return null;
    if (key === "hkl" && Array.isArray(val)) {
      return pyTuple(val.map((x) => Math.trunc(Number(x))));
    }
    if (key === "axes" && Array.isArray(val)) {
      return pyTuple(val.map((x) => Math.trunc(Number(x))));
    }
    if (key === "fault_shift" && Array.isArray(val)) {
      return pyTuple(val.map((x) => pyFloat(x)));
    }
    if (key === "pivot" && Array.isArray(val)) {
      return wrapFloatDeep(val);
    }
    if (FLOAT_PARAM_KEYS.has(key)) {
      return wrapFloatDeep(val);
    }
    return val;
  }

  function collectOptKwargsJS(params, defaults) {
    const out = [];
    for (const [key, defVal] of defaults) {
      if (Object.prototype.hasOwnProperty.call(params, key) && !valuesEqualDeep(params[key], defVal)) {
        out.push([key, coercePyParamVal(key, params[key])]);
      }
    }
    return out;
  }

  const STANDARD_OP_SPECS_JS = {
    add_atom: [
      "xm.add_atom",
      ["symbol", "position"],
      [
        ["fractional", false],
        ["site_id", null],
        ["charge", null],
        ["magnetic_moment", null],
        ["occupancy", 1.0],
        ["label", null],
        ["selective_dynamics", null],
      ],
    ],
    remove_sites: ["xm.remove_sites", ["targets"], [["by_index", false]]],
    set_positions: [
      "xm.set_positions",
      ["positions"],
      [["site_ids", null], ["indices", null], ["fractional", false]],
    ],
    substitute_sites: [
      "xm.substitute_sites",
      ["targets", "new_symbol"],
      [["by_index", false]],
    ],
    set_cell: ["xm.set_cell", ["cell"], [["scale_atoms", true]]],
    make_supercell: ["xm.make_supercell", ["matrix"], []],
    build_slab: [
      "xm.build_slab",
      ["hkl"],
      [
        ["layers", 4],
        ["vacuum", 12.0],
        ["shift", 0.0],
        ["min_inplane_length", 0.0],
        ["orthogonalize", false],
        ["center", true],
      ],
    ],
    apply_strain: ["xm.apply_strain", ["strain"], [["mode", "engineering"]]],
    transform_sites: [
      "xm.transform_sites",
      [],
      [
        ["site_ids", null],
        ["indices", null],
        ["translation", null],
        ["rotation_deg", 0.0],
        ["axis", [0.0, 0.0, 1.0]],
        ["pivot", "com"],
      ],
    ],
    create_vacancy: ["xm.create_vacancy", ["site_id"], [["by_index", false]]],
    create_antisite: [
      "xm.create_antisite",
      ["site_id", "new_symbol"],
      [["swap_site_id", null], ["by_index", false]],
    ],
    create_interstitial: [
      "xm.create_interstitial",
      ["symbol"],
      [["position", "voronoi"], ["fractional", true], ["rank", 0]],
    ],
    create_defect_complex: ["xm.create_defect_complex", ["steps"], []],
    create_stacking_fault: [
      "xm.create_stacking_fault",
      ["hkl", "fault_shift"],
      [["layers", 6], ["vacuum", 12.0], ["mode", "atomistic"]],
    ],
    build_mirror_twin_boundary: [
      "xm.build_mirror_twin_boundary",
      ["hkl"],
      [["layers_per_grain", 4], ["merge_tol", 0.5], ["mode", "atomistic"]],
    ],
    apply_dislocation_field: [
      "xm.apply_dislocation_field",
      ["burgers_vector"],
      [
        ["line_direction", [0.0, 0.0, 1.0]],
        ["core_point", null],
        ["kind", "screw"],
        ["poisson_ratio", 0.3],
        ["mode", "atomistic"],
      ],
    ],
    niggli_reduce: ["xm.niggli_reduce", [], [["eps", 1e-5]]],
    find_primitive_cell: ["xm.find_primitive_cell", [], [["symprec", 1e-3]]],
    standardize_cell: [
      "xm.standardize_cell",
      [],
      [["to_primitive", false], ["symprec", 1e-3]],
    ],
  };

  function formatOperationLinesJS(opKind, params, varName, stepIdx) {
    if (opKind === "wrap_positions") {
      const tol = Number(params.tol ?? 1e-9);
      if (tol === 1e-9) return [`${varName} = ${varName}.wrap_positions()`];
      return formatPyCallStmt(
        varName,
        `${varName}.wrap_positions`,
        [],
        [["tol", pyFloat(tol)]]
      );
    }
    if (opKind === "center_in_cell") {
      const axes = Array.isArray(params.axes)
        ? params.axes.map((a) => Math.trunc(Number(a)))
        : [0, 1, 2];
      if (valuesEqualDeep(axes, [0, 1, 2])) {
        return [`${varName} = ${varName}.center_in_cell()`];
      }
      return formatPyCallStmt(
        varName,
        `${varName}.center_in_cell`,
        [],
        [["axes", pyTuple(axes)]]
      );
    }
    if (opKind === "dope_sublattice") {
      if (params.deterministic_python_seed === true) {
        const kws = collectOptKwargsJS(params, [["seed", 0]]);
        return formatPyCallStmt(
          `${varName}, _doping_report`,
          "xm.dope_sublattice",
          [
            params.target_symbol,
            params.dopant_symbol,
            pyFloat(params.fraction),
          ],
          kws,
          varName
        );
      }
      return formatPyCallStmt(
        varName,
        "xm.substitute_sites",
        [params.substituted_site_ids, params.dopant_symbol],
        [],
        varName
      );
    }
    if (opKind === "realize_disordered_supercell") {
      let scArg = params.supercell ?? [2, 2, 2];
      if (Array.isArray(scArg) && scArg.length === 3 && !Array.isArray(scArg[0])) {
        scArg = pyTuple(scArg.map((v) => Math.trunc(Number(v))));
      }
      const kws = [
        ["supercell", scArg],
        ...collectOptKwargsJS(params, [["seed", 0]]),
      ];
      return formatPyCallStmt(
        `${varName}, _disorder_report`,
        "xm.realize_disordered_supercell",
        [],
        kws,
        varName
      );
    }
    if (opKind === "build_coherent_interface") {
      const topVar = `_top_slab_${stepIdx}`;
      const lines = formatAtomsInitJS(params.top_slab, topVar);
      const kws = collectOptKwargsJS(params, [
        ["interface_gap", 2.2],
        ["vacuum", 12.0],
        ["strain_top", true],
        ["mode", "atomistic"],
      ]);
      lines.push(
        ...formatPyCallStmt(
          varName,
          "xm.build_coherent_interface",
          [],
          kws,
          `${varName}, ${topVar}`
        ).map((ln) =>
          ln === `    ${varName}, ${topVar},`
            ? `    ${varName},\n    ${topVar},`
            : ln
        ).flatMap((ln) => ln.split("\n"))
      );
      return lines;
    }
    if (opKind === "set_selective_dynamics") {
      const lines = [
        `if ${varName}.selective_dynamics is None:`,
        `    ${varName}.selective_dynamics = np.ones(`,
        `        (len(${varName}), 3), dtype=bool`,
        "    )",
      ];
      if (Array.isArray(params.site_ids)) {
        const maskExpr = formatPyExprLines(params.mask, 0);
        if (maskExpr.length === 1 && !Array.isArray(params.mask[0])) {
          lines.push(...formatPyExprLines(params.site_ids, 0, "_sd_ids = ", ""));
          lines.push("for _sid in _sd_ids:");
          lines.push(
            `    _idx = int(np.flatnonzero(${varName}.site_ids == _sid)[0])`
          );
          lines.push(`    ${varName}.selective_dynamics[_idx] = ${maskExpr[0]}`);
        } else {
          lines.push(...formatPyExprLines(params.site_ids, 0, "_sd_ids = ", ""));
          lines.push(...formatPyExprLines(params.mask, 0, "_sd_mask = ", ""));
          lines.push("for _k, _sid in enumerate(_sd_ids):");
          lines.push(
            `    _idx = int(np.flatnonzero(${varName}.site_ids == _sid)[0])`
          );
          lines.push(`    ${varName}.selective_dynamics[_idx] = _sd_mask[_k]`);
        }
      } else {
        lines.push(`${varName}.selective_dynamics[:] = np.array(`);
        lines.push(...formatPyExprLines(params.mask, 4, "", ","));
        lines.push("    dtype=bool,");
        lines.push(")");
      }
      lines.push(
        `${varName}.metadata['selective_dynamics'] = (`,
        `    ${varName}.selective_dynamics.tolist()`,
        ")"
      );
      return lines;
    }

    const spec = STANDARD_OP_SPECS_JS[opKind];
    if (!spec) {
      throw new Error(`Unknown edit operation '${opKind}' in Python codegen.`);
    }
    const [fnName, posKeys, defaultKws] = spec;
    const posVals = posKeys.map((k) => coercePyParamVal(k, params[k]));
    if (
      (opKind === "substitute_sites" || opKind === "create_antisite") &&
      posVals[posVals.length - 1] === null
    ) {
      posVals.pop();
    }
    const kws = collectOptKwargsJS(params, defaultKws);
    return formatPyCallStmt(varName, fnName, posVals, kws, varName);
  }

  function buildRelaxationPythonSnippetJS(opts = {}) {
    const varName = String(opts.varName ?? opts.var_name ?? "atoms");
    if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(varName)) {
      throw new Error(`Invalid Python variable identifier: '${varName}'.`);
    }
    const outVarName = String(
      opts.outVarName ?? opts.out_var_name ?? "relaxed_atoms"
    );
    if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(outVarName)) {
      throw new Error(`Invalid Python variable identifier: '${outVarName}'.`);
    }
    const optimizer = String(opts.optimizer ?? "BFGS").trim().toUpperCase();
    const fmax = Number(opts.fmax ?? 0.05);
    const steps = Math.trunc(Number(opts.steps ?? 200));
    const relaxCell = Boolean(opts.relaxCell ?? opts.relax_cell ?? false);
    const fixIdsRaw = opts.fixSiteIds ?? opts.fix_site_ids ?? null;
    const fixSiteIds = Array.isArray(fixIdsRaw) && fixIdsRaw.length
      ? fixIdsRaw.map((x) => Math.trunc(Number(x)))
      : null;
    const includeImports = Boolean(opts.includeImports ?? opts.include_imports ?? false);

    const calcPreset = String(
      opts.calculator ?? opts.calculatorExpr ?? opts.calculator_expr ?? "emt"
    ).trim();
    const calcLower = calcPreset.toLowerCase();

    let calcImport = "from ase.calculators.emt import EMT";
    let calcInit = "calc = EMT()";
    let customComment = null;
    if (calcLower === "emt") {
      calcImport = "from ase.calculators.emt import EMT";
      calcInit = "calc = EMT()";
    } else if (calcLower === "lj") {
      calcImport = "from ase.calculators.lj import LennardJones";
      calcInit = "calc = LennardJones()";
    } else if (calcLower === "mace") {
      calcImport = "from mace.calculators import mace_mp";
      calcInit = "calc = mace_mp(model='medium', default_dtype='float64')";
    } else if (calcLower === "chgnet") {
      calcImport = "from chgnet.model.dynamics import CHGNetCalculator";
      calcInit = "calc = CHGNetCalculator()";
    } else if (calcLower === "sevennet") {
      calcImport = "from sevenn.sevennet_calculator import SevenNetCalculator";
      calcInit = "calc = SevenNetCalculator('7net-0')";
    } else {
      customComment = formatPyExprLines(calcPreset, 0, "# Replace with calculator: ", "");
      if (/^[A-Za-z_][A-Za-z0-9_.]*\(.*\)$/.test(calcPreset) && calcPreset.length <= 70) {
        calcImport = null;
        calcInit = `calc = ${calcPreset}`;
      }
    }

    const noteLines = [
      "# NOTE: Browser Studio edits are unrelaxed geometric constructions.",
      "# Select an explicit ASE / MLIP / DFT calculator appropriate for your",
      "# chemistry before running opt-in structural relaxation:",
    ];

    const lines = [];
    if (includeImports) {
      if (calcImport) lines.push(calcImport);
      lines.push("import xkcd_matchem as xm", "");
      if (opts.defineInput !== false) {
        const srcRaw = String(
          opts.sourceExpr ?? opts.source_expr ?? "xm.load('si_diamond.cif')"
        ).trim();
        const initLine = `${varName} = ${srcRaw}`;
        if (initLine.length <= MAX_PY_COL) {
          lines.push(initLine);
        } else {
          lines.push(`${varName} = (`, `    ${srcRaw}`, ")");
        }
        lines.push("");
      }
      lines.push(...noteLines);
    } else {
      lines.push(...noteLines);
      if (calcImport) lines.push(calcImport);
    }
    if (customComment) lines.push(...customComment);
    lines.push(calcInit);

    const kwArgs = [
      ["optimizer", optimizer],
      ["fmax", pyFloat(fmax)],
      ["steps", steps],
    ];
    if (fixSiteIds) kwArgs.push(["fix_site_ids", fixSiteIds]);
    if (relaxCell) kwArgs.push(["relax_cell", true]);

    const callLines = [
      `${outVarName}, relax_report = xm.relax_structure(`,
      `    ${varName},`,
      "    calculator=calc,",
    ];
    for (const [k, v] of kwArgs) {
      callLines.push(...formatPyExprLines(v, 4, `${k}=`, ","));
    }
    callLines.push(")");
    lines.push(...callLines);
    return lines.join("\n") + "\n";
  }

  function buildVisualizationLinesJS(currentStruct, varName, plotOpts) {
    const isPeriodic = Boolean(currentStruct.cell);
    const isSlab = isPeriodic && (
      Array.isArray(currentStruct.metadata.hkl) ||
      (currentStruct.pbc[0] && currentStruct.pbc[1] && !currentStruct.pbc[2])
    );
    let plotFn = plotOpts.plotFn || plotOpts.plot_fn || "auto";
    if (plotFn === "auto") {
      plotFn = isSlab
        ? "xm.plot_slab"
        : (isPeriodic ? "xm.plot_crystal" : "xm.plot_molecule");
    } else if (!plotFn.startsWith("xm.")) {
      plotFn = `xm.${plotFn}`;
    }

    const lines = [];
    let hasCam = false;
    if (plotOpts.camera && typeof plotOpts.camera === "object") {
      const cam = plotOpts.camera;
      hasCam = true;
      lines.push(
        ...formatPyCallStmt(
          "cam",
          "xm.Camera",
          [],
          [
            ["azimuth", pyFloat(Number((cam.azimuth ?? -118.0).toFixed(1)))],
            ["elevation", pyFloat(Number((cam.elevation ?? 24.0).toFixed(1)))],
            ["roll", pyFloat(Number((cam.roll ?? 0.0).toFixed(1)))],
            ["perspective", pyFloat(Number((cam.perspective ?? 0.0).toFixed(2)))],
            ["zoom", pyFloat(Number((cam.zoom ?? 1.0).toFixed(2)))],
          ]
        )
      );
    }

    const preset = plotOpts.preset ?? "classic";
    const precise = Boolean(plotOpts.precise ?? false);
    const useStyleCtx = Boolean(plotOpts.useStyleContext ?? precise);
    const baseIndent = useStyleCtx ? 4 : 0;

    if (useStyleCtx) {
      const styleArgs = [];
      if (preset !== "classic") styleArgs.push(`preset=${pyReprString(preset)}`);
      if (precise) styleArgs.push("precise=True");
      lines.push(`with xm.xkcd_style(${styleArgs.join(", ")}):`);
    }

    const kw = [];
    if (plotFn === "xm.plot_slab") {
      if (plotOpts.view) kw.push(["view", String(plotOpts.view)]);
      if (preset !== "classic" && !useStyleCtx) kw.push(["preset", String(preset)]);
    } else {
      if (isPeriodic && Array.isArray(plotOpts.supercell)) {
        const sc = plotOpts.supercell.map((x) => Math.trunc(Number(x)));
        if (!valuesEqualDeep(sc, [1, 1, 1])) kw.push(["supercell", pyTuple(sc)]);
      }
      if (plotOpts.style) kw.push(["style", String(plotOpts.style)]);
      if (hasCam) {
        // pass camera=cam as raw identifier via format below
      }
      if (plotOpts.palette) kw.push(["palette", plotOpts.palette]);
      if (preset !== "classic" && !useStyleCtx) kw.push(["preset", String(preset)]);
      if (plotOpts.show_labels || plotOpts.showLabels) kw.push(["show_labels", true]);
      if (plotOpts.show_legend === false || plotOpts.showLegend === false) {
        kw.push(["show_legend", false]);
      }
      if (plotOpts.show_bonds === false || plotOpts.showBonds === false) {
        kw.push(["show_bonds", false]);
      }
      if (isPeriodic && (plotOpts.boundary_atoms === false || plotOpts.boundaryAtoms === false)) {
        kw.push(["boundary_atoms", false]);
      }
      if (isPeriodic && (plotOpts.center_in_cell || plotOpts.centerInCell)) {
        kw.push(["center_in_cell", true]);
      }
    }

    if (hasCam && plotFn !== "xm.plot_slab") {
      const pad = " ".repeat(baseIndent);
      lines.push(`${pad}ax = ${plotFn}(`);
      lines.push(`${pad}    ${varName},`);
      lines.push(`${pad}    camera=cam,`);
      for (const [k, v] of kw) {
        lines.push(...formatPyExprLines(v, baseIndent + 4, `${k}=`, ","));
      }
      lines.push(`${pad})`);
    } else {
      lines.push(
        ...formatPyCallStmt("ax", plotFn, [], kw, varName, baseIndent)
      );
    }
    return lines;
  }

  function toPythonCodeJS(sessionOrPayload, opts = {}) {
    const varName = String(opts.varName ?? opts.var_name ?? "atoms");
    if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(varName)) {
      throw new Error(`Invalid Python variable identifier: '${varName}'.`);
    }
    const sourceExprRaw = opts.sourceExpr ?? opts.source_expr ?? null;
    const sourceExpr = typeof sourceExprRaw === "string" && sourceExprRaw.trim()
      ? sourceExprRaw.trim()
      : null;

    let pristine;
    let current;
    let opsList;
    if (sessionOrPayload instanceof StructureSessionJS) {
      pristine = sessionOrPayload.pristine;
      current = sessionOrPayload.current;
      opsList = sessionOrPayload.history;
    } else if (sessionOrPayload && typeof sessionOrPayload === "object") {
      pristine = normalizeStructureJS(
        sessionOrPayload.pristine_atoms ?? sessionOrPayload.pristine ?? sessionOrPayload
      );
      current = normalizeStructureJS(
        sessionOrPayload.current_atoms ?? sessionOrPayload.current ?? pristine
      );
      opsList = Array.isArray(sessionOrPayload.operations)
        ? sessionOrPayload.operations
        : (Array.isArray(sessionOrPayload.history) ? sessionOrPayload.history : []);
    } else {
      throw new Error("toPythonCodeJS requires a StructureSessionJS or session dict.");
    }

    const bodyLines = [];
    if (sourceExpr !== null) {
      const initLine = `${varName} = ${sourceExpr}`;
      if (initLine.length <= MAX_PY_COL) {
        bodyLines.push(initLine);
      } else {
        bodyLines.push(`${varName} = (`, `    ${sourceExpr}`, ")");
      }
    } else {
      bodyLines.push(...formatAtomsInitJS(pristine, varName));
    }

    for (let idx = 0; idx < opsList.length; idx++) {
      const item = opsList[idx];
      bodyLines.push(...formatOperationLinesJS(item.op, item.params || {}, varName, idx));
    }

    const extraImports = [];
    if (opts.includeRelaxation || opts.relaxation) {
      const userRelax = typeof opts.relaxation === "object" && opts.relaxation !== null
        ? opts.relaxation
        : {};
      const relaxOpts = {
        ...userRelax,
        varName,
        outVarName: userRelax.outVarName ?? userRelax.out_var_name ?? varName,
        includeImports: false,
      };
      bodyLines.push("");
      const relaxLines = buildRelaxationPythonSnippetJS(relaxOpts).trimEnd().split("\n");
      let seenCalc = false;
      for (const rLine of relaxLines) {
        if (!seenCalc && (rLine.startsWith("from ") || rLine.startsWith("import "))) {
          if (!extraImports.includes(rLine)) extraImports.push(rLine);
        } else {
          if (rLine.startsWith("calc = ")) seenCalc = true;
          bodyLines.push(rLine);
        }
      }
    }

    if (opts.includePlot || opts.plot) {
      const plotOpts = typeof opts.plot === "object" && opts.plot !== null
        ? opts.plot
        : {};
      bodyLines.push("");
      bodyLines.push(...buildVisualizationLinesJS(current, varName, plotOpts));
    }

    const imports = [];
    for (const imp of extraImports) {
      if (!imports.includes(imp)) imports.push(imp);
    }
    if (bodyLines.some((line) => line.includes("np."))) {
      imports.push("import numpy as np");
    }
    imports.push("import xkcd_matchem as xm");
    return [...imports, "", ...bodyLines].join("\n") + "\n";
  }

  // -------------------------------------------------------------------------
  // 6. StructureSessionJS Class (Schema v1.0, Undo/Redo, Diff & Serialization)
  // -------------------------------------------------------------------------

  function formatStoichDeltaJS(delta) {
    const keys = Object.keys(delta).sort();
    if (!keys.length) return "0";
    return keys
      .map((sym) => `${delta[sym] > 0 ? "+" : ""}${delta[sym]} ${sym}`)
      .join(", ");
  }

  class StructureSessionJS {
    constructor(structureInput) {
      const norm = normalizeStructureJS(structureInput);
      this._pristine = cloneStructureJS(norm);
      this._snapshots = [cloneStructureJS(norm)];
      this._history = [];
      this._redoOps = [];
      this._redoSnapshots = [];
      this._lastReport = null;
    }

    get schemaVersion() {
      return SCHEMA_VERSION;
    }

    get schema_version() {
      return SCHEMA_VERSION;
    }

    get pristine() {
      return cloneStructureJS(this._pristine);
    }

    get pristineAtoms() {
      return this.pristine;
    }

    get pristine_atoms() {
      return this.pristine;
    }

    get current() {
      return cloneStructureJS(this._snapshots[this._snapshots.length - 1]);
    }

    get currentAtoms() {
      return this.current;
    }

    get current_atoms() {
      return this.current;
    }

    get history() {
      return this._history.map((op) => new EditOperationJS(op.op, op.params, op.summary));
    }

    get redoStack() {
      const out = [];
      for (let i = this._redoOps.length - 1; i >= 0; i--) {
        const op = this._redoOps[i];
        out.push(new EditOperationJS(op.op, op.params, op.summary));
      }
      return out;
    }

    get redo_stack() {
      return this.redoStack;
    }

    get lastReport() {
      return this._lastReport;
    }

    get last_report() {
      return this._lastReport;
    }

    canUndo() {
      return this._history.length > 0;
    }

    get can_undo() {
      return this.canUndo();
    }

    canRedo() {
      return this._redoOps.length > 0;
    }

    get can_redo() {
      return this.canRedo();
    }

    _record(normOp, nextAtoms, report = null) {
      this._history.push(normOp);
      this._snapshots.push(cloneStructureJS(nextAtoms));
      this._redoOps.length = 0;
      this._redoSnapshots.length = 0;
      this._lastReport = report;
      return this.current;
    }

    applyOperation(operation) {
      const opObj = operation instanceof EditOperationJS
        ? operation
        : EditOperationJS.fromDict(operation);
      const curSnap = this._snapshots[this._snapshots.length - 1];
      const { atoms, report, normalizedOp } = applyEditOperationJS(curSnap, opObj);
      return this._record(normalizedOp, atoms, report);
    }

    apply_operation(operation) {
      return this.applyOperation(operation);
    }

    apply(opNameOrObj, params = {}, summary = "") {
      if (opNameOrObj && typeof opNameOrObj === "object") {
        return this.applyOperation(opNameOrObj);
      }
      const op = new EditOperationJS(String(opNameOrObj), params, summary);
      return this.applyOperation(op);
    }

    undo() {
      if (!this._history.length) {
        throw new Error("Nothing to undo in session.");
      }
      const op = this._history.pop();
      const snap = this._snapshots.pop();
      this._redoOps.push(op);
      this._redoSnapshots.push(snap);
      return this.current;
    }

    redo() {
      if (!this._redoOps.length) {
        throw new Error("Nothing to redo in session.");
      }
      const op = this._redoOps.pop();
      const snap = this._redoSnapshots.pop();
      this._history.push(op);
      this._snapshots.push(snap);
      return this.current;
    }

    reset() {
      this._snapshots = [cloneStructureJS(this._pristine)];
      this._history.length = 0;
      this._redoOps.length = 0;
      this._redoSnapshots.length = 0;
      this._lastReport = null;
      return this.current;
    }

    validate(opts = {}) {
      return validateStructureJS(this._snapshots[this._snapshots.length - 1], {
        ...opts,
        reference: this._pristine,
      });
    }

    diffSummary() {
      const base = this._pristine;
      const cur = this._snapshots[this._snapshots.length - 1];
      const cBase = computeCompositionCounts(base.symbols);
      const cCur = computeCompositionCounts(cur.symbols);
      const allSyms = Array.from(
        new Set([...Object.keys(cBase), ...Object.keys(cCur)])
      ).sort();
      const stoichDelta = {};
      for (const sym of allSyms) {
        const d = (cCur[sym] || 0) - (cBase[sym] || 0);
        if (d !== 0) stoichDelta[sym] = d;
      }

      const baseIds = getSiteIdsJS(base);
      const curIds = getSiteIdsJS(cur);
      const baseMap = new Map();
      const curMap = new Map();
      for (let i = 0; i < baseIds.length; i++) baseMap.set(baseIds[i], i);
      for (let i = 0; i < curIds.length; i++) curMap.set(curIds[i], i);

      const added = curIds.filter((sid) => !baseMap.has(sid)).sort((a, b) => a - b);
      const removed = baseIds.filter((sid) => !curMap.has(sid)).sort((a, b) => a - b);

      let sameCell = Boolean(base.cell && cur.cell);
      if (sameCell) {
        for (let r = 0; r < 3; r++) {
          for (let c = 0; c < 3; c++) {
            if (Math.abs(base.cell[r][c] - cur.cell[r][c]) > 1e-9) {
              sameCell = false;
              break;
            }
          }
        }
      }
      const isCurPeriodic = Boolean(
        cur.cell && (cur.pbc[0] || cur.pbc[1] || cur.pbc[2])
      );

      const shared = baseIds.filter((sid) => curMap.has(sid)).sort((a, b) => a - b);
      const modified = [];
      for (const sid of shared) {
        const i0 = baseMap.get(sid);
        const i1 = curMap.get(sid);
        if (base.symbols[i0] !== cur.symbols[i1]) {
          modified.push(sid);
          continue;
        }
        let disp = [
          cur.positions[i1][0] - base.positions[i0][0],
          cur.positions[i1][1] - base.positions[i0][1],
          cur.positions[i1][2] - base.positions[i0][2],
        ];
        if (sameCell && isCurPeriodic) {
          disp = minimumImageVectorJS(disp, cur.cell, cur.pbc);
        }
        if (norm3(disp) > 1e-7) {
          modified.push(sid);
        }
      }

      const v0 = volumeJS(base);
      const v1 = volumeJS(cur);
      const f0 = formatHillFormulaJS(base.symbols);
      const f1 = formatHillFormulaJS(cur.symbols);
      const deltaFormula = `${f0} -> ${f1} (${formatStoichDeltaJS(stoichDelta)})`;
      const n0 = base.symbols.length;
      const n1 = cur.symbols.length;

      return {
        pristineFormula: f0,
        pristine_formula: f0,
        currentFormula: f1,
        current_formula: f1,
        deltaFormula,
        delta_formula: deltaFormula,
        pristineAtomCount: n0,
        pristine_atom_count: n0,
        currentAtomCount: n1,
        current_atom_count: n1,
        deltaAtomCount: n1 - n0,
        delta_atom_count: n1 - n0,
        pristineVolume: v0,
        pristine_volume: v0,
        currentVolume: v1,
        current_volume: v1,
        deltaVolume: v1 - v0,
        delta_volume: v1 - v0,
        stoichiometryDelta: deepCloneJSON(stoichDelta),
        stoichiometry_delta: deepCloneJSON(stoichDelta),
        addedSiteIds: added,
        added_site_ids: added.slice(),
        removedSiteIds: removed,
        removed_site_ids: removed.slice(),
        modifiedSiteIds: modified,
        modified_site_ids: modified.slice(),
        operationCount: this._history.length,
        operation_count: this._history.length,
      };
    }

    diff_summary() {
      return this.diffSummary();
    }

    toDict() {
      return {
        schema_version: SCHEMA_VERSION,
        pristine_atoms: atomsToDictJS(this._pristine),
        current_atoms: atomsToDictJS(this._snapshots[this._snapshots.length - 1]),
        operations: this._history.map((op) => op.toDict()),
        redo_operations: this.redoStack.map((op) => op.toDict()),
      };
    }

    to_dict() {
      return this.toDict();
    }

    toJSON(indent = 2) {
      const space = typeof indent === "object" && indent !== null
        ? (indent.indent ?? 2)
        : indent;
      return JSON.stringify(this.toDict(), null, space);
    }

    to_json(opts = {}) {
      const indent = typeof opts === "number" ? opts : (opts.indent ?? 2);
      return this.toJSON(indent);
    }

    static fromDict(payload) {
      if (!payload || typeof payload !== "object" || Array.isArray(payload)) {
        throw new Error("StructureSession JSON root must be an object.");
      }
      const ver = String(payload.schema_version ?? "");
      if (ver !== SCHEMA_VERSION) {
        throw new Error(
          `Unsupported StructureSession schema_version '${ver}'; expected '${SCHEMA_VERSION}'.`
        );
      }
      const rawPristine = payload.pristine_atoms ?? payload.pristine;
      if (!rawPristine) {
        throw new Error("Serialized StructureSession requires 'pristine_atoms'.");
      }
      const session = new StructureSessionJS(atomsFromDictJS(rawPristine));
      const ops = Array.isArray(payload.operations)
        ? payload.operations.map(EditOperationJS.fromDict)
        : [];
      const redoOps = Array.isArray(payload.redo_operations)
        ? payload.redo_operations.map(EditOperationJS.fromDict)
        : [];
      for (const op of ops) {
        session.applyOperation(op);
      }
      if (redoOps.length) {
        for (const rop of redoOps) session.applyOperation(rop);
        for (let i = 0; i < redoOps.length; i++) session.undo();
      }
      return session;
    }

    static from_dict(payload) {
      return StructureSessionJS.fromDict(payload);
    }

    static fromJSON(text) {
      let raw;
      try {
        raw = JSON.parse(text);
      } catch (err) {
        throw new Error(`Invalid StructureSession JSON: ${err.message}`);
      }
      return StructureSessionJS.fromDict(raw);
    }

    static from_json(text) {
      return StructureSessionJS.fromJSON(text);
    }

    toPythonCode(opts = {}) {
      return toPythonCodeJS(this, opts);
    }

    to_python_code(opts = {}) {
      return this.toPythonCode(opts);
    }

    // --- Convenience Methods (Supporting both Object and Positional Args) ---

    addAtom(arg0, position, extra = {}) {
      const p = arg0 && typeof arg0 === "object" && !Array.isArray(arg0)
        ? arg0
        : { ...extra, symbol: arg0, position };
      return this.apply("add_atom", p);
    }

    add_atom(arg0, position, extra = {}) {
      return this.addAtom(arg0, position, extra);
    }

    removeSites(arg0, extra = {}) {
      const p = arg0 && typeof arg0 === "object" && !Array.isArray(arg0)
        ? arg0
        : { ...extra, targets: arg0 };
      return this.apply("remove_sites", p);
    }

    remove_sites(arg0, extra = {}) {
      return this.removeSites(arg0, extra);
    }

    duplicateSite(arg0, extra = {}) {
      const p = arg0 && typeof arg0 === "object" && !Array.isArray(arg0)
        ? arg0
        : { ...extra, site_id: arg0 };
      return this.apply("duplicate_site", p);
    }

    duplicate_site(arg0, extra = {}) {
      return this.duplicateSite(arg0, extra);
    }

    setPositions(arg0, extra = {}) {
      const p = arg0 && typeof arg0 === "object" && !Array.isArray(arg0)
        ? arg0
        : { ...extra, positions: arg0 };
      return this.apply("set_positions", p);
    }

    set_positions(arg0, extra = {}) {
      return this.setPositions(arg0, extra);
    }

    setSelectiveDynamics(arg0, mask, extra = {}) {
      const p = arg0 && typeof arg0 === "object" && !Array.isArray(arg0)
        ? arg0
        : { ...extra, site_ids: arg0, mask };
      return this.apply("set_selective_dynamics", p);
    }

    set_selective_dynamics(arg0, mask, extra = {}) {
      return this.setSelectiveDynamics(arg0, mask, extra);
    }

    setCell(arg0, extra = {}) {
      const p = arg0 && typeof arg0 === "object" && !Array.isArray(arg0)
        ? arg0
        : { ...extra, cell: arg0 };
      return this.apply("set_cell", p);
    }

    set_cell(arg0, extra = {}) {
      return this.setCell(arg0, extra);
    }

    setCellParameters(arg0, b, c, alpha = 90.0, beta = 90.0, gamma = 90.0, extra = {}) {
      const p = arg0 && typeof arg0 === "object" && !Array.isArray(arg0)
        ? arg0
        : { ...extra, a: arg0, b, c, alpha, beta, gamma };
      return this.apply("set_cell_parameters", p);
    }

    set_cell_parameters(arg0, b, c, alpha = 90.0, beta = 90.0, gamma = 90.0, extra = {}) {
      return this.setCellParameters(arg0, b, c, alpha, beta, gamma, extra);
    }

    makeSupercell(arg0) {
      const p = arg0 && typeof arg0 === "object" && !Array.isArray(arg0)
        ? arg0
        : { matrix: arg0 };
      return this.apply("make_supercell", p);
    }

    make_supercell(arg0) {
      return this.makeSupercell(arg0);
    }

    buildSlab(arg0, layers = 4, vacuum = 12.0, extra = {}) {
      const p = arg0 && typeof arg0 === "object" && !Array.isArray(arg0)
        ? arg0
        : { ...extra, hkl: arg0, layers, vacuum };
      return this.apply("build_slab", p);
    }

    build_slab(arg0, layers = 4, vacuum = 12.0, extra = {}) {
      return this.buildSlab(arg0, layers, vacuum, extra);
    }

    applyStrain(arg0, extra = {}) {
      const p = arg0 && typeof arg0 === "object" && !Array.isArray(arg0)
        ? arg0
        : { ...extra, strain: arg0 };
      return this.apply("apply_strain", p);
    }

    apply_strain(arg0, extra = {}) {
      return this.applyStrain(arg0, extra);
    }

    transformSites(opts = {}) {
      return this.apply("transform_sites", opts);
    }

    transform_sites(opts = {}) {
      return this.transformSites(opts);
    }

    wrapPositions(opts = {}) {
      return this.apply("wrap_positions", opts);
    }

    wrap_positions(opts = {}) {
      return this.wrapPositions(opts);
    }

    centerInCell(opts = {}) {
      return this.apply("center_in_cell", opts);
    }

    center_in_cell(opts = {}) {
      return this.centerInCell(opts);
    }

    niggliReduce(opts = {}) {
      return this.apply("niggli_reduce", opts);
    }

    niggli_reduce(opts = {}) {
      return this.niggliReduce(opts);
    }

    findPrimitiveCell(opts = {}) {
      return this.apply("find_primitive_cell", opts);
    }

    find_primitive_cell(opts = {}) {
      return this.findPrimitiveCell(opts);
    }

    standardizeCell(opts = {}) {
      return this.apply("standardize_cell", opts);
    }

    standardize_cell(opts = {}) {
      return this.standardizeCell(opts);
    }

    substituteSites(arg0, newSymbol = null, extra = {}) {
      const p = arg0 &&
        typeof arg0 === "object" &&
        !Array.isArray(arg0) &&
        ("targets" in arg0 || "site_ids" in arg0 || "siteIds" in arg0)
        ? arg0
        : { ...extra, targets: arg0, new_symbol: newSymbol };
      return this.apply("substitute_sites", p);
    }

    substitute_sites(arg0, newSymbol = null, extra = {}) {
      return this.substituteSites(arg0, newSymbol, extra);
    }

    dopeSublattice(arg0, dopantSymbol, fraction, extra = {}) {
      const p = arg0 && typeof arg0 === "object" && !Array.isArray(arg0)
        ? arg0
        : {
            ...extra,
            target_symbol: arg0,
            dopant_symbol: dopantSymbol,
            fraction,
          };
      this.apply("dope_sublattice", p);
      return this._lastReport;
    }

    dope_sublattice(arg0, dopantSymbol, fraction, extra = {}) {
      return this.dopeSublattice(arg0, dopantSymbol, fraction, extra);
    }

    realizeDisorderedSupercell(arg0 = [2, 2, 2], extra = {}) {
      const p = arg0 && typeof arg0 === "object" && !Array.isArray(arg0)
        ? arg0
        : { ...extra, supercell: arg0 };
      this.apply("realize_disordered_supercell", p);
      return this._lastReport;
    }

    realize_disordered_supercell(arg0 = [2, 2, 2], extra = {}) {
      return this.realizeDisorderedSupercell(arg0, extra);
    }

    createVacancy(arg0, extra = {}) {
      const p = arg0 && typeof arg0 === "object" && !Array.isArray(arg0)
        ? arg0
        : { ...extra, site_id: arg0 };
      return this.apply("create_vacancy", p);
    }

    create_vacancy(arg0, extra = {}) {
      return this.createVacancy(arg0, extra);
    }

    createAntisite(arg0, newSymbol = null, extra = {}) {
      const p = arg0 && typeof arg0 === "object" && !Array.isArray(arg0)
        ? arg0
        : { ...extra, site_id: arg0, new_symbol: newSymbol };
      return this.apply("create_antisite", p);
    }

    create_antisite(arg0, newSymbol = null, extra = {}) {
      return this.createAntisite(arg0, newSymbol, extra);
    }

    createInterstitial(arg0, position = "voronoi", extra = {}) {
      const p = arg0 && typeof arg0 === "object" && !Array.isArray(arg0)
        ? arg0
        : { ...extra, symbol: arg0, position };
      return this.apply("create_interstitial", p);
    }

    create_interstitial(arg0, position = "voronoi", extra = {}) {
      return this.createInterstitial(arg0, position, extra);
    }

    createDefectComplex(arg0) {
      const p = arg0 && typeof arg0 === "object" && !Array.isArray(arg0)
        ? arg0
        : { steps: arg0 };
      return this.apply("create_defect_complex", p);
    }

    create_defect_complex(arg0) {
      return this.createDefectComplex(arg0);
    }

    createStackingFault(arg0, faultShift, extra = {}) {
      const p = arg0 && typeof arg0 === "object" && !Array.isArray(arg0)
        ? arg0
        : { ...extra, hkl: arg0, fault_shift: faultShift };
      return this.apply("create_stacking_fault", p);
    }

    create_stacking_fault(arg0, faultShift, extra = {}) {
      return this.createStackingFault(arg0, faultShift, extra);
    }

    buildCoherentInterface(arg0, extra = {}) {
      const p = arg0 &&
        typeof arg0 === "object" &&
        !Array.isArray(arg0) &&
        ("top_slab" in arg0 || "topSlab" in arg0)
        ? arg0
        : { ...extra, top_slab: arg0 };
      return this.apply("build_coherent_interface", p);
    }

    build_coherent_interface(arg0, extra = {}) {
      return this.buildCoherentInterface(arg0, extra);
    }

    buildMirrorTwinBoundary(arg0, extra = {}) {
      const p = arg0 && typeof arg0 === "object" && !Array.isArray(arg0)
        ? arg0
        : { ...extra, hkl: arg0 };
      return this.apply("build_mirror_twin_boundary", p);
    }

    build_mirror_twin_boundary(arg0, extra = {}) {
      return this.buildMirrorTwinBoundary(arg0, extra);
    }

    applyDislocationField(arg0, extra = {}) {
      const p = arg0 && typeof arg0 === "object" && !Array.isArray(arg0)
        ? arg0
        : { ...extra, burgers_vector: arg0 };
      return this.apply("apply_dislocation_field", p);
    }

    apply_dislocation_field(arg0, extra = {}) {
      return this.applyDislocationField(arg0, extra);
    }
  }

  const XMEditorSession = {
    SCHEMA_VERSION,
    StructureSessionJS,
    StructureSession: StructureSessionJS,
    fromDict: (obj) => StructureSessionJS.fromDict(obj),
    fromJSON: (str) => StructureSessionJS.fromJSON(str),
    EditOperationJS,
    EditOperation: EditOperationJS,
    canonicalSymbolJS,
    getAtomicMassJS,
    getCovalentRadiusJS,
    createNumpyPCG64,
    det3x3,
    inv3x3,
    cellparToCellJS,
    cellToCellparJS,
    lllReduceWithTransformJS,
    lllReduceCellJS,
    minimumImageVectorJS,
    maxMinImageRadiusJS,
    wignerSeitzDiameterJS,
    bestFractionalShiftJS,
    formatHillFormulaJS,
    normalizeStructureJS,
    cloneStructureJS,
    atomsToDictJS,
    atomsFromDictJS,
    applyEditOperationJS,
    addAtomJS,
    removeSitesJS,
    duplicateSiteJS,
    setPositionsJS,
    setSelectiveDynamicsJS,
    setCellJS,
    setCellParametersJS,
    makeSupercellJS,
    enumerateSlabTerminationsJS,
    buildSlabJS,
    applyStrainJS,
    transformSitesJS,
    wrapPositionsJS,
    centerInCellJS,
    niggliReduceJS,
    findPrimitiveCellJS,
    standardizeCellJS,
    substituteSitesJS,
    dopeSublatticeJS,
    realizeDisorderedSupercellJS,
    createVacancyJS,
    createAntisiteJS,
    findInterstitialSitesJS,
    createInterstitialJS,
    createDefectComplexJS,
    createStackingFaultJS,
    buildCoherentInterfaceJS,
    buildMirrorTwinBoundaryJS,
    applyDislocationFieldJS,
    validateStructureJS,
    toPythonCodeJS,
    buildRelaxationPythonSnippetJS,
  };

  root.XMEditorSession = XMEditorSession;
  if (typeof window !== "undefined") {
    window.XMEditorSession = XMEditorSession;
  }
  if (typeof module !== "undefined" && module.exports) {
    module.exports = XMEditorSession;
  }
})(typeof globalThis !== "undefined" ? globalThis : this);

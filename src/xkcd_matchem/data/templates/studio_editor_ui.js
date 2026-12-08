/* Copyright 2026 xkcd-matchem contributors
 * Licensed under the Apache License, Version 2.0.
 * Milestone 3 Interactive Structure & Defect Editing Workspace UI.
 */
(() => {
  const rootGlobal = typeof globalThis !== "undefined" ? globalThis : window;
  const bridge = rootGlobal.XMStudioBridge;
  if (!bridge || typeof document === "undefined") return;

  const BOHR_TO_ANGSTROM = 0.529177210544;
  const DEG2RAD = Math.PI / 180;
  const RAD2DEG = 180 / Math.PI;

  const payload = bridge.getPayload() || {};
  const elemTable = payload.elements_table || {};
  const sgTable = payload.spacegroups_table || {};
  const rawPTable = Array.isArray(payload.periodic_table) ? payload.periodic_table : [];

  function normalizeCategoryKey(rawCat, z) {
    if (z >= 57 && z <= 71) return "lanthanide";
    if (z >= 89 && z <= 103) return "actinide";
    const s = String(rawCat || "").toLowerCase().replace(/[\s_-]+/g, "");
    if (s.includes("noble")) return "noblegas";
    if (s.includes("alkaline")) return "alkaline";
    if (s.includes("alkali")) return "alkali";
    if (s.includes("halogen")) return "halogen";
    if (s.includes("metalloid") || s.includes("semimetal")) return "metalloid";
    if (s.includes("nonmetal")) return "nonmetal";
    if (s.includes("transition") && !s.includes("post")) return "transition";
    if (s.includes("rareearth") || s.includes("lanthan")) return "lanthanide";
    if (s.includes("actin")) return "actinide";
    return "post-transition";
  }

  const CATEGORY_LABELS = {
    all: "All (118)",
    nonmetal: "Nonmetals",
    noblegas: "Noble Gases",
    alkali: "Alkali",
    alkaline: "Alkaline Earth",
    metalloid: "Metalloids",
    halogen: "Halogens",
    transition: "Transition",
    "post-transition": "Post-Transition",
    lanthanide: "Lanthanides",
    actinide: "Actinides",
  };

  const ptableList = rawPTable.map((r) => {
    const z = Number(r.z);
    return {
      z,
      symbol: String(r.symbol),
      name: String(r.name || r.symbol),
      row: Number(r.row) || 1,
      col: Number(r.col) || 1,
      category: String(r.category || ""),
      catKey: normalizeCategoryKey(r.category, z),
      mass: Number(r.mass) || 1.0,
      cov: Number(r.cov) || 0.77,
      vdw: Number(r.vdw) || 1.7,
      en: r.en !== null && r.en !== undefined ? Number(r.en) : null,
    };
  });
  const elemBySymbol = new Map();
  ptableList.forEach((rec) => elemBySymbol.set(rec.symbol, rec));

  // Safe DOM builder (never emits raw HTML form tags inside JS literals)
  function dom(tag, attrs, children) {
    const node = document.createElement(tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v === null || v === undefined) continue;
        if (k === "className") node.className = String(v);
        else if (k === "textContent") node.textContent = String(v);
        else if (k === "value") node.value = String(v);
        else if (k === "checked") node.checked = Boolean(v);
        else if (k === "disabled") node.disabled = Boolean(v);
        else if (k === "style" && typeof v === "object") {
          Object.assign(node.style, v);
        } else if (k.startsWith("on") && typeof v === "function") {
          node.addEventListener(k.slice(2).toLowerCase(), v);
        } else {
          node.setAttribute(k, String(v));
        }
      }
    }
    if (Array.isArray(children)) {
      for (const ch of children) {
        if (ch === null || ch === undefined) continue;
        if (typeof ch === "string") {
          const sp = document.createElement("span");
          sp.textContent = ch;
          node.appendChild(sp);
        } else {
          node.appendChild(ch);
        }
      }
    }
    return node;
  }

  function clearNode(node) {
    if (node) node.innerHTML = "";
  }

  function announceStatus(msg) {
    const st = document.getElementById("xm-status");
    if (st) st.textContent = String(msg || "");
  }

  // Linear algebra & Crystallographic fallbacks (delegating to XMCrystIO when loaded)
  function getCrystIO() {
    return rootGlobal.XMCrystIO || null;
  }

  function getEditorSessionMod() {
    return rootGlobal.XMEditorSession || null;
  }

  function det3(m) {
    const io = getCrystIO();
    if (io && typeof io.det3x3 === "function") return io.det3x3(m);
    return (
      m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
      m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
      m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    );
  }

  function cellVolume(cell) {
    return cell ? Math.abs(det3(cell)) : null;
  }

  function cellToCellpar(cell) {
    if (!cell) return [10.0, 10.0, 10.0, 90.0, 90.0, 90.0];
    const io = getCrystIO();
    if (io && typeof io.cellToCellpar === "function") {
      const res = io.cellToCellpar(cell);
      if (Array.isArray(res) && res.length === 6) return res.map(Number);
      if (res && typeof res.a === "number") {
        return [res.a, res.b, res.c, res.alpha, res.beta, res.gamma];
      }
    }
    const a = bridge.norm3(cell[0]);
    const b = bridge.norm3(cell[1]);
    const c = bridge.norm3(cell[2]);
    const clamp = (v) => Math.max(-1, Math.min(1, v));
    const alpha = b > 1e-12 && c > 1e-12 ? Math.acos(clamp(bridge.dot3(cell[1], cell[2]) / (b * c))) * RAD2DEG : 90;
    const beta = a > 1e-12 && c > 1e-12 ? Math.acos(clamp(bridge.dot3(cell[0], cell[2]) / (a * c))) * RAD2DEG : 90;
    const gamma = a > 1e-12 && b > 1e-12 ? Math.acos(clamp(bridge.dot3(cell[0], cell[1]) / (a * b))) * RAD2DEG : 90;
    return [a, b, c, alpha, beta, gamma];
  }

  function cellparToCell(a, b, c, alpha, beta, gamma) {
    const io = getCrystIO();
    if (io && typeof io.cellparToCell === "function") {
      return io.cellparToCell.length <= 2
        ? io.cellparToCell([a, b, c, alpha, beta, gamma])
        : io.cellparToCell(a, b, c, alpha, beta, gamma);
    }
    const cosA = Math.cos(alpha * DEG2RAD);
    const cosB = Math.cos(beta * DEG2RAD);
    const cosG = Math.cos(gamma * DEG2RAD);
    const sinG = Math.sin(gamma * DEG2RAD);
    if (Math.abs(sinG) < 1e-10) throw new Error("Invalid cell angle gamma.");
    const cx = c * cosB;
    const cy = (c * (cosA - cosB * cosG)) / sinG;
    const czSq = c * c - cx * cx - cy * cy;
    if (czSq <= 1e-10) throw new Error("Cell angles do not form a valid 3D basis.");
    return [
      [a, 0.0, 0.0],
      [b * cosG, b * sinG, 0.0],
      [cx, cy, Math.sqrt(czSq)],
    ];
  }

  function minimumImageVec(cell, pbc, dr) {
    if (!cell || !pbc || !(pbc[0] || pbc[1] || pbc[2])) return dr.slice();
    const io = getCrystIO();
    if (io && typeof io.minimumImageVectorJS === "function") {
      return io.minimumImageVectorJS(cell, pbc, dr);
    }
    const inv = bridge.inv3x3(cell);
    if (!inv) return dr.slice();
    const df = bridge.matVec3T(inv, dr);
    const base = [
      pbc[0] ? df[0] - Math.round(df[0]) : df[0],
      pbc[1] ? df[1] - Math.round(df[1]) : df[1],
      pbc[2] ? df[2] - Math.round(df[2]) : df[2],
    ];
    let best = bridge.matVec3T(cell, base);
    let bestD2 = bridge.dot3(best, best);
    const rx = pbc[0] ? [-1, 0, 1] : [0];
    const ry = pbc[1] ? [-1, 0, 1] : [0];
    const rz = pbc[2] ? [-1, 0, 1] : [0];
    for (const sx of rx) {
      for (const sy of ry) {
        for (const sz of rz) {
          if (sx === 0 && sy === 0 && sz === 0) continue;
          const cand = bridge.matVec3T(cell, [base[0] + sx, base[1] + sy, base[2] + sz]);
          const d2 = bridge.dot3(cand, cand);
          if (d2 < bestD2 - 1e-12) {
            bestD2 = d2;
            best = cand;
          }
        }
      }
    }
    return best;
  }

  function wignerSeitzDiam(cell, pbc) {
    if (!cell || !pbc || !(pbc[0] || pbc[1] || pbc[2])) return null;
    const io = getCrystIO();
    if (io && typeof io.wignerSeitzDiameterJS === "function") {
      return io.wignerSeitzDiameterJS(cell, pbc);
    }
    let minLen = Infinity;
    const r0 = pbc[0] ? [-1, 0, 1] : [0];
    const r1 = pbc[1] ? [-1, 0, 1] : [0];
    const r2 = pbc[2] ? [-1, 0, 1] : [0];
    for (const i of r0) {
      for (const j of r1) {
        for (const k of r2) {
          if (i === 0 && j === 0 && k === 0) continue;
          const v = bridge.matVec3T(cell, [i, j, k]);
          const d = bridge.norm3(v);
          if (d < minLen) minLen = d;
        }
      }
    }
    return Number.isFinite(minLen) ? minLen : null;
  }

  function normalizeEditableStruct(src) {
    const n = Array.isArray(src.symbols) ? src.symbols.length : 0;
    const hasCell = Boolean(src.cell);
    return {
      name: src.name || "structure",
      source_sample: src.source_sample || null,
      symbols: (src.symbols || []).map(String),
      positions: (src.positions || []).map((p) => [Number(p[0]), Number(p[1]), Number(p[2])]),
      cell: hasCell ? src.cell.map((r) => [Number(r[0]), Number(r[1]), Number(r[2])]) : null,
      pbc: Array.isArray(src.pbc)
        ? [Boolean(src.pbc[0]), Boolean(src.pbc[1]), Boolean(src.pbc[2])]
        : [hasCell, hasCell, hasCell],
      site_ids: Array.isArray(src.site_ids) && src.site_ids.length === n
        ? src.site_ids.map(Number)
        : Array.from({ length: n }, (_, i) => i),
      occupancies: Array.isArray(src.occupancies) && src.occupancies.length === n
        ? src.occupancies.map(Number)
        : null,
      site_species: Array.isArray(src.site_species) && src.site_species.length === n
        ? JSON.parse(JSON.stringify(src.site_species))
        : null,
      selective_dynamics: Array.isArray(src.selective_dynamics) && src.selective_dynamics.length === n
        ? src.selective_dynamics.map((r) => [Boolean(r[0]), Boolean(r[1]), Boolean(r[2])])
        : null,
      atom_labels: Array.isArray(src.atom_labels) && src.atom_labels.length === n
        ? src.atom_labels.map(String)
        : null,
      charges: Array.isArray(src.charges) && src.charges.length === n
        ? src.charges.map(Number)
        : null,
      magnetic_moments: src.magnetic_moments !== undefined && src.magnetic_moments !== null
        ? JSON.parse(JSON.stringify(src.magnetic_moments))
        : null,
      velocities: Array.isArray(src.velocities) && src.velocities.length === n
        ? src.velocities.map((r) => r.map(Number))
        : null,
      forces: Array.isArray(src.forces) && src.forces.length === n
        ? src.forces.map((r) => r.map(Number))
        : null,
      bonds: Array.isArray(src.bonds)
        ? src.bonds.map((b) => (
            Array.isArray(b)
              ? {
                  i: Number(b[0]) || 0,
                  j: Number(b[1]) || 0,
                  order: b[2] !== undefined ? Number(b[2]) : 1.0,
                  shift: Array.isArray(b[3]) ? [b[3][0] | 0, b[3][1] | 0, b[3][2] | 0] : [0, 0, 0],
                  stereo: "none",
                }
              : {
                  i: Number(b.i) || 0,
                  j: Number(b.j) || 0,
                  order: b.order !== undefined ? Number(b.order) : 1.0,
                  shift: Array.isArray(b.shift) ? [b.shift[0] | 0, b.shift[1] | 0, b.shift[2] | 0] : [0, 0, 0],
                  stereo: String(b.stereo || "none"),
                }
          ))
        : [],
      energies: Object.assign({}, src.energies || {}),
      metadata: JSON.parse(JSON.stringify(src.metadata || {})),
    };
  }

  function structFormula(st) {
    const counts = {};
    for (const s of st.symbols) counts[s] = (counts[s] || 0) + 1;
    return bridge.formatFormulaJS(counts);
  }

  function hasUnresolvedDisorderStruct(st) {
    if (Array.isArray(st.site_species)) {
      for (const sp of st.site_species) {
        const keys = Object.keys(sp || {});
        const sum = keys.reduce((acc, k) => acc + Number(sp[k] || 0), 0);
        if (keys.length > 1 || sum < 1.0 - 1e-6) return true;
      }
    }
    if (Array.isArray(st.occupancies)) {
      for (const occ of st.occupancies) {
        if (Number(occ) < 1.0 - 1e-6) return true;
      }
    }
    return false;
  }

  // Lightweight standalone FallbackSessionJS used ONLY if studio_editor_session.js isn't bundled yet
  class FallbackSessionJS {
    constructor(pristine) {
      this.pristine = normalizeEditableStruct(pristine);
      this.current = normalizeEditableStruct(pristine);
      this.history = [];
      this.redoStack = [];
      this._snaps = [normalizeEditableStruct(pristine)];
      this._redoSnaps = [];
      this.lastReport = null;
    }
    canUndo() { return this.history.length > 0; }
    canRedo() { return this.redoStack.length > 0; }
    undo() {
      if (!this.history.length) return this.current;
      this.redoStack.push(this.history.pop());
      this._redoSnaps.push(this._snaps.pop());
      this.current = normalizeEditableStruct(this._snaps[this._snaps.length - 1]);
      return this.current;
    }
    redo() {
      if (!this.redoStack.length) return this.current;
      this.history.push(this.redoStack.pop());
      const next = this._redoSnaps.pop();
      this._snaps.push(next);
      this.current = normalizeEditableStruct(next);
      return this.current;
    }
    reset() {
      this.history = [];
      this.redoStack = [];
      this._snaps = [normalizeEditableStruct(this.pristine)];
      this._redoSnaps = [];
      this.current = normalizeEditableStruct(this.pristine);
      this.lastReport = null;
      return this.current;
    }
    apply(op, params) {
      const p = JSON.parse(JSON.stringify(params || {}));
      const cur = normalizeEditableStruct(this.current);
      let report = null;
      const nextSid = () => (cur.site_ids.length ? Math.max(...cur.site_ids) + 1 : 0);
      const findIdx = (sid) => cur.site_ids.findIndex((x) => Number(x) === Number(sid));

      if (op === "add_atom") {
        const pos = p.fractional && cur.cell ? bridge.matVec3T(cur.cell, p.position) : p.position.slice();
        const sid = p.site_id !== undefined && p.site_id !== null ? Number(p.site_id) : nextSid();
        p.site_id = sid;
        cur.symbols.push(String(p.symbol));
        cur.positions.push(pos);
        cur.site_ids.push(sid);
        if (cur.occupancies || (p.occupancy !== undefined && Math.abs(p.occupancy - 1) > 1e-9)) {
          if (!cur.occupancies) cur.occupancies = Array(cur.symbols.length - 1).fill(1.0);
          cur.occupancies.push(Number(p.occupancy ?? 1.0));
        }
        if (cur.selective_dynamics || p.selective_dynamics) {
          if (!cur.selective_dynamics) {
            cur.selective_dynamics = Array.from({ length: cur.symbols.length - 1 }, () => [true, true, true]);
          }
          cur.selective_dynamics.push((p.selective_dynamics || [true, true, true]).map(Boolean));
        }
        if (cur.site_species) cur.site_species.push({ [String(p.symbol)]: Number(p.occupancy ?? 1.0) });
        cur.bonds = [];
      } else if (op === "duplicate_site") {
        const idx = findIdx(p.site_id);
        if (idx < 0) throw new Error(`Site #${p.site_id} not found.`);
        const off = p.offset || [0.25, 0.25, 0.25];
        const delta = p.fractional && cur.cell ? bridge.matVec3T(cur.cell, off) : off;
        return this.apply("add_atom", {
          symbol: cur.symbols[idx],
          position: [cur.positions[idx][0] + delta[0], cur.positions[idx][1] + delta[1], cur.positions[idx][2] + delta[2]],
          fractional: false,
          occupancy: cur.occupancies ? cur.occupancies[idx] : 1.0,
        });
      } else if (op === "remove_sites" || op === "create_vacancy") {
        const dropSet = new Set(op === "create_vacancy" ? [Number(p.site_id)] : (p.targets || p.site_ids || []).map(Number));
        const keep = [];
        cur.site_ids.forEach((sid, i) => { if (!dropSet.has(Number(sid))) keep.push(i); });
        const sliceArr = (arr) => (Array.isArray(arr) ? keep.map((i) => arr[i]) : null);
        cur.symbols = sliceArr(cur.symbols);
        cur.positions = sliceArr(cur.positions);
        cur.site_ids = sliceArr(cur.site_ids);
        cur.occupancies = sliceArr(cur.occupancies);
        cur.site_species = sliceArr(cur.site_species);
        cur.selective_dynamics = sliceArr(cur.selective_dynamics);
        cur.atom_labels = sliceArr(cur.atom_labels);
        cur.charges = sliceArr(cur.charges);
        cur.velocities = sliceArr(cur.velocities);
        cur.forces = sliceArr(cur.forces);
        cur.bonds = [];
        if (op === "create_vacancy") cur.metadata.defect_info = { kind: "vacancy", site_id: p.site_id };
      } else if (op === "set_positions") {
        const sids = p.site_ids || cur.site_ids;
        sids.forEach((sid, k) => {
          const idx = findIdx(sid);
          if (idx >= 0 && p.positions[k]) {
            cur.positions[idx] = p.fractional && cur.cell
              ? bridge.matVec3T(cur.cell, p.positions[k])
              : p.positions[k].slice();
          }
        });
        cur.bonds = [];
      } else if (op === "set_selective_dynamics") {
        if (!cur.selective_dynamics) {
          cur.selective_dynamics = cur.symbols.map(() => [true, true, true]);
        }
        const mask = (p.mask || [true, true, true]).map(Boolean);
        (p.site_ids || []).forEach((sid) => {
          const idx = findIdx(sid);
          if (idx >= 0) cur.selective_dynamics[idx] = mask.slice();
        });
      } else if (op === "substitute_sites") {
        const tgt = p.targets;
        const sym = String(p.new_symbol);
        if (typeof tgt === "string") {
          cur.symbols.forEach((s, i) => {
            if (s === tgt) {
              cur.symbols[i] = sym;
              if (cur.site_species) cur.site_species[i] = { [sym]: 1.0 };
            }
          });
        } else if (Array.isArray(tgt)) {
          const idSet = new Set(tgt.map(Number));
          cur.site_ids.forEach((sid, i) => {
            if (idSet.has(Number(sid))) {
              cur.symbols[i] = sym;
              if (cur.site_species) cur.site_species[i] = { [sym]: 1.0 };
            }
          });
        }
        cur.bonds = [];
      } else if (op === "dope_sublattice") {
        const host = String(p.target_symbol);
        const dop = String(p.dopant_symbol);
        const frac = Math.max(0, Math.min(1, Number(p.fraction) || 0));
        const candIds = [];
        cur.symbols.forEach((s, i) => { if (s === host) candIds.push(cur.site_ids[i]); });
        const nSub = candIds.length;
        const k = Math.min(nSub, Math.max(0, Math.round(frac * nSub)));
        let stateRng = (Number(p.seed) || 0) >>> 0;
        const nextRand = () => {
          stateRng = (1664525 * stateRng + 1013904223) >>> 0;
          return stateRng / 4294967296;
        };
        const pool = candIds.slice();
        for (let i = pool.length - 1; i > 0; i--) {
          const j = Math.floor(nextRand() * (i + 1));
          const tmp = pool[i]; pool[i] = pool[j]; pool[j] = tmp;
        }
        const chosen = (p.substituted_site_ids || pool.slice(0, k)).slice().sort((a, b) => a - b);
        p.substituted_site_ids = chosen;
        p.deterministic_python_seed = false;
        const cSet = new Set(chosen);
        cur.site_ids.forEach((sid, i) => { if (cSet.has(sid)) cur.symbols[i] = dop; });
        cur.bonds = [];
        const ach = nSub > 0 ? chosen.length / nSub : 0;
        let recFactor = 1;
        if (nSub > 0 && Math.abs(ach - frac) > 0.01) {
          for (let m = 2; m <= 12; m++) {
            const km = Math.round(frac * nSub * m);
            if (Math.abs(km / (nSub * m) - frac) <= 0.01) { recFactor = m; break; }
          }
        }
        report = {
          target_symbol: host,
          dopant_symbol: dop,
          requested_fraction: frac,
          achieved_fraction: ach,
          substituted_count: chosen.length,
          sublattice_size: nSub,
          concentration_denominator: `${chosen.length}/${nSub}`,
          substituted_site_ids: chosen,
          formula: structFormula(cur),
          recommended_supercell_factor: recFactor > 1 ? recFactor : null,
        };
      } else if (op === "set_cell") {
        const nextCell = p.cell.map((r) => r.map(Number));
        if (p.scale_atoms && cur.cell) {
          const inv = bridge.inv3x3(cur.cell);
          if (inv) {
            cur.positions = cur.positions.map((pos) => bridge.matVec3T(nextCell, bridge.matVec3T(inv, pos)));
          }
        }
        cur.cell = nextCell;
        if (!cur.pbc || !(cur.pbc[0] || cur.pbc[1] || cur.pbc[2])) cur.pbc = [true, true, true];
        cur.bonds = [];
      } else if (op === "make_supercell") {
        if (!cur.cell) throw new Error("make_supercell requires a periodic unit cell.");
        const M = Array.isArray(p.matrix[0])
          ? p.matrix
          : [[p.matrix[0], 0, 0], [0, p.matrix[1], 0], [0, 0, p.matrix[2]]];
        const detM = Math.round(Math.abs(det3(M)));
        if (detM < 1) throw new Error("Supercell matrix must have non-zero integer determinant.");
        const newCell = [
          bridge.matVec3T(cur.cell, M[0]),
          bridge.matVec3T(cur.cell, M[1]),
          bridge.matVec3T(cur.cell, M[2]),
        ];
        const invNew = bridge.inv3x3(newCell);
        const corners = [];
        for (let a = 0; a <= 1; a++) for (let b = 0; b <= 1; b++) for (let c = 0; c <= 1; c++) {
          corners.push([
            a * M[0][0] + b * M[1][0] + c * M[2][0],
            a * M[0][1] + b * M[1][1] + c * M[2][1],
            a * M[0][2] + b * M[1][2] + c * M[2][2],
          ]);
        }
        const lo = [0, 1, 2].map((d) => Math.floor(Math.min(...corners.map((c) => c[d]))) - 1);
        const hi = [0, 1, 2].map((d) => Math.ceil(Math.max(...corners.map((c) => c[d]))) + 1);
        const latPts = [];
        for (let i = lo[0]; i <= hi[0]; i++) {
          for (let j = lo[1]; j <= hi[1]; j++) {
            for (let k = lo[2]; k <= hi[2]; k++) {
              const cart = bridge.matVec3T(cur.cell, [i, j, k]);
              const f = bridge.matVec3T(invNew, cart);
              if (f.every((v) => v >= -1e-8 && v < 1.0 - 1e-8)) {
                if (!latPts.some((q) => f.every((v, ax) => Math.abs(v - q.f[ax]) < 1e-6))) {
                  latPts.push({ ijk: [i, j, k], cart, f });
                }
              }
            }
          }
        }
        const syms = [], pos = [];
        latPts.slice(0, detM).forEach((lp) => {
          for (let a = 0; a < cur.symbols.length; a++) {
            syms.push(cur.symbols[a]);
            pos.push([
              cur.positions[a][0] + lp.cart[0],
              cur.positions[a][1] + lp.cart[1],
              cur.positions[a][2] + lp.cart[2],
            ]);
          }
        });
        cur.symbols = syms;
        cur.positions = pos;
        cur.cell = newCell;
        cur.site_ids = syms.map((_, i) => i);
        cur.occupancies = null;
        cur.site_species = null;
        cur.selective_dynamics = null;
        cur.bonds = [];
      } else if (op === "apply_strain") {
        if (!cur.cell) throw new Error("apply_strain requires a unit cell.");
        const s = p.strain;
        const eps = Array.isArray(s[0])
          ? s
          : [
              [s[0], 0.5 * s[5], 0.5 * s[4]],
              [0.5 * s[5], s[1], 0.5 * s[3]],
              [0.5 * s[4], 0.5 * s[3], s[2]],
            ];
        const F = [[1 + eps[0][0], eps[0][1], eps[0][2]], [eps[1][0], 1 + eps[1][1], eps[1][2]], [eps[2][0], eps[2][1], 1 + eps[2][2]]];
        const applyF = (v) => [
          v[0] * F[0][0] + v[1] * F[1][0] + v[2] * F[2][0],
          v[0] * F[0][1] + v[1] * F[1][1] + v[2] * F[2][1],
          v[0] * F[0][2] + v[1] * F[1][2] + v[2] * F[2][2],
        ];
        cur.cell = cur.cell.map(applyF);
        cur.positions = cur.positions.map(applyF);
        cur.bonds = [];
      } else if (op === "transform_sites") {
        const sids = p.site_ids && p.site_ids.length ? new Set(p.site_ids.map(Number)) : null;
        const idxs = [];
        cur.site_ids.forEach((sid, i) => { if (!sids || sids.has(sid)) idxs.push(i); });
        const tr = p.translation || [0, 0, 0];
        const ang = (Number(p.rotation_deg) || 0) * DEG2RAD;
        let piv = [0, 0, 0];
        if (Array.isArray(p.pivot)) piv = p.pivot;
        else if (p.pivot !== "origin" && idxs.length) {
          idxs.forEach((i) => { piv[0] += cur.positions[i][0]; piv[1] += cur.positions[i][1]; piv[2] += cur.positions[i][2]; });
          piv = piv.map((v) => v / idxs.length);
        }
        const axRaw = p.axis || [0, 0, 1];
        const axLen = bridge.norm3(axRaw) || 1;
        const kAx = axRaw.map((v) => v / axLen);
        idxs.forEach((i) => {
          let r = [cur.positions[i][0] - piv[0], cur.positions[i][1] - piv[1], cur.positions[i][2] - piv[2]];
          if (Math.abs(ang) > 1e-12) {
            const c = Math.cos(ang), s = Math.sin(ang);
            const kxr = bridge.cross3(kAx, r);
            const kdr = bridge.dot3(kAx, r);
            r = [
              r[0] * c + kxr[0] * s + kAx[0] * kdr * (1 - c),
              r[1] * c + kxr[1] * s + kAx[1] * kdr * (1 - c),
              r[2] * c + kxr[2] * s + kAx[2] * kdr * (1 - c),
            ];
          }
          cur.positions[i] = [r[0] + piv[0] + tr[0], r[1] + piv[1] + tr[1], r[2] + piv[2] + tr[2]];
        });
        cur.bonds = [];
      } else if (op === "wrap_positions" && cur.cell) {
        const inv = bridge.inv3x3(cur.cell);
        if (inv) {
          cur.positions = cur.positions.map((pos) => {
            const f = bridge.matVec3T(inv, pos);
            for (let ax = 0; ax < 3; ax++) if (cur.pbc[ax]) f[ax] = ((f[ax] % 1) + 1) % 1;
            return bridge.matVec3T(cur.cell, f);
          });
        }
      } else if (op === "center_in_cell" && cur.cell) {
        const inv = bridge.inv3x3(cur.cell);
        if (inv && cur.positions.length) {
          const fracs = cur.positions.map((pos) => bridge.matVec3T(inv, pos));
          for (let ax = 0; ax < 3; ax++) {
            if (!cur.pbc[ax]) continue;
            const fs = fracs.map((f) => ((f[ax] % 1) + 1) % 1).sort((a, b) => a - b);
            let bestK = 0, bestGap = -1;
            for (let k = 0; k < fs.length; k++) {
              const gap = (k + 1 < fs.length ? fs[k + 1] : fs[0] + 1) - fs[k];
              if (gap > bestGap) { bestGap = gap; bestK = k; }
            }
            const sh = -(((fs[bestK] + 0.5 * bestGap) % 1 + 1) % 1);
            fracs.forEach((f) => { f[ax] = (((f[ax] + sh) % 1) + 1) % 1; });
          }
          cur.positions = fracs.map((f) => bridge.matVec3T(cur.cell, f));
        }
      } else if (op === "create_antisite") {
        const idx = findIdx(p.site_id);
        if (idx < 0) throw new Error(`Site #${p.site_id} not found.`);
        if (p.swap_site_id !== undefined && p.swap_site_id !== null) {
          const idx2 = findIdx(p.swap_site_id);
          if (idx2 < 0) throw new Error(`Swap site #${p.swap_site_id} not found.`);
          const tmp = cur.symbols[idx]; cur.symbols[idx] = cur.symbols[idx2]; cur.symbols[idx2] = tmp;
        } else {
          cur.symbols[idx] = String(p.new_symbol);
        }
        cur.bonds = [];
      } else if (op === "create_interstitial") {
        const cands = findInterstitialCandidates(cur);
        let pos = Array.isArray(p.position)
          ? (p.fractional && cur.cell ? bridge.matVec3T(cur.cell, p.position) : p.position.slice())
          : (cands[p.rank || 0] ? cands[p.rank || 0].position : [0.5, 0.5, 0.5]);
        return this.apply("add_atom", { symbol: p.symbol, position: pos, fractional: false });
      } else if (op === "create_defect_complex") {
        for (const step of (p.steps || [])) {
          if (step.kind === "vacancy") {
            const idx = findIdx(step.site_id);
            if (idx >= 0) {
              cur.symbols.splice(idx, 1);
              cur.positions.splice(idx, 1);
              cur.site_ids.splice(idx, 1);
            }
          } else if (step.kind === "antisite" || step.kind === "substitute") {
            const idx = findIdx(step.site_id);
            if (idx >= 0) cur.symbols[idx] = String(step.new_symbol || step.symbol);
          } else if (step.kind === "interstitial") {
            const pos = step.fractional && cur.cell
              ? bridge.matVec3T(cur.cell, step.position)
              : (Array.isArray(step.position) ? step.position : [0.5, 0.5, 0.5]);
            cur.symbols.push(String(step.symbol));
            cur.positions.push(pos.slice());
            cur.site_ids.push(nextSid());
          }
        }
        cur.bonds = [];
      } else if (
        op === "build_slab" ||
        op === "create_stacking_fault" ||
        op === "build_mirror_twin_boundary"
      ) {
        if (!cur.cell) throw new Error(`${op} requires a periodic crystal.`);
        const layers = Math.max(2, Number(p.layers || p.layers_per_grain || 4));
        const vac = Math.max(2.0, Number(p.vacuum || 12.0));
        const mode = p.mode === "schematic" ? "schematic" : "atomistic";
        const cVec = cur.cell[2];
        const cLen = bridge.norm3(cVec) || 4.0;
        const cHat = cVec.map((v) => v / cLen);
        const syms = [], pos = [];
        const fShift = p.fault_shift || [0, 0];
        for (let l = 0; l < layers; l++) {
          const slip = (op === "create_stacking_fault" && l >= Math.floor(layers / 2))
            ? (mode === "schematic" ? 1.5 : 1.0)
            : 0.0;
          const sh = [
            l * cur.cell[2][0] + slip * (fShift[0] * cur.cell[0][0] + fShift[1] * cur.cell[1][0]),
            l * cur.cell[2][1] + slip * (fShift[0] * cur.cell[0][1] + fShift[1] * cur.cell[1][1]),
            l * cur.cell[2][2] + slip * (fShift[0] * cur.cell[0][2] + fShift[1] * cur.cell[1][2]),
          ];
          for (let i = 0; i < cur.symbols.length; i++) {
            syms.push(cur.symbols[i]);
            pos.push([
              cur.positions[i][0] + sh[0] + 0.5 * vac * cHat[0],
              cur.positions[i][1] + sh[1] + 0.5 * vac * cHat[1],
              cur.positions[i][2] + sh[2] + 0.5 * vac * cHat[2],
            ]);
          }
        }
        cur.symbols = syms;
        cur.positions = pos;
        cur.cell = [
          cur.cell[0].slice(),
          cur.cell[1].slice(),
          [layers * cVec[0] + vac * cHat[0], layers * cVec[1] + vac * cHat[1], layers * cVec[2] + vac * cHat[2]],
        ];
        cur.pbc = [true, true, false];
        cur.site_ids = syms.map((_, i) => i);
        cur.metadata.representation_mode = mode;
        cur.metadata.hkl = p.hkl || [0, 0, 1];
        cur.metadata.vacuum = vac;
        cur.bonds = [];
      } else if (op === "build_coherent_interface") {
        const top = normalizeEditableStruct(p.top_slab);
        const gap = Number(p.interface_gap ?? 2.2);
        const vac = Number(p.vacuum ?? 12.0);
        const mode = p.mode === "schematic" ? "schematic" : "atomistic";
        const zMaxBot = Math.max(...cur.positions.map((r) => r[2]), 0);
        const zMinTop = Math.min(...top.positions.map((r) => r[2]), 0);
        const dz = zMaxBot + gap - zMinTop;
        let topPos = top.positions.map((r) => [r[0], r[1], r[2] + dz]);
        if (p.strain_top && cur.cell && top.cell) {
          const invT = bridge.inv3x3(top.cell);
          if (invT) {
            topPos = top.positions.map((r) => {
              const f = bridge.matVec3T(invT, r);
              const strained = bridge.matVec3T(cur.cell, [f[0], f[1], 0]);
              return [strained[0], strained[1], r[2] + dz];
            });
          }
        }
        cur.symbols = cur.symbols.concat(top.symbols);
        cur.positions = cur.positions.concat(topPos);
        const zSpan = Math.max(...cur.positions.map((r) => r[2])) - Math.min(...cur.positions.map((r) => r[2]));
        if (cur.cell) {
          cur.cell = [cur.cell[0].slice(), cur.cell[1].slice(), [0, 0, zSpan + vac]];
        }
        cur.pbc = [true, true, false];
        cur.site_ids = cur.symbols.map((_, i) => i);
        cur.metadata.representation_mode = mode;
        cur.bonds = [];
      } else if (op === "apply_dislocation_field") {
        const bVec = p.burgers_vector || [0, 0, 2.5];
        const nu = Number(p.poisson_ratio ?? 0.3);
        const mode = p.mode === "schematic" ? "schematic" : "atomistic";
        const amp = mode === "schematic" ? 1.6 : 1.0;
        const cx = cur.positions.reduce((s, r) => s + r[0], 0) / Math.max(cur.positions.length, 1);
        const cy = cur.positions.reduce((s, r) => s + r[1], 0) / Math.max(cur.positions.length, 1);
        cur.positions = cur.positions.map((r) => {
          const dx = r[0] - cx + 1e-6, dy = r[1] - cy + 1e-6;
          const th = Math.atan2(dy, dx);
          if (p.kind === "edge") {
            const bMag = bridge.norm3(bVec) || 2.5;
            const r2 = dx * dx + dy * dy + 1e-6;
            const ux = (bMag / (2 * Math.PI)) * (th + (dx * dy) / (2 * (1 - nu) * r2));
            const uy = -(bMag / (2 * Math.PI)) * (((1 - 2 * nu) / (4 * (1 - nu))) * Math.log(r2) + (dx * dx - dy * dy) / (4 * (1 - nu) * r2));
            return [r[0] + amp * ux, r[1] + amp * uy, r[2]];
          }
          const f = (amp * th) / (2 * Math.PI);
          return [r[0] + f * bVec[0], r[1] + f * bVec[1], r[2] + f * bVec[2]];
        });
        cur.pbc = [false, false, Boolean(cur.cell)];
        cur.metadata.representation_mode = mode;
        cur.metadata.defect_warnings = ["Lateral PBC disabled across Volterra branch cut."];
        cur.bonds = [];
      } else if (op === "realize_disordered_supercell") {
        const sc = p.supercell || [2, 2, 2];
        this.apply("make_supercell", { matrix: sc });
        this.history.pop();
        this._snaps.pop();
        const expanded = normalizeEditableStruct(this.current);
        expanded.occupancies = null;
        expanded.site_species = null;
        Object.assign(cur, expanded);
        report = {
          achieved_formula: structFormula(cur),
          final_atom_count: cur.symbols.length,
          removed_vacancy_count: 0,
          denominator_error: 0.0,
          notes: ["Collapsed site disorder onto integer supercell configuration."],
        };
      } else if (op === "niggli_reduce" || op === "find_primitive_cell" || op === "standardize_cell") {
        const io = getCrystIO();
        let next = cur;
        if (io) {
          if (op === "niggli_reduce" && typeof io.niggliReduceJS === "function") next = io.niggliReduceJS(cur);
          else if (op === "find_primitive_cell" && typeof io.findPrimitiveCellJS === "function") next = io.findPrimitiveCellJS(cur);
          else if (op === "standardize_cell" && typeof io.standardizeCellJS === "function") next = io.standardizeCellJS(cur, p);
        }
        Object.assign(cur, normalizeEditableStruct(next));
      }

      this.history.push({ op, params: p, summary: `${op}` });
      this.redoStack = [];
      this._redoSnaps = [];
      this._snaps.push(normalizeEditableStruct(cur));
      this.current = normalizeEditableStruct(cur);
      this.lastReport = report;
      return this.current;
    }
    diffSummary() {
      const pForm = structFormula(this.pristine);
      const cForm = structFormula(this.current);
      const pVol = cellVolume(this.pristine.cell) || 0;
      const cVol = cellVolume(this.current.cell) || 0;
      const pMap = new Map();
      this.pristine.site_ids.forEach((id, i) => pMap.set(id, { sym: this.pristine.symbols[i], pos: this.pristine.positions[i] }));
      const cSet = new Set(this.current.site_ids);
      const added = [], modified = [], removed = [];
      this.current.site_ids.forEach((id, i) => {
        if (!pMap.has(id)) added.push(id);
        else {
          const ref = pMap.get(id);
          const d = Math.hypot(
            this.current.positions[i][0] - ref.pos[0],
            this.current.positions[i][1] - ref.pos[1],
            this.current.positions[i][2] - ref.pos[2]
          );
          if (ref.sym !== this.current.symbols[i] || d > 1e-6) modified.push(id);
        }
      });
      this.pristine.site_ids.forEach((id) => { if (!cSet.has(id)) removed.push(id); });
      return {
        pristineFormula: pForm,
        currentFormula: cForm,
        deltaAtomCount: this.current.symbols.length - this.pristine.symbols.length,
        pristineVolume: pVol,
        currentVolume: cVol,
        deltaVolume: cVol - pVol,
        addedSiteIds: added,
        removedSiteIds: removed,
        modifiedSiteIds: modified,
        operationCount: this.history.length,
      };
    }
    toDict() {
      return {
        schema_version: "1.0",
        pristine_atoms: normalizeEditableStruct(this.pristine),
        current_atoms: normalizeEditableStruct(this.current),
        operations: JSON.parse(JSON.stringify(this.history)),
        redo_operations: JSON.parse(JSON.stringify(this.redoStack)),
      };
    }
    toJSON() {
      return JSON.stringify(this.toDict(), null, 2);
    }
  }

  function createSessionForStruct(structObj) {
    const clean = normalizeEditableStruct(structObj);
    const mod = getEditorSessionMod();
    if (typeof mod === "function") return new mod(clean);
    if (mod && typeof mod.StructureSessionJS === "function") {
      return new mod.StructureSessionJS(clean);
    }
    return new FallbackSessionJS(clean);
  }

  function restoreSessionFromJSON(jsonText) {
    const mod = getEditorSessionMod();
    if (mod && typeof mod.fromJSON === "function") return mod.fromJSON(jsonText);
    if (
      mod &&
      mod.StructureSessionJS &&
      typeof mod.StructureSessionJS.fromJSON === "function"
    ) {
      return mod.StructureSessionJS.fromJSON(jsonText);
    }
    const parsed = JSON.parse(jsonText);
    const base = parsed.pristine_atoms || parsed.pristine;
    if (!base || !Array.isArray(base.symbols)) {
      throw new Error("Invalid StructureSession JSON payload.");
    }
    const s = createSessionForStruct(base);
    for (const item of (parsed.operations || parsed.history || [])) {
      s.apply(item.op, item.params || {});
    }
    return s;
  }

  function sessionPristine(sess) {
    return sess.pristine || sess.pristine_atoms || (typeof sess.getPristine === "function" && sess.getPristine());
  }

  function sessionCurrent(sess) {
    return sess.current || sess.current_atoms || (typeof sess.getCurrent === "function" && sess.getCurrent());
  }

  function sessionCanUndo(sess) {
    return typeof sess.canUndo === "function" ? Boolean(sess.canUndo()) : Boolean(sess.canUndo ?? sess.can_undo);
  }

  function sessionCanRedo(sess) {
    return typeof sess.canRedo === "function" ? Boolean(sess.canRedo()) : Boolean(sess.canRedo ?? sess.can_redo);
  }

  function sessionHistory(sess) {
    return Array.isArray(sess.history) ? sess.history : [];
  }

  function sessionRedoStack(sess) {
    return Array.isArray(sess.redoStack)
      ? sess.redoStack
      : Array.isArray(sess.redo_stack)
      ? sess.redo_stack
      : [];
  }

  // Fallback symmetry, interstitial, validation, fidelity & export adapters
  function analyzeSymmetry(st) {
    const io = getCrystIO();
    if (io && typeof io.analyzeSymmetryJS === "function") {
      try {
        const res = io.analyzeSymmetryJS(st, 1e-3, sgTable);
        if (res) {
          return {
            crystalSystem: res.crystalSystem || res.crystal_system || (st.cell ? "triclinic" : "aperiodic"),
            pointGroup: res.pointGroup || res.point_group || "1",
            spaceGroupNumber: res.spaceGroupNumber ?? res.space_group_number ?? null,
            spaceGroupSymbol: res.spaceGroupSymbol ?? res.space_group_symbol ?? null,
            equivalentAtoms: Array.from(res.equivalentAtoms || res.equivalent_atoms || st.symbols.map((_, i) => i)),
            siteMultiplicities: Array.from(res.siteMultiplicities || res.site_multiplicities || st.symbols.map(() => 1)),
          };
        }
      } catch (_) {
        // Fallback below on degenerate cells.
      }
    }
    // Metric neighbor-signature fallback when XMCrystIO is not loaded
    const sigs = st.symbols.map((sym, i) => {
      const dists = [];
      for (let j = 0; j < st.symbols.length; j++) {
        if (i === j) continue;
        const dr = [
          st.positions[j][0] - st.positions[i][0],
          st.positions[j][1] - st.positions[i][1],
          st.positions[j][2] - st.positions[i][2],
        ];
        const dv = minimumImageVec(st.cell, st.pbc, dr);
        const d = bridge.norm3(dv);
        if (d < 4.5) dists.push(`${st.symbols[j]}:${d.toFixed(2)}`);
      }
      dists.sort();
      return `${sym}|${dists.slice(0, 8).join(",")}`;
    });
    const firstBySig = new Map();
    const eq = sigs.map((sg, i) => {
      if (!firstBySig.has(sg)) firstBySig.set(sg, i);
      return firstBySig.get(sg);
    });
    const counts = new Map();
    eq.forEach((rep) => counts.set(rep, (counts.get(rep) || 0) + 1));
    const mult = eq.map((rep) => counts.get(rep) || 1);
    return {
      crystalSystem: st.cell ? "periodic" : "aperiodic",
      pointGroup: "1",
      spaceGroupNumber: (st.metadata && st.metadata.space_group_number) || null,
      spaceGroupSymbol: (st.metadata && st.metadata.space_group) || (st.cell ? "P 1" : "C1"),
      equivalentAtoms: eq,
      siteMultiplicities: mult,
    };
  }

  function findInterstitialCandidates(st) {
    const mod = getEditorSessionMod();
    if (mod && typeof mod.findInterstitialSitesJS === "function") {
      const out = mod.findInterstitialSitesJS(st, { max_sites: 8, grid_spacing: 0.45 });
      if (Array.isArray(out)) return out;
    }
    if (!st.cell || !st.positions.length) return [];
    const gridN = 6;
    const raw = [];
    for (let ia = 0; ia < gridN; ia++) {
      for (let ib = 0; ib < gridN; ib++) {
        for (let ic = 0; ic < gridN; ic++) {
          const f = [(ia + 0.5) / gridN, (ib + 0.5) / gridN, (ic + 0.5) / gridN];
          const cart = bridge.matVec3T(st.cell, f);
          const dists = st.positions.map((p, idx) => {
            const dv = minimumImageVec(st.cell, st.pbc, [p[0] - cart[0], p[1] - cart[1], p[2] - cart[2]]);
            const rCov = (elemTable[st.symbols[idx]] || { cov: 0.77 }).cov;
            const d = bridge.norm3(dv);
            return { d, voidR: d - rCov };
          }).sort((a, b) => a.d - b.d);
          const d0 = dists[0].d;
          if (d0 < 0.8) continue;
          const cn = dists.filter((x) => x.d <= d0 * 1.18).length;
          const geom = cn === 6 ? "octahedral" : cn === 4 ? "tetrahedral" : "general";
          raw.push({
            position: cart,
            fractional_position: f,
            nearest_distance: d0,
            void_radius: Math.max(0.1, dists[0].voidR),
            coordination_number: cn,
            geometry: geom,
          });
        }
      }
    }
    raw.sort((a, b) => b.void_radius - a.void_radius);
    const dedup = [];
    for (const c of raw) {
      const minSep = Math.max(0.25, 0.42 * c.nearest_distance);
      const clash = dedup.some((prev) => {
        const dv = minimumImageVec(st.cell, st.pbc, [
          prev.position[0] - c.position[0],
          prev.position[1] - c.position[1],
          prev.position[2] - c.position[2],
        ]);
        return bridge.norm3(dv) < minSep;
      });
      if (!clash) {
        dedup.push(Object.assign({ rank: dedup.length }, c));
        if (dedup.length >= 8) break;
      }
    }
    return dedup;
  }

  function validateCurrentStructure(st, refSt) {
    const io = getCrystIO();
    if (io && typeof io.validateStructureJS === "function") {
      const r = io.validateStructureJS(st, {
        reference: refSt,
        clashScale: 0.70,
        minSelfImageDistance: 8.0,
      });
      if (r) {
        return {
          isValid: Boolean(r.isGeometricallyValid ?? r.is_geometrically_valid ?? true),
          atomCount: Number(r.atomCount ?? r.atom_count ?? st.symbols.length),
          formula: String(r.formula || structFormula(st)),
          volume: r.volume !== undefined ? r.volume : cellVolume(st.cell),
          minDistance: r.minDistance ?? r.min_distance ?? null,
          clashingPairs: r.clashingPairs || r.clashing_pairs || [],
          duplicatePairs: r.duplicatePairs || r.duplicate_pairs || [],
          wsDiameter: r.wignerSeitzDiameter ?? r.wigner_seitz_diameter ?? wignerSeitzDiam(st.cell, st.pbc),
          periodicImageWarning: Boolean(r.periodicImageWarning ?? r.periodic_image_warning),
          hasPartialOccupancy: Boolean(r.hasPartialOccupancy ?? r.has_partial_occupancy ?? hasUnresolvedDisorderStruct(st)),
          representationMode: String(r.representationMode || r.representation_mode || (st.metadata && st.metadata.representation_mode) || "atomistic"),
          warnings: Array.from(r.warnings || []),
          disclaimer: String(
            r.disclaimer ||
            "Geometric validation checks interatomic distances and lattice sanity only; it does NOT establish DFT thermodynamic stability, electronic convergence, or force relaxation."
          ),
        };
      }
    }
    const n = st.symbols.length;
    let minD = Infinity;
    const clashes = [];
    const dups = [];
    for (let i = 0; i < n; i++) {
      const ri = (elemTable[st.symbols[i]] || { cov: 0.77 }).cov;
      for (let j = i + 1; j < n; j++) {
        const rj = (elemTable[st.symbols[j]] || { cov: 0.77 }).cov;
        const dv = minimumImageVec(st.cell, st.pbc, [
          st.positions[j][0] - st.positions[i][0],
          st.positions[j][1] - st.positions[i][1],
          st.positions[j][2] - st.positions[i][2],
        ]);
        const d = bridge.norm3(dv);
        if (d < minD) minD = d;
        if (d < 1e-3) {
          dups.push([i, j, d]);
          clashes.push([i, j, d]);
        } else if (d < 0.70 * (ri + rj)) {
          clashes.push([i, j, d]);
        }
      }
    }
    const ws = wignerSeitzDiam(st.cell, st.pbc);
    const pbcWarn = ws !== null && ws < 8.0;
    const partial = hasUnresolvedDisorderStruct(st);
    const repMode = String((st.metadata && st.metadata.representation_mode) || "atomistic");
    const warnings = [];
    if (dups.length) warnings.push(`Detected ${dups.length} overlapping site pair(s) (< 1e-3 Å).`);
    if (clashes.length) warnings.push(`Detected ${clashes.length} covalent clash pair(s) (< 0.70 * sum r_cov).`);
    if (pbcWarn) warnings.push(`Wigner-Seitz periodic self-image diameter (${ws.toFixed(2)} Å) is < 8.00 Å.`);
    if (partial) warnings.push("Structure has unresolved partial occupancy / site disorder; realize an explicit supercell before DFT/MD export.");
    if (repMode === "schematic") warnings.push("Structure is in 'schematic' illustration mode, not physical relaxed DFT coordinates.");
    if (st.metadata && st.metadata.polar_surface_warning) warnings.push("Slab carries an out-of-plane Tasker polar dipole warning.");
    for (const w of ((st.metadata && st.metadata.defect_warnings) || [])) warnings.push(String(w));
    return {
      isValid: clashes.length === 0 && dups.length === 0,
      atomCount: n,
      formula: structFormula(st),
      volume: cellVolume(st.cell),
      minDistance: Number.isFinite(minD) ? minD : (ws !== null ? ws : null),
      clashingPairs: clashes,
      duplicatePairs: dups,
      wsDiameter: ws,
      periodicImageWarning: pbcWarn,
      hasPartialOccupancy: partial,
      representationMode: repMode,
      warnings,
      disclaimer:
        "Geometric validation checks interatomic distances, periodic self-image separation, and occupancy completeness only; it does NOT establish thermodynamic stability, electronic convergence, or force relaxation.",
    };
  }

  function assessFidelity(st, fmt, allowDisorder) {
    const io = getCrystIO();
    if (io && typeof io.assessExportFidelityJS === "function") {
      const rep = io.assessExportFidelityJS(st, fmt, { allowDisorder: Boolean(allowDisorder) });
      if (rep) {
        return {
          canExport: rep.canExport !== undefined ? Boolean(rep.canExport) : true,
          blockReason: rep.blockReason || rep.block_reason || "",
          targetFormat: rep.targetFormat || rep.target_format || fmt,
          preservedFields: Array.from(rep.preservedFields || rep.preserved_fields || []),
          droppedFields: Array.from(rep.droppedFields || rep.dropped_fields || []),
          reorderedSites: Boolean(rep.reorderedSites ?? rep.reordered_sites),
          hasUnresolvedDisorder: Boolean(rep.hasUnresolvedDisorder ?? rep.has_unresolved_disorder),
          isSchematic: Boolean(rep.isSchematic ?? (st.metadata && st.metadata.representation_mode === "schematic")),
          warnings: Array.from(rep.warnings || []),
        };
      }
    }
    const f = String(fmt).toLowerCase();
    const isSchem = Boolean(st.metadata && st.metadata.representation_mode === "schematic");
    const hasDis = hasUnresolvedDisorderStruct(st);
    const strictFmt = f === "poscar" || f === "xyz" || f === "extxyz";
    let canExport = true;
    let blockReason = "";
    if (isSchem && strictFmt && !allowDisorder) {
      canExport = false;
      blockReason = "Schematic defect illustrations cannot be exported as physical DFT/MD coordinates unless explicitly overridden.";
    } else if (hasDis && strictFmt && !allowDisorder) {
      canExport = false;
      blockReason = "Structure has unresolved partial occupancies / co-occupied site_species; realize an explicit disordered supercell first (or export CIF / Session JSON).";
    }
    const preserved = ["symbols", "positions"];
    const dropped = [];
    const warnings = [];
    if (st.cell) {
      if (f === "xyz") { dropped.push("cell"); warnings.push("Standard XYZ drops periodic unit-cell vectors (use extXYZ or CIF/POSCAR)."); }
      else preserved.push("cell");
    }
    if (st.selective_dynamics) {
      if (f === "poscar" || f === "extxyz" || f === "session") preserved.push("selective_dynamics");
      else { dropped.push("selective_dynamics"); warnings.push(`${f.toUpperCase()} does not preserve Selective dynamics flags.`); }
    }
    if (hasDis) {
      if (f === "cif" || f === "session") preserved.push("occupancies/site_species");
      else { dropped.push("site_species"); warnings.push(`${f.toUpperCase()} collapses fractional site disorder to majority species.`); }
    }
    if (st.charges) {
      if (f === "extxyz" || f === "session") preserved.push("charges");
      else dropped.push("charges");
    }
    if (st.forces) {
      if (f === "extxyz" || f === "session") preserved.push("forces");
      else dropped.push("forces");
    }
    let reordered = false;
    if (f === "poscar") {
      let blocks = 0;
      for (let i = 1; i < st.symbols.length; i++) {
        if (st.symbols[i] !== st.symbols[i - 1] && st.symbols.slice(0, i).includes(st.symbols[i])) {
          reordered = true;
          blocks++;
        }
      }
      if (reordered && blocks > 0) {
        warnings.push("POSCAR groups atoms by chemical species, permuting atom indices (persistent site_ids recorded in Session JSON).");
      }
    }
    if (dropped.length) {
      warnings.push(`Dropped populated fields in ${f.toUpperCase()}: ${dropped.join(", ")}.`);
    }
    return {
      canExport,
      blockReason,
      targetFormat: f,
      preservedFields: preserved,
      droppedFields: dropped,
      reorderedSites: reordered,
      hasUnresolvedDisorder: hasDis,
      isSchematic: isSchem,
      warnings,
    };
  }

  function exportStructureString(st, fmt, allowDisorder) {
    const f = String(fmt).toLowerCase();
    if (f === "session") return activeSession.toJSON();
    if (f === "python") return buildEditorPythonSnippet(true);
    const fid = assessFidelity(st, f, allowDisorder);
    if (!fid.canExport) throw new Error(fid.blockReason);
    const io = getCrystIO();
    if (io && typeof io.exportStructureTextJS === "function") {
      return io.exportStructureTextJS(st, f, {
        allowDisorder: Boolean(allowDisorder),
        extended: f === "extxyz",
      });
    }
    if (f === "cif") {
      if (io && typeof io.writeCIFJS === "function") return io.writeCIFJS(st);
      const cell = st.cell || [[20, 0, 0], [0, 20, 0], [0, 0, 20]];
      const [a, b, c, al, be, ga] = cellToCellpar(cell);
      const inv = bridge.inv3x3(cell) || [[0.05, 0, 0], [0, 0.05, 0], [0, 0, 0.05]];
      const lines = [
        `data_${(st.name || "structure").replace(/\s+/g, "_")}`,
        `_cell_length_a    ${a.toFixed(6)}`,
        `_cell_length_b    ${b.toFixed(6)}`,
        `_cell_length_c    ${c.toFixed(6)}`,
        `_cell_angle_alpha ${al.toFixed(6)}`,
        `_cell_angle_beta  ${be.toFixed(6)}`,
        `_cell_angle_gamma ${ga.toFixed(6)}`,
        "_space_group_name_H-M_alt 'P 1'",
        "_space_group_IT_number 1",
        "loop_",
        "  _atom_site_label",
        "  _atom_site_type_symbol",
        "  _atom_site_fract_x",
        "  _atom_site_fract_y",
        "  _atom_site_fract_z",
        "  _atom_site_occupancy",
      ];
      let rowIdx = 1;
      st.symbols.forEach((sym, i) => {
        const frac = bridge.matVec3T(inv, st.positions[i]);
        const sp = st.site_species && st.site_species[i];
        const entries = sp && Object.keys(sp).length
          ? Object.entries(sp)
          : [[sym, st.occupancies ? st.occupancies[i] : 1.0]];
        for (const [elSym, occ] of entries) {
          lines.push(
            `  ${elSym}${rowIdx++} ${elSym} ${frac[0].toFixed(8)} ${frac[1].toFixed(8)} ${frac[2].toFixed(8)} ${Number(occ).toFixed(4)}`
          );
        }
      });
      return lines.join("\n") + "\n";
    }
    if (f === "poscar") {
      if (io && typeof io.writePOSCARJS === "function") {
        return io.writePOSCARJS(st, { allowDisorder: Boolean(allowDisorder) });
      }
      const cell = st.cell || [[20, 0, 0], [0, 20, 0], [0, 0, 20]];
      const orderSyms = [];
      st.symbols.forEach((s) => { if (!orderSyms.includes(s)) orderSyms.push(s); });
      const grouped = [];
      const counts = orderSyms.map((sym) => {
        let cnt = 0;
        st.symbols.forEach((s, idx) => {
          if (s === sym) { grouped.push(idx); cnt++; }
        });
        return cnt;
      });
      const lines = [
        st.name || structFormula(st),
        "1.0000000000",
        ...cell.map((r) => `  ${r[0].toFixed(10)} ${r[1].toFixed(10)} ${r[2].toFixed(10)}`),
        `  ${orderSyms.join(" ")}`,
        `  ${counts.join(" ")}`,
      ];
      if (st.selective_dynamics) lines.push("Selective dynamics");
      lines.push("Cartesian");
      for (const idx of grouped) {
        const p = st.positions[idx];
        const sd = st.selective_dynamics
          ? ` ${st.selective_dynamics[idx].map((b) => (b ? "T" : "F")).join(" ")}`
          : "";
        lines.push(`  ${p[0].toFixed(10)} ${p[1].toFixed(10)} ${p[2].toFixed(10)}${sd}`);
      }
      return lines.join("\n") + "\n";
    }
    if (io && typeof io.writeXYZJS === "function") {
      return io.writeXYZJS(st, { extended: f === "extxyz" });
    }
    const ext = f === "extxyz";
    let header = st.name || structFormula(st);
    if (ext) {
      const parts = [];
      if (st.cell) {
        const flat = [...st.cell[0], ...st.cell[1], ...st.cell[2]].map((v) => v.toFixed(8)).join(" ");
        parts.push(`Lattice="${flat}"`);
      }
      parts.push(`pbc="${(st.pbc || [false, false, false]).map((b) => (b ? "T" : "F")).join(" ")}"`);
      let propSpec = "Properties=species:S:1:pos:R:3:site_id:I:1";
      if (st.selective_dynamics) propSpec += ":move_mask:I:3";
      parts.push(propSpec);
      header = parts.join(" ");
    }
    const lines = [String(st.symbols.length), header];
    st.symbols.forEach((sym, i) => {
      const p = st.positions[i];
      let row = `${sym} ${p[0].toFixed(10)} ${p[1].toFixed(10)} ${p[2].toFixed(10)}`;
      if (ext) {
        row += ` ${st.site_ids[i]}`;
        if (st.selective_dynamics) {
          row += ` ${st.selective_dynamics[i].map((b) => (b ? 1 : 0)).join(" ")}`;
        }
      }
      lines.push(row);
    });
    return lines.join("\n") + "\n";
  }

  function parseCubeTextJS(name, text) {
    const lines = text.replace(/\r/g, "").split("\n").filter((l) => l.trim().length > 0);
    if (lines.length < 7) throw new Error("Invalid Gaussian CUBE file.");
    const hdr2 = lines[2].trim().split(/\s+/);
    const rawN = parseInt(hdr2[0], 10);
    const nAtoms = Math.abs(rawN);
    let unitScale = rawN < 0 ? BOHR_TO_ANGSTROM : BOHR_TO_ANGSTROM;
    const axRows = [3, 4, 5].map((i) => lines[i].trim().split(/\s+/));
    const nVox = axRows.map((r) => parseInt(r[0], 10));
    if (nVox.every((n) => n < 0)) unitScale = 1.0;
    const shape = nVox.map((n) => Math.abs(n));
    const origin = [1, 2, 3].map((k) => parseFloat(hdr2[k]) * unitScale);
    const vvecs = axRows.map((r) => [
      parseFloat(r[1]) * unitScale,
      parseFloat(r[2]) * unitScale,
      parseFloat(r[3]) * unitScale,
    ]);
    const syms = [], pos = [];
    for (let a = 0; a < nAtoms; a++) {
      const parts = lines[6 + a].trim().split(/\s+/);
      const z = parseInt(parts[0], 10);
      const rec = ptableList.find((e) => e.z === z);
      syms.push(rec ? rec.symbol : "C");
      pos.push([
        parseFloat(parts[2]) * unitScale,
        parseFloat(parts[3]) * unitScale,
        parseFloat(parts[4]) * unitScale,
      ]);
    }
    const startLine = 6 + nAtoms + (rawN < 0 ? 1 : 0);
    const nTot = shape[0] * shape[1] * shape[2];
    const data = [];
    for (let li = startLine; li < lines.length && data.length < nTot; li++) {
      const toks = lines[li].trim().split(/\s+/);
      for (let ti = 0; ti < toks.length && data.length < nTot; ti++) {
        const v = parseFloat(toks[ti]);
        if (Number.isFinite(v)) data.push(v);
      }
    }
    let maxAbs = 1e-6;
    let minVal = 0;
    for (const v of data) {
      if (Math.abs(v) > maxAbs) maxAbs = Math.abs(v);
      if (v < minVal) minVal = v;
    }
    const level = 0.35 * maxAbs;
    const symIso = minVal < -0.05 * maxAbs;
    const gridObj = { origin, voxel_vectors: vvecs, shape, data };
    const isosurfaces = [];
    if (data.length === nTot && typeof bridge.extractIsoMeshJS === "function") {
      const mPos = bridge.extractIsoMeshJS(gridObj, level, "#0072B2", 1);
      if (mPos.faces.length) isosurfaces.push(mPos);
      if (symIso) {
        const mNeg = bridge.extractIsoMeshJS(gridObj, -level, "#D55E00", -1);
        if (mNeg.faces.length) isosurfaces.push(mNeg);
      }
    }
    return {
      name,
      source_sample: name,
      symbols: syms,
      positions: pos,
      cell: null,
      pbc: [false, false, false],
      show_cell: false,
      boundary_atoms: false,
      bonds: [],
      isosurfaces,
      iso_grid: data.length === nTot ? gridObj : null,
      iso_level: Number(level.toFixed(5)),
      iso_max: Number(maxAbs.toFixed(5)),
      iso_symmetric: symIso,
      iso_shade: "crosshatch",
    };
  }

  // Editor State
  const uiState = {
    mode: "explore", // "explore" | "edit"
    activeTab: "sites", // "sites" | "cell" | "defects" | "export"
    multiSelect: false,
    selectedSiteIds: [],
    ghostHighlight: null,
    cellScaleMode: "fractional", // "fractional" | "cartesian"
    defectRepMode: "atomistic", // "atomistic" | "schematic"
    addAtomSymbol: "C",
    subDopantSymbol: "Ge",
    alloyDopantSymbol: "Al",
    defectElementSymbol: "C",
    interstitialCandidates: [],
    selectedInterstitialRank: 0,
    slabTerminations: [],
    exportFormat: "cif",
    allowDisorderExport: false,
    relaxCalc: "emt",
    relaxOpt: "BFGS",
    relaxFmax: 0.05,
    relaxSteps: 200,
    relaxCell: false,
    relaxFreezeSelected: true,
    appendRelaxToSnippet: false,
    ptableOpen: false,
    ptableQuery: "",
    ptableCat: "all",
    ptableLayout: (typeof window !== "undefined" && window.innerWidth <= 520) ? "cards" : "table",
    ptableCallback: null,
    ptableCurrentSym: "C",
    ptableTriggerEl: null,
  };

  let activeSession = createSessionForStruct(bridge.getBaseData());
  let lastValidationReport = validateCurrentStructure(sessionCurrent(activeSession), sessionPristine(activeSession));
  let lastDopingReport = null;
  let lastDisorderReport = null;
  let lastFidelityReport = assessFidelity(sessionCurrent(activeSession), uiState.exportFormat, false);

  function buildRelaxationSnippetText() {
    const mod = getEditorSessionMod();
    const cur = sessionCurrent(activeSession);
    const fixedIds = uiState.relaxFreezeSelected && uiState.selectedSiteIds.length
      ? uiState.selectedSiteIds.slice()
      : [];
    if (mod && typeof mod.buildRelaxationPythonSnippetJS === "function") {
      return mod.buildRelaxationPythonSnippetJS({
        calculator: uiState.relaxCalc,
        optimizer: uiState.relaxOpt,
        fmax: uiState.relaxFmax,
        steps: uiState.relaxSteps,
        relax_cell: uiState.relaxCell,
        fix_site_ids: fixedIds,
      });
    }
    const calcLines = uiState.relaxCalc === "mace"
      ? ["from mace.calculators import mace_mp", 'calc = mace_mp(model="medium", device="cpu")']
      : uiState.relaxCalc === "chgnet"
      ? ["from chgnet.model import CHGNetCalculator", "calc = CHGNetCalculator()"]
      : uiState.relaxCalc === "sevennet"
      ? ["from sevenn.sevennet_calculator import SevenNetCalculator", "calc = SevenNetCalculator()"]
      : ["from ase.calculators.emt import EMT", "calc = EMT()"];
    const args = [
      "atoms",
      "calculator=calc",
      `optimizer=${JSON.stringify(uiState.relaxOpt)}`,
      `fmax=${Number(uiState.relaxFmax).toFixed(3)}`,
      `steps=${Math.max(1, Math.round(uiState.relaxSteps))}`,
    ];
    if (fixedIds.length) args.push(`fix_site_ids=[${fixedIds.join(", ")}]`);
    if (uiState.relaxCell && cur.cell) args.push("relax_cell=True");
    return [
      "# Browser structure edits are unrelaxed geometric constructions.",
      "# Opt-in relaxation via ASE / MLIP calculator (pip install 'xkcd-matchem[ase]'):",
      ...calcLines,
      "relaxed_atoms, relax_report = xm.relax_structure(",
      ...args.map((a) => `    ${a},`),
      ")",
    ].join("\n");
  }

  function buildEditorPythonSnippet(forceSessionEmit) {
    const hist = sessionHistory(activeSession);
    if (!forceSessionEmit && hist.length === 0 && !uiState.appendRelaxToSnippet) {
      return null;
    }
    const smp = bridge.getCurrentSample() || {};
    const st = bridge.getState();
    const srcExpr = smp.source_sample ? `xm.load(${JSON.stringify(smp.source_sample)})` : null;
    let code = "";
    if (typeof activeSession.toPythonCode === "function") {
      code = activeSession.toPythonCode({ source_expr: srcExpr, sourceExpr: srcExpr });
    } else if (typeof activeSession.toPythonCodeJS === "function") {
      code = activeSession.toPythonCodeJS({ source_expr: srcExpr, sourceExpr: srcExpr });
    } else {
      const mod = getEditorSessionMod();
      if (mod && typeof mod.toPythonCodeJS === "function") {
        code = mod.toPythonCodeJS(activeSession, { source_expr: srcExpr, sourceExpr: srcExpr });
      }
    }
    if (!code) {
      const pris = sessionPristine(activeSession);
      const lines = ["import xkcd_matchem as xm", ""];
      if (srcExpr) {
        lines.push(`session = xm.StructureSession(${srcExpr})`);
      } else {
        lines.push("pristine = xm.AtomsData(");
        lines.push(`    symbols=${JSON.stringify(pris.symbols)},`);
        lines.push("    positions=[");
        for (const p of pris.positions) {
          lines.push(`        [${p[0]}, ${p[1]}, ${p[2]}],`);
        }
        lines.push("    ],");
        if (pris.cell) {
          lines.push("    cell=[");
          for (const r of pris.cell) lines.push(`        [${r[0]}, ${r[1]}, ${r[2]}],`);
          lines.push("    ],");
        }
        const pbcLit = `(${pris.pbc.map((b) => (b ? "True" : "False")).join(", ")})`;
        lines.push(`    pbc=${pbcLit},`);
        lines.push(")");
        lines.push("session = xm.StructureSession(pristine)");
      }
      for (const item of hist) {
        lines.push("session.apply_operation(");
        lines.push("    xm.EditOperation(");
        lines.push(`        op=${JSON.stringify(item.op)},`);
        lines.push(`        params=${JSON.stringify(item.params)
          .replace(/\btrue\b/g, "True")
          .replace(/\bfalse\b/g, "False")
          .replace(/\bnull\b/g, "None")},`);
        lines.push("    )");
        lines.push(")");
      }
      lines.push("atoms = session.current_atoms");
      code = lines.join("\n") + "\n";
    }

    const cur = sessionCurrent(activeSession);
    const plotFn = cur.cell
      ? (cur.pbc && cur.pbc[0] && cur.pbc[1] && !cur.pbc[2] ? "xm.plot_slab" : "xm.plot_crystal")
      : "xm.plot_molecule";
    const tail = [];
    if (!code.includes("xm.Camera(")) {
      if (uiState.appendRelaxToSnippet) {
        tail.push("", buildRelaxationSnippetText(), "atoms = relaxed_atoms");
      }
      tail.push(
        "",
        "cam = xm.Camera(",
        `    azimuth=${st.azimuth.toFixed(1)},`,
        `    elevation=${st.elevation.toFixed(1)},`,
        `    roll=${st.roll.toFixed(1)},`,
        `    perspective=${st.perspective.toFixed(2)},`,
        `    zoom=${st.zoom.toFixed(2)},`,
        ")",
        plotFn === "xm.plot_slab"
          ? `ax = xm.plot_slab(atoms, preset=${JSON.stringify(st.preset)})`
          : `ax = ${plotFn}(atoms, style=${JSON.stringify(st.style)}, camera=cam)`
      );
    } else if (uiState.appendRelaxToSnippet) {
      tail.push("", buildRelaxationSnippetText());
    }
    return code.trimEnd() + (tail.length ? "\n" + tail.join("\n") : "") + "\n";
  }

  bridge.setPythonSnippetProvider(() => buildEditorPythonSnippet(false));

  bridge.setUploadInterceptor((name, text) => {
    const low = String(name || "").toLowerCase();
    if (low.endsWith(".cube")) {
      return parseCubeTextJS(name, text);
    }
    if (low.endsWith(".json")) {
      const sess = restoreSessionFromJSON(text);
      const cur = normalizeEditableStruct(sessionCurrent(sess));
      cur.name = name.replace(/\.session\.json$|\.json$/i, "") || "restored_session";
      setTimeout(() => {
        activeSession = sess;
        syncAfterSessionMutation({ resetViewSupercell: true, announce: `Restored session ${name}` });
      }, 0);
      return cur;
    }
    return null;
  });

  // Geometric measurement calculator (2 -> distance, 3 -> angle, 4 -> dihedral)
  function computeSelectionMeasurement(st, siteIds) {
    if (!siteIds || siteIds.length < 2) return null;
    const pts = [];
    for (let k = 0; k < Math.min(4, siteIds.length); k++) {
      const idx = st.site_ids.findIndex((x) => Number(x) === Number(siteIds[k]));
      if (idx < 0) return null;
      pts.push({ sid: siteIds[k], idx, sym: st.symbols[idx], pos: st.positions[idx] });
    }
    if (pts.length === 2) {
      const dr = [
        pts[1].pos[0] - pts[0].pos[0],
        pts[1].pos[1] - pts[0].pos[1],
        pts[1].pos[2] - pts[0].pos[2],
      ];
      const dCart = bridge.norm3(dr);
      const dMic = bridge.norm3(minimumImageVec(st.cell, st.pbc, dr));
      const label = st.cell && Math.abs(dMic - dCart) > 1e-4
        ? `d(${pts[0].sym}#${pts[0].sid}–${pts[1].sym}#${pts[1].sid}) = ${dMic.toFixed(3)} Å (MIC; direct ${dCart.toFixed(3)} Å)`
        : `d(${pts[0].sym}#${pts[0].sid}–${pts[1].sym}#${pts[1].sid}) = ${dMic.toFixed(3)} Å`;
      return { kind: "distance", pts, value: dMic, direct: dCart, label, shortLabel: `${dMic.toFixed(3)} Å` };
    }
    if (pts.length === 3) {
      const v1 = minimumImageVec(st.cell, st.pbc, [
        pts[0].pos[0] - pts[1].pos[0],
        pts[0].pos[1] - pts[1].pos[1],
        pts[0].pos[2] - pts[1].pos[2],
      ]);
      const v2 = minimumImageVec(st.cell, st.pbc, [
        pts[2].pos[0] - pts[1].pos[0],
        pts[2].pos[1] - pts[1].pos[1],
        pts[2].pos[2] - pts[1].pos[2],
      ]);
      const n1 = bridge.norm3(v1) || 1e-12;
      const n2 = bridge.norm3(v2) || 1e-12;
      const cosT = Math.max(-1, Math.min(1, bridge.dot3(v1, v2) / (n1 * n2)));
      const deg = Math.acos(cosT) * RAD2DEG;
      return {
        kind: "angle",
        pts,
        value: deg,
        label: `∠(${pts[0].sym}#${pts[0].sid}–${pts[1].sym}#${pts[1].sid}–${pts[2].sym}#${pts[2].sid}) = ${deg.toFixed(2)}°`,
        shortLabel: `${deg.toFixed(2)}°`,
      };
    }
    const b1 = minimumImageVec(st.cell, st.pbc, [pts[1].pos[0] - pts[0].pos[0], pts[1].pos[1] - pts[0].pos[1], pts[1].pos[2] - pts[0].pos[2]]);
    const b2 = minimumImageVec(st.cell, st.pbc, [pts[2].pos[0] - pts[1].pos[0], pts[2].pos[1] - pts[1].pos[1], pts[2].pos[2] - pts[1].pos[2]]);
    const b3 = minimumImageVec(st.cell, st.pbc, [pts[3].pos[0] - pts[2].pos[0], pts[3].pos[1] - pts[2].pos[1], pts[3].pos[2] - pts[2].pos[2]]);
    const n1 = bridge.cross3(b1, b2);
    const n2 = bridge.cross3(b2, b3);
    const b2Len = bridge.norm3(b2) || 1e-12;
    const b2Hat = [b2[0] / b2Len, b2[1] / b2Len, b2[2] / b2Len];
    const m1 = bridge.cross3(n1, b2Hat);
    const x = bridge.dot3(n1, n2);
    const y = bridge.dot3(m1, n2);
    const phi = Math.atan2(y, x) * RAD2DEG;
    return {
      kind: "dihedral",
      pts,
      value: phi,
      label: `φ(#${pts[0].sid}–#${pts[1].sid}–#${pts[2].sid}–#${pts[3].sid}) = ${phi.toFixed(2)}°`,
      shortLabel: `φ = ${phi.toFixed(2)}°`,
    };
  }

  function drawHaloPillCanvas(ctx, x, y, text, dark) {
    ctx.save();
    ctx.font = 'bold 13px "Patrick Hand", system-ui, sans-serif';
    const padX = 8;
    const m = ctx.measureText ? ctx.measureText(text) : null;
    const tw = (m && m.width) ? m.width : text.length * 7.2;
    const w = tw + padX * 2;
    const h = 22;
    const rx = x - w * 0.5;
    const ry = y - h * 0.5;
    ctx.fillStyle = dark ? "rgba(15, 23, 42, 0.92)" : "rgba(255, 255, 255, 0.94)";
    ctx.strokeStyle = dark ? "#93C5FD" : "#1E3A8A";
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    ctx.rect(rx, ry, w, h);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = dark ? "#F8FAFC" : "#111827";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(text, x, y + 0.5);
    ctx.restore();
  }

  // Canvas Overlay Hook: Selection Rings, Periodic Ghost Halo, Split View Diffs & Measurement HUD
  bridge.onAfterPaneRender((info) => {
    const { ctx, paneRole, nAtoms, vpW, screenX, screenY, atomRadBuf, pxPerA, siteMeta, dark, ink } = info;
    if (paneRole === "pristine") {
      drawHaloPillCanvas(ctx, Math.min(vpW - 56, 56), 18, "PRISTINE", dark);
      return;
    }
    if (paneRole === "modified") {
      drawHaloPillCanvas(ctx, Math.min(vpW - 58, 58), 18, "MODIFIED", dark);
      const diff = activeSession.diffSummary ? activeSession.diffSummary() : null;
      if (diff) {
        const modSet = new Set([
          ...(diff.modifiedSiteIds || diff.modified_site_ids || []),
          ...(diff.addedSiteIds || diff.added_site_ids || []),
        ].map(Number));
        for (let k = 0; k < nAtoms; k++) {
          const m = siteMeta[k];
          if (!m || m.isBoundaryGhost || !modSet.has(Number(m.canonicalSiteId))) continue;
          const r = Math.max(4, atomRadBuf[k] * pxPerA) + 4.5;
          ctx.save();
          ctx.beginPath();
          ctx.arc(screenX[k], screenY[k], r, 0, Math.PI * 2);
          ctx.strokeStyle = dark ? "#34D399" : "#059669";
          ctx.lineWidth = 2.2;
          ctx.stroke();
          ctx.restore();
        }
      }
    }

    const selOrder = new Map();
    uiState.selectedSiteIds.forEach((sid, idx) => selOrder.set(Number(sid), idx + 1));
    const canonScreenBySid = new Map();

    for (let k = 0; k < nAtoms; k++) {
      const m = siteMeta[k];
      if (!m) continue;
      const isCanonTile = !m.isBoundaryGhost && m.supercellIJK[0] === 0 && m.supercellIJK[1] === 0 && m.supercellIJK[2] === 0;
      if (isCanonTile && !canonScreenBySid.has(Number(m.canonicalSiteId))) {
        canonScreenBySid.set(Number(m.canonicalSiteId), { k, x: screenX[k], y: screenY[k], r: Math.max(3, atomRadBuf[k] * pxPerA) });
      }
    }

    // Draw canonical selection rings
    if (selOrder.size > 0) {
      for (const [sid, ord] of selOrder.entries()) {
        const pt = canonScreenBySid.get(sid);
        if (!pt) continue;
        ctx.save();
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, pt.r + 5.5, 0, Math.PI * 2);
        ctx.strokeStyle = dark ? "#0F172A" : "#FFFFFF";
        ctx.lineWidth = 4.2;
        ctx.stroke();
        ctx.strokeStyle = dark ? "#60A5FA" : "#1D4ED8";
        ctx.lineWidth = 2.4;
        ctx.stroke();
        if (selOrder.size >= 2 && ord <= 4) {
          const bx = pt.x + (pt.r + 7) * 0.72;
          const by = pt.y - (pt.r + 7) * 0.72;
          ctx.beginPath();
          ctx.arc(bx, by, 8.5, 0, Math.PI * 2);
          ctx.fillStyle = dark ? "#2563EB" : "#1D4ED8";
          ctx.fill();
          ctx.strokeStyle = "#FFFFFF";
          ctx.lineWidth = 1.3;
          ctx.stroke();
          ctx.fillStyle = "#FFFFFF";
          ctx.font = 'bold 11px system-ui, sans-serif';
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(String(ord), bx, by + 0.5);
        }
        ctx.restore();
      }
    }

    // Draw periodic ghost -> canonical resolution highlight
    const gh = uiState.ghostHighlight;
    if (gh && gh.renderIndex < nAtoms) {
      const gk = gh.renderIndex;
      const gm = siteMeta[gk];
      const canon = canonScreenBySid.get(Number(gh.canonicalSiteId));
      if (gm && Number(gm.canonicalSiteId) === Number(gh.canonicalSiteId)) {
        const gr = Math.max(3.5, atomRadBuf[gk] * pxPerA) + 6.0;
        ctx.save();
        ctx.beginPath();
        ctx.setLineDash([5, 3]);
        ctx.arc(screenX[gk], screenY[gk], gr, 0, Math.PI * 2);
        ctx.strokeStyle = ink;
        ctx.lineWidth = 3.4;
        ctx.stroke();
        ctx.strokeStyle = "#D97706";
        ctx.lineWidth = 2.2;
        ctx.stroke();
        if (canon && Math.hypot(canon.x - screenX[gk], canon.y - screenY[gk]) > 6) {
          ctx.beginPath();
          ctx.setLineDash([4, 4]);
          ctx.moveTo(screenX[gk], screenY[gk]);
          ctx.lineTo(canon.x, canon.y);
          ctx.strokeStyle = dark ? "#FBBF24" : "#B45309";
          ctx.lineWidth = 1.6;
          ctx.stroke();
        }
        ctx.restore();
      }
    }

    // Draw live geometric measurement callout (2 -> d_ij, 3 -> angle, 4 -> dihedral)
    const meas = computeSelectionMeasurement(sessionCurrent(activeSession), uiState.selectedSiteIds);
    if (meas) {
      const scPts = meas.pts.map((p) => canonScreenBySid.get(Number(p.sid))).filter(Boolean);
      if (scPts.length === meas.pts.length) {
        ctx.save();
        ctx.beginPath();
        ctx.setLineDash([5, 4]);
        ctx.moveTo(scPts[0].x, scPts[0].y);
        for (let i = 1; i < scPts.length; i++) ctx.lineTo(scPts[i].x, scPts[i].y);
        ctx.strokeStyle = ink;
        ctx.lineWidth = 1.6;
        ctx.stroke();
        ctx.restore();
        if (scPts.length === 2) {
          drawHaloPillCanvas(
            ctx,
            0.5 * (scPts[0].x + scPts[1].x),
            0.5 * (scPts[0].y + scPts[1].y) - 14,
            meas.shortLabel,
            dark
          );
        } else if (scPts.length === 3) {
          drawHaloPillCanvas(ctx, scPts[1].x, scPts[1].y - 20, meas.shortLabel, dark);
        } else if (scPts.length === 4) {
          drawHaloPillCanvas(
            ctx,
            0.5 * (scPts[1].x + scPts[2].x),
            0.5 * (scPts[1].y + scPts[2].y) - 18,
            meas.shortLabel,
            dark
          );
        }
      }
    }
  });

  if (typeof bridge.onExportSVGOverlay === "function") {
    bridge.onExportSVGOverlay((svgInfo) => {
      const { scene, proj, sc, pxPerA, w, dark, ink, escXml, splitDiffState, visualRadius } = svgInfo;
      const out = [];
      const canonMap = new Map();
      for (let k = 0; k < scene.symbols.length; k++) {
        const m = scene.siteMeta && scene.siteMeta[k];
        if (!m) continue;
        const isCanon = !m.isBoundaryGhost && m.supercellIJK[0] === 0 && m.supercellIJK[1] === 0 && m.supercellIJK[2] === 0;
        if (isCanon && !canonMap.has(Number(m.canonicalSiteId))) {
          const p2 = sc(proj[k]);
          canonMap.set(Number(m.canonicalSiteId), {
            x: p2[0],
            y: p2[1],
            r: Math.max(3, visualRadius(scene.symbols[k]) * pxPerA),
          });
        }
      }
      const ringCol = dark ? "#60A5FA" : "#1D4ED8";
      const haloBg = dark ? "#0F172A" : "#FFFFFF";
      for (const sid of uiState.selectedSiteIds) {
        const pt = canonMap.get(Number(sid));
        if (!pt) continue;
        out.push(`<circle cx="${pt.x.toFixed(1)}" cy="${pt.y.toFixed(1)}" r="${(pt.r + 5.5).toFixed(1)}" fill="none" stroke="${haloBg}" stroke-width="4.2"/>`);
        out.push(`<circle cx="${pt.x.toFixed(1)}" cy="${pt.y.toFixed(1)}" r="${(pt.r + 5.5).toFixed(1)}" fill="none" stroke="${ringCol}" stroke-width="2.4"/>`);
      }
      const svgPill = (px, py, txt) => {
        const pw = Math.max(52, txt.length * 7.6 + 16);
        const ph = 22;
        const rx = px - pw * 0.5, ry = py - ph * 0.5;
        const fg = dark ? "#F8FAFC" : "#111827";
        return (
          `<rect x="${rx.toFixed(1)}" y="${ry.toFixed(1)}" width="${pw.toFixed(1)}" height="${ph}" rx="5" fill="${haloBg}" fill-opacity="0.95" stroke="${ringCol}" stroke-width="1.3"/>` +
          `<text x="${px.toFixed(1)}" y="${(py + 0.5).toFixed(1)}" fill="${fg}" font-family="Patrick Hand, sans-serif" font-size="13" font-weight="bold" text-anchor="middle" dominant-baseline="central">${escXml(txt)}</text>`
        );
      };
      const meas = computeSelectionMeasurement(sessionCurrent(activeSession), uiState.selectedSiteIds);
      if (meas) {
        const pts = meas.pts.map((p) => canonMap.get(Number(p.sid))).filter(Boolean);
        if (pts.length === meas.pts.length) {
          const polyStr = pts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
          out.push(`<polyline fill="none" points="${polyStr}" stroke="${ink}" stroke-width="1.6" stroke-dasharray="5,4"/>`);
          const mx = pts.length === 3 ? pts[1].x : 0.5 * (pts[0].x + pts[pts.length - 1].x);
          const my = (pts.length === 3 ? pts[1].y : 0.5 * (pts[0].y + pts[pts.length - 1].y)) - 18;
          out.push(svgPill(mx, my, meas.shortLabel));
        }
      }
      if (splitDiffState && splitDiffState.enabled && splitDiffState.diffLabel) {
        out.push(svgPill(w * 0.5, 20, splitDiffState.diffLabel));
      }
      return out.join("\n");
    });
  }

  // Hit-testing & Selection actions
  function handleAtomHit(hit, additive) {
    if (!hit) {
      if (!additive) {
        uiState.selectedSiteIds = [];
        uiState.ghostHighlight = null;
        refreshInspectorAndOverlays();
      }
      return;
    }
    const meta = hit.siteMeta;
    const canonId = Number(meta.canonicalSiteId);
    const isPeriodicImg = Boolean(
      meta.isBoundaryGhost ||
      (meta.supercellIJK && (meta.supercellIJK[0] || meta.supercellIJK[1] || meta.supercellIJK[2]))
    );
    if (isPeriodicImg) {
      uiState.ghostHighlight = {
        renderIndex: hit.renderIndex,
        canonicalSiteId: canonId,
        isBoundaryGhost: Boolean(meta.isBoundaryGhost),
        supercellIJK: meta.supercellIJK ? meta.supercellIJK.slice() : [0, 0, 0],
      };
      announceStatus(`Resolved periodic image -> canonical site #${canonId} (${hit.symbol})`);
    } else {
      uiState.ghostHighlight = null;
      announceStatus(`Selected site #${canonId} (${hit.symbol})`);
    }

    if (additive) {
      const idx = uiState.selectedSiteIds.indexOf(canonId);
      if (idx >= 0) uiState.selectedSiteIds.splice(idx, 1);
      else uiState.selectedSiteIds.push(canonId);
    } else {
      uiState.selectedSiteIds = [canonId];
    }
    refreshInspectorAndOverlays();
  }

  bridge.onCanvasClick((ev) => {
    const hit = bridge.hitTestProjectedSphere(ev.canvasX, ev.canvasY);
    handleAtomHit(hit, Boolean(ev.shiftKey || uiState.multiSelect));
  });

  bridge.onBoxSelect((box, ev) => {
    const proj = bridge.getProjection();
    if (!proj || !proj.nAtoms) return;
    const x0 = Math.min(box.x0, box.x1);
    const x1 = Math.max(box.x0, box.x1);
    const y0 = Math.min(box.y0, box.y1);
    const y1 = Math.max(box.y0, box.y1);
    const next = (ev && ev.shiftKey) || uiState.multiSelect ? uiState.selectedSiteIds.slice() : [];
    const seen = new Set(next);
    for (let k = 0; k < proj.nAtoms; k++) {
      if (proj.screenX[k] >= x0 && proj.screenX[k] <= x1 && proj.screenY[k] >= y0 && proj.screenY[k] <= y1) {
        const sid = Number(proj.siteMeta[k].canonicalSiteId);
        if (!seen.has(sid)) {
          seen.add(sid);
          next.push(sid);
        }
      }
    }
    uiState.selectedSiteIds = next;
    uiState.ghostHighlight = null;
    announceStatus(`Box-selected ${next.length} canonical site(s)`);
    refreshInspectorAndOverlays();
  });

  bridge.onSampleChange((_smp, newBase) => {
    activeSession = createSessionForStruct(newBase);
    uiState.selectedSiteIds = [];
    uiState.ghostHighlight = null;
    uiState.interstitialCandidates = [];
    uiState.slabTerminations = [];
    lastDopingReport = null;
    lastDisorderReport = null;
    syncSplitDiffBridge();
    recomputeReportsAndRefreshUI();
  });

  function cycleSiteSelection(step) {
    const cur = sessionCurrent(activeSession);
    if (!cur.site_ids.length) return;
    const curId = uiState.selectedSiteIds.length ? uiState.selectedSiteIds[uiState.selectedSiteIds.length - 1] : -1;
    const idx = cur.site_ids.indexOf(curId);
    const nextIdx = idx < 0
      ? (step >= 0 ? 0 : cur.site_ids.length - 1)
      : ((idx + step) % cur.site_ids.length + cur.site_ids.length) % cur.site_ids.length;
    const nextSid = cur.site_ids[nextIdx];
    uiState.selectedSiteIds = [nextSid];
    uiState.ghostHighlight = null;
    announceStatus(`Selected site #${nextSid} (${cur.symbols[nextIdx]}) [${nextIdx + 1}/${cur.site_ids.length}]`);
    refreshInspectorAndOverlays();
  }

  function syncSplitDiffBridge() {
    const shell = document.getElementById("xm-shell");
    const splitOn = bridge.getSplitDiffState().enabled;
    if (shell) {
      shell.classList.toggle("xm-split-active", Boolean(splitOn));
      shell.classList.toggle("xm-has-edits", sessionHistory(activeSession).length > 0);
    }
    const diff = activeSession.diffSummary ? activeSession.diffSummary() : null;
    const badge = document.getElementById("xm-split-diff-badge");
    if (splitOn && diff) {
      const pF = diff.pristineFormula || diff.pristine_formula || "";
      const cF = diff.currentFormula || diff.current_formula || "";
      const dN = diff.deltaAtomCount ?? diff.delta_atom_count ?? 0;
      const dV = diff.deltaVolume ?? diff.delta_volume ?? 0;
      const signN = dN > 0 ? `+${dN}` : String(dN);
      const signV = dV >= 0 ? `+${dV.toFixed(1)}` : dV.toFixed(1);
      const txt = `${pF} → ${cF} | ΔN=${signN} | ΔV=${signV} Å³`;
      if (badge) {
        badge.textContent = txt;
        badge.style.display = "block";
      }
      bridge.setSplitDiffState({
        enabled: true,
        pristineStruct: sessionPristine(activeSession),
        modifiedSiteIds: diff.modifiedSiteIds || diff.modified_site_ids || [],
        addedSiteIds: diff.addedSiteIds || diff.added_site_ids || [],
        diffLabel: txt,
      });
    } else {
      if (badge) badge.style.display = "none";
      if (splitOn) {
        bridge.setSplitDiffState({
          enabled: true,
          pristineStruct: sessionPristine(activeSession),
        });
      }
    }
  }

  function syncAfterSessionMutation(opts) {
    const options = opts || {};
    const cur = normalizeEditableStruct(sessionCurrent(activeSession));
    const validSet = new Set(cur.site_ids.map(Number));
    uiState.selectedSiteIds = uiState.selectedSiteIds.filter((id) => validSet.has(Number(id)));
    uiState.ghostHighlight = null;
    bridge.updateEditedStructure(cur, {
      resetViewSupercell: Boolean(options.resetViewSupercell),
      clearIsosurfaces: true,
    });
    syncSplitDiffBridge();
    recomputeReportsAndRefreshUI();
    bridge.refreshPythonSnippet();
    if (options.announce) announceStatus(options.announce);
  }

  function runSessionOp(opName, params, opts) {
    try {
      const res = activeSession.apply(opName, params || {});
      const rep = (res && res.report)
        ? res.report
        : (activeSession.lastReport || activeSession.last_report || null);
      if (opName === "dope_sublattice" && rep) lastDopingReport = rep;
      if (opName === "realize_disordered_supercell" && rep) lastDisorderReport = rep;
      syncAfterSessionMutation(Object.assign({
        announce: (opts && opts.announce) || `Applied ${opName}`,
      }, opts));
      return true;
    } catch (err) {
      announceStatus(`Error: ${err && err.message ? err.message : String(err)}`);
      return false;
    }
  }

  function recomputeReportsAndRefreshUI() {
    const cur = sessionCurrent(activeSession);
    const pris = sessionPristine(activeSession);
    lastValidationReport = validateCurrentStructure(cur, pris);
    lastFidelityReport = assessFidelity(cur, uiState.exportFormat, uiState.allowDisorderExport);
    syncToolbarState();
    syncStageModeBadges();
    renderActiveEditorTab();
    bridge.requestRender();
  }

  function refreshInspectorAndOverlays() {
    syncToolbarState();
    if (uiState.mode === "edit" && (uiState.activeTab === "sites" || uiState.activeTab === "defects" || uiState.activeTab === "export")) {
      renderActiveEditorTab();
    }
    bridge.requestRender();
  }

  function syncStageModeBadges() {
    const repEl = document.getElementById("xm-rep-mode-badge");
    if (!repEl) return;
    const cur = sessionCurrent(activeSession);
    const mode = (cur.metadata && cur.metadata.representation_mode) || "atomistic";
    if (mode === "schematic") {
      repEl.textContent = "Schematic Illustration (Non-DFT)";
      repEl.style.display = "block";
    } else if (hasUnresolvedDisorderStruct(cur)) {
      repEl.textContent = "Disordered Partial Occupancy";
      repEl.style.display = "block";
    } else {
      repEl.style.display = "none";
    }
  }

  function syncToolbarState() {
    const canU = sessionCanUndo(activeSession);
    const canR = sessionCanRedo(activeSession);
    const hasEdits = sessionHistory(activeSession).length > 0;
    const undoBtn = document.getElementById("xm-btn-undo");
    const redoBtn = document.getElementById("xm-btn-redo");
    const rstBtn = document.getElementById("xm-btn-reset-pristine");
    const splitBtn = document.getElementById("xm-btn-split-diff");
    const multiBtn = document.getElementById("xm-btn-multiselect");
    const boxBtn = document.getElementById("xm-btn-box-select");
    const clearBtn = document.getElementById("xm-btn-clear-sel");

    if (undoBtn) undoBtn.disabled = !canU;
    if (redoBtn) redoBtn.disabled = !canR;
    if (rstBtn) rstBtn.disabled = !hasEdits;
    if (clearBtn) clearBtn.disabled = uiState.selectedSiteIds.length === 0;
    if (splitBtn) {
      const on = bridge.getSplitDiffState().enabled;
      splitBtn.classList.toggle("active", on);
      splitBtn.setAttribute("aria-pressed", on ? "true" : "false");
    }
    if (multiBtn) {
      multiBtn.classList.toggle("active", uiState.multiSelect);
      multiBtn.setAttribute("aria-pressed", uiState.multiSelect ? "true" : "false");
    }
    if (boxBtn) {
      const on = bridge.getBoxSelectMode();
      boxBtn.classList.toggle("active", on);
      boxBtn.setAttribute("aria-pressed", on ? "true" : "false");
    }
  }

  function setWorkspaceMode(mode) {
    uiState.mode = mode === "edit" ? "edit" : "explore";
    const isEdit = uiState.mode === "edit";
    const shell = document.getElementById("xm-shell");
    if (shell) shell.classList.toggle("xm-edit-mode", isEdit);

    const explorePane = document.getElementById("xm-explore-pane");
    const editorPane = document.getElementById("xm-editor-pane");
    if (explorePane) explorePane.style.display = isEdit ? "none" : "flex";
    if (editorPane) editorPane.style.display = isEdit ? "flex" : "none";

    const mExp = document.getElementById("xm-mode-explore");
    const mEd = document.getElementById("xm-mode-edit");
    if (mExp) {
      mExp.classList.toggle("active", !isEdit);
      mExp.setAttribute("aria-selected", !isEdit ? "true" : "false");
    }
    if (mEd) {
      mEd.classList.toggle("active", isEdit);
      mEd.setAttribute("aria-selected", isEdit ? "true" : "false");
    }

    const sExp = document.getElementById("xm-side-mode-explore");
    const sEd = document.getElementById("xm-side-mode-edit");
    if (sExp) {
      sExp.classList.toggle("active", !isEdit);
      sExp.setAttribute("aria-pressed", !isEdit ? "true" : "false");
    }
    if (sEd) {
      sEd.classList.toggle("active", isEdit);
      sEd.setAttribute("aria-pressed", isEdit ? "true" : "false");
    }

    const qBtn = document.getElementById("xm-mode-quick-btn");
    if (qBtn) {
      qBtn.classList.toggle("active", isEdit);
      qBtn.setAttribute("aria-pressed", isEdit ? "true" : "false");
    }

    if (isEdit && !bridge.isSidebarOpen()) {
      bridge.setSidebarOpen(true, false);
    }
    if (isEdit) renderActiveEditorTab();
    bridge.requestRender();
  }

  function setSplitDiff(enabled) {
    const next = Boolean(enabled);
    bridge.setSplitDiffState({
      enabled: next,
      pristineStruct: next ? sessionPristine(activeSession) : null,
    });
    syncSplitDiffBridge();
    syncToolbarState();
    if (uiState.mode === "edit" && uiState.activeTab === "export") renderActiveEditorTab();
  }

  // Interactive 118-Element Periodic Table Modal / Mobile Bottom-Sheet
  function renderPeriodicTableModal() {
    const modal = document.getElementById("xm-ptable-modal");
    if (!modal) return;
    clearNode(modal);
    if (!uiState.ptableOpen) {
      modal.style.display = "none";
      modal.setAttribute("aria-hidden", "true");
      return;
    }
    modal.style.display = "flex";
    modal.setAttribute("aria-hidden", "false");

    const detailBar = dom("div", {
      id: "xm-ptable-detail",
      className: "xm-ptable-detail",
      "aria-live": "polite",
    });
    const showElementDetail = (rec) => {
      if (!rec) return;
      const enTxt = rec.en !== null ? `χ=${rec.en.toFixed(2)}` : "χ=n/a";
      detailBar.textContent = `Z=${rec.z} ${rec.symbol} (${rec.name}) · ${rec.mass.toFixed(3)} Da · r_cov=${rec.cov.toFixed(2)} Å · r_vdW=${rec.vdw.toFixed(2)} Å · ${enTxt}`;
    };
    showElementDetail(elemBySymbol.get(uiState.ptableCurrentSym) || ptableList[5]);

    const gridHost = dom("div", { id: "xm-ptable-body", className: "xm-ptable-body" });
    const searchInput = dom("input", {
      id: "xm-ptable-search",
      type: "search",
      className: "xm-ptable-search",
      placeholder: "Search symbol, name, or Z (1-118)...",
      "aria-label": "Search periodic table by symbol, name, or atomic number",
      value: uiState.ptableQuery,
    });

    const matchesFilter = (rec) => {
      if (uiState.ptableCat !== "all" && rec.catKey !== uiState.ptableCat) return false;
      const q = uiState.ptableQuery.trim().toLowerCase();
      if (!q) return true;
      return (
        rec.symbol.toLowerCase().includes(q) ||
        rec.name.toLowerCase().includes(q) ||
        String(rec.z) === q
      );
    };

    const rebuildCells = () => {
      clearNode(gridHost);
      const isCards = uiState.ptableLayout === "cards" || Boolean(uiState.ptableQuery.trim());
      const grid = dom("div", {
        className: isCards ? "xm-pt-grid-cards" : "xm-pt-grid-table",
        role: "grid",
        "aria-label": "118-Element IUPAC Periodic Table",
      });
      const occupied = new Set();
      for (const rec of ptableList) {
        const hit = matchesFilter(rec);
        if (isCards && !hit) continue;
        occupied.add(`${rec.row},${rec.col}`);
        const btn = dom("button", {
          type: "button",
          id: `xm-pt-el-${rec.symbol}`,
          className: `xm-pt-cell${rec.symbol === uiState.ptableCurrentSym ? " selected-elem" : ""}${!hit ? " dimmed" : ""}`,
          "data-symbol": rec.symbol,
          "data-z": String(rec.z),
          "data-cat": rec.catKey,
          "aria-label": `${rec.name} (${rec.symbol}), atomic number ${rec.z}`,
          title: `${rec.z} ${rec.symbol} — ${rec.name} (${rec.mass} Da)`,
          onmouseenter: () => showElementDetail(rec),
          onfocus: () => showElementDetail(rec),
          onclick: () => {
            const cb = uiState.ptableCallback;
            closePeriodicTable();
            if (typeof cb === "function") cb(rec.symbol, rec);
          },
        }, [
          dom("span", { className: "xm-pt-z", textContent: String(rec.z) }),
          dom("span", { className: "xm-pt-sym", textContent: rec.symbol }),
          dom("span", { className: "xm-pt-name", textContent: rec.name }),
        ]);
        if (!isCards) {
          btn.style.gridRow = String(rec.row >= 8 ? rec.row + 1 : rec.row);
          btn.style.gridColumn = String(rec.col);
        }
        grid.appendChild(btn);
      }
      if (!isCards) {
        if (!occupied.has("6,3")) {
          const lnMark = dom("div", { className: "xm-pt-ref-marker", "aria-hidden": "true", textContent: "57–71 Ln" });
          lnMark.style.gridRow = "6";
          lnMark.style.gridColumn = "3";
          grid.appendChild(lnMark);
        }
        if (!occupied.has("7,3")) {
          const acMark = dom("div", { className: "xm-pt-ref-marker", "aria-hidden": "true", textContent: "89–103 Ac" });
          acMark.style.gridRow = "7";
          acMark.style.gridColumn = "3";
          grid.appendChild(acMark);
        }
      }
      gridHost.appendChild(grid);
    };

    searchInput.addEventListener("input", (e) => {
      uiState.ptableQuery = e.target.value || "";
      rebuildCells();
    });
    searchInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        const q = uiState.ptableQuery.trim().toLowerCase();
        const exact = ptableList.find(
          (r) => r.symbol.toLowerCase() === q || String(r.z) === q || r.name.toLowerCase() === q
        ) || ptableList.find(matchesFilter);
        if (exact) {
          e.preventDefault();
          const cb = uiState.ptableCallback;
          closePeriodicTable();
          if (typeof cb === "function") cb(exact.symbol, exact);
        }
      }
    });

    const catBar = dom("div", { className: "xm-ptable-cats", role: "toolbar", "aria-label": "Filter elements by IUPAC family" });
    for (const [catKey, label] of Object.entries(CATEGORY_LABELS)) {
      const cBtn = dom("button", {
        type: "button",
        className: `xm-scene-chip${uiState.ptableCat === catKey ? " active" : ""}`,
        "aria-pressed": uiState.ptableCat === catKey ? "true" : "false",
        textContent: label,
        onclick: () => {
          uiState.ptableCat = catKey;
          renderPeriodicTableModal();
        },
      });
      catBar.appendChild(cBtn);
    }

    const layoutBtn = dom("button", {
      type: "button",
      id: "xm-ptable-layout-toggle",
      className: "xm-btn",
      "aria-label": "Toggle periodic table 18-column grid or compact card layout",
      textContent: uiState.ptableLayout === "cards" ? "18-Col Grid" : "Card Grid",
      onclick: () => {
        uiState.ptableLayout = uiState.ptableLayout === "cards" ? "table" : "cards";
        renderPeriodicTableModal();
      },
    });

    const closeBtn = dom("button", {
      type: "button",
      id: "xm-ptable-close",
      className: "xm-btn",
      "aria-label": "Close Periodic Table",
      textContent: "Close (Esc)",
      onclick: () => closePeriodicTable(),
    });

    const dialog = dom("div", {
      className: "xm-ptable-dialog",
      onclick: (e) => { if (e && e.stopPropagation) e.stopPropagation(); },
    }, [
      dom("div", { className: "xm-ptable-head" }, [
        dom("h2", { id: "xm-ptable-title", className: "xm-ptable-title", textContent: uiState.ptableTitle || "Select Chemical Element (1–118)" }),
        dom("div", { className: "xm-ed-btn-row" }, [layoutBtn, closeBtn]),
      ]),
      dom("div", { className: "xm-ptable-controls" }, [searchInput, catBar]),
      detailBar,
      gridHost,
    ]);

    modal.onclick = (e) => {
      if (e.target === modal) closePeriodicTable();
    };
    modal.appendChild(dialog);
    rebuildCells();
    searchInput.focus();
  }

  function openPeriodicTable(opts) {
    const o = opts || {};
    uiState.ptableOpen = true;
    uiState.ptableQuery = "";
    uiState.ptableCat = "all";
    uiState.ptableTitle = o.title || "Select Chemical Element (IUPAC 1–118)";
    uiState.ptableCurrentSym = o.currentSymbol || "C";
    uiState.ptableCallback = o.onSelect || null;
    uiState.ptableTriggerEl = o.triggerEl || document.activeElement || null;
    if (typeof window !== "undefined" && window.innerWidth <= 480) {
      uiState.ptableLayout = "cards";
    }
    renderPeriodicTableModal();
  }

  function closePeriodicTable() {
    if (!uiState.ptableOpen) return;
    uiState.ptableOpen = false;
    const ret = uiState.ptableTriggerEl;
    uiState.ptableTriggerEl = null;
    renderPeriodicTableModal();
    if (ret && typeof ret.focus === "function") ret.focus();
  }

  function makeElementPickerButton(btnId, currentSym, labelPrefix, onPick) {
    const btn = dom("button", {
      type: "button",
      id: btnId,
      className: "xm-btn xm-ed-elem-btn",
      "aria-label": `${labelPrefix}: ${currentSym} (open 118-element Periodic Table)`,
      onclick: () => openPeriodicTable({
        title: labelPrefix,
        currentSymbol: currentSym,
        triggerEl: btn,
        onSelect: (sym) => onPick(sym),
      }),
    }, [
      dom("span", {
        className: "xm-ed-elem-dot",
        style: { background: bridge.elementColor(currentSym) },
      }),
      dom("span", { textContent: `${currentSym} (Periodic Table)` }),
    ]);
    return btn;
  }

  function makeNumField(id, labelTxt, val, stepVal, extraAttrs) {
    const inp = dom("input", Object.assign({
      id,
      type: "number",
      step: String(stepVal || "any"),
      value: Number.isFinite(Number(val)) ? String(val) : "0",
      "aria-label": labelTxt,
    }, extraAttrs || {}));
    const lbl = dom("label", { className: "xm-ed-field", for: id }, [
      dom("span", { textContent: labelTxt }),
      inp,
    ]);
    return { wrap: lbl, input: inp };
  }

  // 4-Tab Build & Edit Structure Workspace Renderer
  const TAB_DEFS = [
    { id: "sites", label: "Atoms & Sites" },
    { id: "cell", label: "Cell & Slab" },
    { id: "defects", label: "Doping & Defects" },
    { id: "export", label: "Validate & Export" },
  ];

  function renderActiveEditorTab() {
    const host = document.getElementById("xm-editor-pane");
    if (!host) return;
    clearNode(host);

    const tabBar = dom("div", {
      className: "xm-ed-tabs",
      role: "tablist",
      "aria-label": "Structure and Defect Builder Sections",
    });
    TAB_DEFS.forEach((t, idx) => {
      const isAct = uiState.activeTab === t.id;
      const tb = dom("button", {
        type: "button",
        id: `xm-ed-tab-${t.id}`,
        className: `xm-ed-tab${isAct ? " active" : ""}`,
        role: "tab",
        "aria-selected": isAct ? "true" : "false",
        "aria-controls": `xm-ed-panel-${t.id}`,
        tabindex: isAct ? "0" : "-1",
        textContent: t.label,
        onclick: () => {
          uiState.activeTab = t.id;
          renderActiveEditorTab();
        },
        onkeydown: (e) => {
          if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
            e.preventDefault();
            const d = e.key === "ArrowRight" ? 1 : -1;
            const nIdx = (idx + d + TAB_DEFS.length) % TAB_DEFS.length;
            uiState.activeTab = TAB_DEFS[nIdx].id;
            renderActiveEditorTab();
            const nextEl = document.getElementById(`xm-ed-tab-${TAB_DEFS[nIdx].id}`);
            if (nextEl) nextEl.focus();
          }
        },
      });
      tabBar.appendChild(tb);
    });
    host.appendChild(tabBar);

    const panel = dom("div", {
      id: `xm-ed-panel-${uiState.activeTab}`,
      className: "xm-ed-tabpanel",
      role: "tabpanel",
      "aria-labelledby": `xm-ed-tab-${uiState.activeTab}`,
    });
    if (uiState.activeTab === "sites") buildTabSites(panel);
    else if (uiState.activeTab === "cell") buildTabCellAndSlab(panel);
    else if (uiState.activeTab === "defects") buildTabDopingAndDefects(panel);
    else buildTabValidateAndExport(panel);
    host.appendChild(panel);
  }

  // TAB 1: Atoms & Sites (Selection, Ghost Lineage, Measurement HUD & Site Inspector)
  function buildTabSites(panel) {
    const cur = sessionCurrent(activeSession);
    const symInfo = analyzeSymmetry(cur);
    const invCell = cur.cell ? bridge.inv3x3(cur.cell) : null;

    panel.appendChild(dom("div", {
      className: "xm-ed-banner",
      textContent:
        "Chemical edits here mutate atomic species, coordinates, occupancies, and exported files. Visual swatch colors & radii live separately under Explore & Style.",
    }));

    // Selection & Live Measurement Card
    const selCard = dom("div", { className: "xm-ed-card" });
    selCard.appendChild(dom("div", { className: "xm-ed-card-title" }, [
      dom("span", { textContent: `3D Selection (${uiState.selectedSiteIds.length} / ${cur.symbols.length} sites)` }),
      dom("div", { className: "xm-ed-btn-row" }, [
        dom("button", {
          type: "button",
          id: "xm-ed-prev-site",
          className: "xm-btn",
          "aria-label": "Select previous site ([)",
          title: "Previous site ([)",
          textContent: "[ Prev",
          onclick: () => cycleSiteSelection(-1),
        }),
        dom("button", {
          type: "button",
          id: "xm-ed-next-site",
          className: "xm-btn",
          "aria-label": "Select next site (])",
          title: "Next site (])",
          textContent: "Next ]",
          onclick: () => cycleSiteSelection(1),
        }),
      ]),
    ]));

    const activeSid = uiState.selectedSiteIds.length
      ? uiState.selectedSiteIds[uiState.selectedSiteIds.length - 1]
      : null;
    const activeIdx = activeSid !== null
      ? cur.site_ids.findIndex((x) => Number(x) === Number(activeSid))
      : -1;

    selCard.appendChild(dom("div", { className: "xm-ed-btn-row" }, [
      dom("button", {
        type: "button",
        id: "xm-ed-sel-elem",
        className: "xm-btn",
        disabled: activeIdx < 0,
        "aria-label": "Select all sites of active element",
        textContent: activeIdx >= 0 ? `Select All ${cur.symbols[activeIdx]}` : "Select Element",
        onclick: () => {
          if (activeIdx < 0) return;
          const targetSym = cur.symbols[activeIdx];
          uiState.selectedSiteIds = cur.site_ids.filter((_, i) => cur.symbols[i] === targetSym);
          announceStatus(`Selected ${uiState.selectedSiteIds.length} ${targetSym} site(s)`);
          refreshInspectorAndOverlays();
        },
      }),
      dom("button", {
        type: "button",
        id: "xm-ed-sel-orbit",
        className: "xm-btn",
        disabled: activeIdx < 0,
        "aria-label": "Select crystallographic symmetry orbit",
        textContent: "Select Symmetry Orbit",
        onclick: () => {
          if (activeIdx < 0) return;
          const rep = symInfo.equivalentAtoms[activeIdx];
          uiState.selectedSiteIds = cur.site_ids.filter((_, i) => symInfo.equivalentAtoms[i] === rep);
          announceStatus(`Selected symmetry orbit (${uiState.selectedSiteIds.length} equivalent sites)`);
          refreshInspectorAndOverlays();
        },
      }),
      dom("button", {
        type: "button",
        id: "xm-ed-sel-clear",
        className: "xm-btn",
        disabled: uiState.selectedSiteIds.length === 0,
        "aria-label": "Clear selected sites",
        textContent: "Clear Selection",
        onclick: () => {
          uiState.selectedSiteIds = [];
          uiState.ghostHighlight = null;
          refreshInspectorAndOverlays();
        },
      }),
    ]));

    // Spatial Sphere / Fractional Box Region Selector
    const sphRadF = makeNumField("xm-ed-region-radius", "Sphere Radius (Å)", "3.2", "0.1");
    selCard.appendChild(dom("div", { className: "xm-ed-btn-row" }, [
      sphRadF.wrap,
      dom("button", {
        type: "button",
        id: "xm-ed-sel-sphere",
        className: "xm-btn",
        "aria-label": "Select sites within spatial sphere around active site or cell center",
        textContent: "Select Sphere Region",
        onclick: () => {
          const rad = Math.max(0.1, parseFloat(sphRadF.input.value) || 3.2);
          const center = activeIdx >= 0
            ? cur.positions[activeIdx]
            : cur.cell
            ? bridge.matVec3T(cur.cell, [0.5, 0.5, 0.5])
            : [0, 0, 0];
          uiState.selectedSiteIds = cur.site_ids.filter((_, i) => {
            const dv = minimumImageVec(cur.cell, cur.pbc, [
              cur.positions[i][0] - center[0],
              cur.positions[i][1] - center[1],
              cur.positions[i][2] - center[2],
            ]);
            return bridge.norm3(dv) <= rad + 1e-9;
          });
          announceStatus(`Selected ${uiState.selectedSiteIds.length} site(s) within ${rad.toFixed(2)} Å sphere`);
          refreshInspectorAndOverlays();
        },
      }),
    ]));

    const meas = computeSelectionMeasurement(cur, uiState.selectedSiteIds);
    selCard.appendChild(dom("div", {
      id: "xm-ed-measure-readout",
      className: `xm-ed-banner${meas ? " ok" : ""}`,
      textContent: meas
        ? meas.label
        : "Click/tap atoms (Shift+Click or Multi-Select for 2=distance, 3=angle, 4=dihedral; [ / ] cycles sites).",
    }));
    panel.appendChild(selCard);

    // Site Inspector Card
    const inspCard = dom("div", { className: "xm-ed-card" });
    const sgTxt = symInfo.spaceGroupSymbol
      ? `${symInfo.spaceGroupSymbol}${symInfo.spaceGroupNumber ? ` (#${symInfo.spaceGroupNumber})` : ""} · ${symInfo.crystalSystem}`
      : symInfo.crystalSystem;
    inspCard.appendChild(dom("div", { className: "xm-ed-card-title" }, [
      dom("span", { textContent: "Contextual Atom & Site Inspector" }),
      dom("span", { className: "xm-ed-pill", textContent: sgTxt }),
    ]));

    if (activeIdx < 0) {
      inspCard.appendChild(dom("p", {
        className: "xm-ed-note",
        textContent: "Select any atom in the 3D viewport (including periodic boundary ghosts, which auto-resolve to their canonical unit-cell site) or press Next ] to inspect.",
      }));
    } else {
      const sym = cur.symbols[activeIdx];
      const elRec = elemBySymbol.get(sym) || { z: 0, name: sym, cov: 0.77 };
      const cart = cur.positions[activeIdx];
      const frac = invCell ? bridge.matVec3T(invCell, cart) : null;
      const occ = cur.occupancies ? Number(cur.occupancies[activeIdx]) : 1.0;
      const spMap = cur.site_species && cur.site_species[activeIdx];
      const sdRow = cur.selective_dynamics ? cur.selective_dynamics[activeIdx] : [true, true, true];
      const mult = symInfo.siteMultiplicities[activeIdx] || 1;
      const orbitRepSid = cur.site_ids[symInfo.equivalentAtoms[activeIdx]];

      // Local CN & nearest neighbors
      const nbs = [];
      for (let j = 0; j < cur.symbols.length; j++) {
        if (j === activeIdx) continue;
        const rj = (elemTable[cur.symbols[j]] || { cov: 0.77 }).cov;
        const dv = minimumImageVec(cur.cell, cur.pbc, [
          cur.positions[j][0] - cart[0],
          cur.positions[j][1] - cart[1],
          cur.positions[j][2] - cart[2],
        ]);
        const d = bridge.norm3(dv);
        if (d <= Math.min(3.6, 1.25 * (elRec.cov + rj))) {
          nbs.push({ sym: cur.symbols[j], sid: cur.site_ids[j], d });
        }
      }
      nbs.sort((a, b) => a.d - b.d);
      const nbTxt = nbs.length
        ? `CN=${nbs.length} (${nbs.slice(0, 4).map((n) => `${n.sym}#${n.sid} ${n.d.toFixed(2)}Å`).join(", ")})`
        : "CN=0 (isolated)";

      const ghostTxt = uiState.ghostHighlight && Number(uiState.ghostHighlight.canonicalSiteId) === Number(activeSid)
        ? (uiState.ghostHighlight.isBoundaryGhost
            ? `Resolved boundary ghost → canonical site #${activeSid}`
            : `Resolved tile [${uiState.ghostHighlight.supercellIJK.join(",")}] → canonical site #${activeSid}`)
        : "Canonical [0,1)³ site";

      const kvGrid = dom("div", { className: "xm-ed-kv-grid" }, [
        dom("div", { className: "xm-ed-kv" }, [
          dom("span", { className: "xm-ed-kv-k", textContent: "Element & Z" }),
          dom("span", { className: "xm-ed-kv-v", textContent: `${sym} (${elRec.name}, Z=${elRec.z})` }),
        ]),
        dom("div", { className: "xm-ed-kv" }, [
          dom("span", { className: "xm-ed-kv-k", textContent: "Index / site_id" }),
          dom("span", { className: "xm-ed-kv-v", textContent: `idx ${activeIdx} · site_id #${activeSid}` }),
        ]),
        dom("div", { className: "xm-ed-kv" }, [
          dom("span", { className: "xm-ed-kv-k", textContent: "Orbit & Multiplicity" }),
          dom("span", { className: "xm-ed-kv-v", textContent: `${mult}× (orbit #${orbitRepSid})` }),
        ]),
        dom("div", { className: "xm-ed-kv" }, [
          dom("span", { className: "xm-ed-kv-k", textContent: "Coordination" }),
          dom("span", { className: "xm-ed-kv-v", textContent: nbTxt }),
        ]),
      ]);
      inspCard.appendChild(kvGrid);

      inspCard.appendChild(dom("div", {
        className: `xm-ed-banner${uiState.ghostHighlight ? " warn" : ""}`,
        textContent: `Periodic Lineage: ${ghostTxt}`,
      }));

      // Occupancy & Co-occupied disorder badge
      const spEntries = spMap ? Object.entries(spMap) : [[sym, occ]];
      const isDisorderedSite = spEntries.length > 1 || occ < 1.0 - 1e-6;
      const occDesc = spEntries.map(([s, w]) => `${s}:${Number(w).toFixed(3)}`).join(" + ");
      const occBox = dom("div", {
        className: `xm-ed-banner${isDisorderedSite ? " warn" : ""}`,
      }, [
        dom("span", {
          textContent: isDisorderedSite
            ? `Partial/Co-Occupied Disorder (${occDesc}, Σ=${occ.toFixed(3)}) `
            : `Ordered Occupancy: ${occ.toFixed(3)} (${sym})`,
        }),
      ]);
      if (isDisorderedSite || hasUnresolvedDisorderStruct(cur)) {
        occBox.appendChild(dom("button", {
          type: "button",
          id: "xm-ed-realize-quick",
          className: "xm-btn xm-btn-primary",
          style: { marginTop: "5px" },
          "aria-label": "Realize explicit disordered supercell",
          textContent: "Realize Explicit Supercell (2×2×2)",
          onclick: () => runSessionOp("realize_disordered_supercell", { supercell: [2, 2, 2], seed: 42 }, {
            resetViewSupercell: true,
            announce: "Realized explicit 2x2x2 disordered supercell",
          }),
        }));
      }
      inspCard.appendChild(occBox);

      // Editable Fractional & Cartesian Coordinates
      let editedMode = frac ? "fractional" : "cartesian";
      const fu = makeNumField("xm-ed-frac-u", "Frac u", frac ? frac[0].toFixed(6) : "0", "0.01", { disabled: !frac });
      const fv = makeNumField("xm-ed-frac-v", "Frac v", frac ? frac[1].toFixed(6) : "0", "0.01", { disabled: !frac });
      const fw = makeNumField("xm-ed-frac-w", "Frac w", frac ? frac[2].toFixed(6) : "0", "0.01", { disabled: !frac });
      const cxF = makeNumField("xm-ed-cart-x", "Cart x (Å)", cart[0].toFixed(6), "0.05");
      const cyF = makeNumField("xm-ed-cart-y", "Cart y (Å)", cart[1].toFixed(6), "0.05");
      const czF = makeNumField("xm-ed-cart-z", "Cart z (Å)", cart[2].toFixed(6), "0.05");

      if (frac && cur.cell) {
        [fu.input, fv.input, fw.input].forEach((inp) => inp.addEventListener("input", () => {
          editedMode = "fractional";
          const fVec = [parseFloat(fu.input.value) || 0, parseFloat(fv.input.value) || 0, parseFloat(fw.input.value) || 0];
          const cVec = bridge.matVec3T(cur.cell, fVec);
          cxF.input.value = cVec[0].toFixed(6);
          cyF.input.value = cVec[1].toFixed(6);
          czF.input.value = cVec[2].toFixed(6);
        }));
        [cxF.input, cyF.input, czF.input].forEach((inp) => inp.addEventListener("input", () => {
          editedMode = "cartesian";
          const cVec = [parseFloat(cxF.input.value) || 0, parseFloat(cyF.input.value) || 0, parseFloat(czF.input.value) || 0];
          const fVec = bridge.matVec3T(invCell, cVec);
          fu.input.value = fVec[0].toFixed(6);
          fv.input.value = fVec[1].toFixed(6);
          fw.input.value = fVec[2].toFixed(6);
        }));
      }

      inspCard.appendChild(dom("div", { className: "xm-ed-tri" }, [fu.wrap, fv.wrap, fw.wrap]));
      inspCard.appendChild(dom("div", { className: "xm-ed-tri" }, [cxF.wrap, cyF.wrap, czF.wrap]));
      inspCard.appendChild(dom("button", {
        type: "button",
        id: "xm-ed-apply-coords",
        className: "xm-btn xm-btn-primary",
        "aria-label": "Apply edited coordinates to site",
        textContent: "Apply Coordinates",
        onclick: () => {
          const useFrac = editedMode === "fractional" && Boolean(cur.cell);
          const vec = useFrac
            ? [parseFloat(fu.input.value) || 0, parseFloat(fv.input.value) || 0, parseFloat(fw.input.value) || 0]
            : [parseFloat(cxF.input.value) || 0, parseFloat(cyF.input.value) || 0, parseFloat(czF.input.value) || 0];
          runSessionOp("set_positions", {
            site_ids: [activeSid],
            positions: [vec],
            fractional: useFrac,
          }, { announce: `Updated coordinates for site #${activeSid}` });
        },
      }));

      // Selective dynamics (Tx, Ty, Tz)
      const sdBoxes = ["Tx", "Ty", "Tz"].map((axisName, axIdx) => {
        const cb = dom("input", {
          id: `xm-ed-sd-${axisName.toLowerCase()}`,
          type: "checkbox",
          checked: Boolean(sdRow[axIdx]),
          "aria-label": `Selective dynamics movable along ${axisName}`,
        });
        const applySd = () => {
          const mask = sdBoxes.map((b) => Boolean(b.cb.checked));
          runSessionOp("set_selective_dynamics", {
            site_ids: uiState.selectedSiteIds.slice(),
            mask,
          }, { announce: `Selective dynamics [${mask.map((m) => (m ? "T" : "F")).join(" ")}] applied` });
        };
        cb.addEventListener("change", applySd);
        return {
          cb,
          label: dom("label", { className: "xm-ed-check-inline", for: `xm-ed-sd-${axisName.toLowerCase()}` }, [
            cb,
            dom("span", { textContent: axisName }),
          ]),
        };
      });
      inspCard.appendChild(dom("div", { className: "xm-ed-sd-row" }, [
        dom("span", { className: "xm-ed-note", textContent: "Selective dynamics:" }),
        ...sdBoxes.map((x) => x.label),
      ]));

      // Site Chemical Actions
      const subBtn = dom("button", {
        type: "button",
        id: "xm-ed-btn-substitute",
        className: "xm-btn xm-btn-primary",
        "aria-label": "Substitute selected site element from Periodic Table",
        textContent: "Substitute Element (Periodic Table)",
        onclick: () => openPeriodicTable({
          title: `Substitute ${uiState.selectedSiteIds.length} Selected Site(s)`,
          currentSymbol: sym,
          triggerEl: subBtn,
          onSelect: (newSym) => runSessionOp("substitute_sites", {
            targets: uiState.selectedSiteIds.slice(),
            new_symbol: newSym,
          }, { announce: `Substituted ${uiState.selectedSiteIds.length} site(s) → ${newSym}` }),
        }),
      });
      const dupBtn = dom("button", {
        type: "button",
        id: "xm-ed-btn-duplicate",
        className: "xm-btn",
        "aria-label": "Duplicate active site with offset",
        textContent: "Duplicate Site",
        onclick: () => runSessionOp("duplicate_site", {
          site_id: activeSid,
          offset: cur.cell ? [0.06, 0.06, 0.06] : [0.4, 0.4, 0.4],
          fractional: Boolean(cur.cell),
        }, { announce: `Duplicated site #${activeSid}` }),
      });
      const vacBtn = dom("button", {
        type: "button",
        id: "xm-ed-btn-vacancy",
        className: "xm-btn xm-btn-danger",
        "aria-label": "Remove selected site or create vacancy",
        textContent: uiState.selectedSiteIds.length > 1 ? `Remove ${uiState.selectedSiteIds.length} Sites` : "Remove / Vacancy",
        onclick: () => {
          if (uiState.selectedSiteIds.length === 1) {
            runSessionOp("create_vacancy", { site_id: activeSid }, { announce: `Created vacancy at site #${activeSid}` });
          } else {
            const ids = uiState.selectedSiteIds.slice();
            runSessionOp("remove_sites", { targets: ids, site_ids: ids }, { announce: `Removed ${ids.length} sites` });
          }
        },
      });
      inspCard.appendChild(dom("div", { className: "xm-ed-btn-grid2" }, [subBtn, dupBtn]));
      inspCard.appendChild(vacBtn);
    }
    panel.appendChild(inspCard);

    // Add Atom Card
    const addCard = dom("div", { className: "xm-ed-card" });
    addCard.appendChild(dom("div", { className: "xm-ed-card-title" }, [
      dom("span", { textContent: "Add New Atom / Site" }),
      makeElementPickerButton("xm-ed-add-elem-btn", uiState.addAtomSymbol, "New Atom Element", (sym) => {
        uiState.addAtomSymbol = sym;
        renderActiveEditorTab();
      }),
    ]));
    const axF = makeNumField("xm-ed-add-x", cur.cell ? "u (frac)" : "x (Å)", cur.cell ? "0.5" : "0.0", "0.05");
    const ayF = makeNumField("xm-ed-add-y", cur.cell ? "v (frac)" : "y (Å)", cur.cell ? "0.5" : "0.0", "0.05");
    const azF = makeNumField("xm-ed-add-z", cur.cell ? "w (frac)" : "z (Å)", cur.cell ? "0.5" : "1.5", "0.05");
    const aOccF = makeNumField("xm-ed-add-occ", "Occupancy (0–1)", "1.0", "0.05", { min: "0.01", max: "1.0" });
    addCard.appendChild(dom("div", { className: "xm-ed-tri" }, [axF.wrap, ayF.wrap, azF.wrap]));
    addCard.appendChild(dom("div", { className: "xm-ed-btn-row" }, [
      aOccF.wrap,
      dom("button", {
        type: "button",
        id: "xm-ed-btn-add-atom",
        className: "xm-btn xm-btn-primary",
        "aria-label": "Add atom to structure",
        textContent: `Add ${uiState.addAtomSymbol} Atom`,
        onclick: () => runSessionOp("add_atom", {
          symbol: uiState.addAtomSymbol,
          position: [parseFloat(axF.input.value) || 0, parseFloat(ayF.input.value) || 0, parseFloat(azF.input.value) || 0],
          fractional: Boolean(cur.cell),
          occupancy: Math.max(0.01, Math.min(1.0, parseFloat(aOccF.input.value) || 1.0)),
        }, { announce: `Added ${uiState.addAtomSymbol} atom` }),
      }),
    ]));
    panel.appendChild(addCard);
  }

  // TAB 2: Cell & Slab (Lattice, 3x3 Matrix, Supercell, (hkl) Slab, Strain, Rigid, Symmetry)
  function buildTabCellAndSlab(panel) {
    const cur = sessionCurrent(activeSession);
    const [a0, b0, c0, al0, be0, ga0] = cellToCellpar(cur.cell);
    const mat0 = cur.cell || cellparToCell(a0, b0, c0, al0, be0, ga0);

    // 1. Lattice Parameters & 3x3 Cell Matrix with Preserve Fractional vs Preserve Cartesian radio toggle
    const latCard = dom("div", { className: "xm-ed-card" });
    latCard.appendChild(dom("h3", { className: "xm-ed-card-title", textContent: "Unit Cell & Coordinate Scaling" }));

    const rFrac = dom("input", {
      id: "xm-ed-scale-frac",
      type: "radio",
      name: "xm-cell-scale-mode",
      checked: uiState.cellScaleMode === "fractional",
      "aria-label": "Preserve Fractional Coordinates when changing cell",
      onchange: () => { uiState.cellScaleMode = "fractional"; },
    });
    const rCart = dom("input", {
      id: "xm-ed-scale-cart",
      type: "radio",
      name: "xm-cell-scale-mode",
      checked: uiState.cellScaleMode === "cartesian",
      "aria-label": "Preserve Cartesian Coordinates when changing cell",
      onchange: () => { uiState.cellScaleMode = "cartesian"; },
    });
    latCard.appendChild(dom("div", { className: "xm-ed-radio-group", role: "radiogroup", "aria-label": "Coordinate preservation mode on cell edit" }, [
      dom("label", { className: "xm-ed-radio-label", for: "xm-ed-scale-frac" }, [rFrac, dom("span", { textContent: "Preserve Fractional Coordinates (scale_atoms=True)" })]),
      dom("label", { className: "xm-ed-radio-label", for: "xm-ed-scale-cart" }, [rCart, dom("span", { textContent: "Preserve Cartesian Coordinates (scale_atoms=False)" })]),
    ]));

    const fa = makeNumField("xm-ed-cell-a", "a (Å)", a0.toFixed(4), "0.05", { min: "0.5" });
    const fb = makeNumField("xm-ed-cell-b", "b (Å)", b0.toFixed(4), "0.05", { min: "0.5" });
    const fc = makeNumField("xm-ed-cell-c", "c (Å)", c0.toFixed(4), "0.05", { min: "0.5" });
    const fal = makeNumField("xm-ed-cell-alpha", "α (°)", al0.toFixed(2), "0.5", { min: "5", max: "175" });
    const fbe = makeNumField("xm-ed-cell-beta", "β (°)", be0.toFixed(2), "0.5", { min: "5", max: "175" });
    const fga = makeNumField("xm-ed-cell-gamma", "γ (°)", ga0.toFixed(2), "0.5", { min: "5", max: "175" });
    latCard.appendChild(dom("div", { className: "xm-ed-tri" }, [fa.wrap, fb.wrap, fc.wrap]));
    latCard.appendChild(dom("div", { className: "xm-ed-tri" }, [fal.wrap, fbe.wrap, fga.wrap]));
    latCard.appendChild(dom("button", {
      type: "button",
      id: "xm-ed-apply-cellpar",
      className: "xm-btn xm-btn-primary",
      "aria-label": "Apply lattice parameters a b c alpha beta gamma",
      textContent: "Apply (a, b, c, α, β, γ)",
      onclick: () => {
        try {
          const nextC = cellparToCell(
            parseFloat(fa.input.value) || 5,
            parseFloat(fb.input.value) || 5,
            parseFloat(fc.input.value) || 5,
            parseFloat(fal.input.value) || 90,
            parseFloat(fbe.input.value) || 90,
            parseFloat(fga.input.value) || 90
          );
          runSessionOp("set_cell", {
            cell: nextC,
            scale_atoms: uiState.cellScaleMode === "fractional",
          }, { announce: `Updated cell (${uiState.cellScaleMode} preserved)` });
        } catch (err) {
          announceStatus(`Cell error: ${err.message}`);
        }
      },
    }));

    const mInputs = [];
    const matGrid = dom("div", { className: "xm-ed-mat3" });
    const rNames = ["a", "b", "c"], cNames = ["x", "y", "z"];
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        const mf = makeNumField(`xm-ed-cm-${r}${c}`, `${rNames[r]}_${cNames[c]}`, mat0[r][c].toFixed(4), "0.05");
        mInputs.push(mf.input);
        matGrid.appendChild(mf.wrap);
      }
    }
    latCard.appendChild(matGrid);
    latCard.appendChild(dom("button", {
      type: "button",
      id: "xm-ed-apply-cellmat",
      className: "xm-btn",
      "aria-label": "Apply 3x3 lattice vector matrix",
      textContent: "Apply 3×3 Cell Matrix",
      onclick: () => {
        const vals = mInputs.map((i) => parseFloat(i.value) || 0);
        const nextC = [vals.slice(0, 3), vals.slice(3, 6), vals.slice(6, 9)];
        runSessionOp("set_cell", {
          cell: nextC,
          scale_atoms: uiState.cellScaleMode === "fractional",
        }, { announce: "Applied 3x3 cell matrix" });
      },
    }));
    panel.appendChild(latCard);

    // 2. General 3x3 Supercell Builder
    const scCard = dom("div", { className: "xm-ed-card" });
    const detBadge = dom("span", { className: "xm-ed-pill", textContent: "det(P) = 4×" });
    scCard.appendChild(dom("div", { className: "xm-ed-card-title" }, [
      dom("span", { textContent: "3×3 Supercell Matrix Builder" }),
      detBadge,
    ]));
    const scDefaults = [[2, 0, 0], [0, 2, 0], [0, 0, 1]];
    const scInputs = [];
    const scGrid = dom("div", { className: "xm-ed-mat3" });
    const readScMat = () => [
      [parseInt(scInputs[0].value, 10) || 0, parseInt(scInputs[1].value, 10) || 0, parseInt(scInputs[2].value, 10) || 0],
      [parseInt(scInputs[3].value, 10) || 0, parseInt(scInputs[4].value, 10) || 0, parseInt(scInputs[5].value, 10) || 0],
      [parseInt(scInputs[6].value, 10) || 0, parseInt(scInputs[7].value, 10) || 0, parseInt(scInputs[8].value, 10) || 0],
    ];
    const updateDetLabel = () => {
      const d = Math.round(det3(readScMat()));
      detBadge.textContent = `det(P) = ${d}×`;
    };
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        const sf = makeNumField(`xm-ed-sc-${r}${c}`, `P_${r + 1}${c + 1}`, scDefaults[r][c], "1");
        sf.input.addEventListener("input", updateDetLabel);
        scInputs.push(sf.input);
        scGrid.appendChild(sf.wrap);
      }
    }
    const setScPreset = (mat) => {
      for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) scInputs[r * 3 + c].value = String(mat[r][c]);
      updateDetLabel();
    };
    scCard.appendChild(dom("div", { className: "xm-ed-btn-row" }, [
      dom("button", { type: "button", id: "xm-ed-sc-221", className: "xm-btn", textContent: "2×2×1", onclick: () => setScPreset([[2, 0, 0], [0, 2, 0], [0, 0, 1]]) }),
      dom("button", { type: "button", id: "xm-ed-sc-222", className: "xm-btn", textContent: "2×2×2", onclick: () => setScPreset([[2, 0, 0], [0, 2, 0], [0, 0, 2]]) }),
      dom("button", { type: "button", id: "xm-ed-sc-rt3", className: "xm-btn", textContent: "(√3×√3)R30°", onclick: () => setScPreset([[1, 1, 0], [-1, 2, 0], [0, 0, 1]]) }),
    ]));
    scCard.appendChild(scGrid);
    scCard.appendChild(dom("button", {
      type: "button",
      id: "xm-ed-build-supercell",
      className: "xm-btn xm-btn-primary",
      disabled: !cur.cell,
      "aria-label": "Build 3x3 supercell",
      textContent: "Build Supercell",
      onclick: () => runSessionOp("make_supercell", { matrix: readScMat() }, {
        resetViewSupercell: true,
        announce: `Built supercell (det=${Math.round(Math.abs(det3(readScMat())))}x)`,
      }),
    }));
    panel.appendChild(scCard);

    // 3. (hkl) Surface Slab & Vacuum Builder
    const slabCard = dom("div", { className: "xm-ed-card" });
    slabCard.appendChild(dom("h3", { className: "xm-ed-card-title", textContent: "(hkl) Slab & Vacuum Builder" }));
    const shF = makeNumField("xm-ed-slab-h", "h", "1", "1");
    const skF = makeNumField("xm-ed-slab-k", "k", "1", "1");
    const slF = makeNumField("xm-ed-slab-l", "l", "1", "1");
    const sLayF = makeNumField("xm-ed-slab-layers", "Layers", "4", "1", { min: "1", max: "24" });
    const sVacF = makeNumField("xm-ed-slab-vac", "Vacuum (Å)", "12.0", "0.5", { min: "0" });
    const sShfF = makeNumField("xm-ed-slab-shift", "Shift / Term", "0.0", "0.05");
    slabCard.appendChild(dom("div", { className: "xm-ed-tri" }, [shF.wrap, skF.wrap, slF.wrap]));
    slabCard.appendChild(dom("div", { className: "xm-ed-tri" }, [sLayF.wrap, sVacF.wrap, sShfF.wrap]));

    if (uiState.slabTerminations.length > 0) {
      const termSel = dom("select", {
        id: "xm-ed-slab-term-sel",
        className: "xm-ed-select",
        "aria-label": "Select enumerated slab termination shift",
        onchange: (e) => { sShfF.input.value = e.target.value; },
      });
      uiState.slabTerminations.forEach((t, idx) => {
        const sh = Number(t.shift ?? 0);
        const desc = t.formula || t.PlaneFormula || `Term #${idx + 1}`;
        termSel.appendChild(dom("option", { value: sh.toFixed(4), textContent: `#${idx}: shift=${sh.toFixed(3)} (${desc})` }));
      });
      slabCard.appendChild(termSel);
    }

    slabCard.appendChild(dom("div", { className: "xm-ed-btn-grid2" }, [
      dom("button", {
        type: "button",
        id: "xm-ed-scan-terms",
        className: "xm-btn",
        disabled: !cur.cell,
        "aria-label": "Scan distinct (hkl) slab terminations",
        textContent: "Scan Terminations",
        onclick: () => {
          const hkl = [parseInt(shF.input.value, 10) || 0, parseInt(skF.input.value, 10) || 0, parseInt(slF.input.value, 10) || 0];
          const mod = getEditorSessionMod();
          if (mod && typeof mod.enumerateSlabTerminationsJS === "function") {
            uiState.slabTerminations = mod.enumerateSlabTerminationsJS(cur, hkl) || [];
          } else {
            uiState.slabTerminations = [{ index: 0, shift: 0.0, formula: structFormula(cur) }, { index: 1, shift: 0.25, formula: structFormula(cur) }];
          }
          announceStatus(`Found ${uiState.slabTerminations.length} termination(s) for (${hkl.join("")})`);
          renderActiveEditorTab();
        },
      }),
      dom("button", {
        type: "button",
        id: "xm-ed-build-slab",
        className: "xm-btn xm-btn-primary",
        disabled: !cur.cell,
        "aria-label": "Build (hkl) surface slab with vacuum",
        textContent: "Build (hkl) Slab",
        onclick: () => {
          const hkl = [parseInt(shF.input.value, 10) || 0, parseInt(skF.input.value, 10) || 0, parseInt(slF.input.value, 10) || 0];
          runSessionOp("build_slab", {
            hkl,
            layers: Math.max(1, parseInt(sLayF.input.value, 10) || 4),
            vacuum: Math.max(0, parseFloat(sVacF.input.value) || 12.0),
            shift: parseFloat(sShfF.input.value) || 0.0,
            orthogonalize: false,
            center: true,
          }, { resetViewSupercell: true, announce: `Built (${hkl.join("")}) slab` });
        },
      }),
    ]));
    panel.appendChild(slabCard);

    // 4. Voigt Strain & Rigid Subset Transform
    const strCard = dom("div", { className: "xm-ed-card" });
    strCard.appendChild(dom("h3", { className: "xm-ed-card-title", textContent: "Voigt Strain & Rigid Transform" }));
    const vLabels = ["ε_xx", "ε_yy", "ε_zz", "γ_yz", "γ_xz", "γ_xy"];
    const vFields = vLabels.map((lbl, idx) => makeNumField(`xm-ed-voigt-${idx}`, lbl, idx < 2 ? "0.02" : "0.00", "0.005"));
    strCard.appendChild(dom("div", { className: "xm-ed-voigt" }, vFields.map((f) => f.wrap)));
    strCard.appendChild(dom("button", {
      type: "button",
      id: "xm-ed-apply-strain",
      className: "xm-btn",
      disabled: !cur.cell,
      "aria-label": "Apply 6-component Voigt strain tensor",
      textContent: "Apply Voigt Strain",
      onclick: () => runSessionOp("apply_strain", {
        strain: vFields.map((f) => parseFloat(f.input.value) || 0),
        mode: "engineering",
      }, { announce: "Applied Voigt lattice strain" }),
    }));

    const txF = makeNumField("xm-ed-tr-dx", "Δx (Å)", "0.0", "0.1");
    const tyF = makeNumField("xm-ed-tr-dy", "Δy (Å)", "0.0", "0.1");
    const tzF = makeNumField("xm-ed-tr-dz", "Δz (Å)", "0.5", "0.1");
    const rotF = makeNumField("xm-ed-tr-rot", "Rot z (°)", "0.0", "5");
    strCard.appendChild(dom("div", { className: "xm-ed-tri" }, [txF.wrap, tyF.wrap, tzF.wrap]));
    strCard.appendChild(dom("div", { className: "xm-ed-btn-row" }, [
      rotF.wrap,
      dom("button", {
        type: "button",
        id: "xm-ed-apply-rigid",
        className: "xm-btn",
        "aria-label": "Translate or rotate selected subset or all atoms",
        textContent: uiState.selectedSiteIds.length ? `Transform ${uiState.selectedSiteIds.length} Selected` : "Transform All",
        onclick: () => runSessionOp("transform_sites", {
          site_ids: uiState.selectedSiteIds.length ? uiState.selectedSiteIds.slice() : null,
          translation: [parseFloat(txF.input.value) || 0, parseFloat(tyF.input.value) || 0, parseFloat(tzF.input.value) || 0],
          rotation_deg: parseFloat(rotF.input.value) || 0,
          axis: [0, 0, 1],
          pivot: "com",
        }, { announce: "Applied rigid translation/rotation" }),
      }),
    ]));
    panel.appendChild(strCard);

    // 5. Crystallographic Standardization & Wrapping
    const stdCard = dom("div", { className: "xm-ed-card" });
    stdCard.appendChild(dom("h3", { className: "xm-ed-card-title", textContent: "Cell Reduction & Wrapping" }));
    stdCard.appendChild(dom("div", { className: "xm-ed-btn-grid2" }, [
      dom("button", { type: "button", id: "xm-ed-wrap-cell", className: "xm-btn", disabled: !cur.cell, textContent: "Wrap to Cell", onclick: () => runSessionOp("wrap_positions", {}, { announce: "Wrapped positions into [0,1)³" }) }),
      dom("button", { type: "button", id: "xm-ed-center-cell", className: "xm-btn", disabled: !cur.cell, textContent: "Center in Cell", onclick: () => runSessionOp("center_in_cell", {}, { announce: "Centered structure in unit cell" }) }),
      dom("button", { type: "button", id: "xm-ed-niggli", className: "xm-btn", disabled: !cur.cell, textContent: "Niggli Reduce", onclick: () => runSessionOp("niggli_reduce", {}, { announce: "Applied Krivy-Gruber Niggli reduction" }) }),
      dom("button", { type: "button", id: "xm-ed-primitive", className: "xm-btn", disabled: !cur.cell, textContent: "Find Primitive Cell", onclick: () => runSessionOp("find_primitive_cell", {}, { resetViewSupercell: true, announce: "Reduced to primitive cell" }) }),
    ]));
    stdCard.appendChild(dom("button", {
      type: "button",
      id: "xm-ed-standardize",
      className: "xm-btn",
      disabled: !cur.cell,
      textContent: "Standardize Conventional Cell",
      onclick: () => runSessionOp("standardize_cell", { to_primitive: false }, { resetViewSupercell: true, announce: "Standardized unit cell" }),
    }));
    panel.appendChild(stdCard);
  }

  // TAB 3: Doping & Defects (Substitution, Seeded Alloy Doping, Disorder, Point & Planar Defects)
  function buildTabDopingAndDefects(panel) {
    const cur = sessionCurrent(activeSession);
    const uniqueHostSyms = Array.from(new Set(cur.symbols));
    const hostDefault = uniqueHostSyms[0] || "Si";

    // 1. Seeded Sublattice Alloy Doping & Substitution
    const dopeCard = dom("div", { className: "xm-ed-card" });
    dopeCard.appendChild(dom("h3", { className: "xm-ed-card-title", textContent: "Sublattice Alloy Doping & Disorder" }));

    const hostSel = dom("select", { id: "xm-ed-dope-host", className: "xm-ed-select", "aria-label": "Target host element to dope" });
    uniqueHostSyms.forEach((s) => hostSel.appendChild(dom("option", { value: s, textContent: `${s} (${cur.symbols.filter((x) => x === s).length} sites)` })));

    const fracF = makeNumField("xm-ed-dope-frac", "Target Fraction", "0.25", "0.05", { min: "0", max: "1" });
    const seedF = makeNumField("xm-ed-dope-seed", "RNG Seed", "42", "1");

    dopeCard.appendChild(dom("div", { className: "xm-ed-btn-row" }, [
      dom("label", { className: "xm-ed-field", for: "xm-ed-dope-host", style: { flex: "1" } }, [dom("span", { textContent: "Host Sublattice" }), hostSel]),
      makeElementPickerButton("xm-ed-dope-dopant-btn", uiState.alloyDopantSymbol, "Select Dopant Element", (sym) => {
        uiState.alloyDopantSymbol = sym;
        renderActiveEditorTab();
      }),
    ]));
    dopeCard.appendChild(dom("div", { className: "xm-ed-btn-grid2" }, [fracF.wrap, seedF.wrap]));
    dopeCard.appendChild(dom("div", { className: "xm-ed-btn-grid2" }, [
      dom("button", {
        type: "button",
        id: "xm-ed-apply-doping",
        className: "xm-btn xm-btn-primary",
        "aria-label": "Apply seeded sublattice alloy doping",
        textContent: "Dope Sublattice",
        onclick: () => runSessionOp("dope_sublattice", {
          target_symbol: hostSel.value || hostDefault,
          dopant_symbol: uiState.alloyDopantSymbol,
          fraction: Math.max(0, Math.min(1, parseFloat(fracF.input.value) || 0.25)),
          seed: parseInt(seedF.input.value, 10) || 0,
        }),
      }),
      dom("button", {
        type: "button",
        id: "xm-ed-sub-all-elem",
        className: "xm-btn",
        "aria-label": "Replace all sites of host element",
        textContent: "Replace All Host",
        onclick: () => runSessionOp("substitute_sites", {
          targets: hostSel.value || hostDefault,
          new_symbol: uiState.alloyDopantSymbol,
        }, { announce: `Replaced all ${hostSel.value} → ${uiState.alloyDopantSymbol}` }),
      }),
    ]));

    if (lastDopingReport) {
      const dr = lastDopingReport;
      const ach = Number(dr.achievedFraction ?? dr.achieved_fraction ?? 0);
      const req = Number(dr.requestedFraction ?? dr.requested_fraction ?? 0);
      const kCnt = dr.substitutedCount ?? dr.substituted_count ?? 0;
      const nSub = dr.sublatticeSize ?? dr.sublattice_size ?? 0;
      const denom = dr.concentrationDenominator || dr.concentration_denominator || `${kCnt}/${nSub}`;
      const recSc = dr.recommendedSupercellFactor ?? dr.recommended_supercell_factor;
      const repBox = dom("div", { className: "xm-ed-banner ok", id: "xm-ed-doping-report" }, [
        dom("span", {
          textContent: `DopingReport: Achieved ${(ach * 100).toFixed(1)}% (${denom} sites; requested ${(req * 100).toFixed(1)}%) · Formula: ${dr.formula || structFormula(cur)}` +
            (recSc && recSc > 1 ? ` · Recommend ${recSc}× supercell for closer concentration match.` : ""),
        }),
      ]);
      dopeCard.appendChild(repBox);
    }

    // Disorder Supercell Realization tool
    const dNa = makeNumField("xm-ed-dis-na", "na", "2", "1", { min: "1", max: "6" });
    const dNb = makeNumField("xm-ed-dis-nb", "nb", "2", "1", { min: "1", max: "6" });
    const dNc = makeNumField("xm-ed-dis-nc", "nc", "2", "1", { min: "1", max: "6" });
    dopeCard.appendChild(dom("div", { className: "xm-ed-tri" }, [dNa.wrap, dNb.wrap, dNc.wrap]));
    dopeCard.appendChild(dom("button", {
      type: "button",
      id: "xm-ed-realize-disorder",
      className: "xm-btn",
      disabled: !cur.cell,
      "aria-label": "Realize disordered partial-occupancy structure onto explicit supercell",
      textContent: "Realize Disorder Supercell",
      onclick: () => runSessionOp("realize_disordered_supercell", {
        supercell: [parseInt(dNa.input.value, 10) || 2, parseInt(dNb.input.value, 10) || 2, parseInt(dNc.input.value, 10) || 2],
        seed: parseInt(seedF.input.value, 10) || 0,
      }, { resetViewSupercell: true, announce: "Realized explicit integer-occupancy supercell" }),
    }));
    if (lastDisorderReport) {
      const rr = lastDisorderReport;
      dopeCard.appendChild(dom("div", {
        className: "xm-ed-banner ok",
        textContent: `DisorderRealization: ${rr.achieved_formula || rr.formula || structFormula(cur)} (${rr.final_atom_count || rr.supercell_sites || cur.symbols.length} atoms)`,
      }));
    }
    panel.appendChild(dopeCard);

    // 2. Representation Mode Toggle: Atomistic Configuration vs Schematic Illustration
    const modeCard = dom("div", { className: "xm-ed-card" });
    modeCard.appendChild(dom("h3", { className: "xm-ed-card-title", textContent: "Defect Representation Mode" }));
    const rAtom = dom("input", {
      id: "xm-ed-rep-atomistic",
      type: "radio",
      name: "xm-defect-rep-mode",
      checked: uiState.defectRepMode === "atomistic",
      "aria-label": "Atomistic Configuration defect mode",
      onchange: () => { uiState.defectRepMode = "atomistic"; },
    });
    const rSchem = dom("input", {
      id: "xm-ed-rep-schematic",
      type: "radio",
      name: "xm-defect-rep-mode",
      checked: uiState.defectRepMode === "schematic",
      "aria-label": "Schematic Illustration defect mode",
      onchange: () => { uiState.defectRepMode = "schematic"; },
    });
    modeCard.appendChild(dom("div", { className: "xm-ed-radio-group", role: "radiogroup", "aria-label": "Defect physical vs schematic representation mode" }, [
      dom("label", { className: "xm-ed-radio-label", for: "xm-ed-rep-atomistic" }, [rAtom, dom("span", { textContent: "Atomistic Configuration (physical lattice)" })]),
      dom("label", { className: "xm-ed-radio-label", for: "xm-ed-rep-schematic" }, [rSchem, dom("span", { textContent: "Schematic Illustration (exaggerated; non-DFT)" })]),
    ]));
    panel.appendChild(modeCard);

    // 3. Point Defects & 3D Voronoi Interstitial Finder
    const ptCard = dom("div", { className: "xm-ed-card" });
    ptCard.appendChild(dom("div", { className: "xm-ed-card-title" }, [
      dom("span", { textContent: "Point Defects & Interstitials" }),
      makeElementPickerButton("xm-ed-def-elem-btn", uiState.defectElementSymbol, "Defect / Interstitial Element", (sym) => {
        uiState.defectElementSymbol = sym;
        renderActiveEditorTab();
      }),
    ]));

    const sel0 = uiState.selectedSiteIds.length ? uiState.selectedSiteIds[0] : (cur.site_ids[0] ?? null);
    const sel1 = uiState.selectedSiteIds.length >= 2 ? uiState.selectedSiteIds[1] : (cur.site_ids[1] ?? null);

    ptCard.appendChild(dom("div", { className: "xm-ed-btn-grid2" }, [
      dom("button", {
        type: "button",
        id: "xm-ed-pt-vacancy",
        className: "xm-btn",
        disabled: sel0 === null,
        textContent: sel0 !== null ? `Vacancy (#${sel0})` : "Vacancy",
        onclick: () => runSessionOp("create_vacancy", { site_id: sel0 }, { announce: `Created vacancy at #${sel0}` }),
      }),
      dom("button", {
        type: "button",
        id: "xm-ed-pt-antisite",
        className: "xm-btn",
        disabled: sel0 === null,
        textContent: sel0 !== null ? `Antisite → ${uiState.defectElementSymbol}` : "Antisite",
        onclick: () => runSessionOp("create_antisite", { site_id: sel0, new_symbol: uiState.defectElementSymbol }, { announce: `Created ${uiState.defectElementSymbol} antisite at #${sel0}` }),
      }),
      dom("button", {
        type: "button",
        id: "xm-ed-pt-swap",
        className: "xm-btn",
        disabled: sel0 === null || sel1 === null || sel0 === sel1,
        textContent: sel0 !== null && sel1 !== null ? `Antisite Swap (#${sel0}↔#${sel1})` : "Antisite Swap (2 sites)",
        onclick: () => runSessionOp("create_antisite", { site_id: sel0, swap_site_id: sel1 }, { announce: `Swapped sites #${sel0} and #${sel1}` }),
      }),
      dom("button", {
        type: "button",
        id: "xm-ed-find-voids",
        className: "xm-btn xm-btn-primary",
        disabled: !cur.cell,
        textContent: "Find Voronoi Voids",
        onclick: () => {
          uiState.interstitialCandidates = findInterstitialCandidates(cur);
          uiState.selectedInterstitialRank = 0;
          announceStatus(`Found ${uiState.interstitialCandidates.length} interstitial void candidates`);
          renderActiveEditorTab();
        },
      }),
    ]));

    if (uiState.interstitialCandidates.length > 0) {
      const listEl = dom("div", { className: "xm-ed-list", role: "listbox", "aria-label": "Voronoi interstitial candidates" });
      uiState.interstitialCandidates.forEach((cand, idx) => {
        const geom = cand.geometry || cand.local_geometry || "void";
        const vr = Number(cand.void_radius ?? cand.voidRadius ?? 0);
        const f = cand.fractional_position || cand.fractionalPosition;
        const fStr = f ? `(${f.map((v) => Number(v).toFixed(2)).join(",")})` : "";
        const item = dom("button", {
          type: "button",
          className: `xm-ed-list-item${uiState.selectedInterstitialRank === idx ? " active" : ""}`,
          onclick: () => {
            uiState.selectedInterstitialRank = idx;
            renderActiveEditorTab();
          },
        }, [
          dom("span", { textContent: `#${idx} ${geom} ${fStr}` }),
          dom("span", { className: "xm-ed-pill", textContent: `r=${vr.toFixed(2)} Å` }),
        ]);
        listEl.appendChild(item);
      });
      ptCard.appendChild(listEl);
    }

    ptCard.appendChild(dom("button", {
      type: "button",
      id: "xm-ed-insert-interstitial",
      className: "xm-btn xm-btn-primary",
      disabled: !cur.cell,
      textContent: `Insert ${uiState.defectElementSymbol} Interstitial (Rank #${uiState.selectedInterstitialRank})`,
      onclick: () => {
        const cand = uiState.interstitialCandidates[uiState.selectedInterstitialRank];
        const frac = cand && (cand.fractional_position || cand.fractionalPosition);
        runSessionOp("create_interstitial", {
          symbol: uiState.defectElementSymbol,
          position: frac ? frac : (cand && cand.position ? cand.position : "voronoi"),
          fractional: Boolean(frac || !cand),
          rank: uiState.selectedInterstitialRank,
        }, { announce: `Inserted ${uiState.defectElementSymbol} interstitial` });
      },
    }));

    // Defect Complexes (NV Center, Frenkel Pair, Divacancy)
    ptCard.appendChild(dom("div", { className: "xm-ed-note", textContent: "Defect Complexes (by persistent site_id):" }));
    ptCard.appendChild(dom("div", { className: "xm-ed-btn-row" }, [
      dom("button", {
        type: "button",
        id: "xm-ed-complex-nv",
        className: "xm-btn",
        disabled: sel0 === null || sel1 === null || sel0 === sel1,
        textContent: "NV Complex",
        onclick: () => runSessionOp("create_defect_complex", {
          steps: [
            { kind: "antisite", site_id: sel0, new_symbol: "N" },
            { kind: "vacancy", site_id: sel1 },
          ],
        }, { announce: `Created NV-center complex (#${sel0}=N, V@#${sel1})` }),
      }),
      dom("button", {
        type: "button",
        id: "xm-ed-complex-frenkel",
        className: "xm-btn",
        disabled: sel0 === null || !cur.cell,
        textContent: "Frenkel Pair",
        onclick: () => {
          const idx0 = cur.site_ids.indexOf(sel0);
          const sym0 = idx0 >= 0 ? cur.symbols[idx0] : uiState.defectElementSymbol;
          const cands = uiState.interstitialCandidates.length ? uiState.interstitialCandidates : findInterstitialCandidates(cur);
          const fPos = (cands[0] && (cands[0].fractional_position || cands[0].fractionalPosition)) || [0.5, 0.5, 0.5];
          runSessionOp("create_defect_complex", {
            steps: [
              { kind: "vacancy", site_id: sel0 },
              { kind: "interstitial", symbol: sym0, position: fPos, fractional: true },
            ],
          }, { announce: `Created ${sym0} Frenkel vacancy-interstitial pair` });
        },
      }),
      dom("button", {
        type: "button",
        id: "xm-ed-complex-divac",
        className: "xm-btn",
        disabled: sel0 === null || sel1 === null || sel0 === sel1,
        textContent: "Divacancy",
        onclick: () => runSessionOp("create_defect_complex", {
          steps: [
            { kind: "vacancy", site_id: sel0 },
            { kind: "vacancy", site_id: sel1 },
          ],
        }, { announce: `Created divacancy (#${sel0}, #${sel1})` }),
      }),
    ]));
    panel.appendChild(ptCard);

    // 4. Planar & Extended Defects (Stacking Fault, Mirror Twin, Coherent Interface, Dislocation)
    const extCard = dom("div", { className: "xm-ed-card" });
    extCard.appendChild(dom("h3", { className: "xm-ed-card-title", textContent: "Planar & Extended Defects" }));
    const phF = makeNumField("xm-ed-pl-h", "h", "1", "1");
    const pkF = makeNumField("xm-ed-pl-k", "k", "1", "1");
    const plF = makeNumField("xm-ed-pl-l", "l", "1", "1");
    const s1F = makeNumField("xm-ed-sf-s1", "Shift u", "0.3333", "0.05");
    const s2F = makeNumField("xm-ed-sf-s2", "Shift v", "0.3333", "0.05");
    const pLayF = makeNumField("xm-ed-pl-layers", "Layers", "6", "1", { min: "2", max: "16" });
    extCard.appendChild(dom("div", { className: "xm-ed-tri" }, [phF.wrap, pkF.wrap, plF.wrap]));
    extCard.appendChild(dom("div", { className: "xm-ed-tri" }, [s1F.wrap, s2F.wrap, pLayF.wrap]));

    const readPlHkl = () => [parseInt(phF.input.value, 10) || 1, parseInt(pkF.input.value, 10) || 1, parseInt(plF.input.value, 10) || 1];
    extCard.appendChild(dom("div", { className: "xm-ed-btn-grid2" }, [
      dom("button", {
        type: "button",
        id: "xm-ed-btn-stacking-fault",
        className: "xm-btn",
        disabled: !cur.cell,
        textContent: "Stacking Fault",
        onclick: () => runSessionOp("create_stacking_fault", {
          hkl: readPlHkl(),
          fault_shift: [parseFloat(s1F.input.value) || 0.3333, parseFloat(s2F.input.value) || 0.3333],
          layers: Math.max(2, parseInt(pLayF.input.value, 10) || 6),
          vacuum: 12.0,
          mode: uiState.defectRepMode,
        }, { resetViewSupercell: true }),
      }),
      dom("button", {
        type: "button",
        id: "xm-ed-btn-mirror-twin",
        className: "xm-btn",
        disabled: !cur.cell,
        textContent: "Mirror Twin Boundary",
        onclick: () => runSessionOp("build_mirror_twin_boundary", {
          hkl: readPlHkl(),
          layers_per_grain: Math.max(2, Math.floor((parseInt(pLayF.input.value, 10) || 6) / 2)),
          merge_tol: 0.5,
          mode: uiState.defectRepMode,
        }, { resetViewSupercell: true }),
      }),
    ]));

    // Coherent Bilayer Interface with Live Epitaxial Mismatch Readout
    const periodicSamples = (bridge.getSamples() || []).filter((s) => Boolean(s.cell));
    const topSel = dom("select", {
      id: "xm-ed-iface-top",
      className: "xm-ed-select",
      "aria-label": "Top slab structure for coherent interface",
    });
    topSel.appendChild(dom("option", { value: "__self__", textContent: `Active Structure Copy (${structFormula(cur)})` }));
    periodicSamples.forEach((s, idx) => topSel.appendChild(dom("option", { value: String(idx), textContent: s.name || `Sample ${idx + 1}` })));

    const mismatchBanner = dom("div", { className: "xm-ed-banner", id: "xm-ed-mismatch-readout" });
    const updateMismatchReadout = () => {
      if (!cur.cell) {
        mismatchBanner.textContent = "Requires a periodic bottom cell.";
        return;
      }
      const topSrc = topSel.value === "__self__" ? cur : periodicSamples[parseInt(topSel.value, 10)] || cur;
      const [a1, b1] = cellToCellpar(cur.cell);
      const [a2, b2] = cellToCellpar(topSrc.cell || cur.cell);
      const exx = ((a1 - a2) / Math.max(a2, 1e-6)) * 100;
      const eyy = ((b1 - b2) / Math.max(b2, 1e-6)) * 100;
      const high = Math.max(Math.abs(exx), Math.abs(eyy)) > 5.0;
      mismatchBanner.className = `xm-ed-banner${high ? " warn" : " ok"}`;
      mismatchBanner.textContent = `Epitaxial mismatch: ε_xx=${exx.toFixed(2)}%, ε_yy=${eyy.toFixed(2)}%${high ? " (>5% large mismatch warning)" : ""}`;
    };
    topSel.addEventListener("change", updateMismatchReadout);
    updateMismatchReadout();
    extCard.appendChild(topSel);
    extCard.appendChild(mismatchBanner);
    extCard.appendChild(dom("button", {
      type: "button",
      id: "xm-ed-btn-interface",
      className: "xm-btn",
      disabled: !cur.cell,
      textContent: "Build Coherent Bilayer Interface",
      onclick: () => {
        const topSrc = topSel.value === "__self__" ? cur : periodicSamples[parseInt(topSel.value, 10)] || cur;
        runSessionOp("build_coherent_interface", {
          top_slab: normalizeEditableStruct(topSrc),
          interface_gap: 2.2,
          vacuum: 12.0,
          strain_top: true,
          mode: uiState.defectRepMode,
        }, { resetViewSupercell: true, announce: "Built coherent bilayer interface" });
      },
    }));

    // Volterra Screw / Edge Dislocation
    const disKindSel = dom("select", { id: "xm-ed-disloc-kind", className: "xm-ed-select", "aria-label": "Volterra dislocation type" }, [
      dom("option", { value: "screw", textContent: "Screw Dislocation" }),
      dom("option", { value: "edge", textContent: "Edge Dislocation" }),
    ]);
    const bMagF = makeNumField("xm-ed-disloc-b", "|b| (Å)", "2.50", "0.1");
    extCard.appendChild(dom("div", { className: "xm-ed-btn-row" }, [
      disKindSel,
      bMagF.wrap,
      dom("button", {
        type: "button",
        id: "xm-ed-btn-dislocation",
        className: "xm-btn",
        textContent: "Apply Volterra Field",
        onclick: () => {
          const kind = disKindSel.value;
          const b = parseFloat(bMagF.input.value) || 2.5;
          runSessionOp("apply_dislocation_field", {
            burgers_vector: kind === "edge" ? [b, 0, 0] : [0, 0, b],
            line_direction: [0, 0, 1],
            kind,
            poisson_ratio: 0.30,
            mode: uiState.defectRepMode,
          }, { announce: `Applied ${uiState.defectRepMode} Volterra ${kind} dislocation` });
        },
      }),
    ]));
    panel.appendChild(extCard);
  }

  // TAB 4: Validate & Export (MIC Validation, Opt-In Relaxation, Split View, History, Fidelity I/O)
  function buildTabValidateAndExport(panel) {
    const cur = sessionCurrent(activeSession);
    const val = lastValidationReport;
    const diff = activeSession.diffSummary ? activeSession.diffSummary() : null;

    // 1. Live validateStructureJS Card
    const valCard = dom("div", { className: "xm-ed-card" });
    const statusCls = val.representationMode === "schematic"
      ? "schem"
      : !val.isValid
      ? "err"
      : val.warnings.length
      ? "warn"
      : "ok";
    const statusTxt = val.representationMode === "schematic"
      ? "Schematic Illustration Mode"
      : val.isValid
      ? "Geometrically Valid (Zero Clashes)"
      : `Clash Alert (${val.clashingPairs.length} pair(s))`;
    valCard.appendChild(dom("div", { className: "xm-ed-card-title" }, [
      dom("span", { textContent: "Live Geometric & MIC Validation" }),
    ]));
    valCard.appendChild(dom("div", { id: "xm-ed-val-status", className: `xm-ed-banner ${statusCls}`, textContent: statusTxt }));

    valCard.appendChild(dom("div", { className: "xm-ed-kv-grid" }, [
      dom("div", { className: "xm-ed-kv" }, [
        dom("span", { className: "xm-ed-kv-k", textContent: "Formula & Sites" }),
        dom("span", { className: "xm-ed-kv-v", textContent: `${val.formula || "—"} (${val.atomCount})` }),
      ]),
      dom("div", { className: "xm-ed-kv" }, [
        dom("span", { className: "xm-ed-kv-k", textContent: "Volume" }),
        dom("span", { className: "xm-ed-kv-v", textContent: val.volume !== null && val.volume !== undefined ? `${Number(val.volume).toFixed(2)} Å³` : "Aperiodic" }),
      ]),
      dom("div", { className: "xm-ed-kv" }, [
        dom("span", { className: "xm-ed-kv-k", textContent: "d_min (MIC)" }),
        dom("span", { className: "xm-ed-kv-v", textContent: val.minDistance !== null && val.minDistance !== undefined ? `${Number(val.minDistance).toFixed(3)} Å` : "—" }),
      ]),
      dom("div", { className: "xm-ed-kv" }, [
        dom("span", { className: "xm-ed-kv-k", textContent: "Wigner-Seitz 2r_WS" }),
        dom("span", { className: "xm-ed-kv-v", textContent: val.wsDiameter !== null && val.wsDiameter !== undefined ? `${Number(val.wsDiameter).toFixed(2)} Å${val.periodicImageWarning ? " (<8Å!)" : ""}` : "—" }),
      ]),
    ]));

    if (val.warnings.length > 0) {
      for (const w of val.warnings) {
        valCard.appendChild(dom("div", { className: "xm-ed-banner warn", textContent: w }));
      }
    }

    if (val.clashingPairs && val.clashingPairs.length > 0) {
      const clashList = dom("div", { className: "xm-ed-list", "aria-label": "Clashing atom pairs" });
      val.clashingPairs.slice(0, 10).forEach((pair) => {
        const i = Array.isArray(pair) ? pair[0] : pair.i;
        const j = Array.isArray(pair) ? pair[1] : pair.j;
        const d = Array.isArray(pair) ? pair[2] : pair.distance;
        const sidI = cur.site_ids[i] ?? i;
        const sidJ = cur.site_ids[j] ?? j;
        clashList.appendChild(dom("button", {
          type: "button",
          className: "xm-ed-list-item",
          textContent: `${cur.symbols[i]}#${sidI} – ${cur.symbols[j]}#${sidJ}: ${Number(d).toFixed(3)} Å (Select Pair)`,
          onclick: () => {
            uiState.selectedSiteIds = [sidI, sidJ];
            refreshInspectorAndOverlays();
          },
        }));
      });
      valCard.appendChild(clashList);
    }

    valCard.appendChild(dom("p", {
      className: "xm-ed-note",
      id: "xm-ed-val-disclaimer",
      textContent: val.disclaimer,
    }));
    panel.appendChild(valCard);

    // 2. Synchronized Pristine vs. Modified Split View & Operation History
    const diffCard = dom("div", { className: "xm-ed-card" });
    const splitOn = bridge.getSplitDiffState().enabled;
    diffCard.appendChild(dom("div", { className: "xm-ed-card-title" }, [
      dom("span", { textContent: "Pristine vs. Modified & History" }),
      dom("button", {
        type: "button",
        id: "xm-ed-split-toggle-tab",
        className: `xm-btn${splitOn ? " active" : ""}`,
        "aria-pressed": splitOn ? "true" : "false",
        textContent: splitOn ? "Exit Split Diff" : "Split Diff View",
        onclick: () => setSplitDiff(!splitOn),
      }),
    ]));
    if (diff) {
      const pF = diff.pristineFormula || diff.pristine_formula || "";
      const cF = diff.currentFormula || diff.current_formula || "";
      const dN = diff.deltaAtomCount ?? diff.delta_atom_count ?? 0;
      const dV = diff.deltaVolume ?? diff.delta_volume ?? 0;
      diffCard.appendChild(dom("div", {
        className: "xm-ed-banner",
        textContent: `Pristine ${pF} → Current ${cF} | ΔN=${dN >= 0 ? "+" : ""}${dN} | ΔV=${dV >= 0 ? "+" : ""}${Number(dV).toFixed(2)} Å³ | Ops=${sessionHistory(activeSession).length}`,
      }));
    }

    const hist = sessionHistory(activeSession);
    const redoSt = sessionRedoStack(activeSession);
    if (hist.length || redoSt.length) {
      const histList = dom("div", { className: "xm-ed-list", "aria-label": "Applied edit operations" });
      hist.forEach((opRec, idx) => {
        histList.appendChild(dom("div", {
          className: "xm-ed-list-item",
          textContent: `#${idx + 1} ${opRec.summary || opRec.op}`,
        }));
      });
      diffCard.appendChild(histList);
    }
    panel.appendChild(diffCard);

    // 3. Opt-In Structural Relaxation Recipe Panel
    const rlxCard = dom("div", { className: "xm-ed-card" });
    rlxCard.appendChild(dom("h3", { className: "xm-ed-card-title", textContent: "Opt-In Structural Relaxation Recipe" }));
    rlxCard.appendChild(dom("p", {
      className: "xm-ed-note",
      textContent:
        "Browser edits are unrelaxed geometric constructions. No force field is ever run silently; configure an explicit Python xm.relax_structure(...) script below.",
    }));

    const calcSel = dom("select", {
      id: "xm-ed-relax-calc",
      className: "xm-ed-select",
      "aria-label": "ASE or MLIP calculator for opt-in relaxation",
      value: uiState.relaxCalc,
      onchange: (e) => { uiState.relaxCalc = e.target.value; renderActiveEditorTab(); bridge.refreshPythonSnippet(); },
    }, [
      dom("option", { value: "emt", textContent: "ASE EMT (Cu/Ag/Au/Pt/Ni/Pd/Al)" }),
      dom("option", { value: "mace", textContent: "MACE-MP-0 Foundation MLIP" }),
      dom("option", { value: "chgnet", textContent: "CHGNet Universal Potential" }),
      dom("option", { value: "sevennet", textContent: "SevenNet MLIP" }),
    ]);
    calcSel.value = uiState.relaxCalc;

    const optSel = dom("select", {
      id: "xm-ed-relax-opt",
      className: "xm-ed-select",
      "aria-label": "Geometry optimizer",
      onchange: (e) => { uiState.relaxOpt = e.target.value; renderActiveEditorTab(); bridge.refreshPythonSnippet(); },
    }, [
      dom("option", { value: "BFGS", textContent: "BFGS" }),
      dom("option", { value: "LBFGS", textContent: "LBFGS" }),
      dom("option", { value: "FIRE", textContent: "FIRE" }),
    ]);
    optSel.value = uiState.relaxOpt;

    const fmaxF = makeNumField("xm-ed-relax-fmax", "fmax (eV/Å)", uiState.relaxFmax, "0.01", { min: "0.001" });
    fmaxF.input.addEventListener("change", () => {
      uiState.relaxFmax = Math.max(0.001, parseFloat(fmaxF.input.value) || 0.05);
      renderActiveEditorTab();
      bridge.refreshPythonSnippet();
    });

    const rlxCellCb = dom("input", {
      id: "xm-ed-relax-cell",
      type: "checkbox",
      checked: uiState.relaxCell,
      "aria-label": "Relax unit cell vectors with FrechetCellFilter",
      onchange: (e) => { uiState.relaxCell = e.target.checked; renderActiveEditorTab(); bridge.refreshPythonSnippet(); },
    });
    const rlxAppCb = dom("input", {
      id: "xm-ed-relax-append",
      type: "checkbox",
      checked: uiState.appendRelaxToSnippet,
      "aria-label": "Include opt-in relaxation block in main Copy Python snippet",
      onchange: (e) => { uiState.appendRelaxToSnippet = e.target.checked; bridge.refreshPythonSnippet(); },
    });

    rlxCard.appendChild(dom("div", { className: "xm-ed-btn-grid2" }, [calcSel, optSel]));
    rlxCard.appendChild(dom("div", { className: "xm-ed-btn-row" }, [
      fmaxF.wrap,
      dom("label", { className: "xm-ed-check-inline", for: "xm-ed-relax-cell" }, [rlxCellCb, dom("span", { textContent: "Relax Cell" })]),
    ]));
    rlxCard.appendChild(dom("label", { className: "xm-ed-check-inline", for: "xm-ed-relax-append" }, [
      rlxAppCb,
      dom("span", { textContent: "Append to main Python snippet" }),
    ]));

    const rlxSnippet = buildRelaxationSnippetText();
    rlxCard.appendChild(dom("textarea", {
      id: "xm-ed-relax-preview",
      className: "xm-codebox",
      readonly: "readonly",
      "aria-label": "Opt-in Python relaxation workflow snippet",
      value: rlxSnippet,
    }));
    rlxCard.appendChild(dom("button", {
      type: "button",
      id: "xm-ed-copy-relax",
      className: "xm-btn",
      textContent: "Copy Relaxation Python",
      onclick: async () => {
        if (typeof navigator !== "undefined" && navigator.clipboard) {
          await navigator.clipboard.writeText(rlxSnippet);
        }
        announceStatus("Copied opt-in xm.relax_structure() snippet!");
      },
    }));
    panel.appendChild(rlxCard);

    // 4. Full-Fidelity Import / Export & Live ExportFidelityReport
    const ioCard = dom("div", { className: "xm-ed-card" });
    ioCard.appendChild(dom("h3", { className: "xm-ed-card-title", textContent: "Full-Fidelity Import & Export" }));

    const impInput = dom("input", {
      id: "xm-ed-import-file",
      type: "file",
      accept: ".cif,.poscar,.vasp,.xyz,.extxyz,.pdb,.cube,.json",
      "aria-label": "Import structure or session file",
      style: { display: "none" },
      onchange: async (e) => {
        const f = e.target.files && e.target.files[0];
        if (!f) return;
        const txt = await f.text();
        importFileText(f.name, txt);
      },
    });
    ioCard.appendChild(impInput);
    ioCard.appendChild(dom("button", {
      type: "button",
      id: "xm-ed-import-btn",
      className: "xm-btn",
      textContent: "Import CIF / POSCAR / extXYZ / PDB / CUBE / Session JSON",
      onclick: () => impInput.click(),
    }));

    const fmtSel = dom("select", {
      id: "xm-ed-export-fmt",
      className: "xm-ed-select",
      "aria-label": "Target export file format",
      onchange: (e) => {
        uiState.exportFormat = e.target.value;
        lastFidelityReport = assessFidelity(cur, uiState.exportFormat, uiState.allowDisorderExport);
        renderActiveEditorTab();
      },
    }, [
      dom("option", { value: "cif", textContent: "CIF 1.1 (.cif — preserves disorder)" }),
      dom("option", { value: "poscar", textContent: "VASP 5 POSCAR (.poscar — Selective dynamics)" }),
      dom("option", { value: "extxyz", textContent: "Extended XYZ (.extxyz — full properties)" }),
      dom("option", { value: "xyz", textContent: "Standard XYZ (.xyz — coordinates only)" }),
      dom("option", { value: "session", textContent: "StructureSession JSON (.session.json)" }),
      dom("option", { value: "python", textContent: "Reproducible Python (< 1e-12 Å .py)" }),
    ]);
    fmtSel.value = uiState.exportFormat;
    ioCard.appendChild(fmtSel);

    const fid = assessFidelity(cur, uiState.exportFormat, uiState.allowDisorderExport);
    lastFidelityReport = fid;
    const fidCls = !fid.canExport ? "err" : fid.warnings.length ? "warn" : "ok";
    const fidLines = [];
    if (!fid.canExport) fidLines.push(`BLOCKED: ${fid.blockReason}`);
    else fidLines.push(`Preserved: ${fid.preservedFields.join(", ") || "all core fields"}`);
    if (fid.droppedFields.length) fidLines.push(`Dropped: ${fid.droppedFields.join(", ")}`);
    for (const w of fid.warnings) fidLines.push(w);
    ioCard.appendChild(dom("div", {
      id: "xm-ed-fidelity-report",
      className: `xm-ed-banner ${fidCls}`,
      textContent: fidLines.join(" · "),
    }));

    if (fid.hasUnresolvedDisorder || fid.isSchematic) {
      const allowCb = dom("input", {
        id: "xm-ed-allow-disorder",
        type: "checkbox",
        checked: uiState.allowDisorderExport,
        "aria-label": "Override schematic or partial occupancy export block",
        onchange: (e) => {
          uiState.allowDisorderExport = e.target.checked;
          renderActiveEditorTab();
        },
      });
      ioCard.appendChild(dom("label", { className: "xm-ed-check-inline", for: "xm-ed-allow-disorder" }, [
        allowCb,
        dom("span", { textContent: "Allow lossy disorder collapse / schematic export (allow_disorder=True)" }),
      ]));
    }

    const triggerDownload = (fmt) => {
      try {
        const content = exportStructureString(cur, fmt, uiState.allowDisorderExport);
        const extMap = { cif: "cif", poscar: "poscar", xyz: "xyz", extxyz: "extxyz", session: "session.json", python: "py" };
        const baseName = (cur.name || structFormula(cur) || "structure").replace(/[^a-zA-Z0-9_-]/g, "_");
        const blob = new Blob([content], { type: "text/plain;charset=utf-8" });
        const link = document.createElement("a");
        link.download = `${baseName}.${extMap[fmt] || fmt}`;
        link.href = URL.createObjectURL(blob);
        link.click();
        announceStatus(`Exported ${link.download}`);
      } catch (err) {
        announceStatus(`Export blocked: ${err.message}`);
      }
    };

    ioCard.appendChild(dom("button", {
      type: "button",
      id: "xm-ed-download-selected",
      className: "xm-btn xm-btn-primary",
      disabled: !fid.canExport,
      textContent: `Download ${uiState.exportFormat.toUpperCase()}`,
      onclick: () => triggerDownload(uiState.exportFormat),
    }));

    ioCard.appendChild(dom("div", { className: "xm-ed-btn-grid2" }, [
      dom("button", { type: "button", id: "xm-ed-dl-cif", className: "xm-btn", textContent: "Export CIF", onclick: () => { uiState.exportFormat = "cif"; triggerDownload("cif"); renderActiveEditorTab(); } }),
      dom("button", { type: "button", id: "xm-ed-dl-poscar", className: "xm-btn", textContent: "Export POSCAR", onclick: () => { uiState.exportFormat = "poscar"; renderActiveEditorTab(); triggerDownload("poscar"); } }),
      dom("button", { type: "button", id: "xm-ed-dl-extxyz", className: "xm-btn", textContent: "Export extXYZ", onclick: () => { uiState.exportFormat = "extxyz"; renderActiveEditorTab(); triggerDownload("extxyz"); } }),
      dom("button", { type: "button", id: "xm-ed-dl-session", className: "xm-btn", textContent: "Session JSON", onclick: () => { uiState.exportFormat = "session"; triggerDownload("session"); renderActiveEditorTab(); } }),
    ]));
    panel.appendChild(ioCard);
  }

  function importFileText(filename, text) {
    const low = String(filename || "").toLowerCase();
    if (low.endsWith(".json")) {
      const sess = restoreSessionFromJSON(text);
      const cur = normalizeEditableStruct(sessionCurrent(sess));
      cur.name = filename.replace(/\.session\.json$|\.json$/i, "") || "session";
      bridge.loadUploadedSample(cur, true);
      activeSession = sess;
      syncAfterSessionMutation({ resetViewSupercell: true, announce: `Imported session ${filename}` });
      return cur;
    }
    if (low.endsWith(".cube")) {
      const cubeObj = parseCubeTextJS(filename, text);
      bridge.loadUploadedSample(cubeObj, true);
      announceStatus(`Imported volumetric CUBE ${filename}`);
      return cubeObj;
    }
    const io = getCrystIO();
    if (io && typeof io.parseStructureTextJS === "function") {
      const parsed = io.parseStructureTextJS(filename, text, {
        elementsTable: elemTable,
        spacegroupsTable: sgTable,
      });
      parsed.name = parsed.name || filename;
      parsed.source_sample = filename;
      bridge.loadUploadedSample(parsed, true);
      announceStatus(`Imported ${filename}`);
      return parsed;
    }
    throw new Error(`Unsupported import file ${filename}`);
  }

  // Wire Top Mode Switcher, History Toolbar & Global Keyboard Shortcuts
  const bindClick = (id, fn) => {
    const node = document.getElementById(id);
    if (node) node.addEventListener("click", fn);
  };

  bindClick("xm-mode-explore", () => setWorkspaceMode("explore"));
  bindClick("xm-mode-edit", () => setWorkspaceMode("edit"));
  bindClick("xm-side-mode-explore", () => setWorkspaceMode("explore"));
  bindClick("xm-side-mode-edit", () => setWorkspaceMode("edit"));
  bindClick("xm-mode-quick-btn", () => setWorkspaceMode(uiState.mode === "edit" ? "explore" : "edit"));

  bindClick("xm-btn-undo", () => {
    if (!sessionCanUndo(activeSession)) return;
    activeSession.undo();
    syncAfterSessionMutation({ resetViewSupercell: true, announce: "Undid last structure edit" });
  });
  bindClick("xm-btn-redo", () => {
    if (!sessionCanRedo(activeSession)) return;
    activeSession.redo();
    syncAfterSessionMutation({ resetViewSupercell: true, announce: "Redid structure edit" });
  });
  bindClick("xm-btn-reset-pristine", () => {
    activeSession.reset();
    lastDopingReport = null;
    lastDisorderReport = null;
    syncAfterSessionMutation({ resetViewSupercell: true, announce: "Reset structure to pristine" });
  });
  bindClick("xm-btn-split-diff", () => setSplitDiff(!bridge.getSplitDiffState().enabled));
  bindClick("xm-btn-multiselect", () => {
    uiState.multiSelect = !uiState.multiSelect;
    syncToolbarState();
    announceStatus(uiState.multiSelect ? "Multi-Select enabled" : "Multi-Select disabled");
  });
  bindClick("xm-btn-box-select", () => {
    const next = !bridge.getBoxSelectMode();
    bridge.setBoxSelectMode(next);
    syncToolbarState();
    announceStatus(next ? "Box Select drag mode enabled" : "Orbit drag mode restored");
  });
  bindClick("xm-btn-clear-sel", () => {
    uiState.selectedSiteIds = [];
    uiState.ghostHighlight = null;
    announceStatus("Cleared selection");
    refreshInspectorAndOverlays();
  });

  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (uiState.ptableOpen) {
        e.preventDefault();
        e.stopImmediatePropagation?.();
        closePeriodicTable();
        return;
      }
      if (bridge.getBoxSelectMode()) {
        bridge.setBoxSelectMode(false);
        syncToolbarState();
        return;
      }
    }
    const tag = (e.target && e.target.tagName) ? e.target.tagName.toLowerCase() : "";
    const inFormField = tag === "input" || tag === "select" || tag === "textarea";
    const modKey = Boolean(e.ctrlKey || e.metaKey);

    if (modKey && !inFormField && (e.key === "z" || e.key === "Z")) {
      e.preventDefault();
      if (e.shiftKey) {
        if (sessionCanRedo(activeSession)) {
          activeSession.redo();
          syncAfterSessionMutation({ resetViewSupercell: true, announce: "Redid structure edit" });
        }
      } else if (sessionCanUndo(activeSession)) {
        activeSession.undo();
        syncAfterSessionMutation({ resetViewSupercell: true, announce: "Undid last structure edit" });
      }
      return;
    }
    if (modKey && !inFormField && (e.key === "y" || e.key === "Y")) {
      if (sessionCanRedo(activeSession)) {
        e.preventDefault();
        activeSession.redo();
        syncAfterSessionMutation({ resetViewSupercell: true, announce: "Redid structure edit" });
      }
      return;
    }
    if (inFormField || uiState.ptableOpen) return;

    if (e.key === "[") {
      e.preventDefault();
      cycleSiteSelection(-1);
    } else if (e.key === "]") {
      e.preventDefault();
      cycleSiteSelection(1);
    } else if ((e.key === "Delete" || e.key === "Backspace") && uiState.selectedSiteIds.length > 0) {
      e.preventDefault();
      if (uiState.selectedSiteIds.length === 1) {
        const sid = uiState.selectedSiteIds[0];
        runSessionOp("create_vacancy", { site_id: sid }, { announce: `Created vacancy at site #${sid}` });
      } else {
        const ids = uiState.selectedSiteIds.slice();
        runSessionOp("remove_sites", { targets: ids, site_ids: ids }, { announce: `Removed ${ids.length} sites` });
      }
    }
  }, true);

  syncToolbarState();
  syncStageModeBadges();

  const editorAPI = {
    getUIState: () => uiState,
    getSession: () => activeSession,
    getSelectedSiteIds: () => uiState.selectedSiteIds.slice(),
    selectSites(ids) {
      uiState.selectedSiteIds = (ids || []).map(Number);
      uiState.ghostHighlight = null;
      refreshInspectorAndOverlays();
    },
    cycleSiteSelection,
    setWorkspaceMode,
    setActiveTab(tabId) {
      if (TAB_DEFS.some((t) => t.id === tabId)) {
        uiState.activeTab = tabId;
        if (uiState.mode !== "edit") setWorkspaceMode("edit");
        else renderActiveEditorTab();
      }
    },
    setSplitDiff,
    openPeriodicTable,
    closePeriodicTable,
    runSessionOp,
    getLastValidationReport: () => lastValidationReport,
    getLastFidelityReport: () => lastFidelityReport,
    getLastDopingReport: () => lastDopingReport,
    computeSelectionMeasurement: () => computeSelectionMeasurement(sessionCurrent(activeSession), uiState.selectedSiteIds),
    exportStructureString: (fmt, allowDis) => exportStructureString(sessionCurrent(activeSession), fmt, allowDis),
    importFileText,
    buildRelaxationSnippetText,
  };
  if (typeof window !== "undefined") window.XMStudioEditorUI = editorAPI;
  rootGlobal.XMStudioEditorUI = editorAPI;
})();

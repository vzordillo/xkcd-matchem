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

  function createSessionForStruct(structObj) {
    const clean = normalizeEditableStruct(structObj);
    const mod = getEditorSessionMod();
    if (typeof mod === "function") return new mod(clean);
    if (mod && typeof mod.StructureSessionJS === "function") {
      return new mod.StructureSessionJS(clean);
    }
    throw new Error("XMEditorSession is required for StructureSessionJS.");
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
    return {
      crystalSystem: st.cell ? "periodic" : "aperiodic",
      pointGroup: "1",
      spaceGroupNumber: (st.metadata && st.metadata.space_group_number) || null,
      spaceGroupSymbol: (st.metadata && st.metadata.space_group) || (st.cell ? "P 1" : "C1"),
      equivalentAtoms: st.symbols.map((_, i) => i),
      siteMultiplicities: st.symbols.map(() => 1),
    };
  }

  function findInterstitialCandidates(st) {
    const mod = getEditorSessionMod();
    if (mod && typeof mod.findInterstitialSitesJS === "function") {
      const out = mod.findInterstitialSitesJS(st, { max_sites: 8, grid_spacing: 0.45 });
      if (Array.isArray(out)) return out;
    }
    return [];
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
    throw new Error("XMCrystIO.validateStructureJS is required.");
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
    throw new Error("XMCrystIO.assessExportFidelityJS is required.");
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
    throw new Error("XMCrystIO.exportStructureTextJS is required.");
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
  let activeSessionFrameIdx = Number((bridge.getState() && bridge.getState().frameIdx) || 0);
  let lastValidationReport = validateCurrentStructure(sessionCurrent(activeSession), sessionPristine(activeSession));
  let lastDopingReport = null;
  let lastDisorderReport = null;
  let lastFidelityReport = assessFidelity(sessionCurrent(activeSession), uiState.exportFormat, false);

  function buildRelaxationSnippetText() {
    const mod = getEditorSessionMod();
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
    throw new Error("XMEditorSession.buildRelaxationPythonSnippetJS is required.");
  }

  function buildEditorPythonSnippet(forceSessionEmit) {
    const hist = sessionHistory(activeSession);
    const smp = bridge.getCurrentSample() || {};
    const isUploaded = Boolean(smp.is_uploaded);
    if (!forceSessionEmit && !isUploaded && hist.length === 0 && !uiState.appendRelaxToSnippet) {
      return null;
    }
    const st = bridge.getState();
    let srcExpr = null;
    if (!isUploaded && smp.source_sample) {
      const sName = String(smp.source_sample);
      const sLit = JSON.stringify(sName);
      const isVolumetric = Boolean(
        smp.iso_grid ||
        (Array.isArray(smp.isosurfaces) && smp.isosurfaces.length > 0 && /\.(cube|cub|chgcar|locpot)$/i.test(sName)) ||
        /\.(cube|cub|chgcar|locpot)$/i.test(sName)
      );
      const isMultiFrame = Array.isArray(smp.frames) && smp.frames.length > 1;
      if (isVolumetric) {
        srcExpr = `xm.load(${sLit}).atoms`;
      } else if (isMultiFrame) {
        srcExpr = `xm.load_trajectory(${sLit})[${activeSessionFrameIdx}]`;
      } else {
        srcExpr = `xm.load(${sLit})`;
      }
    }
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
        ...(plotFn === "xm.plot_slab"
          ? [
              "ax = xm.plot_slab(",
              "    atoms,",
              '    view="isometric",',
              "    camera=cam,",
              `    preset=${JSON.stringify(st.preset)},`,
              ")",
            ]
          : [
              `ax = ${plotFn}(`,
              "    atoms,",
              `    style=${JSON.stringify(st.style)},`,
              "    camera=cam,",
              `    preset=${JSON.stringify(st.preset)},`,
              ")",
            ])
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

  function computeMeasurementCalloutLayout(scPts, allPts, labelTxt, boxX, boxY, boxW, boxH) {
    const pillW = Math.max(54, String(labelTxt || "").length * 7.6 + 16);
    const pillH = 22;
    const clampXY = (px, py) => [
      Math.max(boxX + pillW * 0.5 + 8, Math.min(boxX + boxW - pillW * 0.5 - 8, px)),
      Math.max(boxY + pillH * 0.5 + 8, Math.min(boxY + boxH - pillH * 0.5 - 32, py)),
    ];
    const scoreCandidate = (px, py, prefBonus) => {
      let minClear = Infinity;
      for (const a of allPts) {
        const dx = Math.max(0, Math.abs(px - a.x) - pillW * 0.5);
        const dy = Math.max(0, Math.abs(py - a.y) - pillH * 0.5);
        const clear = Math.hypot(dx, dy) - (a.r + 7.5);
        if (clear < minClear) minClear = clear;
      }
      const edgePen =
        (px <= boxX + pillW * 0.5 + 10 || px >= boxX + boxW - pillW * 0.5 - 10 ? 12 : 0) +
        (py <= boxY + pillH * 0.5 + 10 || py >= boxY + boxH - pillH * 0.5 - 34 ? 12 : 0);
      return minClear + prefBonus - edgePen;
    };

    if (scPts.length === 2) {
      const p0 = scPts[0], p1 = scPts[1];
      const mx = 0.5 * (p0.x + p1.x), my = 0.5 * (p0.y + p1.y);
      const dx = p1.x - p0.x, dy = p1.y - p0.y;
      const len = Math.hypot(dx, dy) || 1;
      const tx = dx / len, ty = dy / len;
      const off = Math.max(30, 0.5 * (p0.r + p1.r) + 22);
      const dirs = [
        { nx: -ty, ny: tx },
        { nx: ty, ny: -tx },
        { nx: 0, ny: -1 },
        { nx: 0, ny: 1 },
      ];
      let best = null;
      for (const d of dirs) {
        const [cx, cy] = clampXY(mx + d.nx * off, my + d.ny * off);
        const sc = scoreCandidate(cx, cy, d.ny < 0 ? 4.0 : 0.0);
        if (!best || sc > best.sc) best = { px: cx, py: cy, ax: mx, ay: my, sc };
      }
      return { px: best.px, py: best.py, ax: best.ax, ay: best.ay, arc: null };
    }

    if (scPts.length === 3) {
      const p0 = scPts[0], p1 = scPts[1], p2 = scPts[2];
      const v0x = p0.x - p1.x, v0y = p0.y - p1.y;
      const v2x = p2.x - p1.x, v2y = p2.y - p1.y;
      const l0 = Math.hypot(v0x, v0y) || 1;
      const l2 = Math.hypot(v2x, v2y) || 1;
      const u0x = v0x / l0, u0y = v0y / l0;
      const u2x = v2x / l2, u2y = v2y / l2;
      let bx = -(u0x + u2x), by = -(u0y + u2y);
      let bl = Math.hypot(bx, by);
      if (bl < 1e-3) {
        bx = -u0y; by = u0x;
        if (by > 0) { bx = -bx; by = -by; }
        bl = Math.hypot(bx, by) || 1;
      }
      bx /= bl; by /= bl;
      const off = Math.max(38, p1.r + 31);
      const cands = [
        { nx: bx, ny: by, bonus: 16.0 },
        { nx: -by, ny: bx, bonus: 3.0 },
        { nx: by, ny: -bx, bonus: 3.0 },
        { nx: -bx, ny: -by, bonus: 0.0 },
      ];
      let best = null;
      for (const d of cands) {
        const [cx, cy] = clampXY(p1.x + d.nx * off, p1.y + d.ny * off);
        const sc = scoreCandidate(cx, cy, d.bonus);
        if (!best || sc > best.sc) {
          best = {
            px: cx,
            py: cy,
            ax: p1.x + d.nx * (p1.r + 7.0),
            ay: p1.y + d.ny * (p1.r + 7.0),
            sc,
          };
        }
      }
      const arcR = Math.max(10, Math.min(0.36 * Math.min(l0, l2), p1.r + 12));
      const a0 = Math.atan2(u0y, u0x);
      let da = Math.atan2(u2y, u2x) - a0;
      while (da > Math.PI) da -= 2 * Math.PI;
      while (da < -Math.PI) da += 2 * Math.PI;
      const arcPts = [];
      for (let s = 0; s <= 12; s++) {
        const th = a0 + (da * s) / 12;
        arcPts.push([p1.x + arcR * Math.cos(th), p1.y + arcR * Math.sin(th)]);
      }
      return { px: best.px, py: best.py, ax: best.ax, ay: best.ay, arc: arcPts };
    }

    // 4-atom dihedral: anchor at central torsion bond midpoint (p1--p2)
    const p1 = scPts[1], p2 = scPts[2];
    const mx = 0.5 * (p1.x + p2.x), my = 0.5 * (p1.y + p2.y);
    const dx = p2.x - p1.x, dy = p2.y - p1.y;
    const len = Math.hypot(dx, dy) || 1;
    const tx = dx / len, ty = dy / len;
    const off = Math.max(38, 0.5 * (p1.r + p2.r) + 28);
    const dirs = [
      { nx: -ty, ny: tx },
      { nx: ty, ny: -tx },
      { nx: -0.707 * (tx + ty), ny: 0.707 * (tx - ty) },
      { nx: 0.707 * (tx + ty), ny: -0.707 * (tx - ty) },
      { nx: -1, ny: 0 },
      { nx: 1, ny: 0 },
    ];
    let best = null;
    for (const d of dirs) {
      const [cx, cy] = clampXY(mx + d.nx * off, my + d.ny * off);
      const sc = scoreCandidate(cx, cy, Math.abs(d.nx) > 0.5 ? 4.0 : 0.0);
      if (!best || sc > best.sc) best = { px: cx, py: cy, ax: mx, ay: my, sc };
    }
    return { px: best.px, py: best.py, ax: best.ax, ay: best.ay, arc: null };
  }

  // Canvas Overlay Hook: Selection Rings, Periodic Ghost Halo, Split View Diffs & Measurement HUD
  bridge.onAfterPaneRender((info) => {
    const { ctx, paneRole, nAtoms, vpW, vpH, screenX, screenY, atomRadBuf, pxPerA, siteMeta, dark, ink } = info;
    if (paneRole === "pristine") {
      drawHaloPillCanvas(ctx, Math.min(vpW - 56, 56), 18, "PRISTINE", dark);
      return;
    }

    const selOrder = new Map();
    uiState.selectedSiteIds.forEach((sid, idx) => selOrder.set(Number(sid), idx + 1));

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
          const sidNum = Number(m.canonicalSiteId);
          const rOff = selOrder.has(sidNum) ? 8.5 : 4.5;
          const r = Math.max(4, atomRadBuf[k] * pxPerA) + rOff;
          ctx.save();
          ctx.beginPath();
          ctx.arc(screenX[k], screenY[k], r, 0, Math.PI * 2);
          ctx.strokeStyle = dark ? "#34D399" : "#059669";
          ctx.lineWidth = 2.3;
          ctx.stroke();
          ctx.restore();
        }
      }
    }

    const canonScreenBySid = new Map();
    const allScreenAtoms = [];
    for (let k = 0; k < nAtoms; k++) {
      const rPx = Math.max(3, atomRadBuf[k] * pxPerA);
      allScreenAtoms.push({ x: screenX[k], y: screenY[k], r: rPx });
      const m = siteMeta[k];
      if (!m) continue;
      const isCanonTile = !m.isBoundaryGhost && m.supercellIJK[0] === 0 && m.supercellIJK[1] === 0 && m.supercellIJK[2] === 0;
      if (isCanonTile && !canonScreenBySid.has(Number(m.canonicalSiteId))) {
        canonScreenBySid.set(Number(m.canonicalSiteId), { k, x: screenX[k], y: screenY[k], r: rPx });
      }
    }

    // Draw canonical selection rings & numbered 1..4 badges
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
          allScreenAtoms.push({ x: bx, y: by, r: 9.0 });
          ctx.beginPath();
          ctx.arc(bx, by, 8.5, 0, Math.PI * 2);
          ctx.fillStyle = dark ? "#2563EB" : "#1D4ED8";
          ctx.fill();
          ctx.strokeStyle = "#FFFFFF";
          ctx.lineWidth = 1.3;
          ctx.stroke();
          ctx.fillStyle = "#FFFFFF";
          ctx.font = 'bold 11.5px "Patrick Hand", system-ui, sans-serif';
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

    // Draw live geometric measurement callout along Pillar 3 outward normal
    const meas = computeSelectionMeasurement(sessionCurrent(activeSession), uiState.selectedSiteIds);
    if (meas) {
      const scPts = meas.pts.map((p) => canonScreenBySid.get(Number(p.sid))).filter(Boolean);
      if (scPts.length === meas.pts.length) {
        const haloBg = dark ? "rgba(15, 23, 42, 0.86)" : "rgba(255, 255, 255, 0.86)";
        const leaderCol = dark ? "#93C5FD" : "#1E3A8A";
        const lay = computeMeasurementCalloutLayout(
          scPts, allScreenAtoms, meas.shortLabel, 0, 0, vpW, vpH || 480
        );
        ctx.save();
        ctx.beginPath();
        ctx.moveTo(scPts[0].x, scPts[0].y);
        for (let i = 1; i < scPts.length; i++) ctx.lineTo(scPts[i].x, scPts[i].y);
        ctx.strokeStyle = haloBg;
        ctx.lineWidth = 3.2;
        ctx.stroke();
        ctx.setLineDash([5, 4]);
        ctx.strokeStyle = ink;
        ctx.lineWidth = 1.6;
        ctx.stroke();
        if (lay.arc && lay.arc.length > 1) {
          ctx.setLineDash([]);
          ctx.beginPath();
          ctx.moveTo(lay.arc[0][0], lay.arc[0][1]);
          for (let i = 1; i < lay.arc.length; i++) ctx.lineTo(lay.arc[i][0], lay.arc[i][1]);
          ctx.strokeStyle = leaderCol;
          ctx.lineWidth = 1.25;
          ctx.stroke();
        }
        if (Math.hypot(lay.px - lay.ax, lay.py - lay.ay) > 10) {
          ctx.setLineDash([]);
          ctx.beginPath();
          ctx.moveTo(lay.ax, lay.ay);
          ctx.lineTo(lay.px, lay.py);
          ctx.strokeStyle = haloBg;
          ctx.lineWidth = 2.6;
          ctx.stroke();
          ctx.strokeStyle = leaderCol;
          ctx.lineWidth = 1.15;
          ctx.stroke();
        }
        ctx.restore();
        drawHaloPillCanvas(ctx, lay.px, lay.py, meas.shortLabel, dark);
      }
    }
  });

  if (typeof bridge.onExportSVGOverlay === "function") {
    bridge.onExportSVGOverlay((svgInfo) => {
      const {
        scene,
        paneRole = "single",
        proj,
        sc,
        pxPerA,
        vpX = 0,
        vpY = 0,
        vpW,
        vpH,
        w,
        h,
        dark,
        ink,
        escXml,
        splitDiffState,
        visualRadius,
      } = svgInfo;
      const boxW = vpW !== undefined ? vpW : w;
      const boxH = vpH !== undefined ? vpH : h;
      const out = [];
      const ringCol = dark ? "#60A5FA" : "#1D4ED8";
      const pillBorderCol = dark ? "#93C5FD" : "#1E3A8A";
      const haloBg = dark ? "#0F172A" : "#FFFFFF";
      const svgPill = (px, py, txt) => {
        const pw = Math.max(54, String(txt).length * 7.6 + 16);
        const ph = 22;
        const rx = px - pw * 0.5, ry = py - ph * 0.5;
        const fg = dark ? "#F8FAFC" : "#111827";
        return (
          `<rect x="${rx.toFixed(1)}" y="${ry.toFixed(1)}" width="${pw.toFixed(1)}" height="${ph}" fill="${haloBg}" fill-opacity="0.94" stroke="${pillBorderCol}" stroke-width="1.3"/>` +
          `<text x="${px.toFixed(1)}" y="${(py + 0.5).toFixed(1)}" fill="${fg}" font-family="Patrick Hand, sans-serif" font-size="13" font-weight="bold" text-anchor="middle" dominant-baseline="central">${escXml(txt)}</text>`
        );
      };

      if (paneRole === "pristine") {
        out.push(svgPill(vpX + Math.min(boxW - 56, 56), vpY + 18, "PRISTINE"));
        return out.join("\n");
      }

      const selOrder = new Map();
      uiState.selectedSiteIds.forEach((sid, idx) => selOrder.set(Number(sid), idx + 1));

      if (paneRole === "modified") {
        out.push(svgPill(vpX + Math.min(boxW - 58, 58), vpY + 18, "MODIFIED"));
        const diff = activeSession.diffSummary ? activeSession.diffSummary() : null;
        if (diff) {
          const modSet = new Set([
            ...(diff.modifiedSiteIds || diff.modified_site_ids || []),
            ...(diff.addedSiteIds || diff.added_site_ids || []),
          ].map(Number));
          const emCol = dark ? "#34D399" : "#059669";
          for (let k = 0; k < scene.symbols.length; k++) {
            const m = scene.siteMeta && scene.siteMeta[k];
            if (!m || m.isBoundaryGhost || !modSet.has(Number(m.canonicalSiteId))) continue;
            const p2 = sc(proj[k]);
            const sidNum = Number(m.canonicalSiteId);
            const rOff = selOrder.has(sidNum) ? 8.5 : 4.5;
            const r = Math.max(4, visualRadius(scene.symbols[k]) * pxPerA) + rOff;
            out.push(`<circle cx="${p2[0].toFixed(1)}" cy="${p2[1].toFixed(1)}" r="${r.toFixed(1)}" fill="none" stroke="${emCol}" stroke-width="2.3"/>`);
          }
        }
      }

      const canonMap = new Map();
      const allSvgAtoms = [];
      for (let k = 0; k < scene.symbols.length; k++) {
        const p2 = sc(proj[k]);
        const rPx = Math.max(3, visualRadius(scene.symbols[k]) * pxPerA);
        allSvgAtoms.push({ x: p2[0], y: p2[1], r: rPx });
        const m = scene.siteMeta && scene.siteMeta[k];
        if (!m) continue;
        const isCanon = !m.isBoundaryGhost && m.supercellIJK[0] === 0 && m.supercellIJK[1] === 0 && m.supercellIJK[2] === 0;
        if (isCanon && !canonMap.has(Number(m.canonicalSiteId))) {
          canonMap.set(Number(m.canonicalSiteId), { x: p2[0], y: p2[1], r: rPx });
        }
      }

      for (const [sid, ord] of selOrder.entries()) {
        const pt = canonMap.get(sid);
        if (!pt) continue;
        out.push(`<circle cx="${pt.x.toFixed(1)}" cy="${pt.y.toFixed(1)}" r="${(pt.r + 5.5).toFixed(1)}" fill="none" stroke="${haloBg}" stroke-width="4.2"/>`);
        out.push(`<circle cx="${pt.x.toFixed(1)}" cy="${pt.y.toFixed(1)}" r="${(pt.r + 5.5).toFixed(1)}" fill="none" stroke="${ringCol}" stroke-width="2.4"/>`);
        if (selOrder.size >= 2 && ord <= 4) {
          const bx = pt.x + (pt.r + 7) * 0.72;
          const by = pt.y - (pt.r + 7) * 0.72;
          allSvgAtoms.push({ x: bx, y: by, r: 9.0 });
          const badgeFill = dark ? "#2563EB" : "#1D4ED8";
          out.push(`<circle cx="${bx.toFixed(1)}" cy="${by.toFixed(1)}" r="8.5" fill="${badgeFill}" stroke="#FFFFFF" stroke-width="1.3"/>`);
          out.push(`<text x="${bx.toFixed(1)}" y="${(by + 0.5).toFixed(1)}" fill="#FFFFFF" font-family="Patrick Hand, sans-serif" font-size="11.5" font-weight="bold" text-anchor="middle" dominant-baseline="central">${ord}</text>`);
        }
      }

      // Periodic ghost -> canonical resolution highlight in SVG
      const gh = uiState.ghostHighlight;
      if (gh && gh.renderIndex < scene.symbols.length && scene.siteMeta) {
        const gk = gh.renderIndex;
        const gm = scene.siteMeta[gk];
        const canon = canonMap.get(Number(gh.canonicalSiteId));
        if (gm && Number(gm.canonicalSiteId) === Number(gh.canonicalSiteId)) {
          const gp = sc(proj[gk]);
          const gr = Math.max(3.5, visualRadius(scene.symbols[gk]) * pxPerA) + 6.0;
          out.push(`<circle cx="${gp[0].toFixed(1)}" cy="${gp[1].toFixed(1)}" r="${gr.toFixed(1)}" fill="none" stroke="${ink}" stroke-width="3.4" stroke-dasharray="5,3"/>`);
          out.push(`<circle cx="${gp[0].toFixed(1)}" cy="${gp[1].toFixed(1)}" r="${gr.toFixed(1)}" fill="none" stroke="#D97706" stroke-width="2.2" stroke-dasharray="5,3"/>`);
          if (canon && Math.hypot(canon.x - gp[0], canon.y - gp[1]) > 6) {
            const connCol = dark ? "#FBBF24" : "#B45309";
            out.push(`<line x1="${gp[0].toFixed(1)}" y1="${gp[1].toFixed(1)}" x2="${canon.x.toFixed(1)}" y2="${canon.y.toFixed(1)}" stroke="${connCol}" stroke-width="1.6" stroke-dasharray="4,4"/>`);
          }
        }
      }

      // Live geometric measurement callout along Pillar 3 outward normal in SVG
      const meas = computeSelectionMeasurement(sessionCurrent(activeSession), uiState.selectedSiteIds);
      if (meas) {
        const pts = meas.pts.map((p) => canonMap.get(Number(p.sid))).filter(Boolean);
        if (pts.length === meas.pts.length) {
          const lay = computeMeasurementCalloutLayout(
            pts, allSvgAtoms, meas.shortLabel, vpX, vpY, boxW, boxH
          );
          const polyStr = pts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
          out.push(`<polyline fill="none" points="${polyStr}" stroke="${haloBg}" stroke-opacity="0.86" stroke-width="3.2"/>`);
          out.push(`<polyline fill="none" points="${polyStr}" stroke="${ink}" stroke-width="1.6" stroke-dasharray="5,4"/>`);
          if (lay.arc && lay.arc.length > 1) {
            const arcStr = lay.arc.map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ");
            out.push(`<polyline fill="none" points="${arcStr}" stroke="${pillBorderCol}" stroke-width="1.25"/>`);
          }
          if (Math.hypot(lay.px - lay.ax, lay.py - lay.ay) > 10) {
            out.push(`<line x1="${lay.ax.toFixed(1)}" y1="${lay.ay.toFixed(1)}" x2="${lay.px.toFixed(1)}" y2="${lay.py.toFixed(1)}" stroke="${haloBg}" stroke-opacity="0.86" stroke-width="2.6"/>`);
            out.push(`<line x1="${lay.ax.toFixed(1)}" y1="${lay.ay.toFixed(1)}" x2="${lay.px.toFixed(1)}" y2="${lay.py.toFixed(1)}" stroke="${pillBorderCol}" stroke-width="1.15"/>`);
          }
          out.push(svgPill(lay.px, lay.py, meas.shortLabel));
        }
      }

      if (paneRole === "modified" && splitDiffState && splitDiffState.enabled && splitDiffState.diffLabel) {
        out.push(svgPill(vpX + Math.max(boxW * 0.5, 165), vpY + 18, splitDiffState.diffLabel));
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
    activeSessionFrameIdx = Number((bridge.getState() && bridge.getState().frameIdx) || 0);
    uiState.selectedSiteIds = [];
    uiState.ghostHighlight = null;
    uiState.interstitialCandidates = [];
    uiState.slabTerminations = [];
    lastDopingReport = null;
    lastDisorderReport = null;
    syncSplitDiffBridge();
    recomputeReportsAndRefreshUI();
    bridge.refreshPythonSnippet();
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
    for (const w of fid.warnings) {
      if (w !== fid.blockReason) fidLines.push(w);
    }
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
      cur.is_uploaded = true;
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

  const trajSliderEl = document.getElementById("xm-traj-slider");
  if (trajSliderEl) {
    trajSliderEl.addEventListener("input", () => {
      if (sessionHistory(activeSession).length === 0) {
        activeSessionFrameIdx = Number((bridge.getState() && bridge.getState().frameIdx) || 0);
        activeSession = createSessionForStruct(bridge.getBaseData());
        recomputeReportsAndRefreshUI();
        bridge.refreshPythonSnippet();
      }
    });
  }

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

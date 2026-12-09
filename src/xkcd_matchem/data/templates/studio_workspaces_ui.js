/* Copyright 2026 xkcd-matchem contributors
 * Licensed under the Apache License, Version 2.0.
 * Milestone 5 Multi-Workspace Studio Shell (3D Structure, 2D Plots & Spectra,
 * Synchronized Trajectory Sparklines, and .xkcdmc.json Project Reproducibility).
 */
(() => {
  const rootGlobal = typeof globalThis !== "undefined" ? globalThis : window;
  const winObj = typeof window !== "undefined" ? window : rootGlobal;
  const bridge = winObj.XMStudioBridge || rootGlobal.XMStudioBridge;
  if (!bridge || typeof document === "undefined") return;

  const DEG2RAD = Math.PI / 180;
  const BOHR_A = 0.529177210544;
  const EV_TO_KCAL = 23.06054783;
  const EV_TO_KJ = 96.48533212;
  const EV_A3_TO_GPA = 160.2176634;

  const OKABE_ITO = [
    "#0072B2", "#D55E00", "#009E73", "#CC79A7",
    "#E69F00", "#56B4E9", "#F0E442",
  ];
  const OKABE_ITO_DARK = [
    "#56B4E9", "#FF8C42", "#34D399", "#F472B6",
    "#FBBF24", "#93C5FD", "#FDE047",
  ];

  const XRD_SOURCES = [
    { id: "CuKa", label: "Cu Kα (1.5406 Å)", lambda: 1.54059313 },
    { id: "MoKa", label: "Mo Kα (0.7107 Å)", lambda: 0.71073 },
    { id: "CoKa", label: "Co Kα (1.7890 Å)", lambda: 1.78897 },
    { id: "AgKa", label: "Ag Kα (0.5594 Å)", lambda: 0.55941 },
    { id: "custom", label: "Custom Synchrotron λ", lambda: 1.54059313 },
  ];

  const PLOT_FAMILIES = [
    {
      id: "xrd",
      datasetKind: "xrd",
      label: "1. Live Powder XRD (from active 3D crystal)",
      sciNote:
        "Kinematical Bragg diffraction (nλ = 2d_hkl sin θ) using 9-parameter " +
        "Cromer–Mann neutral atomic form factors f_j(sin θ / λ), occupancy-" +
        "weighted site_species structure factors |F_hkl|², and Lorentz–" +
        "polarization (1 + cos²2θ)/(sin²θ cos θ). Shorter Mo Kα (0.7107 Å) " +
        "compresses reflections to lower 2θ than Cu Kα (1.5406 Å); neglects " +
        "dynamical extinction and anomalous f' + i f'' dispersion.",
    },
    {
      id: "spectrum",
      datasetKind: "spectrum",
      label: "2. IR / Raman / UV-Vis Spectrum",
      sciNote:
        "Vibrational & optical stick transitions broadened by pseudo-Voigt " +
        "profiles η·L(x) + (1−η)·G(x) (η ∈ [0, 1], FWHM > 0). FTIR convention " +
        "inverts wavenumber (4000 → 400 cm⁻¹); transition sticks render " +
        "behind the envelope (Six-Pillar Depth Rule).",
    },
    {
      id: "nmr",
      datasetKind: "nmr",
      label: "3. ¹H NMR Multiplet",
      sciNote:
        "First-order weak-coupling spin splitting (|Δδ·ν₀| ≫ |J|) separates " +
        "sub-lines by Δδ = J (Hz) / ν₀ (MHz) in ppm with Pascal binomial " +
        "intensities and normalized step integrals; δ runs downfield-left to " +
        "TMS (0 ppm) right.",
    },
    {
      id: "xps",
      datasetKind: "xps",
      label: "4. XPS Core-Level (Shirley)",
      sciNote:
        "Core-level X-ray photoelectron spectrum with iterative Proctor–" +
        "Sherwood–Shirley inelastic background proportional to integrated " +
        "higher-kinetic-energy intensity above background (BE inverted " +
        "high → low eV).",
    },
    {
      id: "bands_dos",
      datasetKind: "bands_dos",
      label: "5. Electronic Bands & DOS",
      sciNote:
        "Kohn–Sham electronic dispersion E(k) − E_F and total density of " +
        "states shifted to E_F = 0 eV with straight high-symmetry k-path " +
        "dividers. Note: standard semilocal GGA underestimates fundamental " +
        "quasiparticle band gaps.",
    },
    {
      id: "cohp_phonons",
      datasetKind: "cohp",
      label: "6. COHP & Phonons",
      sciNote:
        "Crystal Orbital Hamilton Population (−pCOHP > 0 bonding right of 0; " +
        "< 0 antibonding left) and harmonic phonon dispersion ω(q) in THz " +
        "(ω < 0 imaginary modes indicate dynamical lattice instability).",
    },
    {
      id: "electrochem",
      datasetKind: "cv",
      label: "7. Electrochemistry (CV / Tafel / Battery)",
      sciNote:
        "Reversible 1e⁻ Nernstian cyclic voltammetry exhibits ΔE_p ≈ 57 mV " +
        "at 298 K; Butler–Volmer Tafel slope holds in the activation-controlled " +
        "regime (|η| ≳ 50–100 mV); galvanostatic V(Q) & dQ/dV resolve two-" +
        "phase plateaus as sharp differential capacity peaks.",
    },
    {
      id: "thermo",
      datasetKind: "eos",
      label: "8. Thermodynamics (Hull / Birch–Murnaghan EOS / Volcano / Defects)",
      sciNote:
        "3rd-order Eulerian Birch–Murnaghan EOS fits (V₀, E₀, B₀ in GPa via " +
        "1 eV/Å³ = 160.2177 GPa, B₀'); T = 0 K convex hull connects E_hull = 0 " +
        "ground states; Sabatier volcano & q₁/q₂ defect envelopes annotate " +
        "kinks strictly in theme ink.",
    },
    {
      id: "reaction",
      datasetKind: "reaction_profile",
      label: "9. Reaction / NEB Profile",
      sciNote:
        "Minimum-energy path (Climbing-Image NEB) connecting reactants through " +
        "a first-order saddle point (TS), reporting forward activation barrier " +
        "E_a = E_TS − E_R and reaction energy ΔE (1 eV = 23.061 kcal/mol = " +
        "96.485 kJ/mol).",
    },
    {
      id: "parity",
      datasetKind: "parity",
      label: "10. MLIP Parity & Uncertainty",
      sciNote:
        "Machine-learning interatomic potential predictions vs. DFT reference " +
        "values around the straight y = x exact-parity guide with MAE/RMSE " +
        "diagnostics and optional ±1σ epistemic uncertainty bars.",
    },
  ];

  // Safe DOM helper (never embeds raw HTML input tags in JS string literals)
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

  function announce(msg) {
    const el = document.getElementById("xm-status");
    if (el) el.textContent = String(msg || "");
  }

  function getPlots2D() {
    return winObj.XMPlots2D || rootGlobal.XMPlots2D || null;
  }

  function getEditorUI() {
    return winObj.XMStudioEditorUI || rootGlobal.XMStudioEditorUI || null;
  }

  function getEditorSessionMod() {
    return winObj.XMEditorSession || rootGlobal.XMEditorSession || null;
  }

  function getThemeCtx() {
    const st = bridge.getState();
    const pTable = (typeof bridge.getPresetsTable === "function" && bridge.getPresetsTable()) || {};
    const pName = (st && st.preset) || "classic";
    const cfg = pTable[pName] || { bg: "#FFFFFF", wiggle: 1.0, ink: "#222222" };
    const mod = getPlots2D();
    const plotPreset = mod && typeof mod.getThemePresetJS === "function" ? mod.getThemePresetJS(pName) : null;
    const rawBg = String((st && st.background) || cfg.bg || "#FFFFFF").toUpperCase();
    const isDefaultPresetBg = rawBg === String(cfg.bg || "#FFFFFF").toUpperCase();
    const bg = (isDefaultPresetBg && plotPreset ? String(plotPreset.axes_facecolor) : rawBg).toUpperCase();
    const customBg = isDefaultPresetBg ? null : bg;
    const dark = bridge.isDarkBg(bg);
    const ink = (plotPreset && plotPreset.ink_color) || cfg.ink || (dark ? "#F3F4F6" : "#222222");
    const baseLw = pName === "poster" || pName === "talk_16x9" || pName === "talk_dark" ? 2.4 : 2.0;
    return {
      preset: pName,
      bg,
      customBg,
      dark,
      ink,
      paperHalo: bg,
      guideColor: dark ? "rgba(226, 232, 240, 0.42)" : "rgba(71, 85, 105, 0.45)",
      precise: Boolean(st && st.precise),
      wiggle: st && st.precise ? 0 : Number(st ? st.wiggle : cfg.wiggle || 1.0),
      seriesColors: dark ? OKABE_ITO_DARK : OKABE_ITO,
      sw: {
        frame: baseLw * 1.06,
        primary: baseLw * 1.0,
        overlay: baseLw * 0.70,
        leader: baseLw * 0.60,
        guide: baseLw * 0.52,
      },
    };
  }

  function escXml(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function formatSymbolsFormula(symbols, fallback = "Crystal") {
    if (!Array.isArray(symbols) || symbols.length === 0) return fallback;
    const edMod = getEditorSessionMod();
    if (edMod && typeof edMod.formatHillFormulaJS === "function") {
      const hill = edMod.formatHillFormulaJS(symbols);
      if (hill) return hill;
    }
    const counts = {};
    for (const rawSym of symbols) {
      const s = String(rawSym || "").trim();
      if (s) counts[s] = (counts[s] || 0) + 1;
    }
    if (typeof bridge.formatFormulaJS === "function") {
      const f = bridge.formatFormulaJS(counts);
      if (f) return f;
    }
    const keys = Object.keys(counts);
    const order = counts.C
      ? ["C", ...(counts.H ? ["H"] : []), ...keys.filter((k) => k !== "C" && k !== "H").sort()]
      : keys.sort();
    return order.map((k) => (counts[k] > 1 ? `${k}${counts[k]}` : k)).join("") || fallback;
  }

  function wrapPyLongKwArg(arg, inner) {
    const line = `${inner}${arg},`;
    if (line.length <= 78 || !/^[a-z_]+=".*"$/.test(arg)) return line;
    const eq = arg.indexOf("=");
    const key = arg.slice(0, eq + 1);
    const val = JSON.parse(arg.slice(eq + 1));
    const chunkLen = Math.max(18, 72 - inner.length - 6);
    const chunks = [];
    for (let i = 0; i < val.length; i += chunkLen) {
      chunks.push(`${inner}    ${JSON.stringify(val.slice(i, i + chunkLen))}`);
    }
    return `${inner}${key}(\n${chunks.join("\n")}\n${inner}),`;
  }

  function wrapPyCall(prefix, callee, args, indent = "") {
    const single = `${indent}${prefix}${callee}(${args.join(", ")})`;
    if (single.length <= 78 && args.every((a) => !a.includes("\n"))) {
      return single;
    }
    const inner = `${indent}    `;
    return `${indent}${prefix}${callee}(\n${args.map((a) => wrapPyLongKwArg(a, inner)).join("\n")}\n${indent})`;
  }

  function formatPyNumList(nums, decimals = 3) {
    return `[${nums.map((v) => Number(v).toFixed(decimals)).join(", ")}]`;
  }

  function wrapPyArrayAssign(varName, nums, decimals = 3, indent = "") {
    const items = nums.map((v) => Number(v).toFixed(decimals));
    const single = `${indent}${varName} = [${items.join(", ")}]`;
    if (single.length <= 78) return single;
    const lines = [`${indent}${varName} = [`];
    let cur = `${indent}    `;
    for (let i = 0; i < items.length; i++) {
      const tok = `${items[i]},`;
      const cand = cur.trim().length === 0 ? `${cur}${tok}` : `${cur} ${tok}`;
      if (cand.length > 76 && cur.trim().length > 0) {
        lines.push(cur);
        cur = `${indent}    ${tok}`;
      } else {
        cur = cand;
      }
    }
    if (cur.trim().length > 0) lines.push(cur);
    lines.push(`${indent}]`);
    return lines.join("\n");
  }

  // -------------------------------------------------------------------------
  // Active Structure & Periodic Crystal Lookup (for Live Powder XRD)
  // -------------------------------------------------------------------------
  function getActiveEditedStructure() {
    const edUI = getEditorUI();
    if (edUI && typeof edUI.getSession === "function") {
      const sess = edUI.getSession();
      if (sess) {
        const cur = sess.currentAtoms || sess.current_atoms ||
          (typeof sess.getCurrentAtoms === "function" ? sess.getCurrentAtoms() : null);
        if (cur && Array.isArray(cur.symbols) && cur.symbols.length) {
          return cur;
        }
      }
    }
    return bridge.getBaseData();
  }

  function resolvePeriodicCrystalForXRD() {
    const active = getActiveEditedStructure();
    if (active && active.cell && active.symbols && active.symbols.length) {
      return { struct: active, isFallback: false, sourceSample: (bridge.getCurrentSample() || {}).source_sample || null };
    }
    const samples = bridge.getSamples() || [];
    const cryst = samples.find((s) => s && s.cell && s.source_sample === "nacl.cif") ||
      samples.find((s) => s && s.cell && s.source_sample === "si_diamond.cif") ||
      samples.find((s) => s && s.cell);
    if (cryst) {
      return { struct: cryst, isFallback: true, sourceSample: cryst.source_sample || "nacl.cif" };
    }
    // Single-scene non-periodic export fallback: canonical diamond Si8 (a = 5.4309 A)
    const a = 5.4309;
    const f = [
      [0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0],
      [0.25, 0.25, 0.25], [0.25, 0.75, 0.75], [0.75, 0.25, 0.75], [0.75, 0.75, 0.25],
    ];
    return {
      isFallback: true,
      sourceSample: "si_diamond.cif",
      struct: {
        name: "Si8 (si_diamond.cif fallback)",
        symbols: Array(8).fill("Si"),
        positions: f.map((u) => [u[0] * a, u[1] * a, u[2] * a]),
        cell: [[a, 0, 0], [0, a, 0], [0, 0, a]],
        pbc: [true, true, true],
      },
    };
  }

  // -------------------------------------------------------------------------
  // Quantitative Wave-1 Fallback Solvers (delegate to window.XMPlots2D first!)
  // -------------------------------------------------------------------------
  /* @xm-standalone-start */
  function cromerMannFactorFallback(sym, sInvA) {
    const s2 = sInvA * sInvA;
    if (sym === "H") {
      const hPref = Math.pow(2 * Math.PI * BOHR_A, 2);
      return 1.0 / Math.pow(1.0 + hPref * s2, 2);
    }
    const cmTable = winObj.XM_CROMER_MANN || rootGlobal.XM_CROMER_MANN || (bridge.getPayload() && bridge.getPayload().cromer_mann) || {};
    const c = cmTable[sym] || cmTable.Si || [6.2915, 3.0353, 1.9891, 1.541, 2.4386, 32.3337, 0.6785, 81.6937, 1.1407];
    return (
      c[8] +
      c[0] * Math.exp(-c[4] * s2) +
      c[1] * Math.exp(-c[5] * s2) +
      c[2] * Math.exp(-c[6] * s2) +
      c[3] * Math.exp(-c[7] * s2)
    );
  }
  /* @xm-standalone-end */

  function computeXRDUnified(struct, opts) {
    const mod = getPlots2D();
    const wavelength = Number(opts.wavelength || 1.54059313);
    const tMin = Number(opts.twoThetaMin ?? 10.0);
    const tMax = Number(opts.twoThetaMax ?? 90.0);
    const fwhm = Math.max(0.05, Number(opts.fwhm || 0.35));
    const eta = Math.max(0, Math.min(1, Number(opts.eta ?? 0.5)));

    if (mod && typeof mod.computeXRDJS === "function") {
      const res = mod.computeXRDJS(struct, {
        wavelength,
        twoThetaRange: [tMin, tMax],
        two_theta_range: [tMin, tMax],
        twoThetaMin: tMin,
        twoThetaMax: tMax,
        xMin: tMin,
        xMax: tMax,
        fwhm,
        eta,
        cromerMannTable: winObj.XM_CROMER_MANN || rootGlobal.XM_CROMER_MANN,
      });
      if (res) {
        const xs = Array.from(res.twoTheta || res.two_theta || res.x || []);
        const ys = Array.from(res.intensity || res.intensities || res.profile || res.y || []);
        const rawPeaks = res.peaks || res.sticks || res.reflections || [];
        const peaks = rawPeaks.map((p) => ({
          x: Number(p.twoTheta ?? p.two_theta ?? p.position ?? p.x ?? 0),
          y: Number(p.intensity ?? p.y ?? 0),
          label: String(p.label || (Array.isArray(p.hkl) ? `(${p.hkl.join("")})` : "")),
          hkl: p.hkl || null,
        }));
        if (xs.length && ys.length) return { x: xs, y: ys, peaks };
      }
    }

    /* @xm-standalone-start:return { x: [tMin, tMax], y: [0, 0], peaks: [] }; */
    // Exact reciprocal-lattice fallback using PAYLOAD.cromer_mann
    const cell = struct.cell;
    const invT = bridge.inv3x3(cell);
    if (!invT) return { x: [tMin, tMax], y: [0, 0], peaks: [] };
    // Reciprocal vectors b_i (without 2*pi): rows of (cell^-1)^T -> columns of cell^-1
    const b0 = [invT[0][0], invT[1][0], invT[2][0]];
    const b1 = [invT[0][1], invT[1][1], invT[2][1]];
    const b2 = [invT[0][2], invT[1][2], invT[2][2]];
    const fracs = struct.positions.map((pos) => bridge.matVec3T(invT, pos));
    const gMax = (2.0 * Math.sin((Math.min(178, tMax) * 0.5) * DEG2RAD)) / wavelength;
    const n0 = Math.min(14, Math.ceil(gMax * bridge.norm3(cell[0])) + 1);
    const n1 = Math.min(14, Math.ceil(gMax * bridge.norm3(cell[1])) + 1);
    const n2 = Math.min(14, Math.ceil(gMax * bridge.norm3(cell[2])) + 1);

    const grouped = new Map();
    for (let h = -n0; h <= n0; h++) {
      for (let k = -n1; k <= n1; k++) {
        for (let l = -n2; l <= n2; l++) {
          if (h === 0 && k === 0 && l === 0) continue;
          const gx = h * b0[0] + k * b1[0] + l * b2[0];
          const gy = h * b0[1] + k * b1[1] + l * b2[1];
          const gz = h * b0[2] + k * b1[2] + l * b2[2];
          const gLen = Math.hypot(gx, gy, gz);
          if (gLen <= 1e-9 || gLen > gMax) continue;
          const sinTh = 0.5 * wavelength * gLen;
          if (sinTh <= 0 || sinTh >= 0.999999) continue;
          const th = Math.asin(sinTh);
          const twoTh = (2.0 * th) / DEG2RAD;
          if (twoTh < tMin || twoTh > tMax) continue;

          const sVal = sinTh / wavelength;
          let fRe = 0;
          let fIm = 0;
          for (let j = 0; j < fracs.length; j++) {
            const sp = struct.site_species && struct.site_species[j];
            let fj = 0;
            if (sp && typeof sp === "object") {
              for (const [elSym, occ] of Object.entries(sp)) {
                fj += Number(occ) * cromerMannFactorFallback(elSym, sVal);
              }
            } else {
              const occ = struct.occupancies ? Number(struct.occupancies[j]) : 1.0;
              fj = occ * cromerMannFactorFallback(struct.symbols[j], sVal);
            }
            const phase = 2.0 * Math.PI * (h * fracs[j][0] + k * fracs[j][1] + l * fracs[j][2]);
            fRe += fj * Math.cos(phase);
            fIm += fj * Math.sin(phase);
          }
          const f2 = fRe * fRe + fIm * fIm;
          if (f2 < 1e-8) continue;
          const cos2Th = Math.cos(2.0 * th);
          const lp = (1.0 + cos2Th * cos2Th) / (sinTh * sinTh * Math.cos(th));
          const rawI = f2 * lp;
          const bucket = Math.round(twoTh * 1000);
          const prev = grouped.get(bucket);
          const scoreHkl = (h >= 0 ? 4 : 0) + (k >= 0 ? 2 : 0) + (l >= 0 ? 1 : 0);
          if (!prev) {
            grouped.set(bucket, { xSum: twoTh * rawI, iSum: rawI, hkl: [h, k, l], score: scoreHkl });
          } else {
            prev.xSum += twoTh * rawI;
            prev.iSum += rawI;
            if (scoreHkl > prev.score) {
              prev.hkl = [h, k, l];
              prev.score = scoreHkl;
            }
          }
        }
      }
    }
    const rawList = Array.from(grouped.values()).map((g) => ({
      x: g.xSum / g.iSum,
      rawI: g.iSum,
      hkl: g.hkl,
      label: `(${g.hkl[0]}${g.hkl[1]}${g.hkl[2]})`,
    }));
    const maxI = rawList.reduce((m, p) => Math.max(m, p.rawI), 1e-12);
    const peaks = rawList
      .map((p) => ({ x: p.x, y: (p.rawI / maxI) * 100.0, hkl: p.hkl, label: p.label }))
      .filter((p) => p.y >= 0.5)
      .sort((a, b) => a.x - b.x);

    const nPts = 640;
    const xs = [];
    const ys = [];
    const sig = fwhm / (2.0 * Math.sqrt(2.0 * Math.log(2.0)));
    const hwhm = 0.5 * fwhm;
    for (let i = 0; i < nPts; i++) {
      const xv = tMin + ((tMax - tMin) * i) / (nPts - 1);
      xs.push(xv);
      let yv = 0;
      for (const pk of peaks) {
        const dx = xv - pk.x;
        if (Math.abs(dx) > fwhm * 9) continue;
        const gPart = Math.exp(-0.5 * (dx / sig) * (dx / sig));
        const lPart = 1.0 / (1.0 + (dx / hwhm) * (dx / hwhm));
        yv += pk.y * (eta * lPart + (1.0 - eta) * gPart);
      }
      ys.push(yv);
    }
    const maxY = ys.reduce((m, v) => Math.max(m, v), 1e-12);
    return { x: xs, y: ys.map((v) => (v / maxY) * 100.0), peaks };
    /* @xm-standalone-end */
  }

  function computeShirleyFallback(be, counts) {
    const mod = getPlots2D();
    if (mod && typeof mod.computeShirleyBackgroundJS === "function") {
      const res = mod.computeShirleyBackgroundJS(be, counts, { tol: 1e-6, maxIter: 80 });
      if (Array.isArray(res)) return res;
      if (res && (res.background || res.shirley)) return Array.from(res.background || res.shirley);
    }
    /* @xm-standalone-start:return counts.slice(); */
    const n = counts.length;
    if (n < 2) return counts.slice();
    const yLeft = counts[0];
    const yRight = counts[n - 1];
    let bg = counts.map(() => yRight);
    for (let iter = 0; iter < 60; iter++) {
      const cum = new Array(n).fill(0);
      for (let i = n - 2; i >= 0; i--) {
        const step = Math.abs(be[i] - be[i + 1]) || 1;
        const hAvg = 0.5 * (Math.max(0, counts[i] - bg[i]) + Math.max(0, counts[i + 1] - bg[i + 1]));
        cum[i] = cum[i + 1] + hAvg * step;
      }
      const tot = cum[0] || 1e-12;
      let maxDiff = 0;
      const next = new Array(n);
      for (let i = 0; i < n; i++) {
        next[i] = yRight + (yLeft - yRight) * (cum[i] / tot);
        maxDiff = Math.max(maxDiff, Math.abs(next[i] - bg[i]));
      }
      bg = next;
      if (maxDiff < 1e-6) break;
    }
    return bg;
    /* @xm-standalone-end */
  }

  function evalBirchMurnaghanCurve(vols, v0, e0, b0Gpa, b0Prime) {
    const vMin = Math.min(...vols);
    const vMax = Math.max(...vols);
    const fitX = [];
    const fitY = [];
    const b0Ev = b0Gpa / EV_A3_TO_GPA;
    for (let i = 0; i < 80; i++) {
      const v = vMin + ((vMax - vMin) * i) / 79;
      const f = 0.5 * (Math.pow(v0 / v, 2 / 3) - 1);
      const ev = e0 + 4.5 * v0 * b0Ev * f * f * (1.0 + f * (b0Prime - 4.0));
      fitX.push(v);
      fitY.push(ev);
    }
    return { fitX, fitY };
  }

  function fitBirchMurnaghanUnified(vols, engs) {
    const mod = getPlots2D();
    if (mod && typeof mod.fitBirchMurnaghanJS === "function") {
      const res = mod.fitBirchMurnaghanJS(vols, engs);
      if (res && Number.isFinite(res.v0 ?? res.V0)) {
        const v0 = Number(res.v0 ?? res.V0);
        const e0 = Number(res.e0 ?? res.E0);
        const b0Gpa = Number(res.b0_gpa ?? res.b0Gpa ?? res.B0_GPa ?? res.B0 ?? 138.0);
        const b0Prime = Number(res.b0_prime ?? res.b0Prime ?? res.B0_prime ?? res.Bp ?? 4.8);
        const rx = res.fitX || res.volumes_fit || (res.curve && res.curve.x);
        const ry = res.fitY || res.energies_fit || (res.curve && res.curve.y);
        const fallbackCurve = (Array.isArray(rx) && Array.isArray(ry) && rx.length >= 2)
          ? { fitX: Array.from(rx), fitY: Array.from(ry) }
          : evalBirchMurnaghanCurve(vols, v0, e0, b0Gpa, b0Prime);
        return { v0, e0, b0Gpa, b0Prime, ...fallbackCurve };
      }
    }
    /* @xm-standalone-start:return { v0: vols[0], e0: engs[0], b0Gpa: 138.0, b0Prime: 4.8, fitX: vols.slice(), fitY: engs.slice() }; */
    // Quadratic strain f = 0.5 * ((V0_est / V)^(2/3) - 1) least-squares fit
    let minIdx = 0;
    for (let i = 1; i < engs.length; i++) if (engs[i] < engs[minIdx]) minIdx = i;
    let v0 = vols[minIdx];
    let e0 = engs[minIdx];
    let b0Gpa = 138.0;
    const b0Prime = 4.8;
    const vMin = Math.min(...vols);
    const vMax = Math.max(...vols);
    for (let step = 0; step < 3; step++) {
      let bestErr = Infinity;
      const span = (vMax - vMin) * Math.pow(0.25, step);
      for (let k = -24; k <= 24; k++) {
        const vc = Math.max(1e-3, v0 + (k / 24) * span);
        const fs = vols.map((v) => 0.5 * (Math.pow(vc / v, 2 / 3) - 1));
        // Fit E(f) = e0 + c2 * f^2 + c3 * f^3 (f=0 is minimum -> c1=0)
        let s00 = vols.length, s02 = 0, s03 = 0, s22 = 0, s23 = 0, s33 = 0;
        let y0 = 0, y2 = 0, y3 = 0;
        for (let i = 0; i < fs.length; i++) {
          const f2 = fs[i] * fs[i];
          const f3 = f2 * fs[i];
          s02 += f2; s03 += f3; s22 += f2 * f2; s23 += f2 * f3; s33 += f3 * f3;
          y0 += engs[i]; y2 += engs[i] * f2; y3 += engs[i] * f3;
        }
        const inv = bridge.inv3x3([[s00, s02, s03], [s02, s22, s23], [s03, s23, s33]]);
        if (!inv) continue;
        const coef = bridge.matVec3T(inv, [y0, y2, y3]);
        // matVec3T multiplies M^T * v; symmetric matrix so M^T == M!
        if (coef[1] <= 0) continue;
        let err = 0;
        for (let i = 0; i < fs.length; i++) {
          const pred = coef[0] + coef[1] * fs[i] * fs[i] + coef[2] * fs[i] * fs[i] * fs[i];
          err += (pred - engs[i]) * (pred - engs[i]);
        }
        if (err < bestErr) {
          bestErr = err;
          v0 = vc;
          e0 = coef[0];
          b0Gpa = ((2.0 * coef[1]) / (9.0 * vc)) * EV_A3_TO_GPA;
        }
      }
    }
    const fitX = [];
    const fitY = [];
    for (let i = 0; i < 80; i++) {
      const v = vMin + ((vMax - vMin) * i) / 79;
      const f = 0.5 * (Math.pow(v0 / v, 2 / 3) - 1);
      const b0Ev = b0Gpa / EV_A3_TO_GPA;
      const ev = e0 + 4.5 * v0 * b0Ev * f * f * (1.0 + f * (b0Prime - 4.0));
      fitX.push(v);
      fitY.push(ev);
    }
    return { v0, e0, b0Gpa, b0Prime, fitX, fitY };
    /* @xm-standalone-end */
  }

  // -------------------------------------------------------------------------
  // State for All 4 Workspaces & .xkcdmc.json Project Store
  // -------------------------------------------------------------------------
  const wsState = {
    activeWorkspace: "structure", // "structure" | "plots2d" | "trajectory" | "project"
    plot2d: {
      family: "xrd",
      subkind: "default",
      uploadedDataset: null,
      inspectIdx: 0,
      customTitle: "",
      customXLabel: "",
      customYLabel: "",
      showGrid: false,
      showUncertainty: true,
      // Family-specific physical parameters
      xrdSource: "CuKa",
      xrdLambda: 1.54059313,
      xrdMin2Theta: 10.0,
      xrdMax2Theta: 90.0,
      xrdFwhm: 0.35,
      xrdEta: 0.50,
      xrdTopPeaks: 5,
      specFwhm: 18.0,
      specProfile: "voigt",
      specEta: 0.60,
      specInvertX: true,
      specShowSticks: true,
      nmrFreqMHz: 400.0,
      nmrLwHz: 1.6,
      nmrShowIntegrals: true,
      xpsShowShirley: true,
      xpsShowComponents: true,
      xpsInvertX: true,
      bandsEfShift: 0.0,
      bandsEMin: -6.0,
      bandsEMax: 6.0,
      cohpMode: "cohp", // "cohp" | "phonons"
      echemMode: "cv", // "cv" | "tafel" | "battery" | "dqdv"
      thermoMode: "eos", // "eos" | "hull_2d" | "volcano" | "defect_formation"
      rxnUnit: "eV",
      rxnAnnotateTs: true,
    },
    traj: {
      metric: "delta_e", // "delta_e" | "rmsd" | "distance"
      pingPong: false,
      pingDir: 1,
      orbitMode: "static", // "static" | "orbit360"
      orbitFrames: 24,
      orbitStepIdx: 0,
      orbitPlaying: false,
      baseAzimuth: -118.0,
      emitNebPlot: true,
      lastMetrics: null,
    },
    project: {
      title: "xkcd-matchem Reproducible Studio Project",
      description: "Offline atomistic structures, 2D spectra/plots, and reproducible Python workflow.",
      savedPlots: [], // Array of { sceneId, datasetId, title, plotType, dataset, params }
      extraStructures: {},
      rasterImports: [],
      composition: {
        template: "single_panel",
        width_mm: 180.0,
        height_mm: 120.0,
        panels: [],
        characters: [],
        annotations: [],
      },
      guiOnlyTransforms: [],
    },
  };

  let orbitTimer = null;
  let lastBuiltPlotSpec = null;

  // -------------------------------------------------------------------------
  // Curated 10-Family Scientific Plot Specs Builder
  // -------------------------------------------------------------------------
  function buildUploadedPlotSpec(up) {
    const xs = up.x || [];
    const ys = up.y || [];
    const leadSeries = {
      label: up.seriesLabel || up.name || "Data",
      x: xs,
      y: ys,
      tier: "primary",
      colorIdx: 0,
    };
    return {
      family: wsState.plot2d.family,
      datasetKind: up.kind || "spectrum",
      title: wsState.plot2d.customTitle || up.title || up.name || "Uploaded 2D Dataset",
      xLabel: wsState.plot2d.customXLabel || up.xLabel || "x",
      yLabel: wsState.plot2d.customYLabel || up.yLabel || "y",
      invertX: Boolean(up.invertX),
      series: [leadSeries, ...(up.extraSeries || [])],
      sticks: up.sticks || [],
      vGuides: up.vGuides || [],
      hGuides: up.hGuides || [{ y: 0, label: "" }],
      annotations: up.annotations || [],
      rawDataset: up.rawDataset && up.rawDataset.kind && up.rawDataset.data
        ? up.rawDataset
        : {
            kind: up.kind || "spectrum",
            name: up.name || "uploaded_dataset",
            units: { x: up.xUnit || "", y: up.yUnit || "" },
            provenance: `Local browser file upload (${up.filename || "custom"})`,
            data: { x: xs, y: ys, x_label: up.xLabel || "x", y_label: up.yLabel || "y" },
          },
    };
  }

  function buildActivePlot2DSpec() {
    const p2 = wsState.plot2d;
    if (p2.uploadedDataset) {
      return buildUploadedPlotSpec(p2.uploadedDataset);
    }
    const fam = p2.family;

    if (fam === "xrd") {
      const resolved = resolvePeriodicCrystalForXRD();
      const st = resolved.struct;
      const formula = formatSymbolsFormula(st.symbols, st.name || "Crystal");
      const xrd = computeXRDUnified(st, {
        wavelength: p2.xrdLambda,
        twoThetaMin: p2.xrdMin2Theta,
        twoThetaMax: p2.xrdMax2Theta,
        fwhm: p2.xrdFwhm,
        eta: p2.xrdEta,
      });
      const topPeaks = xrd.peaks.slice().sort((a, b) => b.y - a.y).slice(0, Math.max(0, p2.xrdTopPeaks));
      return {
        family: "xrd",
        datasetKind: "xrd",
        isFallbackCrystal: resolved.isFallback,
        sourceSample: resolved.sourceSample,
        formula,
        title: p2.customTitle || `Powder XRD — ${formula} (λ = ${p2.xrdLambda.toFixed(4)} Å)`,
        xLabel: p2.customXLabel || "Diffraction Angle 2θ (deg)",
        yLabel: p2.customYLabel || "Relative Intensity (0–100)",
        invertX: false,
        xDomain: [p2.xrdMin2Theta, p2.xrdMax2Theta],
        yDomain: [0, 112],
        series: [{ label: `${formula} I(2θ)`, x: xrd.x, y: xrd.y, tier: "primary", colorIdx: 0 }],
        sticks: xrd.peaks.map((pk) => ({ x: pk.x, y: pk.y })),
        hGuides: [{ y: 0 }],
        vGuides: [],
        annotations: topPeaks.map((pk) => ({
          x: pk.x,
          y: pk.y,
          text: `${pk.label} ${pk.x.toFixed(1)}°`,
        })),
        summaryMetric: topPeaks[0]
          ? `Strongest Bragg reflection ${topPeaks[0].label} at 2θ = ${topPeaks[0].x.toFixed(2)}°`
          : "No Bragg reflections in selected 2θ window",
        rawDataset: {
          kind: "xrd",
          name: `${formula}_xrd`,
          units: { x: "deg", y: "rel_intensity", wavelength_A: p2.xrdLambda },
          provenance: resolved.isFallback ? `Fallback crystal (${resolved.sourceSample})` : "Live active 3D crystal",
          params: {
            two_theta_range: [p2.xrdMin2Theta, p2.xrdMax2Theta],
            label_peaks: p2.xrdTopPeaks,
          },
          data: {
            two_theta: xrd.x.filter((_, i) => i % 4 === 0).map((v) => Number(v.toFixed(3))),
            intensity: xrd.y.filter((_, i) => i % 4 === 0).map((v) => Number(v.toFixed(3))),
            two_theta_range: [p2.xrdMin2Theta, p2.xrdMax2Theta],
            peaks: topPeaks.map((pk) => ({
              position: Number(pk.x.toFixed(3)),
              intensity: Number(pk.y.toFixed(2)),
              label: pk.label,
            })),
            wavelength: p2.xrdLambda,
            fwhm: p2.xrdFwhm,
          },
        },
      };
    }

    if (fam === "spectrum") {
      // Aspirin FTIR characteristic vibrational modes (cm^-1)
      const irPeaks = [
        { x: 3005, y: 44, label: "O-H / C-H" },
        { x: 1754, y: 96, label: "Ester C=O" },
        { x: 1688, y: 100, label: "Acid C=O" },
        { x: 1606, y: 58, label: "Aryl C=C" },
        { x: 1306, y: 74, label: "C-O stretch" },
        { x: 1188, y: 88, label: "Acyl C-O" },
        { x: 916, y: 42, label: "O-H bend" },
        { x: 756, y: 51, label: "o-C6H4" },
      ];
      const xMin = 550, xMax = 3650, nPts = 420;
      const fwhm = Math.max(4, p2.specFwhm);
      const eta = p2.specProfile === "gaussian" ? 0 : (p2.specProfile === "lorentzian" ? 1 : p2.specEta);
      const mod = getPlots2D();
      let xs = [], ys = [];
      if (mod && typeof mod.broadenSpectrumJS === "function") {
        const bRes = mod.broadenSpectrumJS(irPeaks, {
          xMin, xMax, nPoints: nPts, fwhm, profile: p2.specProfile, eta,
        });
        if (bRes && Array.isArray(bRes.x || bRes.wavenumber) && Array.isArray(bRes.y || bRes.intensity)) {
          xs = Array.from(bRes.x || bRes.wavenumber);
          ys = Array.from(bRes.y || bRes.intensity);
        }
      }
      if (!xs.length) {
        const sig = fwhm / (2 * Math.sqrt(2 * Math.log(2)));
        const hw = 0.5 * fwhm;
        for (let i = 0; i < nPts; i++) {
          const xv = xMin + ((xMax - xMin) * i) / (nPts - 1);
          xs.push(xv);
          let yv = 0;
          for (const pk of irPeaks) {
            const dx = xv - pk.x;
            const g = Math.exp(-0.5 * (dx / sig) * (dx / sig));
            const l = 1 / (1 + (dx / hw) * (dx / hw));
            yv += pk.y * (eta * l + (1 - eta) * g);
          }
          ys.push(yv);
        }
      }
      return {
        family: "spectrum",
        datasetKind: "spectrum",
        title: p2.customTitle || "Aspirin Vibrational IR Spectrum",
        xLabel: p2.customXLabel || "Wavenumber ν̃ (cm⁻¹)",
        yLabel: p2.customYLabel || "Absorbance (arb. units)",
        invertX: Boolean(p2.specInvertX),
        series: [{ label: "FTIR Envelope", x: xs, y: ys, tier: "primary", colorIdx: 0 }],
        sticks: p2.specShowSticks ? irPeaks.map((p) => ({ x: p.x, y: p.y * 0.88 })) : [],
        hGuides: [{ y: 0 }],
        vGuides: [],
        annotations: irPeaks.slice(1, 6).map((p) => ({ x: p.x, y: p.y, text: `${p.label} (${p.x})` })),
        summaryMetric: `8 IR modes, FWHM = ${fwhm.toFixed(1)} cm⁻¹ (${p2.specProfile})`,
        rawDataset: {
          kind: "spectrum",
          name: "aspirin_ir",
          units: { x: "cm^-1", y: "arb. units" },
          provenance: "Curated Aspirin vibrational benchmark",
          params: {
            show_sticks: Boolean(p2.specShowSticks),
            invert_x: Boolean(p2.specInvertX),
            annotate_peaks: 5,
          },
          data: {
            peaks: irPeaks.map((p) => ({ position: p.x, intensity: p.y, label: p.label })),
            positions: irPeaks.map((p) => p.x),
            intensities: irPeaks.map((p) => p.y),
            labels: irPeaks.map((p) => p.label),
            x_min: xMin,
            x_max: xMax,
            n_points: nPts,
            x_label: p2.customXLabel || "Wavenumber ν̃ (cm⁻¹)",
            y_label: p2.customYLabel || "Absorbance (arb. units)",
            modality: "ir",
            fwhm,
            eta,
            profile: p2.specProfile === "voigt" ? "lorentzian" : p2.specProfile,
            invert_x: Boolean(p2.specInvertX),
          },
        },
      };
    }

    if (fam === "nmr") {
      const nu0 = Math.max(60, p2.nmrFreqMHz);
      const dJ = 7.0 / nu0;
      const lwPpm = Math.max(0.4, p2.nmrLwHz) / nu0;
      const mod = getPlots2D();
      let xs = [], normY = [];
      if (mod && typeof mod.expandNMRMultipletJS === "function") {
        const nRes = mod.expandNMRMultipletJS(
          [
            { shift: 3.69, multiplicity: "q", jHz: 7.0, integral: 2, label: "CH2" },
            { shift: 2.61, multiplicity: "s", jHz: 0.0, integral: 1, label: "OH" },
            { shift: 1.22, multiplicity: "t", jHz: 7.0, integral: 3, label: "CH3" },
          ],
          { freqMHz: nu0, ppmMin: -0.2, ppmMax: 4.4, lineWidthHz: p2.nmrLwHz }
        );
        if (nRes && Array.isArray(nRes.x || nRes.ppm) && Array.isArray(nRes.y || nRes.intensity)) {
          xs = Array.from(nRes.x || nRes.ppm);
          const rawY = Array.from(nRes.y || nRes.intensity);
          const mY = Math.max(...rawY, 1e-9);
          normY = rawY.map((v) => (v / mY) * 100);
        }
      }
      const nPts = xs.length || 520;
      if (!xs.length) {
        const lines = [
          { x: 3.69 - 1.5 * dJ, h: 0.25 }, { x: 3.69 - 0.5 * dJ, h: 0.75 },
          { x: 3.69 + 0.5 * dJ, h: 0.75 }, { x: 3.69 + 1.5 * dJ, h: 0.25 },
          { x: 2.61, h: 0.65 },
          { x: 1.22 - dJ, h: 0.75 }, { x: 1.22, h: 1.50 }, { x: 1.22 + dJ, h: 0.75 },
          { x: 0.0, h: 0.22 },
        ];
        const ys = [];
        for (let i = 0; i < nPts; i++) {
          const ppm = -0.2 + (4.6 * i) / (nPts - 1);
          xs.push(ppm);
          let yv = 0;
          for (const ln of lines) {
            const dx = (ppm - ln.x) / (0.5 * lwPpm);
            yv += ln.h / (1 + dx * dx);
          }
          ys.push(yv);
        }
        const maxY = Math.max(...ys, 1e-9);
        normY = ys.map((v) => (v / maxY) * 100);
      }
      const series = [{ label: `¹H (${nu0.toFixed(0)} MHz)`, x: xs, y: normY, tier: "primary", colorIdx: 0 }];
      if (p2.nmrShowIntegrals) {
        let revAcc = 0;
        const stepArr = new Array(xs.length);
        for (let i = xs.length - 1; i >= 0; i--) {
          revAcc += xs[i] > 0.15 ? normY[i] : 0;
          stepArr[i] = revAcc;
        }
        const totI = Math.max(revAcc, 1e-9);
        series.push({
          label: "Integral (2H : 1H : 3H)",
          x: xs,
          y: stepArr.map((v) => 12 + (v / totI) * 72),
          tier: "overlay",
          colorIdx: 2,
        });
      }
      return {
        family: "nmr",
        datasetKind: "nmr",
        title: p2.customTitle || `Ethanol ¹H NMR (${nu0.toFixed(0)} MHz, J = 7.0 Hz)`,
        xLabel: p2.customXLabel || "Chemical Shift δ (ppm)",
        yLabel: p2.customYLabel || "Normalized Signal",
        invertX: true,
        series,
        sticks: [],
        hGuides: [{ y: 0 }],
        vGuides: [{ x: 0.0, label: "TMS" }],
        annotations: [
          { x: 3.69, y: 66, text: "CH₂ (q, 2H)" },
          { x: 2.61, y: 54, text: "OH (s, 1H)" },
          { x: 1.22, y: 98, text: "CH₃ (t, 3H)" },
        ],
        summaryMetric: `Ethanol q/s/t splitting Δδ = ${(dJ * 1000).toFixed(1)} ppb at ${nu0.toFixed(0)} MHz`,
        rawDataset: {
          kind: "nmr",
          name: "ethanol_1h_nmr",
          units: { x: "ppm", J: "Hz", spectrometer_mhz: nu0 },
          provenance: "Analytical first-order ¹H NMR ethanol benchmark",
          data: {
            shifts_ppm: [3.69, 2.61, 1.22],
            couplings_hz: [7.0, 0.0, 7.0],
            multiplicities: ["q", "s", "t"],
            integrals: [2.0, 1.0, 3.0],
            labels: ["CH2", "OH", "CH3"],
            spectrometer_mhz: nu0,
            show_integrals: Boolean(p2.nmrShowIntegrals),
          },
        },
      };
    }

    if (fam === "xps") {
      // C 1s core-level XPS (C-C 284.8 eV, C-O 286.4 eV, O-C=O 288.9 eV)
      const comps = [
        { pos: 284.8, amp: 82, sig: 0.55, label: "C-C (284.8 eV)" },
        { pos: 286.4, amp: 38, sig: 0.58, label: "C-O (286.4 eV)" },
        { pos: 288.9, amp: 29, sig: 0.60, label: "O-C=O (288.9 eV)" },
      ];
      const nPts = 180;
      const be = [], rawPeak = [];
      for (let i = 0; i < nPts; i++) {
        const x = 292.0 - (10.0 * i) / (nPts - 1); // descending BE 292 -> 282 eV
        be.push(x);
        let pSum = 0;
        for (const c of comps) {
          const dx = (x - c.pos) / c.sig;
          pSum += c.amp * Math.exp(-0.5 * dx * dx);
        }
        rawPeak.push(pSum);
      }
      // Synthetic inelastic step + raw envelope -> iterative Shirley recovery
      let stepAcc = 0;
      const counts = new Array(nPts);
      for (let i = nPts - 1; i >= 0; i--) {
        stepAcc += rawPeak[i] * 0.012;
        counts[i] = 10.0 + stepAcc + rawPeak[i];
      }
      const shirley = computeShirleyFallback(be, counts);
      const series = [{ label: "C 1s Measured Envelope", x: be, y: counts, tier: "primary", colorIdx: 0 }];
      if (p2.xpsShowShirley) {
        series.push({ label: "Shirley Background", x: be, y: shirley, tier: "overlay", colorIdx: 1, dashed: true });
      }
      if (p2.xpsShowComponents) {
        comps.forEach((c, ci) => {
          series.push({
            label: c.label,
            x: be,
            y: be.map((x, idx) => shirley[idx] + c.amp * Math.exp(-0.5 * Math.pow((x - c.pos) / c.sig, 2))),
            tier: "overlay",
            colorIdx: (ci + 2) % 6,
          });
        });
      }
      return {
        family: "xps",
        datasetKind: "xps",
        title: p2.customTitle || "XPS C 1s Core-Level Deconvolution (Shirley)",
        xLabel: p2.customXLabel || "Binding Energy (eV)",
        yLabel: p2.customYLabel || "Counts / s (arb. units)",
        invertX: Boolean(p2.xpsInvertX),
        series,
        sticks: [],
        hGuides: [],
        vGuides: [],
        annotations: comps.map((c) => ({ x: c.pos, y: c.amp + 24, text: c.label })),
        summaryMetric: "3 C 1s chemical states + converged Shirley inelastic background",
        rawDataset: {
          kind: "xps",
          name: "c1s_xps",
          units: { x: "eV", y: "counts/s" },
          provenance: "C 1s core-level Shirley benchmark",
          params: {
            invert_x: Boolean(p2.xpsInvertX),
            show_shirley: Boolean(p2.xpsShowShirley),
            show_components: Boolean(p2.xpsShowComponents),
            show_residuals: false,
          },
          data: {
            binding_energy: be.map((v) => Number(v.toFixed(3))),
            intensity: counts.map((v) => Number(v.toFixed(3))),
            component_specs: comps.map((c) => ({
              center: c.pos,
              amplitude: c.amp,
              fwhm: Number((c.sig * 2.35482).toFixed(3)),
              profile: "gaussian",
              label: c.label,
            })),
            show_shirley: Boolean(p2.xpsShowShirley),
            show_components: Boolean(p2.xpsShowComponents),
            show_residuals: false,
            x_label: p2.customXLabel || "Binding Energy (eV)",
            y_label: p2.customYLabel || "Counts / s (arb. units)",
            invert_x: Boolean(p2.xpsInvertX),
          },
        },
      };
    }

    if (fam === "bands_dos") {
      // Diamond Si Kohn-Sham bands along L - Gamma - X (VBM = 0.00 eV, indirect gap ~ 1.12 eV)
      const dEf = Number(p2.bandsEfShift || 0);
      const ks = [];
      const vb1 = [], vb2 = [], cb1 = [], cb2 = [];
      const nK = 81;
      for (let i = 0; i < nK; i++) {
        const k = (2.0 * i) / (nK - 1); // 0=L, 1=Gamma, 2=X
        ks.push(k);
        const dg = k - 1.0;
        vb1.push(-1.2 - 2.1 * dg * dg + 1.2 * Math.exp(-6 * dg * dg) - dEf);
        vb2.push(0.0 - 2.9 * dg * dg - dEf);
        const xWell = Math.exp(-14 * Math.pow(k - 1.85, 2));
        cb1.push(3.4 - 1.1 * Math.cos((k - 1) * 1.6) - 2.025 * xWell - dEf);
        cb2.push(4.2 + 0.9 * dg * dg - dEf);
      }
      const siDosE = [
        -12.0, -10.5, -9.0, -7.5, -6.0, -4.5, -3.5, -2.5, -1.5, -0.7, -0.25,
        0.0, 0.5, 1.12, 1.55, 2.1, 2.8, 3.6, 4.5, 5.5, 6.5,
      ].map((e) => Number((e - dEf).toFixed(3)));
      const siDosVal = [
        0.05, 0.55, 1.05, 1.45, 1.85, 1.32, 1.62, 2.25, 2.18, 1.35, 0.42,
        0.0, 0.0, 0.0, 0.52, 1.28, 1.86, 1.72, 1.24, 0.68, 0.22,
      ];
      return {
        family: "bands_dos",
        datasetKind: "bands_dos",
        title: p2.customTitle || "Silicon Electronic Bands & DOS (L–Γ–X)",
        xLabel: p2.customXLabel || "Wavevector k (L → Γ → X)",
        yLabel: p2.customYLabel || "E − E_F (eV)",
        invertX: false,
        yDomain: [p2.bandsEMin, p2.bandsEMax],
        customXTicks: [
          { x: 0.0, label: "L" },
          { x: 1.0, label: "Γ" },
          { x: 2.0, label: "X" },
        ],
        series: [
          { label: "Valence 1", x: ks, y: vb1, tier: "primary", colorIdx: 0 },
          { label: "Valence VBM", x: ks, y: vb2, tier: "primary", colorIdx: 0 },
          { label: "Conduction CBM", x: ks, y: cb1, tier: "primary", colorIdx: 1 },
          { label: "Conduction 2", x: ks, y: cb2, tier: "overlay", colorIdx: 1 },
        ],
        sticks: [],
        hGuides: [{ y: 0.0, label: "E_F = 0" }],
        vGuides: [{ x: 1.0, label: "" }],
        annotations: [
          { x: 1.0, y: 0.0 - dEf, text: "VBM (Γ)" },
          { x: 1.85, y: 1.12 - dEf, text: "CBM (Δ, E_g ≈ 1.12 eV)" },
        ],
        summaryMetric: `Indirect gap E_g ≈ 1.12 eV (Γ → 0.85 ΓX), ΔE_F = ${dEf.toFixed(2)} eV`,
        rawDataset: {
          kind: "bands_dos",
          name: "si_bands_dos",
          units: { x: "k_path", y: "eV" },
          provenance: "Bundled Silicon electronic bands & DOS benchmark (si_qe_bands.dat, si_qe_dos.dat)",
          params: {
            ylim: [p2.bandsEMin, p2.bandsEMax],
            shift_fermi: false,
          },
          data: {
            k_distances: ks.map((v) => Number(v.toFixed(3))),
            eigenvalues: ks.map((_, ki) => [vb1[ki], vb2[ki], cb1[ki], cb2[ki]].map((v) => Number(v.toFixed(3)))),
            fermi_energy: 0.0,
            k_ticks: [0.0, 1.0, 2.0],
            k_labels: ["L", "Γ", "X"],
            energies: siDosE,
            dos_energies: siDosE,
            total_dos: siDosVal,
            dos_fermi_energy: 0.0,
            ylim: [p2.bandsEMin, p2.bandsEMax],
          },
        },
      };
    }

    if (fam === "cohp_phonons") {
      if (p2.cohpMode === "phonons") {
        const qs = [], ta = [], la = [], to = [], lo = [];
        for (let i = 0; i <= 60; i++) {
          const q = (2.0 * i) / 60; // 0=Gamma, 1=X, 2=L
          qs.push(q);
          const s = q <= 1 ? Math.sin(0.5 * Math.PI * q) : 0.85 + 0.15 * Math.cos(Math.PI * (q - 1));
          ta.push(4.5 * s);
          la.push(12.2 * s);
          to.push(15.6 - 1.9 * s * s);
          lo.push(15.6 - 0.8 * s);
        }
        return {
          family: "cohp_phonons",
          datasetKind: "phonons",
          title: p2.customTitle || "Silicon Harmonic Phonon Dispersion ω(q)",
          xLabel: p2.customXLabel || "Phonon Wavevector q (Γ → X → L)",
          yLabel: p2.customYLabel || "Frequency ω (THz)",
          customXTicks: [{ x: 0, label: "Γ" }, { x: 1, label: "X" }, { x: 2, label: "L" }],
          series: [
            { label: "TA", x: qs, y: ta, tier: "primary", colorIdx: 0 },
            { label: "LA", x: qs, y: la, tier: "primary", colorIdx: 2 },
            { label: "TO", x: qs, y: to, tier: "primary", colorIdx: 1 },
            { label: "LO", x: qs, y: lo, tier: "overlay", colorIdx: 3 },
          ],
          sticks: [],
          hGuides: [{ y: 0, label: "ω = 0" }],
          vGuides: [{ x: 1.0 }],
          annotations: [{ x: 0.08, y: 15.6, text: "Γ optical 15.6 THz" }],
          summaryMetric: "0 imaginary modes (ω ≥ 0 THz across Γ–X–L)",
          rawDataset: {
            kind: "phonons",
            name: "si_phonons",
            units: { x: "q_path", y: "THz" },
            provenance: "Silicon harmonic phonon benchmark (si_phonon_bands.yaml)",
            data: {
              q_distances: qs.map((v) => Number(v.toFixed(3))),
              frequencies: qs.map((_, qi) => [ta[qi], la[qi], to[qi], lo[qi]].map((v) => Number(v.toFixed(3)))),
              q_ticks: [0.0, 1.0, 2.0],
              q_labels: ["G", "X", "L"],
            },
          },
        };
      }
      // Fe-C -pCOHP bonding (< E_F) vs antibonding (> -1 eV)
      const es = [], mCohp = [];
      for (let i = 0; i <= 80; i++) {
        const e = -8.0 + (12.0 * i) / 80;
        es.push(e);
        const bonding = 2.4 * Math.exp(-Math.pow((e + 4.8) / 1.1, 2)) + 1.1 * Math.exp(-Math.pow((e + 2.4) / 0.8, 2));
        const anti = -1.65 * Math.exp(-Math.pow((e - 0.6) / 1.0, 2));
        mCohp.push(bonding + anti);
      }
      return {
        family: "cohp_phonons",
        datasetKind: "cohp",
        title: p2.customTitle || "Fe–C Chemical Bonding (−pCOHP)",
        xLabel: p2.customXLabel || "Energy E − E_F (eV)",
        yLabel: p2.customYLabel || "−pCOHP (bonding > 0)",
        series: [{ label: "Fe–C −pCOHP", x: es, y: mCohp, tier: "primary", colorIdx: 0 }],
        sticks: [],
        hGuides: [{ y: 0, label: "0" }],
        vGuides: [{ x: 0, label: "E_F" }],
        annotations: [
          { x: -4.8, y: 2.4, text: "Bonding Fe 3d–C 2p" },
          { x: 0.6, y: -1.65, text: "Antibonding" },
        ],
        summaryMetric: "ICOHP(E_F) = −3.42 eV/bond (strong covalent Fe–C interaction)",
        rawDataset: {
          kind: "cohp",
          name: "fec_cohp",
          units: { x: "eV", y: "eV^-1" },
          provenance: "LOBSTER COHPCAR benchmark",
          data: {
            energies: es.map((v) => Number(v.toFixed(3))),
            cohp: { "Fe-C": mCohp.map((v) => Number((-v).toFixed(4))) },
            fermi_energy: 0.0,
          },
        },
      };
    }

    if (fam === "electrochem") {
      if (p2.echemMode === "tafel") {
        const logJ = [-2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5];
        const jVals = logJ.map((l) => Math.pow(10, l));
        const etaMv = logJ.map((l, i) => 92 + 39.5 * (l + 2.5) + (i % 2 === 0 ? 1.2 : -1.1));
        return {
          family: "electrochem",
          datasetKind: "tafel",
          title: p2.customTitle || "Pt(111) HER Tafel Kinetics (b ≈ 40 mV/dec)",
          xLabel: p2.customXLabel || "log₁₀ |j| (mA/cm²)",
          yLabel: p2.customYLabel || "Overpotential |η| (mV)",
          series: [
            { label: "HER Polarization", x: logJ, y: etaMv, tier: "primary", colorIdx: 0, markers: true },
            { label: "Linear Fit (39.5 mV/dec)", x: [-2.5, 1.5], y: [92, 92 + 39.5 * 4], tier: "overlay", colorIdx: 1, dashed: true },
          ],
          sticks: [],
          hGuides: [],
          vGuides: [],
          annotations: [{ x: 0.0, y: 191, text: "Slope ≈ 40 mV/dec (Heyrovsky)" }],
          summaryMetric: "Tafel slope b = 39.5 mV/dec (Volmer–Heyrovsky regime)",
          rawDataset: {
            kind: "tafel",
            name: "her_tafel",
            units: { overpotential: "mV", current_density: "mA/cm^2" },
            provenance: "Analytical Butler–Volmer HER benchmark",
            data: { overpotential: etaMv, current_density: jVals.map((v) => Number(v.toFixed(5))) },
          },
        };
      }
      if (p2.echemMode === "battery" || p2.echemMode === "dqdv") {
        const cap = [], vDis = [];
        for (let i = 0; i <= 40; i++) {
          const q = (165.0 * i) / 40;
          cap.push(q);
          const v = 3.43 - 0.04 * (q / 165) + 0.14 * Math.exp(-q / 9) - 0.36 * Math.exp(-(165 - q) / 7);
          vDis.push(Number(v.toFixed(4)));
        }
        if (p2.echemMode === "dqdv") {
          const vGrid = [], dq = [];
          for (let i = 0; i <= 60; i++) {
            const v = 3.15 + (0.45 * i) / 60;
            vGrid.push(v);
            dq.push(520 * Math.exp(-Math.pow((v - 3.42) / 0.028, 2)));
          }
          return {
            family: "electrochem",
            datasetKind: "dqdv",
            title: p2.customTitle || "LiFePO₄ Differential Capacity dQ/dV",
            xLabel: p2.customXLabel || "Cell Potential V (V vs. Li/Li⁺)",
            yLabel: p2.customYLabel || "|dQ/dV| (mAh g⁻¹ V⁻¹)",
            series: [{ label: "Discharge |dQ/dV|", x: vGrid, y: dq, tier: "primary", colorIdx: 2 }],
            sticks: [],
            hGuides: [{ y: 0 }],
            vGuides: [{ x: 3.42, label: "3.42 V" }],
            annotations: [{ x: 3.42, y: 520, text: "FePO₄/LiFePO₄ two-phase peak (3.42 V)" }],
            summaryMetric: "Two-phase redox peak at 3.42 V vs. Li/Li⁺",
            rawDataset: {
              kind: "dqdv",
              name: "lfp_dqdv",
              units: { voltage: "V", capacity: "mAh/g" },
              provenance: "Olivine LiFePO4 plateau benchmark",
              data: { voltage: vDis, capacity: cap },
            },
          };
        }
        return {
          family: "electrochem",
          datasetKind: "battery",
          title: p2.customTitle || "LiFePO₄ Galvanostatic Discharge V(Q)",
          xLabel: p2.customXLabel || "Specific Capacity Q (mAh/g)",
          yLabel: p2.customYLabel || "Voltage V (V vs. Li/Li⁺)",
          series: [{ label: "C/10 Discharge", x: cap, y: vDis, tier: "primary", colorIdx: 2 }],
          sticks: [],
          hGuides: [{ y: 3.42, label: "3.42 V plateau" }],
          vGuides: [],
          annotations: [{ x: 82, y: 3.42, text: "3.42 V Two-Phase Plateau" }],
          summaryMetric: "Flat 3.42 V two-phase plateau, Q = 165 mAh/g",
          rawDataset: {
            kind: "battery",
            name: "lfp_battery",
            units: { capacity: "mAh/g", voltage: "V" },
            provenance: "Olivine LiFePO4 galvanostatic benchmark",
            data: { capacity: cap, voltage: vDis },
          },
        };
      }
      // Reversible Ferrocene CV (E_1/2 = 0.40 V, dEp = 0.059 V)
      const pot = [], cur = [];
      for (let i = 0; i <= 120; i++) {
        const t = i / 120;
        const forward = t <= 0.5;
        const u = forward ? (t * 2) : (2 - t * 2);
        const e = 0.05 + 0.70 * u;
        pot.push(e);
        const ep = forward ? 0.43 : 0.37;
        const sign = forward ? 1 : -1;
        const peak = sign * 2.45 * Math.exp(-Math.pow((e - ep) / 0.062, 2));
        const tail = forward && e > 0.43 ? 0.55 / Math.sqrt(1 + 22 * (e - 0.43)) : (!forward && e < 0.37 ? -0.55 / Math.sqrt(1 + 22 * (0.37 - e)) : 0);
        cur.push(peak + tail + (forward ? 0.14 : -0.14));
      }
      return {
        family: "electrochem",
        datasetKind: "cv",
        title: p2.customTitle || "Ferrocene Fc/Fc⁺ Reversible Cyclic Voltammogram",
        xLabel: p2.customXLabel || "Potential E (V vs. Ag/AgCl)",
        yLabel: p2.customYLabel || "Current Density j (mA/cm²)",
        series: [{ label: "100 mV/s Cycle", x: pot, y: cur, tier: "primary", colorIdx: 0 }],
        sticks: [],
        hGuides: [{ y: 0 }],
        vGuides: [{ x: 0.40, label: "E₁/₂ = 0.40 V" }],
        annotations: [
          { x: 0.43, y: 2.58, text: "E_pa = 0.43 V" },
          { x: 0.37, y: -2.58, text: "E_pc = 0.37 V (ΔE_p = 59 mV)" },
        ],
        summaryMetric: "E₁/₂ = 0.400 V, ΔE_p = 59 mV (reversible 1e⁻ Nernstian redox)",
        rawDataset: {
          kind: "cv",
          name: "ferrocene_cv",
          units: { potential: "V", current: "mA/cm^2" },
          provenance: "Reversible 1e- Randles–Ševčík CV benchmark",
          data: {
            potential: pot.map((v) => Number(v.toFixed(4))),
            current: cur.map((v) => Number(v.toFixed(4))),
          },
        },
      };
    }

    if (fam === "thermo") {
      if (p2.thermoMode === "hull_2d") {
        const xs = [0.0, 0.25, 0.333, 0.5, 0.667, 0.75, 1.0];
        const es = [0.0, -0.28, -0.22, -0.46, -0.34, -0.19, 0.0];
        const lbls = ["Li", "Li₃Si", "Li₂Si*", "LiSi", "LiSi₂", "LiSi₃*", "Si"];
        const hullIdx = [0, 1, 3, 4, 6];
        return {
          family: "thermo",
          datasetKind: "hull_2d",
          title: p2.customTitle || "Binary Formation Convex Hull (T = 0 K)",
          xLabel: p2.customXLabel || "Composition x_B",
          yLabel: p2.customYLabel || "Formation Energy ΔE_f (eV/atom)",
          series: [
            { label: "Convex Hull Tie-Line", x: hullIdx.map((i) => xs[i]), y: hullIdx.map((i) => es[i]), tier: "overlay", colorIdx: 0 },
            { label: "Evaluated Phases", x: xs, y: es, tier: "primary", colorIdx: 2, markersOnly: true },
          ],
          sticks: [],
          hGuides: [{ y: 0 }],
          vGuides: [],
          annotations: [1, 2, 3, 4].map((i) => ({ x: xs[i], y: es[i], text: lbls[i] })),
          summaryMetric: "5 ground-state vertices on hull, 2 metastable phases above hull",
          rawDataset: {
            kind: "hull_2d",
            name: "li_si_hull",
            units: { x: "mole_fraction", y: "eV/atom" },
            provenance: "T = 0 K binary convex-hull benchmark",
            data: { compositions: xs, energies: es, labels: lbls },
          },
        };
      }
      if (p2.thermoMode === "volcano") {
        const dG = [-0.62, -0.45, -0.24, -0.09, 0.04, 0.22, 0.48, 0.72];
        const uLim = [-0.58, -0.41, -0.20, -0.06, -0.05, -0.22, -0.48, -0.72];
        const metals = ["Mo", "Ni", "Co", "Pt", "Ir", "Rh", "Cu", "Ag"];
        return {
          family: "thermo",
          datasetKind: "volcano",
          title: p2.customTitle || "Sabatier HER Catalysis Volcano",
          xLabel: p2.customXLabel || "Hydrogen Adsorption ΔG_H* (eV)",
          yLabel: p2.customYLabel || "Limiting Potential U_L (V)",
          series: [
            { label: "Scaling Legs", x: [-0.7, 0.0, 0.8], y: [-0.66, 0.0, -0.8], tier: "overlay", colorIdx: 1, dashed: true },
            { label: "Transition Metals", x: dG, y: uLim, tier: "primary", colorIdx: 0, markersOnly: true },
          ],
          sticks: [],
          hGuides: [{ y: 0 }],
          vGuides: [{ x: 0, label: "ΔG_H* = 0" }],
          annotations: metals.map((m, i) => ({ x: dG[i], y: uLim[i], text: m })),
          summaryMetric: "Sabatier apex near Pt / Ir (ΔG_H* ≈ 0 eV)",
          rawDataset: {
            kind: "volcano",
            name: "her_volcano",
            units: { x: "eV", y: "V" },
            provenance: "Sabatier HER volcano benchmark",
            data: { descriptors: dG, activities: uLim, labels: metals },
          },
        };
      }
      if (p2.thermoMode === "defect_formation") {
        // V_Si charge states (+2, 0, -1, -2) across Si band gap 0..1.12 eV
        const ef = [];
        const env = [];
        for (let i = 0; i <= 56; i++) {
          const x = (1.12 * i) / 56;
          ef.push(x);
          env.push(Math.min(2.95 + 2 * x, 3.45, 4.15 - x, 5.05 - 2 * x));
        }
        return {
          family: "thermo",
          datasetKind: "defect_formation",
          title: p2.customTitle || "Silicon Vacancy V_Si Charge-Transition Envelope",
          xLabel: p2.customXLabel || "Fermi Level E_F − E_VBM (eV)",
          yLabel: p2.customYLabel || "Formation Energy E^f (eV)",
          series: [{ label: "V_Si Min-Energy Envelope", x: ef, y: env, tier: "primary", colorIdx: 0 }],
          sticks: [],
          hGuides: [],
          vGuides: [{ x: 0.0, label: "VBM" }, { x: 1.12, label: "CBM" }],
          annotations: [
            { x: 0.25, y: 3.45, text: "(+2/0) 0.25 eV" },
            { x: 0.70, y: 3.45, text: "(0/−1) 0.70 eV" },
            { x: 0.90, y: 3.25, text: "(−1/−2) 0.90 eV" },
          ],
          summaryMetric: "3 thermodynamic transition levels (+2/0, 0/−1, −1/−2) inside 1.12 eV gap",
          rawDataset: {
            kind: "defect_formation",
            name: "si_vacancy_defects",
            units: { x: "eV", y: "eV" },
            provenance: "Silicon vacancy thermodynamic transition benchmark",
            data: {
              band_gap: 1.12,
              defects: { V_Si: [[2, 2.95], [0, 3.45], [-1, 4.15], [-2, 5.05]] },
            },
          },
        };
      }
      // Cu FCC 4-atom cell Birch-Murnaghan EOS
      const vols = [43.0, 44.5, 46.0, 47.2, 48.5, 50.0, 52.0];
      const engs = [-14.792, -14.908, -14.969, -14.985, -14.971, -14.925, -14.828];
      const bm = fitBirchMurnaghanUnified(vols, engs);
      return {
        family: "thermo",
        datasetKind: "eos",
        title: p2.customTitle || `FCC Cu Birch–Murnaghan EOS (B₀ = ${bm.b0Gpa.toFixed(1)} GPa)`,
        xLabel: p2.customXLabel || "Cell Volume V (Å³)",
        yLabel: p2.customYLabel || "Total Energy E (eV/cell)",
        series: [
          { label: "3rd-Order BM Fit", x: bm.fitX, y: bm.fitY, tier: "overlay", colorIdx: 1 },
          { label: "DFT E(V) Points", x: vols, y: engs, tier: "primary", colorIdx: 0, markersOnly: true },
        ],
        sticks: [],
        hGuides: [],
        vGuides: [{ x: bm.v0, label: `V₀ = ${bm.v0.toFixed(2)} Å³` }],
        annotations: [{ x: bm.v0, y: bm.e0, text: `V₀ = ${bm.v0.toFixed(2)} Å³, B₀ = ${bm.b0Gpa.toFixed(1)} GPa` }],
        summaryMetric: `V₀ = ${bm.v0.toFixed(2)} Å³, E₀ = ${bm.e0.toFixed(3)} eV, B₀ = ${bm.b0Gpa.toFixed(1)} GPa`,
        rawDataset: {
          kind: "eos",
          name: "cu_eos",
          units: { x: "A^3", y: "eV" },
          provenance: "FCC Cu 4-atom Birch–Murnaghan EOS benchmark",
          data: { volumes: vols, energies: engs },
        },
      };
    }

    if (fam === "reaction") {
      // SN2 Cl- + CH3Cl minimum-energy barrier (from bundled sn2_neb.xyz energies if present)
      const nebSample = (bridge.getSamples() || []).find((s) => s && s.source_sample === "sn2_neb.xyz");
      let rawEv = [0.0, 0.08, 0.24, 0.51, 0.68, 0.51, 0.24, 0.08, 0.0];
      if (nebSample && Array.isArray(nebSample.frames) && nebSample.frames.length > 1) {
        const es = nebSample.frames.map((f) => f.energy).filter(Number.isFinite);
        if (es.length === nebSample.frames.length) {
          const e0 = es[0];
          rawEv = es.map((v) => v - e0);
        }
      }
      const mult = p2.rxnUnit === "kcal/mol" ? EV_TO_KCAL : (p2.rxnUnit === "kJ/mol" ? EV_TO_KJ : 1.0);
      const ys = rawEv.map((v) => v * mult);
      const xs = ys.map((_, i) => i / (ys.length - 1));
      let tsIdx = 0;
      for (let i = 1; i < ys.length; i++) if (ys[i] > ys[tsIdx]) tsIdx = i;
      const ea = ys[tsIdx] - ys[0];
      return {
        family: "reaction",
        datasetKind: "reaction_profile",
        title: p2.customTitle || `S_N2 Climbing-Image NEB Barrier (${p2.rxnUnit})`,
        xLabel: p2.customXLabel || "Normalized Reaction Coordinate ξ",
        yLabel: p2.customYLabel || `Relative Energy ΔE (${p2.rxnUnit})`,
        series: [{ label: "MEP Spline", x: xs, y: ys, tier: "primary", colorIdx: 0, markers: true }],
        sticks: [],
        hGuides: [{ y: 0 }],
        vGuides: p2.rxnAnnotateTs ? [{ x: xs[tsIdx], label: "TS" }] : [],
        annotations: p2.rxnAnnotateTs
          ? [{ x: xs[tsIdx], y: ys[tsIdx], text: `TS (E_a = ${ea.toFixed(2)} ${p2.rxnUnit})` }]
          : [],
        summaryMetric: `Forward barrier E_a = ${ea.toFixed(2)} ${p2.rxnUnit} at image #${tsIdx + 1}`,
        rawDataset: {
          kind: "reaction_profile",
          name: "sn2_neb_profile",
          units: { x: "reaction_coord", y: p2.rxnUnit },
          provenance: "Bundled sn2_neb.xyz reaction barrier",
          data: {
            energies: rawEv.map((v) => Number(v.toFixed(4))),
            labels: rawEv.map((_, i) => (i === 0 ? "R" : (i === tsIdx ? "TS" : (i === rawEv.length - 1 ? "P" : `I${i}`)))),
            unit: p2.rxnUnit,
          },
        },
      };
    }

    // Family 10: MLIP Parity & Uncertainty
    const yTrue = [-7.82, -7.41, -6.95, -6.52, -6.10, -5.68, -5.22, -4.85, -4.40, -3.96];
    const yPred = [-7.78, -7.45, -6.91, -6.55, -6.04, -5.73, -5.17, -4.89, -4.35, -4.01];
    const ySig = [0.05, 0.06, 0.05, 0.07, 0.08, 0.06, 0.09, 0.07, 0.08, 0.09];
    let mae = 0, mse = 0;
    for (let i = 0; i < yTrue.length; i++) {
      const d = Math.abs(yPred[i] - yTrue[i]);
      mae += d;
      mse += d * d;
    }
    mae /= yTrue.length;
    const rmse = Math.sqrt(mse / yTrue.length);
    return {
      family: "parity",
      datasetKind: "parity",
      title: p2.customTitle || "MLIP vs. DFT Energy Parity & Epistemic ±1σ",
      xLabel: p2.customXLabel || "DFT Reference Energy (eV/atom)",
      yLabel: p2.customYLabel || "MLIP Predicted Energy (eV/atom)",
      diagonalParity: true,
      series: [
        {
          label: "MLIP Predictions",
          x: yTrue,
          y: yPred,
          yErr: p2.showUncertainty ? ySig : null,
          tier: "primary",
          colorIdx: 0,
          markersOnly: true,
        },
      ],
      sticks: [],
      hGuides: [],
      vGuides: [],
      annotations: [
        {
          x: -7.55,
          y: -4.25,
          text: `MAE = ${(mae * 1000).toFixed(1)} meV | RMSE = ${(rmse * 1000).toFixed(1)} meV`,
          isBox: true,
        },
      ],
      summaryMetric: `MAE = ${(mae * 1000).toFixed(1)} meV/atom, RMSE = ${(rmse * 1000).toFixed(1)} meV/atom`,
      rawDataset: {
        kind: "parity",
        name: "mlip_dft_parity",
        units: { x: "eV/atom", y: "eV/atom" },
        provenance: "Curated MLIP vs. DFT validation set",
        params: { show_uncertainty: Boolean(p2.showUncertainty) },
        data: { y_true: yTrue, y_pred: yPred, y_std: ySig, unit: "eV/atom" },
      },
    };
  }

  // -------------------------------------------------------------------------
  // Local 2D File Parser (.csv, .tsv, .json, .dat, DOSCAR, EIGENVAL, COHPCAR, band.yaml, .xvg)
  // -------------------------------------------------------------------------
  function parse2DDatasetText(filename, text) {
    const base = String(filename || "dataset").trim();
    const mod = getPlots2D();
    if (mod && typeof mod.parse2DFileJS === "function") {
      const parsed = mod.parse2DFileJS(text, base);
      if (parsed && Array.isArray(parsed.x) && parsed.x.length >= 2) {
        return { ...parsed, filename: base };
      }
      if (parsed && parsed.data && typeof parsed.data === "object") {
        const d = parsed.data;
        if (Array.isArray(d.x) && Array.isArray(d.y) && d.x.length >= 2) {
          const extra = Array.isArray(d.extra_series)
            ? d.extra_series.map((s, idx) => ({
                label: s.label || `Series ${idx + 2}`,
                x: Array.from(d.x),
                y: Array.from(s.y || []),
                tier: "overlay",
                colorIdx: (idx + 1) % 6,
              }))
            : [];
          return {
            filename: base,
            kind: parsed.kind || "spectrum",
            name: parsed.name || base,
            title: d.title || parsed.name || `Imported 2D Dataset — ${base}`,
            xLabel: d.x_label || (parsed.units && parsed.units.x) || "x",
            yLabel: d.y_label || (parsed.units && parsed.units.y) || "y",
            invertX: Boolean(d.invert_x),
            x: Array.from(d.x),
            y: Array.from(d.y),
            extraSeries: extra,
            rawDataset: parsed,
          };
        }
        if (parsed.kind === "dos" && Array.isArray(d.energies) && d.energies.length >= 2) {
          const ef = Number(d.fermi_energy || 0);
          return {
            filename: base,
            kind: "dos",
            name: parsed.name || base,
            title: `${parsed.name || base} (E_F = ${ef.toFixed(3)} eV)`,
            xLabel: "E − E_F (eV)",
            yLabel: "Total DOS (states/eV)",
            x: d.energies.map((e) => Number(e) - ef),
            y: Array.from(d.total_dos || []),
            vGuides: [{ x: 0, label: "E_F" }],
            rawDataset: parsed,
          };
        }
        if (parsed.kind === "phonons" && Array.isArray(d.q_distances) && d.q_distances.length >= 2) {
          const freqs = Array.isArray(d.frequencies) ? d.frequencies : [];
          const nModes = Array.isArray(freqs[0]) ? freqs[0].length : 0;
          const extra = [];
          for (let m = 1; m < nModes; m++) {
            extra.push({
              label: `Mode ${m + 1}`,
              x: Array.from(d.q_distances),
              y: freqs.map((row) => Number(row[m] || 0)),
              tier: "primary",
              colorIdx: m % 6,
            });
          }
          return {
            filename: base,
            kind: "phonons",
            name: parsed.name || base,
            title: `Phonopy Dispersion (${base})`,
            xLabel: "Wavevector Path q",
            yLabel: `Frequency (${d.unit || "THz"})`,
            x: Array.from(d.q_distances),
            y: freqs.map((row) => Number(Array.isArray(row) ? row[0] : row)),
            extraSeries: extra,
            rawDataset: parsed,
          };
        }
        if (parsed.kind === "bands" && Array.isArray(d.k_distances) && d.k_distances.length >= 2) {
          const ef = Number(d.fermi_energy || 0);
          const spin0 = Array.isArray(d.eigenvalues) && Array.isArray(d.eigenvalues[0]) && Array.isArray(d.eigenvalues[0][0])
            ? d.eigenvalues[0]
            : (d.eigenvalues || []);
          const nB = Array.isArray(spin0[0]) ? spin0[0].length : 0;
          const extra = [];
          for (let b = 1; b < nB; b++) {
            extra.push({
              label: `Band ${b + 1}`,
              x: Array.from(d.k_distances),
              y: spin0.map((row) => Number(row[b] || 0) - ef),
              tier: "primary",
              colorIdx: b < 4 ? 0 : 1,
            });
          }
          return {
            filename: base,
            kind: "bands",
            name: parsed.name || base,
            title: `Electronic Bands (${base})`,
            xLabel: "Wavevector Path k",
            yLabel: "E − E_F (eV)",
            x: Array.from(d.k_distances),
            y: spin0.map((row) => Number(Array.isArray(row) ? row[0] : row) - ef),
            hGuides: [{ y: 0, label: "E_F" }],
            extraSeries: extra,
            rawDataset: parsed,
          };
        }
        if (parsed.kind === "cohp" && Array.isArray(d.energies) && d.energies.length >= 2) {
          const k0 = Object.keys(d.cohp || {})[0] || "Average";
          const sgn = d.minus_cohp === false ? 1 : -1;
          return {
            filename: base,
            kind: "cohp",
            name: parsed.name || base,
            title: `LOBSTER ${d.is_coop ? "COOP" : "−pCOHP"} (${base})`,
            xLabel: "E − E_F (eV)",
            yLabel: d.is_coop ? "COOP" : "−pCOHP",
            x: Array.from(d.energies),
            y: (d.cohp[k0] || []).map((v) => sgn * Number(v)),
            vGuides: [{ x: 0, label: "E_F" }],
            hGuides: [{ y: 0, label: "0" }],
            rawDataset: parsed,
          };
        }
      }
    }
    /* @xm-standalone-start:throw new Error(`Could not parse 2D dataset from ${base}.`); */
    const low = base.toLowerCase();
    const trimmed = String(text || "").trim();
    if (!trimmed) throw new Error("2D dataset file is empty.");

    if (low.endsWith(".json")) {
      const obj = JSON.parse(trimmed);
      const xs = obj.x || obj.two_theta || obj.energies || obj.volumes || [];
      const ys = obj.y || obj.intensity || obj.dos || obj.counts || [];
      if (!Array.isArray(xs) || xs.length < 2) {
        throw new Error("JSON 2D dataset requires numeric 'x' and 'y' arrays.");
      }
      return {
        filename: base,
        name: obj.name || base,
        title: obj.title || base,
        xLabel: obj.x_label || obj.xLabel || "x",
        yLabel: obj.y_label || obj.yLabel || "y",
        x: xs.map(Number),
        y: ys.map(Number),
      };
    }

    const lines = trimmed.split(/\r?\n/);
    // VASP DOSCAR detection (line 6 has Emax Emin NEDOS E_fermi)
    if (low.includes("doscar") && lines.length > 8) {
      const hdr = lines[5].trim().split(/\s+/).map(Number);
      if (hdr.length >= 4 && Number.isFinite(hdr[2]) && Number.isFinite(hdr[3])) {
        const nedos = Math.min(lines.length - 6, Math.trunc(hdr[2]));
        const ef = hdr[3];
        const xs = [], ys = [];
        for (let i = 0; i < nedos; i++) {
          const cols = lines[6 + i].trim().split(/\s+/).map(Number);
          if (cols.length >= 2 && Number.isFinite(cols[0]) && Number.isFinite(cols[1])) {
            xs.push(cols[0] - ef);
            ys.push(cols[1]);
          }
        }
        if (xs.length >= 2) {
          return {
            filename: base,
            kind: "dos",
            name: base,
            title: `VASP Total DOS (${base}, E_F = ${ef.toFixed(3)} eV)`,
            xLabel: "E − E_F (eV)",
            yLabel: "Total DOS (states/eV)",
            x: xs,
            y: ys,
            vGuides: [{ x: 0, label: "E_F" }],
          };
        }
      }
    }

    // Phonopy band.yaml simple frequency extractor
    if (low.endsWith(".yaml") || low.endsWith(".yml")) {
      const dists = [];
      const f0 = [];
      let curD = null;
      let gotFirstBand = false;
      for (const ln of lines) {
        const dm = ln.match(/^\s*(?:-\s*)?distance:\s*([0-9.eE+-]+)/);
        if (dm) {
          curD = Number(dm[1]);
          gotFirstBand = false;
          continue;
        }
        const fm = ln.match(/^\s*(?:-\s*)?frequency:\s*([0-9.eE+-]+)/);
        if (fm && curD !== null && !gotFirstBand) {
          dists.push(curD);
          f0.push(Number(fm[1]));
          gotFirstBand = true;
        }
      }
      if (dists.length >= 2) {
        return {
          filename: base,
          kind: "phonons",
          name: base,
          title: `Phonopy Dispersion (${base})`,
          xLabel: "Wavevector Path q",
          yLabel: "Frequency (THz)",
          x: dists,
          y: f0,
        };
      }
    }

    // Generic 2-column parser for .csv, .tsv, .dat, .xvg, COHPCAR, EIGENVAL
    let xLbl = "x", yLbl = "y";
    const xs = [], ys = [];
    for (const rawLn of lines) {
      const ln = rawLn.trim();
      if (!ln || ln.startsWith("#")) continue;
      if (ln.startsWith("@")) {
        const xm = ln.match(/xaxis\s+label\s+"([^"]+)"/i);
        const ym = ln.match(/yaxis\s+label\s+"([^"]+)"/i);
        if (xm) xLbl = xm[1];
        if (ym) yLbl = ym[1];
        continue;
      }
      const parts = ln.includes(",") ? ln.split(",") : ln.split(/\s+/);
      if (parts.length >= 2) {
        const a = Number(parts[0]);
        const b = Number(parts[1]);
        if (Number.isFinite(a) && Number.isFinite(b)) {
          xs.push(a);
          ys.push(b);
        } else if (xs.length === 0) {
          xLbl = parts[0].trim() || xLbl;
          yLbl = parts[1].trim() || yLbl;
        }
      }
    }
    if (xs.length < 2) {
      throw new Error(`Could not extract >= 2 numeric (x, y) rows from ${base}.`);
    }
    return {
      filename: base,
      name: base,
      title: `Imported 2D Dataset — ${base}`,
      xLabel: xLbl,
      yLabel: yLbl,
      x: xs,
      y: ys,
    };
    /* @xm-standalone-end */
  }

  // -------------------------------------------------------------------------
  // Six-Pillar 2D Scientific Canvas & Standalone XML-Valid SVG Renderer
  // -------------------------------------------------------------------------
  function computePlotBounds(spec) {
    let xMin = Infinity, xMax = -Infinity, yMin = Infinity, yMax = -Infinity;
    for (const s of spec.series || []) {
      for (let i = 0; i < s.x.length; i++) {
        const xv = s.x[i], yv = s.y[i];
        const eb = s.yErr ? Math.abs(s.yErr[i] || 0) : 0;
        if (Number.isFinite(xv)) { xMin = Math.min(xMin, xv); xMax = Math.max(xMax, xv); }
        if (Number.isFinite(yv)) { yMin = Math.min(yMin, yv - eb); yMax = Math.max(yMax, yv + eb); }
      }
    }
    for (const st of spec.sticks || []) {
      xMin = Math.min(xMin, st.x); xMax = Math.max(xMax, st.x);
      yMin = Math.min(yMin, 0, st.y); yMax = Math.max(yMax, st.y);
    }
    if (!Number.isFinite(xMin) || xMin === xMax) { xMin = 0; xMax = 1; }
    if (!Number.isFinite(yMin) || yMin === yMax) { yMin = 0; yMax = 1; }
    if (spec.diagonalParity) {
      const lo = Math.min(xMin, yMin), hi = Math.max(xMax, yMax);
      const pad = (hi - lo) * 0.08 || 0.5;
      xMin = lo - pad; xMax = hi + pad; yMin = lo - pad; yMax = hi + pad;
    } else {
      const ySpan = yMax - yMin || 1;
      yMin -= ySpan * 0.06;
      yMax += ySpan * 0.14;
    }
    if (Array.isArray(spec.xDomain)) { [xMin, xMax] = spec.xDomain; }
    if (Array.isArray(spec.yDomain)) { [yMin, yMax] = spec.yDomain; }
    return { xMin, xMax, yMin, yMax };
  }

  // Long-wavelength (~100 px) organic hand drift (zero wiggle when precise=true!)
  function sketchJitter(pxDist, seed, wiggle) {
    if (wiggle <= 1e-3) return 0;
    const u = pxDist / 98.0;
    return wiggle * 1.15 * (0.65 * Math.sin(u + seed) + 0.35 * Math.cos(0.53 * u + seed * 1.7));
  }

  function buildSketchedScreenPolyline(pts, seed, wiggle) {
    if (pts.length <= 1 || wiggle <= 1e-3) return pts;
    const out = [pts[0]];
    let dist = 0;
    for (let i = 1; i < pts.length; i++) {
      const dx = pts[i][0] - pts[i - 1][0];
      const dy = pts[i][1] - pts[i - 1][1];
      const segLen = Math.hypot(dx, dy);
      if (segLen < 1e-3) continue;
      const steps = Math.max(1, Math.min(8, Math.ceil(segLen / 18)));
      const nx = -dy / segLen;
      const ny = dx / segLen;
      for (let s = 1; s <= steps; s++) {
        const t = s / steps;
        const dHere = dist + segLen * t;
        const j = sketchJitter(dHere, seed, wiggle);
        out.push([pts[i - 1][0] + dx * t + nx * j, pts[i - 1][1] + dy * t + ny * j]);
      }
      dist += segLen;
    }
    return out;
  }

  function niceTicks(lo, hi, count = 5) {
    const span = Math.abs(hi - lo) || 1;
    const raw = span / Math.max(2, count);
    const p10 = Math.pow(10, Math.floor(Math.log10(raw)));
    const err = raw / p10;
    const step = (err >= 7 ? 10 : err >= 3 ? 5 : err >= 1.5 ? 2 : 1) * p10;
    const start = Math.ceil(Math.min(lo, hi) / step) * step;
    const end = Math.max(lo, hi);
    const out = [];
    for (let v = start; v <= end + step * 1e-6 && out.length < 16; v += step) {
      out.push(Math.abs(v) < step * 1e-9 ? 0 : Number(v.toPrecision(6)));
    }
    return out;
  }

  function renderPlot2DToCanvas(spec) {
    const canvas = document.getElementById("xm-plot2d-canvas");
    if (!canvas) return;
    const wrap = document.getElementById("xm-plot2d-wrap");
    const rect = (wrap || canvas).getBoundingClientRect();
    const cssW = Math.max(260, Math.round(rect.width || 720));
    const cssH = Math.max(180, Math.round(rect.height || 460));
    const t = getThemeCtx();
    const leadSeries = (spec.series || [])[0];
    const mod = getPlots2D();

    if (mod && typeof mod.renderPlot2DCanvasJS === "function") {
      const layout = mod.renderPlot2DCanvasJS(canvas, spec, {
        width: cssW,
        height: cssH,
        preset: t.preset,
        precise: t.precise,
        background: t.customBg || undefined,
        title: spec.title,
        xLabel: wsState.plot2d.customXLabel || undefined,
        yLabel: wsState.plot2d.customYLabel || undefined,
        grid: wsState.plot2d.showGrid ? true : undefined,
      });
      if (
        document.activeElement === canvas &&
        leadSeries &&
        leadSeries.x.length &&
        layout &&
        typeof layout.dataToPx === "function"
      ) {
        const kIdx =
          ((wsState.plot2d.inspectIdx % leadSeries.x.length) + leadSeries.x.length) %
          leadSeries.x.length;
        const [cx, cy] = layout.dataToPx(leadSeries.x[kIdx], leadSeries.y[kIdx], 0);
        const ctxCur = canvas.getContext("2d");
        if (ctxCur) {
          ctxCur.save();
          ctxCur.beginPath();
          ctxCur.arc(cx, cy, 4.8, 0, Math.PI * 2);
          ctxCur.fillStyle = layout.bgColor;
          ctxCur.fill();
          ctxCur.lineWidth = layout.strokeWeights.frame;
          ctxCur.strokeStyle = layout.inkColor;
          ctxCur.stroke();
          ctxCur.restore();
        }
      }
      const rdEl = document.getElementById("xm-plot2d-readout");
      if (rdEl) {
        rdEl.classList.toggle("dark", t.dark);
        if (leadSeries && leadSeries.x.length) {
          const kIdx =
            ((wsState.plot2d.inspectIdx % leadSeries.x.length) + leadSeries.x.length) %
            leadSeries.x.length;
          rdEl.textContent = `${spec.summaryMetric || spec.title} | Cursor (${Number(
            leadSeries.x[kIdx]
          ).toFixed(2)}, ${Number(leadSeries.y[kIdx]).toFixed(2)})`;
        } else {
          rdEl.textContent = spec.summaryMetric || spec.title;
        }
      }
      return;
    }

    /* @xm-standalone-start */
    const dpr = Math.min(2, Number(rootGlobal.devicePixelRatio || 1));
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const compact = cssW <= 460;
    const padL = compact ? 48 : 66;
    const padR = compact ? 14 : 24;
    const padT = compact ? 32 : 42;
    const padB = compact ? 40 : 50;
    const pw = Math.max(80, cssW - padL - padR);
    const ph = Math.max(60, cssH - padT - padB);
    const b = computePlotBounds(spec);

    const mapX = (x) => {
      const u = (x - b.xMin) / (b.xMax - b.xMin || 1);
      return padL + (spec.invertX ? (1 - u) : u) * pw;
    };
    const mapY = (y) => padT + (1 - (y - b.yMin) / (b.yMax - b.yMin || 1)) * ph;

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.fillStyle = t.bg;
    ctx.fillRect(0, 0, cssW, cssH);

    // Pillar 4: Straight reference guides, grid, y=x parity, and k/q dividers
    ctx.save();
    ctx.beginPath();
    ctx.rect(padL, padT, pw, ph);
    ctx.clip();

    if (wsState.plot2d.showGrid) {
      ctx.strokeStyle = t.guideColor;
      ctx.lineWidth = t.sw.guide * 0.85;
      ctx.setLineDash([2, 4]);
      for (const xt of niceTicks(b.xMin, b.xMax, 5)) {
        const sx = mapX(xt);
        ctx.beginPath(); ctx.moveTo(sx, padT); ctx.lineTo(sx, padT + ph); ctx.stroke();
      }
      for (const yt of niceTicks(b.yMin, b.yMax, 5)) {
        const sy = mapY(yt);
        ctx.beginPath(); ctx.moveTo(padL, sy); ctx.lineTo(padL + pw, sy); ctx.stroke();
      }
    }

    ctx.strokeStyle = t.guideColor;
    ctx.lineWidth = t.sw.guide;
    ctx.setLineDash([5, 4]);
    if (spec.diagonalParity) {
      ctx.beginPath();
      ctx.moveTo(mapX(b.xMin), mapY(b.xMin));
      ctx.lineTo(mapX(b.xMax), mapY(b.xMax));
      ctx.stroke();
    }
    for (const hg of spec.hGuides || []) {
      const sy = mapY(hg.y);
      ctx.beginPath(); ctx.moveTo(padL, sy); ctx.lineTo(padL + pw, sy); ctx.stroke();
    }
    for (const vg of spec.vGuides || []) {
      const sx = mapX(vg.x);
      ctx.beginPath(); ctx.moveTo(sx, padT); ctx.lineTo(sx, padT + ph); ctx.stroke();
    }
    ctx.setLineDash([]);

    // Pillar 5: Spectral sticks & uncertainty bars strictly BEHIND primary curves!
    if (spec.sticks && spec.sticks.length) {
      const sy0 = mapY(0);
      ctx.strokeStyle = t.seriesColors[0];
      ctx.globalAlpha = 0.62;
      ctx.lineWidth = t.sw.overlay;
      for (const st of spec.sticks) {
        const sx = mapX(st.x), sy = mapY(st.y);
        ctx.beginPath(); ctx.moveTo(sx, sy0); ctx.lineTo(sx, sy); ctx.stroke();
      }
      ctx.globalAlpha = 1.0;
    }

    // Series curves & markers (Pillar 1: primary 1.00x vs overlay 0.70x)
    (spec.series || []).forEach((s, si) => {
      const col = t.seriesColors[(s.colorIdx ?? si) % t.seriesColors.length];
      if (s.yErr) {
        ctx.strokeStyle = col;
        ctx.lineWidth = t.sw.overlay;
        ctx.globalAlpha = 0.72;
        for (let i = 0; i < s.x.length; i++) {
          const sx = mapX(s.x[i]);
          const syHi = mapY(s.y[i] + s.yErr[i]);
          const syLo = mapY(s.y[i] - s.yErr[i]);
          ctx.beginPath();
          ctx.moveTo(sx, syHi); ctx.lineTo(sx, syLo);
          ctx.moveTo(sx - 3.5, syHi); ctx.lineTo(sx + 3.5, syHi);
          ctx.moveTo(sx - 3.5, syLo); ctx.lineTo(sx + 3.5, syLo);
          ctx.stroke();
        }
        ctx.globalAlpha = 1.0;
      }
      const pts = s.x.map((xv, i) => [mapX(xv), mapY(s.y[i])]);
      if (!s.markersOnly && pts.length >= 2) {
        const sk = buildSketchedScreenPolyline(pts, si * 1.9 + 0.7, t.wiggle);
        ctx.strokeStyle = col;
        ctx.lineWidth = s.tier === "overlay" ? t.sw.overlay : t.sw.primary;
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        if (s.dashed) ctx.setLineDash([6, 4]);
        ctx.beginPath();
        ctx.moveTo(sk[0][0], sk[0][1]);
        for (let i = 1; i < sk.length; i++) ctx.lineTo(sk[i][0], sk[i][1]);
        ctx.stroke();
        ctx.setLineDash([]);
      }
      if (s.markers || s.markersOnly) {
        for (const [sx, sy] of pts) {
          ctx.beginPath();
          ctx.arc(sx, sy, 4.2, 0, Math.PI * 2);
          ctx.fillStyle = col;
          ctx.fill();
          ctx.lineWidth = t.sw.leader;
          ctx.strokeStyle = t.ink;
          ctx.stroke();
        }
      }
    });

    // Inspected keyboard cursor dot (only when canvas is focused)
    if (document.activeElement === canvas && leadSeries && leadSeries.x.length) {
      const kIdx = ((wsState.plot2d.inspectIdx % leadSeries.x.length) + leadSeries.x.length) % leadSeries.x.length;
      const cx = mapX(leadSeries.x[kIdx]);
      const cy = mapY(leadSeries.y[kIdx]);
      ctx.beginPath();
      ctx.arc(cx, cy, 4.8, 0, Math.PI * 2);
      ctx.fillStyle = t.paperHalo;
      ctx.fill();
      ctx.lineWidth = t.sw.frame;
      ctx.strokeStyle = t.ink;
      ctx.stroke();
    }
    ctx.restore(); // end plot clip

    // Pillar 4: Honest straight coordinate frame & ticks
    ctx.strokeStyle = t.ink;
    ctx.lineWidth = t.sw.frame;
    ctx.strokeRect(padL, padT, pw, ph);

    ctx.fillStyle = t.ink;
    ctx.font = `${compact ? 11 : 13}px "Patrick Hand", system-ui, sans-serif`;
    const xTicks = spec.customXTicks || niceTicks(b.xMin, b.xMax, compact ? 4 : 6).map((v) => ({ x: v, label: String(v) }));
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const tk of xTicks) {
      const sx = mapX(tk.x);
      if (sx < padL - 2 || sx > padL + pw + 2) continue;
      ctx.beginPath(); ctx.moveTo(sx, padT + ph); ctx.lineTo(sx, padT + ph + 5); ctx.stroke();
      ctx.fillText(tk.label, sx, padT + ph + 7);
    }
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const yv of niceTicks(b.yMin, b.yMax, compact ? 4 : 5)) {
      const sy = mapY(yv);
      if (sy < padT - 2 || sy > padT + ph + 2) continue;
      ctx.beginPath(); ctx.moveTo(padL - 5, sy); ctx.lineTo(padL, sy); ctx.stroke();
      ctx.fillText(String(yv), padL - 7, sy);
    }

    // Axis titles & figure title strictly in theme ink (Pillar 2)
    ctx.fillStyle = t.ink;
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.font = `bold ${compact ? 13 : 16}px "Patrick Hand", system-ui, sans-serif`;
    ctx.fillText(spec.title || "", padL + pw * 0.5, 8);

    ctx.font = `bold ${compact ? 12 : 14}px "Patrick Hand", system-ui, sans-serif`;
    ctx.fillText(spec.xLabel || "", padL + pw * 0.5, cssH - (compact ? 18 : 22));
    ctx.save();
    ctx.translate(compact ? 13 : 16, padT + ph * 0.5);
    ctx.rotate(-Math.PI * 0.5);
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText(spec.yLabel || "", 0, 0);
    ctx.restore();

    // Pillar 2 & Pillar 3: Theme-ink annotations with outward-normal clearance + un-sketched paper halos!
    const placedBoxes = [];
    ctx.font = `bold ${compact ? 11 : 12.5}px "Patrick Hand", system-ui, sans-serif`;
    for (let ai = 0; ai < (spec.annotations || []).length; ai++) {
      const ann = spec.annotations[ai];
      const ax = mapX(ann.x);
      const ay = mapY(ann.y);
      if (ax < padL - 4 || ax > padL + pw + 4) continue;
      const tw = (ctx.measureText(ann.text).width || ann.text.length * 6.8) + 10;
      const th = 19;
      let lx = Math.max(padL + 4 + tw * 0.5, Math.min(padL + pw - 4 - tw * 0.5, ax + (ai % 2 === 0 ? 10 : -10)));
      let ly = Math.max(padT + 13, Math.min(padT + ph - 13, ay - 18 - (ai % 3) * 8));
      for (let bump = 0; bump < 4; bump++) {
        const hit = placedBoxes.some((bx) => Math.abs(lx - bx.x) < (tw + bx.w) * 0.52 && Math.abs(ly - bx.y) < (th + bx.h) * 0.55);
        if (!hit) break;
        ly = Math.max(padT + 13, ly - 18);
      }
      placedBoxes.push({ x: lx, y: ly, w: tw, h: th });

      if (!ann.isBox && Math.hypot(lx - ax, ly - ay) > 10) {
        ctx.strokeStyle = t.ink;
        ctx.lineWidth = t.sw.leader;
        ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(lx, ly); ctx.stroke();
      }
      // Un-sketched paper halo (Pillar 3)
      ctx.fillStyle = t.paperHalo;
      ctx.globalAlpha = 0.90;
      ctx.fillRect(lx - tw * 0.5, ly - th * 0.5, tw, th);
      ctx.globalAlpha = 1.0;
      if (ann.isBox) {
        ctx.strokeStyle = t.ink;
        ctx.lineWidth = t.sw.leader;
        ctx.strokeRect(lx - tw * 0.5, ly - th * 0.5, tw, th);
      }
      ctx.fillStyle = t.ink;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(ann.text, lx, ly);
    }
    ctx.restore();

    // Update dynamic ARIA summary & readout badge
    const seriesCount = (spec.series || []).length;
    const summary = `2D Scientific Plot: ${spec.title}. Axes: ${spec.xLabel} versus ${spec.yLabel}. ` +
      `${seriesCount} plotted series. ${spec.summaryMetric || ""} ` +
      `${t.precise ? "Precise quantitative mode active." : "Hand-drawn sketch mode active."}`;
    canvas.setAttribute("aria-label", summary);
    const rdEl = document.getElementById("xm-plot2d-readout");
    if (rdEl) {
      rdEl.classList.toggle("dark", t.dark);
      if (leadSeries && leadSeries.x.length) {
        const kIdx = ((wsState.plot2d.inspectIdx % leadSeries.x.length) + leadSeries.x.length) % leadSeries.x.length;
        rdEl.textContent = `${spec.summaryMetric || spec.title} | Cursor (${Number(leadSeries.x[kIdx]).toFixed(2)}, ${Number(leadSeries.y[kIdx]).toFixed(2)})`;
      } else {
        rdEl.textContent = spec.summaryMetric || spec.title;
      }
    }
    /* @xm-standalone-end */
  }

  function exportActivePlot2DSVG() {
    const spec = lastBuiltPlotSpec || buildActivePlot2DSpec();
    const t = getThemeCtx();
    const fontCss = String(winObj.XM_FONT_CSS || rootGlobal.XM_FONT_CSS || "");
    const mod = getPlots2D();
    if (mod && typeof mod.exportPlot2DSVGJS === "function") {
      try {
        const extSvg = mod.exportPlot2DSVGJS(spec, {
          preset: t.preset,
          precise: t.precise,
          background: t.customBg || undefined,
          title: spec.title,
          xLabel: wsState.plot2d.customXLabel || undefined,
          yLabel: wsState.plot2d.customYLabel || undefined,
          grid: wsState.plot2d.showGrid ? true : undefined,
          fontCss,
        });
        if (typeof extSvg === "string" && extSvg.includes("<svg")) return extSvg;
      } catch (_) {
        // Fall through to built-in Six-Pillar XML-valid SVG serializer
      }
    }
    /* @xm-standalone-start:return `<svg xmlns="http://www.w3.org/2000/svg" width="800" height="500" data-preset="${escXml(t.preset)}"/>`; */
    const w = 800, h = 500;
    const padL = 70, padR = 26, padT = 44, padB = 52;
    const pw = w - padL - padR, ph = h - padT - padB;
    const b = computePlotBounds(spec);
    const mapX = (x) => {
      const u = (x - b.xMin) / (b.xMax - b.xMin || 1);
      return padL + (spec.invertX ? (1 - u) : u) * pw;
    };
    const mapY = (y) => padT + (1 - (y - b.yMin) / (b.yMax - b.yMin || 1)) * ph;

    const parts = [
      `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" data-preset="${escXml(t.preset)}">`,
      `<defs>`,
    ];
    if (fontCss) {
      parts.push(`<style type="text/css"><![CDATA[\n${fontCss}\n]]></style>`);
    }
    parts.push(
      `<clipPath id="xm-plot2d-clip"><rect x="${padL}" y="${padT}" width="${pw}" height="${ph}"/></clipPath>`,
      `</defs>`,
      `<rect width="${w}" height="${h}" fill="${escXml(t.bg)}"/>`,
      `<g clip-path="url(#xm-plot2d-clip)">`
    );

    if (spec.diagonalParity) {
      parts.push(`<line x1="${mapX(b.xMin).toFixed(2)}" y1="${mapY(b.xMin).toFixed(2)}" x2="${mapX(b.xMax).toFixed(2)}" y2="${mapY(b.xMax).toFixed(2)}" stroke="${escXml(t.ink)}" stroke-opacity="0.42" stroke-width="${t.sw.guide.toFixed(2)}" stroke-dasharray="5,4"/>`);
    }
    for (const hg of spec.hGuides || []) {
      const sy = mapY(hg.y).toFixed(2);
      parts.push(`<line x1="${padL}" y1="${sy}" x2="${padL + pw}" y2="${sy}" stroke="${escXml(t.ink)}" stroke-opacity="0.42" stroke-width="${t.sw.guide.toFixed(2)}" stroke-dasharray="5,4"/>`);
    }
    for (const vg of spec.vGuides || []) {
      const sx = mapX(vg.x).toFixed(2);
      parts.push(`<line x1="${sx}" y1="${padT}" x2="${sx}" y2="${padT + ph}" stroke="${escXml(t.ink)}" stroke-opacity="0.42" stroke-width="${t.sw.guide.toFixed(2)}" stroke-dasharray="5,4"/>`);
    }
    if (spec.sticks && spec.sticks.length) {
      const sy0 = mapY(0).toFixed(2);
      for (const st of spec.sticks) {
        parts.push(`<line x1="${mapX(st.x).toFixed(2)}" y1="${sy0}" x2="${mapX(st.x).toFixed(2)}" y2="${mapY(st.y).toFixed(2)}" stroke="${escXml(t.seriesColors[0])}" stroke-opacity="0.62" stroke-width="${t.sw.overlay.toFixed(2)}"/>`);
      }
    }
    (spec.series || []).forEach((s, si) => {
      const col = t.seriesColors[(s.colorIdx ?? si) % t.seriesColors.length];
      if (s.yErr) {
        for (let i = 0; i < s.x.length; i++) {
          const sx = mapX(s.x[i]).toFixed(2);
          const yHi = mapY(s.y[i] + s.yErr[i]).toFixed(2);
          const yLo = mapY(s.y[i] - s.yErr[i]).toFixed(2);
          parts.push(`<line x1="${sx}" y1="${yHi}" x2="${sx}" y2="${yLo}" stroke="${escXml(col)}" stroke-opacity="0.75" stroke-width="${t.sw.overlay.toFixed(2)}"/>`);
        }
      }
      const pts = s.x.map((xv, i) => [mapX(xv), mapY(s.y[i])]);
      if (!s.markersOnly && pts.length >= 2) {
        const sk = buildSketchedScreenPolyline(pts, si * 1.9 + 0.7, t.wiggle);
        const d = sk.map((p, i) => `${i === 0 ? "M" : "L"}${p[0].toFixed(2)},${p[1].toFixed(2)}`).join(" ");
        const lw = (s.tier === "overlay" ? t.sw.overlay : t.sw.primary).toFixed(2);
        const dash = s.dashed ? ' stroke-dasharray="6,4"' : "";
        parts.push(`<path d="${d}" fill="none" stroke="${escXml(col)}" stroke-width="${lw}" stroke-linecap="round" stroke-linejoin="round"${dash}/>`);
      }
      if (s.markers || s.markersOnly) {
        for (const [sx, sy] of pts) {
          parts.push(`<circle cx="${sx.toFixed(2)}" cy="${sy.toFixed(2)}" r="4.2" fill="${escXml(col)}" stroke="${escXml(t.ink)}" stroke-width="${t.sw.leader.toFixed(2)}"/>`);
        }
      }
    });
    parts.push(`</g>`);
    parts.push(`<rect x="${padL}" y="${padT}" width="${pw}" height="${ph}" fill="none" stroke="${escXml(t.ink)}" stroke-width="${t.sw.frame.toFixed(2)}"/>`);

    const fontAttr = `font-family="'Patrick Hand', system-ui, sans-serif" fill="${escXml(t.ink)}"`;
    const xTicks = spec.customXTicks || niceTicks(b.xMin, b.xMax, 6).map((v) => ({ x: v, label: String(v) }));
    for (const tk of xTicks) {
      const sx = mapX(tk.x);
      if (sx < padL - 2 || sx > padL + pw + 2) continue;
      parts.push(`<line x1="${sx.toFixed(2)}" y1="${padT + ph}" x2="${sx.toFixed(2)}" y2="${padT + ph + 5}" stroke="${escXml(t.ink)}" stroke-width="${t.sw.frame.toFixed(2)}"/>`);
      parts.push(`<text x="${sx.toFixed(2)}" y="${padT + ph + 19}" text-anchor="middle" font-size="13" ${fontAttr}>${escXml(tk.label)}</text>`);
    }
    for (const yv of niceTicks(b.yMin, b.yMax, 5)) {
      const sy = mapY(yv);
      if (sy < padT - 2 || sy > padT + ph + 2) continue;
      parts.push(`<line x1="${padL - 5}" y1="${sy.toFixed(2)}" x2="${padL}" y2="${sy.toFixed(2)}" stroke="${escXml(t.ink)}" stroke-width="${t.sw.frame.toFixed(2)}"/>`);
      parts.push(`<text x="${padL - 8}" y="${(sy + 4).toFixed(2)}" text-anchor="end" font-size="13" ${fontAttr}>${escXml(yv)}</text>`);
    }

    parts.push(`<text x="${(padL + pw * 0.5).toFixed(1)}" y="26" text-anchor="middle" font-size="17" font-weight="bold" ${fontAttr}>${escXml(spec.title)}</text>`);
    parts.push(`<text x="${(padL + pw * 0.5).toFixed(1)}" y="${h - 10}" text-anchor="middle" font-size="14" font-weight="bold" ${fontAttr}>${escXml(spec.xLabel)}</text>`);
    parts.push(`<text x="18" y="${(padT + ph * 0.5).toFixed(1)}" text-anchor="middle" font-size="14" font-weight="bold" transform="rotate(-90 18 ${(padT + ph * 0.5).toFixed(1)})" ${fontAttr}>${escXml(spec.yLabel)}</text>`);

    (spec.annotations || []).forEach((ann, ai) => {
      const ax = mapX(ann.x), ay = mapY(ann.y);
      if (ax < padL - 4 || ax > padL + pw + 4) return;
      const tw = ann.text.length * 7.0 + 12;
      const lx = Math.max(padL + tw * 0.5 + 4, Math.min(padL + pw - tw * 0.5 - 4, ax + (ai % 2 === 0 ? 10 : -10)));
      const ly = Math.max(padT + 14, Math.min(padT + ph - 14, ay - 18 - (ai % 3) * 12));
      if (!ann.isBox) {
        parts.push(`<line x1="${ax.toFixed(2)}" y1="${ay.toFixed(2)}" x2="${lx.toFixed(2)}" y2="${ly.toFixed(2)}" stroke="${escXml(t.ink)}" stroke-width="${t.sw.leader.toFixed(2)}"/>`);
      }
      parts.push(`<rect x="${(lx - tw * 0.5).toFixed(2)}" y="${(ly - 9.5).toFixed(2)}" width="${tw.toFixed(2)}" height="19" rx="3" fill="${escXml(t.paperHalo)}" fill-opacity="0.92"${ann.isBox ? ` stroke="${escXml(t.ink)}" stroke-width="${t.sw.leader.toFixed(2)}"` : ""}/>`);
      parts.push(`<text x="${lx.toFixed(2)}" y="${(ly + 4).toFixed(2)}" text-anchor="middle" font-size="12.5" font-weight="bold" ${fontAttr}>${escXml(ann.text)}</text>`);
    });
    parts.push(`</svg>`);
    return parts.join("\n");
    /* @xm-standalone-end */
  }

  // -------------------------------------------------------------------------
  // <= 80-Col PEP-8 Python Codegen for 2D Plots & Trajectories
  // -------------------------------------------------------------------------
  function buildPlot2DPythonBody(spec, indent = "    ", opts = {}) {
    const p2 = wsState.plot2d;
    const t = getThemeCtx();
    const pArg = t.preset !== "classic" ? [`preset=${JSON.stringify(t.preset)}`] : [];
    const titleArg = spec.title ? [`title=${JSON.stringify(spec.title)}`] : [];

    if (p2.uploadedDataset) {
      const up = p2.uploadedDataset;
      const xs = up.x.slice(0, 24);
      const ys = up.y.slice(0, 24);
      return [
        wrapPyArrayAssign("x_vals", xs, 3, indent),
        wrapPyArrayAssign("y_vals", ys, 3, indent),
        wrapPyCall("spec = ", "xm.Spectrum", [
          "np.asarray(x_vals)",
          "np.asarray(y_vals)",
          `x_label=${JSON.stringify(spec.xLabel)}`,
          `y_label=${JSON.stringify(spec.yLabel)}`,
        ], indent),
        wrapPyCall("ax = ", "xm.plot_spectrum", ["spec", "show_sticks=False", ...pArg, ...titleArg], indent),
      ];
    }

    const kind = spec.datasetKind;
    const d = (spec.rawDataset && spec.rawDataset.data) || {};

    if (kind === "xrd") {
      const srcFile = spec.sourceSample || "si_diamond.cif";
      const lines = [];
      let xrdTargetVar = "atoms";
      if (opts.reuseExistingAtoms && !spec.isFallbackCrystal) {
        xrdTargetVar = "atoms";
      } else if (opts.reuseExistingAtoms && spec.isFallbackCrystal) {
        xrdTargetVar = "xrd_atoms";
        lines.push(`${indent}xrd_atoms = xm.load(${JSON.stringify(srcFile)})`);
      } else {
        const edUI = getEditorUI();
        const sess = edUI && typeof edUI.getSession === "function" ? edUI.getSession() : null;
        const sessOps = sess && (sess.history || sess.operations || sess._operations);
        const hasEdits = !spec.isFallbackCrystal && Array.isArray(sessOps) && sessOps.length > 0;
        if (hasEdits && typeof sess.toPythonCode === "function") {
          const sCode = sess.toPythonCode({ source_expr: `xm.load(${JSON.stringify(srcFile)})` });
          for (const ln of sCode.split("\n")) {
            if (!ln.trim() || ln.startsWith("import ")) continue;
            lines.push(`${indent}${ln}`);
          }
        } else {
          lines.push(`${indent}atoms = xm.load(${JSON.stringify(srcFile)})`);
        }
      }
      lines.push(wrapPyCall("ax = ", "xm.plot_xrd", [
        xrdTargetVar,
        `wavelength=${p2.xrdLambda.toFixed(6)}`,
        `two_theta_range=(${p2.xrdMin2Theta.toFixed(1)}, ${p2.xrdMax2Theta.toFixed(1)})`,
        `fwhm=${p2.xrdFwhm.toFixed(2)}`,
        `label_peaks=${p2.xrdTopPeaks}`,
        ...pArg,
        ...titleArg,
      ], indent));
      return lines;
    }

    if (kind === "spectrum") {
      return [
        `${indent}x_grid = np.linspace(550.0, 3650.0, 420)`,
        wrapPyArrayAssign("pos", d.positions, 1, indent),
        wrapPyArrayAssign("amps", d.intensities, 1, indent),
        wrapPyCall("y_env = ", "xm.broaden_peaks", [
          "pos", "amps", "x_grid",
          `fwhm=${Number(d.fwhm || 18).toFixed(1)}`,
          `profile=${JSON.stringify(d.profile || "lorentzian")}`,
        ], indent),
        wrapPyCall("ir_spec = ", "xm.Spectrum", [
          "x_grid", "y_env", 'kind="ir"',
          'x_label="Wavenumber (cm^-1)"',
          'y_label="Absorbance (arb. units)"',
        ], indent),
        wrapPyCall("ax = ", "xm.plot_spectrum", [
          "ir_spec",
          `invert_x=${d.invert_x ? "True" : "False"}`,
          `show_sticks=${p2.specShowSticks ? "True" : "False"}`,
          ...pArg,
          ...titleArg,
        ], indent),
      ];
    }

    if (kind === "nmr") {
      return [
        wrapPyCall("ax = ", "xm.plot_nmr", [
          formatPyNumList(d.shifts_ppm, 2),
          `couplings_hz=${formatPyNumList(d.couplings_hz, 1)}`,
          `multiplicities=${JSON.stringify(d.multiplicities)}`,
          `integrals=${formatPyNumList(d.integrals, 1)}`,
          `spectrometer_mhz=${Number(d.spectrometer_mhz).toFixed(1)}`,
          `show_integrals=${d.show_integrals ? "True" : "False"}`,
          ...pArg,
          ...titleArg,
        ], indent),
      ];
    }

    if (kind === "xps") {
      return [
        wrapPyArrayAssign("be_ev", d.binding_energy.filter((_, i) => i % 6 === 0), 2, indent),
        wrapPyArrayAssign("counts", d.intensity.filter((_, i) => i % 6 === 0), 2, indent),
        wrapPyCall("ax = ", "xm.plot_xps", [
          "be_ev",
          "counts",
          `background=${p2.xpsShowShirley ? '"shirley"' : "None"}`,
          `invert_x=${d.invert_x ? "True" : "False"}`,
          ...pArg,
          ...titleArg,
        ], indent),
      ];
    }

    if (kind === "bands" || kind === "bands_dos") {
      return [
        `${indent}bands = xm.load("si_qe_bands.dat")`,
        `${indent}dos = xm.load("si_qe_dos.dat")`,
        wrapPyCall("fig, axes = ", "xm.plot_bands_dos", [
          "bands",
          "dos",
          `ylim=(${p2.bandsEMin.toFixed(1)}, ${p2.bandsEMax.toFixed(1)})`,
          ...pArg,
          ...titleArg,
        ], indent),
      ];
    }

    if (kind === "phonons") {
      return [
        `${indent}ph = xm.load("si_phonon_bands.yaml")`,
        wrapPyCall("ax = ", "xm.plot_phonon_bands", ["ph", ...pArg, ...titleArg], indent),
      ];
    }

    if (kind === "cohp") {
      return [
        `${indent}cohp = xm.load("si_cohp.lobster")`,
        wrapPyCall("ax = ", "xm.plot_cohp", ["cohp", ...pArg, ...titleArg], indent),
      ];
    }

    if (kind === "tafel") {
      return [
        wrapPyArrayAssign("eta_mv", d.overpotential, 1, indent),
        wrapPyArrayAssign("j_ma", d.current_density, 4, indent),
        wrapPyCall("ax = ", "xm.plot_tafel", ["eta_mv", "j_ma", ...pArg, ...titleArg], indent),
      ];
    }

    if (kind === "battery" || kind === "dqdv") {
      const fn = kind === "dqdv" ? "xm.plot_dqdv" : "xm.plot_battery_profile";
      const a1 = kind === "dqdv" ? "volt_v" : "cap_mah";
      const a2 = kind === "dqdv" ? "cap_mah" : "volt_v";
      return [
        wrapPyArrayAssign("cap_mah", d.capacity.filter((_, i) => i % 4 === 0), 1, indent),
        wrapPyArrayAssign("volt_v", d.voltage.filter((_, i) => i % 4 === 0), 3, indent),
        wrapPyCall("ax = ", fn, [a1, a2, ...pArg, ...titleArg], indent),
      ];
    }

    if (kind === "cv") {
      return [
        wrapPyArrayAssign("pot_v", d.potential.filter((_, i) => i % 6 === 0), 3, indent),
        wrapPyArrayAssign("cur_j", d.current.filter((_, i) => i % 6 === 0), 3, indent),
        wrapPyCall("ax = ", "xm.plot_cyclic_voltammetry", ["pot_v", "cur_j", ...pArg, ...titleArg], indent),
      ];
    }

    if (kind === "hull_2d") {
      return [
        wrapPyArrayAssign("x_comp", d.compositions, 3, indent),
        wrapPyArrayAssign("e_form", d.energies, 3, indent),
        `${indent}phase_lbls = ${JSON.stringify(d.labels)}`,
        wrapPyCall("ax = ", "xm.plot_phase_diagram_2d", ["x_comp", "e_form", "labels=phase_lbls", ...pArg, ...titleArg], indent),
      ];
    }

    if (kind === "volcano") {
      return [
        wrapPyArrayAssign("dg_h", d.descriptors, 2, indent),
        wrapPyArrayAssign("u_lim", d.activities, 2, indent),
        `${indent}metals = ${JSON.stringify(d.labels)}`,
        wrapPyCall("ax = ", "xm.plot_volcano", ["dg_h", "u_lim", "labels=metals", ...pArg, ...titleArg], indent),
      ];
    }

    if (kind === "defect_formation") {
      return [
        `${indent}defects = {"V_Si": [(2, 2.95), (0, 3.45), (-1, 4.15), (-2, 5.05)]}`,
        wrapPyCall("ax = ", "xm.plot_defect_formation", ["defects", "band_gap=1.12", ...pArg, ...titleArg], indent),
      ];
    }

    if (kind === "eos") {
      return [
        wrapPyArrayAssign("vols", d.volumes, 2, indent),
        wrapPyArrayAssign("engs", d.energies, 3, indent),
        wrapPyCall("ax = ", "xm.plot_eos", ["vols", "engs", ...pArg, ...titleArg], indent),
      ];
    }

    if (kind === "reaction_profile") {
      return [
        wrapPyArrayAssign("mep_e", d.energies, 3, indent),
        `${indent}rxn_lbls = ${JSON.stringify(d.labels)}`,
        wrapPyCall("ax = ", "xm.plot_reaction_profile", [
          "mep_e",
          "labels=rxn_lbls",
          `unit=${JSON.stringify(d.unit || "eV")}`,
          `barriers=${p2.rxnAnnotateTs ? "True" : "False"}`,
          ...pArg,
          ...titleArg,
        ], indent),
      ];
    }

    // parity
    return [
      wrapPyArrayAssign("y_dft", d.y_true, 2, indent),
      wrapPyArrayAssign("y_mlip", d.y_pred, 2, indent),
      wrapPyCall("ax = ", "xm.plot_parity", [
        "y_dft",
        "y_mlip",
        'unit="eV/atom"',
        ...pArg,
        ...titleArg,
      ], indent),
    ];
  }

  function buildPlot2DPythonSnippet() {
    const spec = lastBuiltPlotSpec || buildActivePlot2DSpec();
    const t = getThemeCtx();
    const mod = getPlots2D();
    if (
      wsState.plot2d.uploadedDataset &&
      wsState.plot2d.uploadedDataset.rawDataset &&
      mod &&
      typeof mod.plot2DToPythonSnippetJS === "function"
    ) {
      try {
        const extPy = mod.plot2DToPythonSnippetJS(
          wsState.plot2d.uploadedDataset.rawDataset,
          { preset: t.preset, precise: t.precise }
        );
        if (typeof extPy === "string" && extPy.includes("xm.") && extPy.split("\n").every((l) => l.length <= 80)) {
          return extPy;
        }
      } catch (_) {
        // Fall through to signature-verified <=80-col builder
      }
    }
    const body = buildPlot2DPythonBody(spec, "    ");
    const needsNp = body.some((ln) => ln.includes("np."));
    const styleArgs = [JSON.stringify(t.preset)];
    if (t.precise) styleArgs.push("precise=True");
    const header = [];
    if (needsNp) header.push("import numpy as np");
    header.push("import xkcd_matchem as xm", "", `${wrapPyCall("with ", "xm.xkcd_style", styleArgs)}:`);
    return [...header, ...body, ""].join("\n");
  }

  function buildTrajectoryPythonSnippet() {
    const st = bridge.getState();
    const smp = bridge.getCurrentSample() || {};
    const t = getThemeCtx();
    const tr = wsState.traj;
    const frames = smp.frames || [];
    const hasMulti = frames.length > 1;
    const rawSrc = smp.source_sample || "sn2_neb.xyz";
    const styleArgs = [JSON.stringify(t.preset)];
    if (t.precise) styleArgs.push("precise=True");
    const lines = ["import xkcd_matchem as xm", ""];

    if (!hasMulti || tr.orbitMode === "orbit360") {
      const orbitSrc = smp.source_sample && !/\.cube$/i.test(smp.source_sample)
        ? smp.source_sample
        : "si_diamond.cif";
      lines.push(`atoms = xm.load(${JSON.stringify(orbitSrc)})`);
      lines.push(`${wrapPyCall("with ", "xm.xkcd_style", styleArgs)}:`);
      const oArgs = [
        "atoms",
        '"turntable_orbit.gif"',
        `n_frames=${tr.orbitFrames}`,
        `fps=${st.fps || 8}`,
        `elevation=${st.elevation.toFixed(1)}`,
        `start_azimuth=${tr.baseAzimuth.toFixed(1)}`,
        `style=${JSON.stringify(st.style === "polyhedra" && !bridge.getBaseData().cell ? "ball_and_stick" : st.style)}`,
      ];
      if (t.preset !== "classic") oArgs.push(`preset=${JSON.stringify(t.preset)}`);
      lines.push(wrapPyCall("gif_path = ", "xm.animate_orbit", oArgs, "    "));
      return lines.join("\n") + "\n";
    }

    const trajSrc = smp.is_uploaded ? "sn2_neb.xyz" : rawSrc;
    lines.push(`traj = xm.load_trajectory(${JSON.stringify(trajSrc)})`);
    lines.push(wrapPyCall("cam = ", "xm.Camera", [
      `azimuth=${st.azimuth.toFixed(1)}`,
      `elevation=${st.elevation.toFixed(1)}`,
      `roll=${st.roll.toFixed(1)}`,
      `perspective=${st.perspective.toFixed(2)}`,
      `zoom=${st.zoom.toFixed(2)}`,
    ]));
    lines.push(`${wrapPyCall("with ", "xm.xkcd_style", styleArgs)}:`);
    const aArgs = [
      "traj",
      '"trajectory.gif"',
      `fps=${st.fps || 8}`,
      "camera=cam",
      `palette=${JSON.stringify(st.palette || "xkcd")}`,
    ];
    if (tr.pingPong) aArgs.push("ping_pong=True");
    if (t.preset !== "classic") aArgs.push(`preset=${JSON.stringify(t.preset)}`);
    lines.push(wrapPyCall("gif_path = ", "xm.animate_trajectory", aArgs, "    "));
    if (tr.emitNebPlot && frames.some((f) => f.energy !== undefined)) {
      const nebArgs = ["traj", 'unit="eV"', "annotate_ts=True"];
      if (t.preset !== "classic") nebArgs.push(`preset=${JSON.stringify(t.preset)}`);
      lines.push(wrapPyCall("ax = ", "xm.plot_neb", nebArgs, "    "));
    }
    return lines.join("\n") + "\n";
  }

  // -------------------------------------------------------------------------
  // Workspace 3: Synchronized 2D Trajectory Sparkline & 360° Turntable Orbit
  // -------------------------------------------------------------------------
  function stopOrbitPreview() {
    if (orbitTimer !== null) {
      clearInterval(orbitTimer);
      orbitTimer = null;
    }
    wsState.traj.orbitPlaying = false;
  }

  function computeTrajectoryMetrics() {
    const smp = bridge.getCurrentSample() || {};
    const frames = smp.frames || [];
    if (frames.length > 1) {
      const mod = getPlots2D();
      let deltaE = null, rmsd = null, dist = null, pairLabel = "d(0–1)";
      if (mod && typeof mod.computeTrajectoryMetricsJS === "function") {
        const res = mod.computeTrajectoryMetricsJS(frames);
        if (res) {
          deltaE = res.deltaE || res.delta_e || res.energies || null;
          rmsd = res.rmsd || res.rmsds || null;
          dist = res.distance || res.distances || res.reactionCoord || null;
        }
      }
      const nF = frames.length;
      const p0 = frames[0].positions;
      const nAt = p0.length;
      const hasE = frames.every((f) => Number.isFinite(f.energy));
      if (!deltaE) {
        const e0 = hasE ? Number(frames[0].energy) : 0;
        deltaE = frames.map((f, idx) => (hasE ? Number(f.energy) - e0 : Math.sin((Math.PI * idx) / (nF - 1)) * 0.5));
      }
      if (!rmsd) {
        rmsd = frames.map((f) => {
          let s2 = 0;
          for (let a = 0; a < nAt; a++) {
            const dx = f.positions[a][0] - p0[a][0];
            const dy = f.positions[a][1] - p0[a][1];
            const dz = f.positions[a][2] - p0[a][2];
            s2 += dx * dx + dy * dy + dz * dz;
          }
          return Math.sqrt(s2 / Math.max(1, nAt));
        });
      }
      if (!dist) {
        let iA = 0, iB = Math.min(1, nAt - 1);
        const edUI = getEditorUI();
        const sel = edUI && typeof edUI.getSelectedSiteIds === "function" ? edUI.getSelectedSiteIds() : [];
        if (sel.length >= 2 && sel[0] < nAt && sel[1] < nAt) {
          iA = sel[0]; iB = sel[1];
        } else if (nAt >= 2) {
          let bestSwing = -1;
          const cap = Math.min(nAt, 16);
          for (let i = 0; i < cap; i++) {
            for (let j = i + 1; j < cap; j++) {
              const d0 = Math.hypot(p0[i][0] - p0[j][0], p0[i][1] - p0[j][1], p0[i][2] - p0[j][2]);
              const pMid = frames[Math.floor(nF / 2)].positions;
              const dM = Math.hypot(pMid[i][0] - pMid[j][0], pMid[i][1] - pMid[j][1], pMid[i][2] - pMid[j][2]);
              const pEnd = frames[nF - 1].positions;
              const dE = Math.hypot(pEnd[i][0] - pEnd[j][0], pEnd[i][1] - pEnd[j][1], pEnd[i][2] - pEnd[j][2]);
              const sw = Math.abs(dE - d0) + Math.abs(dM - d0);
              if (sw > bestSwing) { bestSwing = sw; iA = i; iB = j; }
            }
          }
        }
        const syms = bridge.getBaseData().symbols || [];
        pairLabel = `d(${syms[iA] || ""}${iA}–${syms[iB] || ""}${iB})`;
        dist = frames.map((f) => {
          const a = f.positions[iA], b = f.positions[iB];
          return a && b ? Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) : 0;
        });
      }
      return {
        isStaticScene: false,
        hasEnergies: hasE,
        nFrames: nF,
        deltaE: Array.from(deltaE),
        rmsd: Array.from(rmsd),
        distance: Array.from(dist),
        pairLabel,
      };
    }

    // Single-frame static scene: 360° Turntable Orbit keyframe timeline
    const nOrb = Math.max(8, wsState.traj.orbitFrames);
    const angles = Array.from({ length: nOrb }, (_, i) => (360 * i) / nOrb);
    return {
      isStaticScene: true,
      hasEnergies: false,
      nFrames: nOrb,
      deltaE: angles,
      rmsd: angles,
      distance: angles,
      pairLabel: "Turntable ΔAzimuth (deg)",
    };
  }

  function seekTrajectoryOrOrbitFrame(targetIdx) {
    const metrics = wsState.traj.lastMetrics || computeTrajectoryMetrics();
    wsState.traj.lastMetrics = metrics;
    const n = Math.max(1, metrics.nFrames);
    const clamped = Math.max(0, Math.min(n - 1, Math.round(targetIdx)));

    if (!metrics.isStaticScene) {
      bridge.applyTrajectoryFrame(clamped);
      if (wsState.traj.orbitMode === "orbit360") {
        const az = wsState.traj.baseAzimuth + (360.0 * clamped) / n;
        bridge.setCamera({ azimuth: ((az + 180) % 360) - 180 });
      }
    } else {
      wsState.traj.orbitStepIdx = clamped;
      wsState.traj.orbitMode = "orbit360";
      const az = wsState.traj.baseAzimuth + (360.0 * clamped) / n;
      bridge.setCamera({ azimuth: ((az + 180) % 360) - 180 });
    }
    syncTrajWidgets();
    renderTrajectorySparkline();
    bridge.refreshPythonSnippet();
  }

  function toggleWorkspace3Playback() {
    const metrics = wsState.traj.lastMetrics || computeTrajectoryMetrics();
    const st = bridge.getState();
    const fps = Math.max(1, st.fps || 8);

    if (!metrics.isStaticScene) {
      bridge.stopPlayback();
      if (wsState.traj.orbitPlaying) {
        stopOrbitPreview();
        syncTrajWidgets();
        return;
      }
      wsState.traj.orbitPlaying = true;
      wsState.traj.pingDir = 1;
      syncTrajWidgets();
      orbitTimer = setInterval(() => {
        const cur = bridge.getState().frameIdx || 0;
        const n = metrics.nFrames;
        let next = cur + wsState.traj.pingDir;
        if (wsState.traj.pingPong) {
          if (next >= n) { wsState.traj.pingDir = -1; next = Math.max(0, n - 2); }
          else if (next < 0) { wsState.traj.pingDir = 1; next = Math.min(n - 1, 1); }
        } else {
          next = next % n;
        }
        seekTrajectoryOrOrbitFrame(next);
      }, Math.max(40, Math.round(1000 / fps)));
      return;
    }

    // Static scene turntable orbit playback
    if (wsState.traj.orbitPlaying) {
      stopOrbitPreview();
      syncTrajWidgets();
      return;
    }
    wsState.traj.orbitMode = "orbit360";
    wsState.traj.orbitPlaying = true;
    syncTrajWidgets();
    orbitTimer = setInterval(() => {
      const n = metrics.nFrames;
      const next = (wsState.traj.orbitStepIdx + 1) % n;
      seekTrajectoryOrOrbitFrame(next);
    }, Math.max(40, Math.round(1000 / fps)));
  }

  function activateSN2ReactionQuickScene() {
    stopOrbitPreview();
    const samples = bridge.getSamples() || [];
    const nebIdx = samples.findIndex((s) => s && s.source_sample === "sn2_neb.xyz");
    if (nebIdx >= 0) {
      bridge.selectSampleByIndex(nebIdx);
      wsState.traj.metric = "delta_e";
      wsState.traj.orbitMode = "static";
      wsState.traj.lastMetrics = computeTrajectoryMetrics();
      renderWorkspace3DockAndInspector();
      renderTrajectorySparkline();
      announce("Loaded 9-frame SN2 Reaction Path trajectory");
      return;
    }
    // Single-scene standalone fallback: synthesize 9-frame Cl- + CH3Cl SN2 path
    const frames = [];
    for (let f = 0; f < 9; f++) {
      const xi = f / 8.0;
      const zC = -0.35 + 0.70 * xi;
      const zClIn = -2.95 + 1.15 * xi;
      const zClOut = 1.80 + 1.15 * xi;
      const hZ = zC + (0.36 - 0.72 * xi);
      const rH = 1.03;
      const pos = [
        [0, 0, zC],
        [0, 0, zClIn],
        [0, 0, zClOut],
        [rH, 0, hZ],
        [-0.5 * rH, 0.866 * rH, hZ],
        [-0.5 * rH, -0.866 * rH, hZ],
      ];
      frames.push({
        positions: pos,
        cell: null,
        bonds: xi < 0.5 ? [[0, 2, 1, [0, 0, 0]], [0, 3, 1, [0, 0, 0]], [0, 4, 1, [0, 0, 0]], [0, 5, 1, [0, 0, 0]]]
          : [[0, 1, 1, [0, 0, 0]], [0, 3, 1, [0, 0, 0]], [0, 4, 1, [0, 0, 0]], [0, 5, 1, [0, 0, 0]]],
        energy: Number((0.68 * Math.pow(Math.sin(Math.PI * xi), 2)).toFixed(4)),
      });
    }
    bridge.loadUploadedSample({
      name: "SN2 Reaction Path (sn2_neb.xyz)",
      source_sample: "sn2_neb.xyz",
      category: "Reactions & MD",
      symbols: ["C", "Cl", "Cl", "H", "H", "H"],
      positions: frames[0].positions,
      cell: null,
      pbc: [false, false, false],
      show_cell: false,
      boundary_atoms: false,
      bonds: frames[0].bonds,
      frames,
    }, false);
    wsState.traj.metric = "delta_e";
    wsState.traj.orbitMode = "static";
    wsState.traj.lastMetrics = computeTrajectoryMetrics();
    renderWorkspace3DockAndInspector();
    renderTrajectorySparkline();
    announce("Activated 9-frame SN2 Reaction Path");
  }

  function getSparklineLayout(canvas) {
    const wrap = document.getElementById("xm-traj-spark-wrap");
    const rect = (wrap || canvas).getBoundingClientRect();
    const cssW = Math.max(220, Math.round(rect.width || 640));
    const cssH = Math.max(54, Math.round(rect.height || 96));
    const padL = 48, padR = 16, padT = 14, padB = 18;
    return { cssW, cssH, padL, padR, padT, padB, pw: Math.max(60, cssW - padL - padR), ph: Math.max(20, cssH - padT - padB) };
  }

  function renderTrajectorySparkline() {
    const canvas = document.getElementById("xm-traj-sparkline");
    if (!canvas) return;
    const metrics = computeTrajectoryMetrics();
    wsState.traj.lastMetrics = metrics;
    const lay = getSparklineLayout(canvas);
    const dpr = Math.min(2, Number(rootGlobal.devicePixelRatio || 1));
    canvas.width = Math.round(lay.cssW * dpr);
    canvas.height = Math.round(lay.cssH * dpr);
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const t = getThemeCtx();
    let vals = metrics.deltaE;
    let unitLbl = "ΔE (eV)";
    if (metrics.isStaticScene) {
      vals = metrics.deltaE;
      unitLbl = "Orbit θ (°)";
    } else if (wsState.traj.metric === "rmsd") {
      vals = metrics.rmsd;
      unitLbl = "RMSD (Å)";
    } else if (wsState.traj.metric === "distance") {
      vals = metrics.distance;
      unitLbl = `${metrics.pairLabel} (Å)`;
    } else if (!metrics.hasEnergies) {
      vals = metrics.rmsd;
      unitLbl = "RMSD (Å)";
    }

    const curIdx = metrics.isStaticScene ? wsState.traj.orbitStepIdx : (bridge.getState().frameIdx || 0);
    const n = Math.max(1, vals.length);
    let yMin = Math.min(...vals), yMax = Math.max(...vals);
    if (Math.abs(yMax - yMin) < 1e-6) { yMin -= 0.5; yMax += 0.5; }
    const padY = (yMax - yMin) * 0.14;
    yMin -= padY; yMax += padY;

    const mapX = (i) => lay.padL + (n <= 1 ? 0.5 : i / (n - 1)) * lay.pw;
    const mapY = (v) => lay.padT + (1 - (v - yMin) / (yMax - yMin || 1)) * lay.ph;

    ctx.save();
    ctx.scale(dpr, dpr);
    ctx.fillStyle = t.bg;
    ctx.fillRect(0, 0, lay.cssW, lay.cssH);

    // Straight zero / baseline & vertical active-frame cursor (Pillar 4)
    const curX = mapX(curIdx);
    ctx.strokeStyle = t.guideColor;
    ctx.lineWidth = t.sw.guide;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(lay.padL, mapY(vals[0]));
    ctx.lineTo(lay.padL + lay.pw, mapY(vals[0]));
    ctx.stroke();

    ctx.strokeStyle = t.seriesColors[1];
    ctx.lineWidth = t.sw.overlay;
    ctx.beginPath();
    ctx.moveTo(curX, lay.padT);
    ctx.lineTo(curX, lay.padT + lay.ph);
    ctx.stroke();
    ctx.setLineDash([]);

    // Sparkline trace
    const pts = vals.map((v, i) => [mapX(i), mapY(v)]);
    const sk = buildSketchedScreenPolyline(pts, 1.3, t.wiggle * 0.65);
    ctx.strokeStyle = t.seriesColors[0];
    ctx.lineWidth = t.sw.primary;
    ctx.beginPath();
    ctx.moveTo(sk[0][0], sk[0][1]);
    for (let i = 1; i < sk.length; i++) ctx.lineTo(sk[i][0], sk[i][1]);
    ctx.stroke();

    for (let i = 0; i < pts.length; i++) {
      const active = i === curIdx;
      ctx.beginPath();
      ctx.arc(pts[i][0], pts[i][1], active ? 5.2 : 2.8, 0, Math.PI * 2);
      ctx.fillStyle = active ? t.seriesColors[1] : t.seriesColors[0];
      ctx.fill();
      if (active) {
        ctx.lineWidth = t.sw.leader;
        ctx.strokeStyle = t.ink;
        ctx.stroke();
      }
    }

    // Labels in theme ink (Pillar 2)
    ctx.fillStyle = t.ink;
    ctx.font = 'bold 11.5px "Patrick Hand", system-ui, sans-serif';
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    const curVal = Number(vals[curIdx] || 0);
    ctx.fillText(`${unitLbl}: ${curVal.toFixed(3)}  (Frame ${curIdx + 1}/${n} — click or drag to seek 3D)`, lay.padL + 4, 2);
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.font = '10.5px "Patrick Hand", system-ui, sans-serif';
    ctx.fillText(yMax.toFixed(2), lay.padL - 5, lay.padT + 4);
    ctx.fillText(yMin.toFixed(2), lay.padL - 5, lay.padT + lay.ph - 4);
    ctx.restore();

    canvas.setAttribute("aria-valuemin", "1");
    canvas.setAttribute("aria-valuemax", String(n));
    canvas.setAttribute("aria-valuenow", String(curIdx + 1));
    canvas.setAttribute("aria-valuetext", `Frame ${curIdx + 1} of ${n}, ${unitLbl} = ${curVal.toFixed(3)}`);
  }

  // Wire interactive 2D-to-3D click/drag seeking & keyboard arrows on #xm-traj-sparkline
  const sparkCanvas = document.getElementById("xm-traj-sparkline");
  if (sparkCanvas) {
    let sparkDragging = false;
    const seekFromClientX = (clientX) => {
      const metrics = wsState.traj.lastMetrics || computeTrajectoryMetrics();
      const rect = sparkCanvas.getBoundingClientRect();
      const lay = getSparklineLayout(sparkCanvas);
      const localX = clientX - rect.left;
      const u = Math.max(0, Math.min(1, (localX - lay.padL) / Math.max(1, lay.pw)));
      const idx = Math.round(u * Math.max(0, metrics.nFrames - 1));
      stopOrbitPreview();
      bridge.stopPlayback();
      seekTrajectoryOrOrbitFrame(idx);
    };
    sparkCanvas.addEventListener("pointerdown", (e) => {
      sparkDragging = true;
      sparkCanvas.setPointerCapture?.(e.pointerId);
      seekFromClientX(e.clientX);
    });
    sparkCanvas.addEventListener("pointermove", (e) => {
      if (!sparkDragging) return;
      seekFromClientX(e.clientX);
    });
    sparkCanvas.addEventListener("pointerup", () => { sparkDragging = false; });
    sparkCanvas.addEventListener("pointercancel", () => { sparkDragging = false; });
    sparkCanvas.addEventListener("keydown", (e) => {
      const metrics = wsState.traj.lastMetrics || computeTrajectoryMetrics();
      const cur = metrics.isStaticScene ? wsState.traj.orbitStepIdx : (bridge.getState().frameIdx || 0);
      if (e.key === "ArrowRight" || e.key === "ArrowUp") {
        e.preventDefault();
        stopOrbitPreview();
        seekTrajectoryOrOrbitFrame(Math.min(metrics.nFrames - 1, cur + 1));
      } else if (e.key === "ArrowLeft" || e.key === "ArrowDown") {
        e.preventDefault();
        stopOrbitPreview();
        seekTrajectoryOrOrbitFrame(Math.max(0, cur - 1));
      } else if (e.key === "Home") {
        e.preventDefault();
        seekTrajectoryOrOrbitFrame(0);
      } else if (e.key === "End") {
        e.preventDefault();
        seekTrajectoryOrOrbitFrame(metrics.nFrames - 1);
      }
    });
  }

  // Keyboard navigation on 2D plot canvas (#xm-plot2d-canvas)
  const plot2dCanvas = document.getElementById("xm-plot2d-canvas");
  if (plot2dCanvas) {
    plot2dCanvas.addEventListener("keydown", (e) => {
      const spec = lastBuiltPlotSpec;
      const lead = spec && spec.series && spec.series[0];
      const len = lead ? lead.x.length : 1;
      if (e.key === "ArrowRight") {
        e.preventDefault();
        wsState.plot2d.inspectIdx = (wsState.plot2d.inspectIdx + Math.max(1, Math.round(len / 32))) % len;
        renderPlot2DToCanvas(spec);
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        wsState.plot2d.inspectIdx = (wsState.plot2d.inspectIdx - Math.max(1, Math.round(len / 32)) + len) % len;
        renderPlot2DToCanvas(spec);
      } else if (e.key === "p" || e.key === "P") {
        e.preventDefault();
        const cb = document.getElementById("xm-precise");
        if (cb) cb.click();
      }
    });
  }

  // Drag-and-drop on #xm-plot2d-wrap
  const plot2dWrap = document.getElementById("xm-plot2d-wrap");
  const dropHint = document.getElementById("xm-plot2d-drop-hint");
  if (plot2dWrap) {
    plot2dWrap.addEventListener("dragover", (e) => {
      e.preventDefault();
      if (dropHint) dropHint.style.display = "flex";
    });
    plot2dWrap.addEventListener("dragleave", () => {
      if (dropHint) dropHint.style.display = "none";
    });
    plot2dWrap.addEventListener("drop", async (e) => {
      e.preventDefault();
      if (dropHint) dropHint.style.display = "none";
      const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (!file) return;
      try {
        const txt = await file.text();
        wsState.plot2d.uploadedDataset = parse2DDatasetText(file.name, txt);
        refreshWorkspace2();
        announce(`Loaded 2D dataset ${file.name}`);
      } catch (err) {
        announce(`2D parse error: ${err.message}`);
      }
    });
  }

  // -------------------------------------------------------------------------
  // Contextual Inspectors for Workspaces 2, 3 & 4
  // -------------------------------------------------------------------------
  function labeledField(id, labelText, ctrlNode) {
    return dom("div", { className: "xm-ed-field" }, [
      dom("label", { for: id, textContent: labelText }),
      ctrlNode,
    ]);
  }

  function renderWorkspace2Inspector() {
    const pane = document.getElementById("xm-ws-inspector-plots2d");
    if (!pane) return;
    pane.innerHTML = "";
    const p2 = wsState.plot2d;
    const st = bridge.getState();
    const famMeta = PLOT_FAMILIES.find((f) => f.id === p2.family) || PLOT_FAMILIES[0];

    // 1. Plot Family & Data Source Card
    const famSel = dom("select", {
      id: "xm-plot2d-family",
      className: "xm-ed-select",
      "aria-label": "2D scientific plot family",
      onchange: (e) => {
        p2.family = e.target.value;
        p2.uploadedDataset = null;
        p2.customTitle = "";
        p2.customXLabel = "";
        p2.customYLabel = "";
        p2.inspectIdx = 0;
        refreshWorkspace2();
      },
    }, PLOT_FAMILIES.map((f) => dom("option", { value: f.id, textContent: f.label })));
    famSel.value = p2.family;

    const famCard = dom("div", { className: "xm-ed-card" }, [
      dom("div", { className: "xm-ed-card-title", textContent: "2D Scientific Plot Family" }),
      labeledField("xm-plot2d-family", "Domain Plotter (10 Families)", famSel),
    ]);

    if (p2.family === "xrd") {
      const res = resolvePeriodicCrystalForXRD();
      if (res.isFallback) {
        famCard.appendChild(dom("div", {
          id: "xm-plot2d-xrd-fallback-note",
          className: "xm-ed-banner warn",
          textContent: `Active 3D scene has no periodic lattice; previewing ${res.sourceSample}. Switch 3D crystal to compute live edited XRD:`,
        }));
        const samples = bridge.getSamples() || [];
        const btnRow = dom("div", { className: "xm-ed-btn-row" });
        [["nacl.cif", "Switch to NaCl"], ["si_diamond.cif", "Switch to Si"], ["tio2_slab.poscar", "Switch to TiO₂"]].forEach(([fn, lbl], bi) => {
          const idx = samples.findIndex((s) => s && s.source_sample === fn);
          if (idx >= 0) {
            btnRow.appendChild(dom("button", {
              type: "button",
              id: `xm-plot2d-switch-cryst-${bi}`,
              className: "xm-btn",
              textContent: lbl,
              onclick: () => { bridge.selectSampleByIndex(idx); refreshWorkspace2(); },
            }));
          }
        });
        famCard.appendChild(btnRow);
      } else {
        const liveFormula = formatSymbolsFormula(res.struct.symbols, "Active Crystal");
        famCard.appendChild(dom("div", {
          id: "xm-plot2d-xrd-live-badge",
          className: "xm-ed-banner ok",
          textContent: `Coupled to live 3D crystal (${liveFormula}) — any M3 doping, supercell, strain, or vacancy updates XRD instantly.`,
        }));
      }
    }

    const dropZone = dom("div", {
      id: "xm-plot2d-dropzone",
      className: "xm-ws-dropzone",
    }, [
      dom("span", { textContent: "Drop .csv, .tsv, .json, .dat, DOSCAR, EIGENVAL, COHPCAR, band.yaml, or .xvg" }),
      dom("div", { className: "xm-ed-btn-row" }, [
        dom("button", {
          type: "button",
          id: "xm-plot2d-upload-btn",
          className: "xm-btn",
          textContent: "Choose 2D File...",
          onclick: () => document.getElementById("xm-plot2d-file-input")?.click(),
        }),
        ...(p2.uploadedDataset ? [dom("button", {
          type: "button",
          id: "xm-plot2d-reset-data",
          className: "xm-btn",
          textContent: "Reset Benchmark",
          onclick: () => { p2.uploadedDataset = null; refreshWorkspace2(); },
        })] : []),
      ]),
    ]);
    dropZone.addEventListener("dragover", (e) => { e.preventDefault(); dropZone.classList.add("drag-over"); });
    dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
    dropZone.addEventListener("drop", async (e) => {
      e.preventDefault();
      dropZone.classList.remove("drag-over");
      const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (!file) return;
      try {
        p2.uploadedDataset = parse2DDatasetText(file.name, await file.text());
        refreshWorkspace2();
        announce(`Loaded 2D dataset ${file.name}`);
      } catch (err) {
        announce(`2D parse error: ${err.message}`);
      }
    });
    famCard.appendChild(dropZone);
    pane.appendChild(famCard);

    // 2. Derived Scientific Parameters + Contextual Explanation Card
    const paramCard = dom("div", { className: "xm-ed-card" }, [
      dom("div", { className: "xm-ed-card-title", textContent: "Scientific Parameters & Assumptions" }),
    ]);

    if (p2.family === "xrd") {
      const srcSel = dom("select", {
        id: "xm-plot2d-xrd-source",
        className: "xm-ed-select",
        "aria-label": "X-ray anode wavelength source",
        onchange: (e) => {
          p2.xrdSource = e.target.value;
          const found = XRD_SOURCES.find((s) => s.id === p2.xrdSource);
          if (found && found.id !== "custom") p2.xrdLambda = found.lambda;
          refreshWorkspace2();
        },
      }, XRD_SOURCES.map((s) => dom("option", { value: s.id, textContent: s.label })));
      srcSel.value = p2.xrdSource;
      paramCard.appendChild(labeledField("xm-plot2d-xrd-source", "Anode / Wavelength Source", srcSel));

      const tri = dom("div", { className: "xm-ed-tri" }, [
        labeledField("xm-plot2d-xrd-lambda", "λ (Å, 0.2–3.0)", dom("input", {
          id: "xm-plot2d-xrd-lambda", type: "number", step: "0.0001", min: "0.20", max: "3.00",
          value: p2.xrdLambda.toFixed(4), "aria-label": "X-ray wavelength in Angstrom",
          onchange: (e) => {
            p2.xrdLambda = Math.max(0.2, Math.min(3.0, Number(e.target.value) || 1.5406));
            p2.xrdSource = "custom";
            refreshWorkspace2();
          },
        })),
        labeledField("xm-plot2d-xrd-fwhm", "FWHM (deg)", dom("input", {
          id: "xm-plot2d-xrd-fwhm", type: "number", step: "0.05", min: "0.05", max: "2.50",
          value: p2.xrdFwhm.toFixed(2), "aria-label": "XRD pseudo-Voigt FWHM in degrees",
          onchange: (e) => { p2.xrdFwhm = Math.max(0.05, Math.min(2.5, Number(e.target.value) || 0.35)); refreshWorkspace2(); },
        })),
        labeledField("xm-plot2d-xrd-eta", "Voigt η (0–1)", dom("input", {
          id: "xm-plot2d-xrd-eta", type: "number", step: "0.05", min: "0", max: "1",
          value: p2.xrdEta.toFixed(2), "aria-label": "Lorentzian mixing fraction eta",
          onchange: (e) => { p2.xrdEta = Math.max(0, Math.min(1, Number(e.target.value) || 0.5)); refreshWorkspace2(); },
        })),
      ]);
      paramCard.appendChild(tri);

      const rangeRow = dom("div", { className: "xm-ed-tri" }, [
        labeledField("xm-plot2d-xrd-min2t", "2θ min (°)", dom("input", {
          id: "xm-plot2d-xrd-min2t", type: "number", step: "1", min: "5", max: "80",
          value: String(p2.xrdMin2Theta), "aria-label": "Minimum 2-theta angle in degrees",
          onchange: (e) => { p2.xrdMin2Theta = Math.max(5, Math.min(80, Number(e.target.value) || 10)); refreshWorkspace2(); },
        })),
        labeledField("xm-plot2d-xrd-max2t", "2θ max (°)", dom("input", {
          id: "xm-plot2d-xrd-max2t", type: "number", step: "1", min: "25", max: "140",
          value: String(p2.xrdMax2Theta), "aria-label": "Maximum 2-theta angle in degrees",
          onchange: (e) => { p2.xrdMax2Theta = Math.max(p2.xrdMin2Theta + 10, Math.min(140, Number(e.target.value) || 90)); refreshWorkspace2(); },
        })),
        labeledField("xm-plot2d-xrd-peaks", "Peak Tags", dom("input", {
          id: "xm-plot2d-xrd-peaks", type: "number", step: "1", min: "0", max: "10",
          value: String(p2.xrdTopPeaks), "aria-label": "Number of top Bragg peaks to label",
          onchange: (e) => { p2.xrdTopPeaks = Math.max(0, Math.min(10, Math.trunc(Number(e.target.value) || 0))); refreshWorkspace2(); },
        })),
      ]);
      paramCard.appendChild(rangeRow);
    } else if (p2.family === "spectrum") {
      const profSel = dom("select", {
        id: "xm-plot2d-spec-profile", className: "xm-ed-select", "aria-label": "Spectral broadening profile",
        onchange: (e) => { p2.specProfile = e.target.value; refreshWorkspace2(); },
      }, [
        dom("option", { value: "voigt", textContent: "Pseudo-Voigt (η·L + (1−η)·G)" }),
        dom("option", { value: "lorentzian", textContent: "Lorentzian (homogeneous)" }),
        dom("option", { value: "gaussian", textContent: "Gaussian (inhomogeneous)" }),
      ]);
      profSel.value = p2.specProfile;
      paramCard.appendChild(labeledField("xm-plot2d-spec-profile", "Broadening Lineshape", profSel));
      paramCard.appendChild(dom("div", { className: "xm-ed-tri" }, [
        labeledField("xm-plot2d-spec-fwhm", "FWHM (cm⁻¹)", dom("input", {
          id: "xm-plot2d-spec-fwhm", type: "number", min: "4", max: "120", step: "2",
          value: String(p2.specFwhm), "aria-label": "Spectral broadening FWHM in inverse centimeters",
          onchange: (e) => { p2.specFwhm = Math.max(4, Math.min(120, Number(e.target.value) || 18)); refreshWorkspace2(); },
        })),
        labeledField("xm-plot2d-spec-eta", "Voigt η (0–1)", dom("input", {
          id: "xm-plot2d-spec-eta", type: "number", min: "0", max: "1", step: "0.05",
          value: p2.specEta.toFixed(2), "aria-label": "Pseudo-Voigt Lorentzian mixing fraction",
          onchange: (e) => { p2.specEta = Math.max(0, Math.min(1, Number(e.target.value) || 0.6)); refreshWorkspace2(); },
        })),
      ]));
      paramCard.appendChild(dom("div", { className: "xm-ed-sd-row" }, [
        dom("label", { className: "xm-ed-check-inline", for: "xm-plot2d-spec-inv" }, [
          dom("input", {
            id: "xm-plot2d-spec-inv", type: "checkbox", checked: p2.specInvertX,
            "aria-label": "Invert FTIR wavenumber axis",
            onchange: (e) => { p2.specInvertX = e.target.checked; refreshWorkspace2(); },
          }),
          "Invert ν̃ axis (FTIR)",
        ]),
        dom("label", { className: "xm-ed-check-inline", for: "xm-plot2d-spec-sticks" }, [
          dom("input", {
            id: "xm-plot2d-spec-sticks", type: "checkbox", checked: p2.specShowSticks,
            "aria-label": "Show transition sticks behind spectral curve",
            onchange: (e) => { p2.specShowSticks = e.target.checked; refreshWorkspace2(); },
          }),
          "Sticks behind curve",
        ]),
      ]));
    } else if (p2.family === "nmr") {
      paramCard.appendChild(dom("div", { className: "xm-ed-tri" }, [
        labeledField("xm-plot2d-nmr-mhz", "ν₀ (MHz)", dom("input", {
          id: "xm-plot2d-nmr-mhz", type: "number", min: "60", max: "1000", step: "50",
          value: String(p2.nmrFreqMHz), "aria-label": "NMR spectrometer frequency in MHz",
          onchange: (e) => { p2.nmrFreqMHz = Math.max(60, Math.min(1000, Number(e.target.value) || 400)); refreshWorkspace2(); },
        })),
        labeledField("xm-plot2d-nmr-lw", "Δν₁/₂ (Hz)", dom("input", {
          id: "xm-plot2d-nmr-lw", type: "number", min: "0.4", max: "8.0", step: "0.2",
          value: String(p2.nmrLwHz), "aria-label": "NMR Lorentzian line width in Hz",
          onchange: (e) => { p2.nmrLwHz = Math.max(0.4, Math.min(8, Number(e.target.value) || 1.6)); refreshWorkspace2(); },
        })),
      ]));
      paramCard.appendChild(dom("label", { className: "xm-ed-check-inline", for: "xm-plot2d-nmr-int" }, [
        dom("input", {
          id: "xm-plot2d-nmr-int", type: "checkbox", checked: p2.nmrShowIntegrals,
          "aria-label": "Show normalized step integral curve",
          onchange: (e) => { p2.nmrShowIntegrals = e.target.checked; refreshWorkspace2(); },
        }),
        "Show step integrals (2H : 1H : 3H)",
      ]));
    } else if (p2.family === "xps") {
      paramCard.appendChild(dom("div", { className: "xm-ed-sd-row" }, [
        dom("label", { className: "xm-ed-check-inline", for: "xm-plot2d-xps-shirley" }, [
          dom("input", {
            id: "xm-plot2d-xps-shirley", type: "checkbox", checked: p2.xpsShowShirley,
            "aria-label": "Show iterative Shirley inelastic background",
            onchange: (e) => { p2.xpsShowShirley = e.target.checked; refreshWorkspace2(); },
          }),
          "Shirley Background",
        ]),
        dom("label", { className: "xm-ed-check-inline", for: "xm-plot2d-xps-comp" }, [
          dom("input", {
            id: "xm-plot2d-xps-comp", type: "checkbox", checked: p2.xpsShowComponents,
            "aria-label": "Show deconvolved chemical state subpeaks",
            onchange: (e) => { p2.xpsShowComponents = e.target.checked; refreshWorkspace2(); },
          }),
          "Subpeaks",
        ]),
        dom("label", { className: "xm-ed-check-inline", for: "xm-plot2d-xps-inv" }, [
          dom("input", {
            id: "xm-plot2d-xps-inv", type: "checkbox", checked: p2.xpsInvertX,
            "aria-label": "Invert binding energy axis",
            onchange: (e) => { p2.xpsInvertX = e.target.checked; refreshWorkspace2(); },
          }),
          "Invert BE (eV)",
        ]),
      ]));
    } else if (p2.family === "bands_dos") {
      paramCard.appendChild(dom("div", { className: "xm-ed-tri" }, [
        labeledField("xm-plot2d-ef-shift", "ΔE_F (eV)", dom("input", {
          id: "xm-plot2d-ef-shift", type: "number", min: "-5", max: "5", step: "0.1",
          value: p2.bandsEfShift.toFixed(2), "aria-label": "Fermi energy shift in eV",
          onchange: (e) => { p2.bandsEfShift = Math.max(-5, Math.min(5, Number(e.target.value) || 0)); refreshWorkspace2(); },
        })),
        labeledField("xm-plot2d-emin", "E_min (eV)", dom("input", {
          id: "xm-plot2d-emin", type: "number", min: "-15", max: "-1", step: "0.5",
          value: String(p2.bandsEMin), "aria-label": "Minimum energy window in eV",
          onchange: (e) => { p2.bandsEMin = Number(e.target.value) || -6; refreshWorkspace2(); },
        })),
        labeledField("xm-plot2d-emax", "E_max (eV)", dom("input", {
          id: "xm-plot2d-emax", type: "number", min: "1", max: "15", step: "0.5",
          value: String(p2.bandsEMax), "aria-label": "Maximum energy window in eV",
          onchange: (e) => { p2.bandsEMax = Number(e.target.value) || 6; refreshWorkspace2(); },
        })),
      ]));
    } else if (p2.family === "cohp_phonons") {
      const mSel = dom("select", {
        id: "xm-plot2d-cohp-mode", className: "xm-ed-select", "aria-label": "COHP or phonon mode",
        onchange: (e) => { p2.cohpMode = e.target.value; refreshWorkspace2(); },
      }, [
        dom("option", { value: "cohp", textContent: "Fe–C Chemical Bonding (−pCOHP)" }),
        dom("option", { value: "phonons", textContent: "Si Harmonic Phonon Dispersion ω(q)" }),
      ]);
      mSel.value = p2.cohpMode;
      paramCard.appendChild(labeledField("xm-plot2d-cohp-mode", "Sub-Modality", mSel));
    } else if (p2.family === "electrochem") {
      const eSel = dom("select", {
        id: "xm-plot2d-echem-mode", className: "xm-ed-select", "aria-label": "Electrochemistry modality",
        onchange: (e) => { p2.echemMode = e.target.value; refreshWorkspace2(); },
      }, [
        dom("option", { value: "cv", textContent: "Cyclic Voltammetry (Ferrocene Fc/Fc⁺)" }),
        dom("option", { value: "tafel", textContent: "HER Tafel Polarization (mV/dec)" }),
        dom("option", { value: "battery", textContent: "Galvanostatic Battery Profile V(Q)" }),
        dom("option", { value: "dqdv", textContent: "Differential Capacity |dQ/dV|" }),
      ]);
      eSel.value = p2.echemMode;
      paramCard.appendChild(labeledField("xm-plot2d-echem-mode", "Electrochemical Technique", eSel));
    } else if (p2.family === "thermo") {
      const tSel = dom("select", {
        id: "xm-plot2d-thermo-mode", className: "xm-ed-select", "aria-label": "Thermodynamics plot modality",
        onchange: (e) => { p2.thermoMode = e.target.value; refreshWorkspace2(); },
      }, [
        dom("option", { value: "eos", textContent: "Birch–Murnaghan 3rd-Order EOS (Cu)" }),
        dom("option", { value: "hull_2d", textContent: "Binary Convex Hull ΔE_f (T = 0 K)" }),
        dom("option", { value: "volcano", textContent: "Sabatier HER Catalysis Volcano" }),
        dom("option", { value: "defect_formation", textContent: "Defect Charge-Transition (q₁/q₂) Envelope" }),
      ]);
      tSel.value = p2.thermoMode;
      paramCard.appendChild(labeledField("xm-plot2d-thermo-mode", "Thermodynamic Diagram", tSel));
    } else if (p2.family === "reaction") {
      const uSel = dom("select", {
        id: "xm-plot2d-rxn-unit", className: "xm-ed-select", "aria-label": "Reaction energy unit",
        onchange: (e) => { p2.rxnUnit = e.target.value; refreshWorkspace2(); },
      }, [
        dom("option", { value: "eV", textContent: "eV" }),
        dom("option", { value: "kcal/mol", textContent: "kcal/mol (1 eV = 23.061)" }),
        dom("option", { value: "kJ/mol", textContent: "kJ/mol (1 eV = 96.485)" }),
      ]);
      uSel.value = p2.rxnUnit;
      paramCard.appendChild(labeledField("xm-plot2d-rxn-unit", "Energy Unit", uSel));
      paramCard.appendChild(dom("label", { className: "xm-ed-check-inline", for: "xm-plot2d-rxn-ts" }, [
        dom("input", {
          id: "xm-plot2d-rxn-ts", type: "checkbox", checked: p2.rxnAnnotateTs,
          "aria-label": "Annotate transition state and activation barrier",
          onchange: (e) => { p2.rxnAnnotateTs = e.target.checked; refreshWorkspace2(); },
        }),
        "Annotate TS & E_a barrier",
      ]));
    } else if (p2.family === "parity") {
      paramCard.appendChild(dom("label", { className: "xm-ed-check-inline", for: "xm-plot2d-uncertainty" }, [
        dom("input", {
          id: "xm-plot2d-uncertainty", type: "checkbox", checked: p2.showUncertainty,
          "aria-label": "Show plus or minus 1 sigma epistemic uncertainty bars",
          onchange: (e) => { p2.showUncertainty = e.target.checked; refreshWorkspace2(); },
        }),
        "Show ±1σ uncertainty bars",
      ]));
    }

    paramCard.appendChild(dom("div", {
      id: "xm-plot2d-sci-note",
      className: "xm-ws-sci-note",
      textContent: famMeta.sciNote,
    }));
    pane.appendChild(paramCard);

    // 3. Axes, Theme & Precise Mode Card
    const presetSel = dom("select", {
      id: "xm-plot2d-preset",
      className: "xm-ed-select",
      "aria-label": "2D plot theme preset",
      onchange: (e) => {
        bridge.setThemeState({ preset: e.target.value });
        refreshWorkspace2();
      },
    }, ["classic", "notebook", "poster", "minimal", "dark_chalk", "blueprint", "talk_16x9", "talk_dark", "graphical_abstract"]
      .map((p) => dom("option", { value: p, textContent: p })));
    presetSel.value = st.preset || "classic";

    const styleCard = dom("div", { className: "xm-ed-card" }, [
      dom("div", { className: "xm-ed-card-title", textContent: "Theme, Axes & Quantitative Mode" }),
      labeledField("xm-plot2d-preset", "Theme Preset (9 Presets)", presetSel),
      labeledField("xm-plot2d-title", "Plot Title Override", dom("input", {
        id: "xm-plot2d-title", type: "text", className: "xm-ed-input",
        value: p2.customTitle, placeholder: lastBuiltPlotSpec ? lastBuiltPlotSpec.title : "Auto scientific title",
        "aria-label": "Custom 2D plot title",
        onchange: (e) => { p2.customTitle = e.target.value; refreshWorkspace2(); },
      })),
      dom("div", { className: "xm-ed-btn-grid2" }, [
        labeledField("xm-plot2d-xlabel", "X-Axis Label / Unit", dom("input", {
          id: "xm-plot2d-xlabel", type: "text", className: "xm-ed-input",
          value: p2.customXLabel, placeholder: lastBuiltPlotSpec ? lastBuiltPlotSpec.xLabel : "X label",
          "aria-label": "Custom 2D X-axis label",
          onchange: (e) => { p2.customXLabel = e.target.value; refreshWorkspace2(); },
        })),
        labeledField("xm-plot2d-ylabel", "Y-Axis Label / Unit", dom("input", {
          id: "xm-plot2d-ylabel", type: "text", className: "xm-ed-input",
          value: p2.customYLabel, placeholder: lastBuiltPlotSpec ? lastBuiltPlotSpec.yLabel : "Y label",
          "aria-label": "Custom 2D Y-axis label",
          onchange: (e) => { p2.customYLabel = e.target.value; refreshWorkspace2(); },
        })),
      ]),
      dom("div", { className: "xm-ed-sd-row" }, [
        dom("label", { className: "xm-ed-check-inline", for: "xm-plot2d-precise" }, [
          dom("input", {
            id: "xm-plot2d-precise", type: "checkbox", checked: Boolean(st.precise),
            "aria-label": "Toggle Precise zero-wiggle quantitative geometry",
            onchange: (e) => { bridge.setThemeState({ precise: e.target.checked }); refreshWorkspace2(); },
          }),
          "Precise (zero-wiggle)",
        ]),
        dom("label", { className: "xm-ed-check-inline", for: "xm-plot2d-grid" }, [
          dom("input", {
            id: "xm-plot2d-grid", type: "checkbox", checked: p2.showGrid,
            "aria-label": "Show straight coordinate reference grid",
            onchange: (e) => { p2.showGrid = e.target.checked; refreshWorkspace2(); },
          }),
          "Reference Grid",
        ]),
      ]),
    ]);
    pane.appendChild(styleCard);
  }

  function syncTrajWidgets() {
    const metrics = wsState.traj.lastMetrics || computeTrajectoryMetrics();
    const curIdx = metrics.isStaticScene ? wsState.traj.orbitStepIdx : (bridge.getState().frameIdx || 0);
    const playing = wsState.traj.orbitPlaying || Boolean(bridge.getState().playing);
    const playText = playing ? "Pause" : "Play";
    ["xm-ws3-dock-play", "xm-ws3-play"].forEach((id) => {
      const b = document.getElementById(id);
      if (b) b.textContent = playText;
    });
    ["xm-ws3-dock-slider", "xm-ws3-slider"].forEach((id) => {
      const s = document.getElementById(id);
      if (s) {
        s.max = String(Math.max(0, metrics.nFrames - 1));
        s.value = String(curIdx);
      }
    });
    const rd = document.getElementById("xm-ws3-readout");
    if (rd) rd.textContent = `Frame ${curIdx + 1} / ${metrics.nFrames}`;
  }

  function renderWorkspace3DockAndInspector() {
    const dockBar = document.getElementById("xm-traj-dock-bar");
    const pane = document.getElementById("xm-ws-inspector-trajectory");
    const metrics = computeTrajectoryMetrics();
    wsState.traj.lastMetrics = metrics;
    const st = bridge.getState();
    const curIdx = metrics.isStaticScene ? wsState.traj.orbitStepIdx : (st.frameIdx || 0);

    if (dockBar) {
      dockBar.innerHTML = "";
      const leftGrp = dom("div", { className: "xm-traj-dock-group" }, [
        dom("button", {
          type: "button",
          id: "xm-ws3-dock-play",
          className: "xm-btn xm-btn-primary",
          textContent: wsState.traj.orbitPlaying ? "Pause" : "Play",
          "aria-label": "Play or pause synchronized trajectory",
          onclick: toggleWorkspace3Playback,
        }),
        dom("input", {
          id: "xm-ws3-dock-slider",
          type: "range",
          min: "0",
          max: String(Math.max(0, metrics.nFrames - 1)),
          step: "1",
          value: String(curIdx),
          "aria-label": "Seek trajectory frame",
          style: { width: "110px" },
          oninput: (e) => {
            stopOrbitPreview();
            seekTrajectoryOrOrbitFrame(Number(e.target.value) || 0);
          },
        }),
        dom("span", { id: "xm-ws3-readout", className: "xm-ed-pill", textContent: `Frame ${curIdx + 1} / ${metrics.nFrames}` }),
      ]);
      dockBar.appendChild(leftGrp);

      const rightGrp = dom("div", { className: "xm-traj-dock-group" });
      if (metrics.isStaticScene) {
        rightGrp.appendChild(dom("button", {
          type: "button",
          id: "xm-ws3-load-sn2",
          className: "xm-btn",
          textContent: "SN2 Reaction Path ->",
          onclick: activateSN2ReactionQuickScene,
        }));
        rightGrp.appendChild(dom("button", {
          type: "button",
          id: "xm-ws3-start-orbit",
          className: "xm-btn",
          textContent: "360° Turntable Preview",
          onclick: () => {
            wsState.traj.orbitMode = "orbit360";
            if (!wsState.traj.orbitPlaying) toggleWorkspace3Playback();
          },
        }));
      } else {
        const metricSel = dom("select", {
          id: "xm-ws3-dock-metric",
          className: "xm-ed-select",
          "aria-label": "2D trajectory sparkline metric",
          style: { width: "auto" },
          onchange: (e) => {
            wsState.traj.metric = e.target.value;
            renderTrajectorySparkline();
            renderWorkspace3DockAndInspector();
          },
        }, [
          dom("option", { value: "delta_e", textContent: "ΔE(t) (eV)" }),
          dom("option", { value: "rmsd", textContent: "RMSD(t) (Å)" }),
          dom("option", { value: "distance", textContent: `${metrics.pairLabel} (Å)` }),
        ]);
        metricSel.value = wsState.traj.metric;
        rightGrp.appendChild(metricSel);
      }
      dockBar.appendChild(rightGrp);
    }

    if (!pane) return;
    pane.innerHTML = "";

    if (metrics.isStaticScene) {
      pane.appendChild(dom("div", { className: "xm-ed-card", id: "xm-ws3-static-banner" }, [
        dom("div", { className: "xm-ed-card-title", textContent: "Single-Frame Scene Active" }),
        dom("p", {
          className: "xm-ed-note",
          textContent: "Load the 9-frame SN2 Climbing-Image NEB reaction path or scrub a 24-frame 360° camera turntable orbit on the current 3D structure:",
        }),
        dom("div", { className: "xm-ed-btn-grid2" }, [
          dom("button", {
            type: "button",
            id: "xm-ws3-side-sn2",
            className: "xm-btn xm-btn-primary",
            textContent: "SN2 Reaction Path",
            onclick: activateSN2ReactionQuickScene,
          }),
          dom("button", {
            type: "button",
            id: "xm-ws3-side-orbit",
            className: "xm-btn",
            textContent: "360° Turntable Orbit",
            onclick: () => {
              wsState.traj.orbitMode = "orbit360";
              if (!wsState.traj.orbitPlaying) toggleWorkspace3Playback();
            },
          }),
        ]),
      ]));
    }

    const fpsSel = dom("select", {
      id: "xm-ws3-fps",
      className: "xm-ed-select",
      "aria-label": "Animation playback speed in frames per second",
      onchange: (e) => {
        const nextFps = Number(e.target.value) || 8;
        st.fps = nextFps;
        const baseFps = document.getElementById("xm-traj-fps");
        if (baseFps) baseFps.value = String(nextFps);
        if (wsState.traj.orbitPlaying) {
          stopOrbitPreview();
          toggleWorkspace3Playback();
        }
        bridge.refreshPythonSnippet();
      },
    }, [4, 8, 12, 16, 24].map((v) => dom("option", { value: String(v), textContent: `${v} fps` })));
    fpsSel.value = String(st.fps || 8);

    const orbitSel = dom("select", {
      id: "xm-ws3-orbit-mode",
      className: "xm-ed-select",
      "aria-label": "Camera orbit keyframe mode",
      onchange: (e) => {
        wsState.traj.orbitMode = e.target.value;
        wsState.traj.baseAzimuth = st.azimuth;
        bridge.refreshPythonSnippet();
      },
    }, [
      dom("option", { value: "static", textContent: "Static Camera Viewpoint" }),
      dom("option", { value: "orbit360", textContent: "360° Turntable Orbit Keyframes" }),
    ]);
    orbitSel.value = metrics.isStaticScene ? "orbit360" : wsState.traj.orbitMode;

    const metricSideSel = dom("select", {
      id: "xm-ws3-metric",
      className: "xm-ed-select",
      "aria-label": "Sparkline physical observable",
      onchange: (e) => {
        wsState.traj.metric = e.target.value;
        renderTrajectorySparkline();
        renderWorkspace3DockAndInspector();
      },
    }, [
      dom("option", { value: "delta_e", textContent: "Relative Energy ΔE(t) (eV)" }),
      dom("option", { value: "rmsd", textContent: "Cartesian RMSD(t) vs. Frame 1 (Å)" }),
      dom("option", { value: "distance", textContent: `Reaction Distance ${metrics.pairLabel} (Å)` }),
    ]);
    metricSideSel.value = wsState.traj.metric;

    pane.appendChild(dom("div", { className: "xm-ed-card" }, [
      dom("div", { className: "xm-ed-card-title", textContent: "Playback & 2D-to-3D Coupling" }),
      labeledField("xm-ws3-metric", "Sparkline Observable", metricSideSel),
      labeledField("xm-ws3-slider", "Active Frame", dom("input", {
        id: "xm-ws3-slider",
        type: "range",
        min: "0",
        max: String(Math.max(0, metrics.nFrames - 1)),
        step: "1",
        value: String(curIdx),
        "aria-label": "Active trajectory frame slider",
        oninput: (e) => { stopOrbitPreview(); seekTrajectoryOrOrbitFrame(Number(e.target.value) || 0); },
      })),
      dom("div", { className: "xm-ed-btn-grid2" }, [
        labeledField("xm-ws3-fps", "Frame Rate", fpsSel),
        labeledField("xm-ws3-orbit-frames", "Orbit Steps", dom("input", {
          id: "xm-ws3-orbit-frames",
          type: "number",
          min: "8",
          max: "72",
          step: "4",
          value: String(wsState.traj.orbitFrames),
          "aria-label": "Number of 360 degree turntable orbit frames",
          onchange: (e) => {
            wsState.traj.orbitFrames = Math.max(8, Math.min(72, Math.trunc(Number(e.target.value) || 24)));
            renderTrajectorySparkline();
            renderWorkspace3DockAndInspector();
            bridge.refreshPythonSnippet();
          },
        })),
      ]),
      labeledField("xm-ws3-orbit-mode", "Camera Keyframing", orbitSel),
      dom("div", { className: "xm-ed-sd-row" }, [
        dom("label", { className: "xm-ed-check-inline", for: "xm-ws3-pingpong" }, [
          dom("input", {
            id: "xm-ws3-pingpong",
            type: "checkbox",
            checked: wsState.traj.pingPong,
            "aria-label": "Ping-pong bounce playback",
            onchange: (e) => { wsState.traj.pingPong = e.target.checked; bridge.refreshPythonSnippet(); },
          }),
          "Ping-Pong Bounce",
        ]),
        dom("label", { className: "xm-ed-check-inline", for: "xm-ws3-emit-neb" }, [
          dom("input", {
            id: "xm-ws3-emit-neb",
            type: "checkbox",
            checked: wsState.traj.emitNebPlot,
            "aria-label": "Include xm.plot_neb in generated Python code",
            onchange: (e) => { wsState.traj.emitNebPlot = e.target.checked; bridge.refreshPythonSnippet(); },
          }),
          "Emit xm.plot_neb",
        ]),
      ]),
      dom("button", {
        type: "button",
        id: "xm-ws3-play",
        className: "xm-btn xm-btn-primary",
        textContent: wsState.traj.orbitPlaying ? "Pause" : "Play",
        onclick: toggleWorkspace3Playback,
      }),
    ]));
  }

  // -------------------------------------------------------------------------
  // Workspace 4: .xkcdmc.json v1.0 Serializer, Open/Save & Reproducibility Audit
  // -------------------------------------------------------------------------
  function getActiveSessionSummary() {
    const edUI = getEditorUI();
    const sess = edUI && typeof edUI.getSession === "function" ? edUI.getSession() : null;
    const base = getActiveEditedStructure();
    const formula = formatSymbolsFormula(base.symbols || [], "Structure");
    let sessionDict = null;
    let opCount = 0;
    if (sess) {
      const ops = sess.history || sess.operations || sess._operations || (typeof sess.getOperations === "function" ? sess.getOperations() : []);
      opCount = Array.isArray(ops) ? ops.length : 0;
      if (typeof sess.toDict === "function") sessionDict = sess.toDict();
      else if (typeof sess.toJSON === "function") sessionDict = JSON.parse(sess.toJSON());
    }
    if (!sessionDict) {
      const mod = getEditorSessionMod();
      if (mod && typeof mod.StructureSessionJS === "function") {
        sessionDict = new mod.StructureSessionJS(base).toDict();
      } else {
        sessionDict = { schema_version: "1.0", pristine_atoms: base, operations: [] };
      }
    }
    const structId = String((bridge.getCurrentSample() && bridge.getCurrentSample().source_sample) || formula || "active_structure")
      .replace(/[^a-zA-Z0-9_]/g, "_");
    return { structId, formula, nSites: (base.symbols || []).length, isPeriodic: Boolean(base.cell), opCount, sessionDict };
  }

  function addActivePlotToProject() {
    const spec = lastBuiltPlotSpec || buildActivePlot2DSpec();
    const idx = wsState.project.savedPlots.length + 1;
    const dsId = `${spec.datasetKind}_${idx}`;
    const scId = `plot_${spec.family}_${idx}`;
    wsState.project.savedPlots.push({
      sceneId: scId,
      datasetId: dsId,
      title: spec.title,
      family: spec.family,
      plotType: spec.datasetKind,
      dataset: JSON.parse(JSON.stringify(spec.rawDataset)),
      params: JSON.parse(JSON.stringify({
        family: wsState.plot2d.family,
        xrdLambda: wsState.plot2d.xrdLambda,
        xrdMin2Theta: wsState.plot2d.xrdMin2Theta,
        xrdMax2Theta: wsState.plot2d.xrdMax2Theta,
        xrdFwhm: wsState.plot2d.xrdFwhm,
        xrdTopPeaks: wsState.plot2d.xrdTopPeaks,
        specFwhm: wsState.plot2d.specFwhm,
        specProfile: wsState.plot2d.specProfile,
        specInvertX: wsState.plot2d.specInvertX,
        nmrFreqMHz: wsState.plot2d.nmrFreqMHz,
        xpsShowShirley: wsState.plot2d.xpsShowShirley,
        bandsEMin: wsState.plot2d.bandsEMin,
        bandsEMax: wsState.plot2d.bandsEMax,
        cohpMode: wsState.plot2d.cohpMode,
        echemMode: wsState.plot2d.echemMode,
        thermoMode: wsState.plot2d.thermoMode,
        rxnUnit: wsState.plot2d.rxnUnit,
      })),
    });
    announce(`Added "${spec.title}" to project (.xkcdmc.json)`);
    if (wsState.activeWorkspace === "project") renderWorkspace4Project();
  }

  function buildProjectObject() {
    const st = bridge.getState();
    for (const hk of externalWorkspaceHooks) {
      if (typeof hk.onBeforeBuildProject === "function") hk.onBeforeBuildProject(wsState);
    }
    const t = getThemeCtx();
    const sInfo = getActiveSessionSummary();
    const structures = Object.assign(
      { [sInfo.structId]: sInfo.sessionDict },
      wsState.project.extraStructures,
      { [sInfo.structId]: sInfo.sessionDict }
    );
    const datasets = {};
    const showCellPy = st.cellMode === "off" ? false : (st.cellMode === "wireframe" ? "wireframe" : true);
    const stylePy = !sInfo.isPeriodic && st.style === "polyhedra" ? "ball_and_stick" : st.style;
    const structParams = {
      style: stylePy,
      camera: {
        azimuth: st.azimuth,
        elevation: st.elevation,
        roll: st.roll,
        perspective: st.perspective,
        zoom: st.zoom,
      },
    };
    if (sInfo.isPeriodic) {
      structParams.show_cell = showCellPy;
      structParams.crystal_axes = st.axesMode;
      structParams.boundary_atoms = Boolean(st.boundaryAtoms);
      structParams.supercell = st.supercell.slice();
    }
    const scenes = [
      {
        scene_id: "scene_structure_3d",
        kind: "structure_3d",
        title: (bridge.getCurrentSample() && bridge.getCurrentSample().name) || sInfo.formula,
        source_id: sInfo.structId,
        plot_type: sInfo.isPeriodic ? "crystal" : "molecule",
        params: structParams,
        preserve_physical_scale: true,
      },
    ];

    const plotsToInclude = wsState.project.savedPlots.length
      ? wsState.project.savedPlots
      : (() => {
          const spec = lastBuiltPlotSpec || buildActivePlot2DSpec();
          return [{
            sceneId: "scene_plot_2d_active",
            datasetId: spec.rawDataset.name || "dataset_2d_1",
            title: spec.title,
            family: spec.family,
            plotType: spec.datasetKind,
            dataset: spec.rawDataset,
            params: { family: wsState.plot2d.family },
          }];
        })();

    for (const item of plotsToInclude) {
      datasets[item.datasetId] = item.dataset;
      scenes.push({
        scene_id: item.sceneId,
        kind: "plot_2d",
        title: item.title,
        source_id: item.datasetId,
        plot_type: item.plotType,
        params: item.params || {},
        preserve_physical_scale: true,
      });
    }

    const smp = bridge.getCurrentSample() || {};
    const hasMultiFrames = Array.isArray(smp.frames) && smp.frames.length > 1;
    if (hasMultiFrames) {
      const mTraj = computeTrajectoryMetrics();
      const trajDsId = mTraj.hasEnergies ? "traj_neb_1" : "traj_rmsd_1";
      datasets[trajDsId] = mTraj.hasEnergies
        ? {
            kind: "neb",
            name: trajDsId,
            units: { y: "eV" },
            provenance: "Synchronized Studio trajectory",
            data: { energies: mTraj.deltaE.map((v) => Number(v.toFixed(4))) },
          }
        : {
            kind: "md_timeseries",
            name: trajDsId,
            units: { x: "frame", y: "A" },
            provenance: "Synchronized Studio trajectory",
            data: {
              times: mTraj.rmsd.map((_, i) => i),
              rmsd: mTraj.rmsd.map((v) => Number(v.toFixed(4))),
            },
          };
      scenes.push({
        scene_id: "scene_trajectory_1",
        kind: "trajectory",
        title: `${smp.name || sInfo.formula} Animation`,
        source_id: trajDsId,
        plot_type: mTraj.hasEnergies ? "neb" : "md_timeseries",
        params: {
          fps: st.fps || 8,
          frame_index: st.frameIdx || 0,
          ping_pong: wsState.traj.pingPong,
          orbit_mode: wsState.traj.orbitMode,
          orbit_frames: wsState.traj.orbitFrames,
          metric: wsState.traj.metric,
        },
        preserve_physical_scale: true,
      });
    } else if (wsState.traj.orbitMode === "orbit360" && sInfo.isPeriodic) {
      scenes.push({
        scene_id: "scene_trajectory_1",
        kind: "trajectory",
        title: `${smp.name || sInfo.formula} Orbit`,
        source_id: sInfo.structId,
        plot_type: "orbit",
        params: {
          fps: st.fps || 8,
          n_frames: wsState.traj.orbitFrames,
          orbit_mode: "orbit360",
          orbit_frames: wsState.traj.orbitFrames,
          metric: wsState.traj.metric,
        },
        preserve_physical_scale: true,
      });
    }

    if (wsState.project.extraDatasets && typeof wsState.project.extraDatasets === "object") {
      Object.assign(datasets, wsState.project.extraDatasets);
    }
    if (Array.isArray(wsState.project.extraScenes)) {
      for (const esc of wsState.project.extraScenes) {
        if (esc && esc.scene_id && !scenes.some((s) => s.scene_id === esc.scene_id)) {
          scenes.push(esc);
        }
      }
    }

    return {
      schema_version: "1.0",
      metadata: {
        title: wsState.project.title || "xkcd-matchem Studio Project",
        created_utc: new Date().toISOString(),
        xkcd_matchem_version: "0.1.0",
        commercial_safe: true,
        description: wsState.project.description || "",
        provenance: {
          source: "xkcd-matchem Offline Browser Studio",
          source_sample: smp.source_sample || null,
        },
      },
      theme: {
        preset: t.preset,
        font_family: "Patrick Hand",
        precise_mode: t.precise,
        palette: "okabe_ito",
        element_palette: st.palette || "xkcd",
        background: t.bg,
      },
      structures,
      datasets,
      scenes,
      raster_imports: wsState.project.rasterImports.slice(),
      composition: JSON.parse(JSON.stringify(wsState.project.composition)),
      gui_only_transforms: wsState.project.guiOnlyTransforms.slice(),
    };
  }

  function openProjectFromObject(proj) {
    if (!proj || typeof proj !== "object") {
      throw new Error("Invalid .xkcdmc.json project object.");
    }
    const verStr = String(proj.schema_version || "1.0");
    const major = parseInt(verStr.split(".")[0], 10);
    if (!Number.isFinite(major) || major >= 2 || major < 1) {
      throw new Error(`Unsupported .xkcdmc.json major schema_version '${verStr}' (expected 1.x).`);
    }

    const meta = proj.metadata || {};
    wsState.project.title = String(meta.title || "Restored Studio Project");
    wsState.project.description = String(meta.description || "");
    wsState.project.rasterImports = Array.isArray(proj.raster_imports) ? JSON.parse(JSON.stringify(proj.raster_imports)) : [];
    wsState.project.guiOnlyTransforms = Array.isArray(proj.gui_only_transforms) ? JSON.parse(JSON.stringify(proj.gui_only_transforms)) : [];
    if (proj.composition && typeof proj.composition === "object") {
      wsState.project.composition = JSON.parse(JSON.stringify(proj.composition));
    }

    // 1. Restore theme & precise_mode
    if (proj.theme && typeof proj.theme === "object") {
      bridge.setThemeState(proj.theme);
    }

    // 2. Restore edited M3 StructureSession (preserving full undo/redo operations!)
    const structMap = proj.structures && typeof proj.structures === "object" ? proj.structures : {};
    const structEntries = Object.entries(structMap);
    wsState.project.extraStructures = {};
    if (structEntries.length > 0) {
      const [leadId, leadSessObj] = structEntries[0];
      for (let i = 1; i < structEntries.length; i++) {
        wsState.project.extraStructures[structEntries[i][0]] = structEntries[i][1];
      }
      const edUI = getEditorUI();
      if (edUI && typeof edUI.importFileText === "function") {
        const normalizedSess = leadSessObj && leadSessObj.pristine_atoms
          ? leadSessObj
          : { schema_version: "1.0", pristine_atoms: leadSessObj, operations: [] };
        edUI.importFileText(`${leadId}.session.json`, JSON.stringify(normalizedSess));
      }
    }

    // 3. Restore 3D camera, 2D datasets/plots, and trajectory settings
    const dsMap = proj.datasets && typeof proj.datasets === "object" ? proj.datasets : {};
    const scenes = Array.isArray(proj.scenes) ? proj.scenes : [];
    wsState.project.savedPlots = [];

    for (const sc of scenes) {
      if (!sc || typeof sc !== "object") continue;
      const p = sc.params || {};
      if (sc.kind === "structure_3d") {
        if (p.camera) bridge.setCamera(p.camera);
        if (p.style) {
          bridge.getState().style = p.style;
          bridge.syncControlInputs();
          bridge.requestRender();
        }
      } else if (sc.kind === "plot_2d") {
        const ds = dsMap[sc.source_id] || {
          kind: sc.plot_type || "xrd",
          name: sc.source_id || "dataset",
          units: {},
          provenance: "Restored from .xkcdmc.json",
          data: {},
        };
        const famFromKind = PLOT_FAMILIES.find((f) => f.id === p.family || f.datasetKind === ds.kind || f.datasetKind === sc.plot_type);
        wsState.project.savedPlots.push({
          sceneId: sc.scene_id || `scene_${wsState.project.savedPlots.length + 1}`,
          datasetId: sc.source_id || `dataset_${wsState.project.savedPlots.length + 1}`,
          title: sc.title || ds.name || "Restored 2D Plot",
          family: famFromKind ? famFromKind.id : "xrd",
          plotType: sc.plot_type || ds.kind || "xrd",
          dataset: JSON.parse(JSON.stringify(ds)),
          params: JSON.parse(JSON.stringify(p)),
        });
      } else if (sc.kind === "trajectory") {
        if (p.fps) bridge.getState().fps = Number(p.fps);
        if (p.ping_pong !== undefined) wsState.traj.pingPong = Boolean(p.ping_pong);
        if (p.orbit_mode) wsState.traj.orbitMode = String(p.orbit_mode);
        if (p.orbit_frames) wsState.traj.orbitFrames = Number(p.orbit_frames);
        if (p.metric) wsState.traj.metric = String(p.metric);
        if (Number.isInteger(p.frame_index)) bridge.applyTrajectoryFrame(p.frame_index);
      }
    }

    if (wsState.project.savedPlots.length > 0) {
      const firstPlot = wsState.project.savedPlots[0];
      wsState.plot2d.family = firstPlot.family;
      Object.assign(wsState.plot2d, firstPlot.params || {});
    }

    for (const hk of externalWorkspaceHooks) {
      if (typeof hk.onProjectOpened === "function") hk.onProjectOpened(proj, wsState);
    }
    syncLiveXrdButton();
    if (wsState.activeWorkspace === "plots2d") refreshWorkspace2();
    else if (wsState.activeWorkspace === "trajectory") {
      renderWorkspace3DockAndInspector();
      renderTrajectorySparkline();
    } else if (wsState.activeWorkspace === "project") {
      renderWorkspace4Project();
    }
    for (const hk of externalWorkspaceHooks) {
      if (typeof hk.onActivate === "function") hk.onActivate(wsState.activeWorkspace, wsState);
    }
    bridge.refreshPythonSnippet();
    announce(`Restored project "${wsState.project.title}"`);
    return proj;
  }

  function buildFullProjectPythonScript(projInput) {
    const proj = projInput || buildProjectObject();
    for (const hk of externalWorkspaceHooks) {
      if (typeof hk.buildCompositionProjectPython === "function") {
        const customPy = hk.buildCompositionProjectPython(proj, wsState);
        if (typeof customPy === "string" && customPy.trim()) return customPy;
      }
    }
    const rawTitle = String((proj.metadata && proj.metadata.title) || "Studio Project")
      .replace(/"""/g, "'''")
      .trim();
    const oneDoc = `"""Reproducible xkcd-matchem script: ${rawTitle}."""`;
    const lines =
      oneDoc.length <= 76
        ? [oneDoc, ""]
        : [
            '"""Reproducible xkcd-matchem script:',
            `${rawTitle.slice(0, 72)}."""`,
            "",
          ];

    const guiOps = proj.gui_only_transforms || [];
    const rasters = proj.raster_imports || [];
    for (const g of guiOps) {
      lines.push(`# NOTE [GUI-ONLY OPERATION]: ${String(g.target_id || "scene").slice(0, 22)} -> ${String(g.operation || "transform").slice(0, 22)}`);
      if (g.reason) lines.push(`#   Reason: ${String(g.reason).slice(0, 64)}`);
    }
    for (const r of rasters) {
      lines.push(`# NOTE [GUI-ONLY OPERATION]: Raster import '${String(r.name || r.asset_id).slice(0, 28)}'`);
      lines.push("#   Static external bitmap is not an editable physical scene.");
    }
    if (guiOps.length || rasters.length) lines.push("");

    const spec = lastBuiltPlotSpec || buildActivePlot2DSpec();
    const plotBody = buildPlot2DPythonBody(spec, "    ", { reuseExistingAtoms: true });
    const needsNp = plotBody.some((l) => l.includes("np."));
    if (needsNp) lines.push("import numpy as np");
    lines.push("import xkcd_matchem as xm", "");

    // Reconstruct active structure (including <1e-12 A M3 StructureSession operations!)
    const edUI = getEditorUI();
    const sess = edUI && typeof edUI.getSession === "function" ? edUI.getSession() : null;
    const smp = bridge.getCurrentSample() || {};
    const srcExpr = !smp.is_uploaded && smp.source_sample && !/\.cube$/i.test(smp.source_sample)
      ? (Array.isArray(smp.frames) && smp.frames.length > 1
          ? `xm.load_trajectory(${JSON.stringify(smp.source_sample)})[0]`
          : `xm.load(${JSON.stringify(smp.source_sample)})`)
      : null;

    if (sess && typeof sess.toPythonCode === "function") {
      const sCode = sess.toPythonCode({ source_expr: srcExpr, sourceExpr: srcExpr });
      for (const ln of sCode.split("\n")) {
        if (ln.startsWith("import xkcd_matchem") || (needsNp && ln.startsWith("import numpy"))) continue;
        if (ln.trim().length > 0 || lines[lines.length - 1] !== "") lines.push(ln);
      }
    } else {
      lines.push(`atoms = xm.load(${JSON.stringify(smp.source_sample || "si_diamond.cif")})`);
    }
    if (lines[lines.length - 1] !== "") lines.push("");

    const th = proj.theme || {};
    const styleArgs = [JSON.stringify(th.preset || "classic")];
    if (th.precise_mode) styleArgs.push("precise=True");
    lines.push(`${wrapPyCall("with ", "xm.xkcd_style", styleArgs)}:`);

    const st = bridge.getState();
    const isPer = Boolean(getActiveEditedStructure().cell);
    lines.push(wrapPyCall("cam = ", "xm.Camera", [
      `azimuth=${st.azimuth.toFixed(1)}`,
      `elevation=${st.elevation.toFixed(1)}`,
      `roll=${st.roll.toFixed(1)}`,
      `perspective=${st.perspective.toFixed(2)}`,
      `zoom=${st.zoom.toFixed(2)}`,
    ], "    "));
    lines.push(wrapPyCall("ax_3d = ", isPer ? "xm.plot_crystal" : "xm.plot_molecule", [
      "atoms",
      `style=${JSON.stringify(isPer ? st.style : (st.style === "polyhedra" ? "ball_and_stick" : st.style))}`,
      "camera=cam",
    ], "    "));
    lines.push(...plotBody);
    return lines.join("\n").trimEnd() + "\n";
  }

  function downloadTextFile(filename, content, mime = "application/json;charset=utf-8") {
    const blob = new Blob([content], { type: mime });
    const link = document.createElement("a");
    link.download = filename;
    link.href = URL.createObjectURL(blob);
    link.click();
  }

  function saveProjectDownload() {
    const proj = buildProjectObject();
    const slug = (proj.metadata.title || "studio_project")
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "_")
      .replace(/^_|_$/g, "") || "studio_project";
    downloadTextFile(`${slug}.xkcdmc.json`, JSON.stringify(proj, null, 2));
    announce(`Saved ${slug}.xkcdmc.json`);
  }

  function renderWorkspace4Project() {
    const stage = document.getElementById("xm-ws-stage-project");
    const inspector = document.getElementById("xm-ws-inspector-project");
    if (!stage) return;
    stage.innerHTML = "";
    const proj = buildProjectObject();
    const sInfo = getActiveSessionSummary();
    const guiOps = proj.gui_only_transforms || [];
    const rasters = proj.raster_imports || [];
    const fontFam = (proj.theme && proj.theme.font_family) || "Patrick Hand";
    const commSafe = Boolean((proj.metadata && proj.metadata.commercial_safe !== false) && !/^xkcd\b/i.test(fontFam));

    // 1. Header & Metadata Card
    const metaCard = dom("div", { className: "xm-ed-card" }, [
      dom("div", { className: "xm-ed-card-title" }, [
        dom("span", { textContent: "Project & Reproducibility (.xkcdmc.json v1.0)" }),
        dom("span", { className: "xm-ed-pill", textContent: 'schema_version = "1.0"' }),
      ]),
      dom("div", { className: "xm-proj-grid" }, [
        labeledField("xm-proj-title", "Project Title", dom("input", {
          id: "xm-proj-title",
          type: "text",
          className: "xm-ed-input",
          value: wsState.project.title,
          "aria-label": "Project title",
          onchange: (e) => {
            wsState.project.title = e.target.value;
            bridge.refreshPythonSnippet();
          },
        })),
        labeledField("xm-proj-desc", "Scientific Description & Provenance", dom("textarea", {
          id: "xm-proj-desc",
          className: "xm-proj-textarea",
          value: wsState.project.description,
          "aria-label": "Project scientific description",
          onchange: (e) => { wsState.project.description = e.target.value; },
        })),
      ]),
      dom("div", { className: "xm-ed-btn-row" }, [
        dom("button", {
          type: "button",
          id: "xm-proj-save-btn",
          className: "xm-btn xm-btn-primary",
          textContent: "Save Project (.xkcdmc.json)",
          onclick: saveProjectDownload,
        }),
        dom("button", {
          type: "button",
          id: "xm-proj-open-btn",
          className: "xm-btn",
          textContent: "Open Project (.xkcdmc.json)",
          onclick: () => document.getElementById("xm-proj-file-input")?.click(),
        }),
        dom("button", {
          type: "button",
          id: "xm-proj-copy-py-btn",
          className: "xm-btn",
          textContent: "Copy Full Project Python",
          onclick: async () => {
            const py = buildFullProjectPythonScript(proj);
            if (navigator.clipboard) await navigator.clipboard.writeText(py);
            announce("Copied full project Python script!");
          },
        }),
        dom("button", {
          type: "button",
          id: "xm-proj-dl-py-btn",
          className: "xm-btn",
          textContent: "Download Project Python (.py)",
          onclick: () => {
            const py = buildFullProjectPythonScript(proj);
            downloadTextFile("reproduce_project.py", py, "text/x-python;charset=utf-8");
            announce("Downloaded reproduce_project.py");
          },
        }),
      ]),
    ]);
    stage.appendChild(metaCard);

    // 2. Live Manifest Grid: Structures + 2D Datasets & Plot Scenes
    const structRows = Object.keys(proj.structures).map((sid) => {
      const sObj = proj.structures[sid] || {};
      const rawOps = sObj.operations || sObj.history;
      const ops = Array.isArray(rawOps) ? rawOps.length : 0;
      const isLead = sid === sInfo.structId;
      return dom("div", { className: "xm-proj-item-row" }, [
        dom("span", {
          textContent: isLead
            ? `${sid} — ${sInfo.formula} (${sInfo.nSites} ${sInfo.isPeriodic ? "sites, Periodic" : "atoms, Molecule"})`
            : `${sid} (stored session)`,
        }),
        dom("span", {
          className: "xm-ed-pill",
          textContent: `${ops} M3 edit op${ops === 1 ? "" : "s"}`,
        }),
      ]);
    });

    const plotScenes = proj.scenes.filter((s) => s.kind === "plot_2d");
    const plotRows = plotScenes.map((sc, idx) => dom("div", { className: "xm-proj-item-row" }, [
      dom("span", { textContent: `${sc.title} [${sc.plot_type}]` }),
      dom("div", { className: "xm-ed-btn-row" }, [
        dom("button", {
          type: "button",
          id: `xm-proj-open-plot-${idx}`,
          className: "xm-btn",
          textContent: "Open in 2D Studio",
          onclick: () => {
            if (wsState.project.savedPlots[idx]) {
              wsState.plot2d.family = wsState.project.savedPlots[idx].family;
              Object.assign(wsState.plot2d, wsState.project.savedPlots[idx].params || {});
            }
            setActiveWorkspace("plots2d");
          },
        }),
        ...(wsState.project.savedPlots[idx] ? [dom("button", {
          type: "button",
          id: `xm-proj-rm-plot-${idx}`,
          className: "xm-btn",
          textContent: "Remove",
          onclick: () => {
            wsState.project.savedPlots.splice(idx, 1);
            renderWorkspace4Project();
          },
        })] : []),
      ]),
    ]));

    stage.appendChild(dom("div", { className: "xm-proj-grid" }, [
      dom("div", { className: "xm-ed-card", id: "xm-proj-structures-card" }, [
        dom("div", { className: "xm-ed-card-title", textContent: `Structures Manifest (${Object.keys(proj.structures).length})` }),
        ...structRows,
      ]),
      dom("div", { className: "xm-ed-card", id: "xm-proj-plots-card" }, [
        dom("div", { className: "xm-ed-card-title" }, [
          dom("span", { textContent: `2D Datasets & Plot Scenes (${plotScenes.length})` }),
          dom("button", {
            type: "button",
            id: "xm-proj-add-active-plot",
            className: "xm-btn",
            textContent: "+ Pin Active 2D Plot",
            onclick: addActivePlotToProject,
          }),
        ]),
        ...plotRows,
      ]),
    ]));

    // 3. Theme & Font Licensing Policy + Reproducibility Audit Grid
    const fontBanner = dom("div", {
      id: "xm-proj-font-policy",
      className: `xm-ed-banner ${commSafe ? "ok" : "warn"}`,
      textContent: commSafe
        ? `Font Policy: ${fontFam} (SIL Open Font License 1.1) — Commercial-Safe Status: VERIFIED (commercial_safe: true). Preset: ${proj.theme.preset}, Precise Mode: ${proj.theme.precise_mode ? "ON" : "OFF"}.`
        : "Font Policy Warning: CC BY-NC 3.0 non-commercial font active (non-commercial only; blocked under XM_COMMERCIAL_SAFE=1).",
    });

    const reproClean = guiOps.length === 0 && rasters.length === 0;
    const reproBanner = dom("div", {
      id: "xm-proj-repro-audit",
      className: `xm-ed-banner ${reproClean ? "ok" : "warn"}`,
      textContent: reproClean
        ? "Reproducibility Audit: 0 GUI-only non-API transforms and 0 flattened raster imports — 100% reproducible via pure xkcd_matchem Python API (< 1e-12 Å structure parity)."
        : `Reproducibility Warning: ${guiOps.length} gui_only_transforms and ${rasters.length} raster_imports require # NOTE [GUI-ONLY OPERATION] provenance annotations in Python codegen.`,
    });

    const reproCard = dom("div", { className: "xm-ed-card" }, [
      dom("div", { className: "xm-ed-card-title", textContent: "Theme, Font Licensing & Reproducibility Audit" }),
      fontBanner,
      reproBanner,
    ]);
    for (const g of guiOps) {
      reproCard.appendChild(dom("div", {
        className: "xm-ed-banner warn",
        textContent: `GUI-Only Transform [${g.target_id || "scene"}]: ${g.operation} — ${g.reason || "No 1:1 Python API parameter"}`,
      }));
    }
    for (const r of rasters) {
      reproCard.appendChild(dom("div", {
        className: "xm-ed-banner warn",
        textContent: `External Raster Asset [${r.name || r.asset_id}]: ${r.width_px || "?"}×${r.height_px || "?"} px (locked_aspect: true, static image).`,
      }));
    }
    stage.appendChild(reproCard);

    // 4. Offline Browser Studio vs. Optional Local Python Capabilities Table
    const capRows = [
      [
        "Atomistic Viewing, Picking & 230-Group Editing",
        "100% Offline in Browser (persistent site_ids, slabs, alloys, defects, LLL MIC validateStructureJS, Split Diff)",
        "Identical StructureSession & < 1e-12 Å replay via xm.load_project()",
      ],
      [
        "Native Structure & Volumetric File I/O",
        "100% Offline CIF (230 ITA symops + site_species), POSCAR, XYZ/extXYZ, PDB (CONECT), CUBE + ExportFidelityReport",
        "29 native readers + pymatgen, ASE, cclib QM log, RDKit SMILES, and MDAnalysis adapters",
      ],
      [
        "2D Diffraction, Spectroscopy & Domain Plots",
        "100% Offline Cromer–Mann Powder XRD, pseudo-Voigt IR/UV-Vis, ¹H NMR, Shirley XPS, Bands/DOS, COHP/Phonons, CV/Tafel/dQ/dV, Hull/EOS/Volcano/Defects, NEB, Parity",
        "Full 43+ Matplotlib publication plotters + multi-panel Board, ComicStrip, TalkSlide, & Poster composition",
      ],
      [
        "Force-Field / MLIP Structural Relaxation",
        "Never run implicitly (emits explicit opt-in xm.relax_structure Python recipe)",
        "Explicit opt-in xm.relax_structure(atoms, calculator=...) with ASE / EMT / MACE / CHGNet + RelaxationReport",
      ],
      [
        "Trajectories, Streaming & Archival Export",
        "Interactive 3D + clickable 2D ΔE(t)/RMSD(t) sparkline scrubber, 360° turntable preview, standalone PNG & vector SVG",
        "Multi-GB MD trajectory streaming + archival Matplotlib PDF, EPS, high-DPI PNG, GIF, and MP4 export",
      ],
    ];

    const tbody = dom("tbody", null, capRows.map((cols) => dom("tr", null, [
      dom("td", null, [dom("strong", { textContent: cols[0] })]),
      dom("td", { textContent: cols[1] }),
      dom("td", { textContent: cols[2] }),
    ])));
    const table = dom("table", { className: "xm-proj-table", id: "xm-proj-cap-table" }, [
      dom("thead", null, [dom("tr", null, [
        dom("th", { scope: "col", textContent: "Scientific Capability" }),
        dom("th", { scope: "col", textContent: "100% Offline Browser Studio (Static HTML)" }),
        dom("th", { scope: "col", textContent: "Optional Local Python Library & CLI" }),
      ])]),
      tbody,
    ]);
    stage.appendChild(dom("div", { className: "xm-ed-card" }, [
      dom("div", { className: "xm-ed-card-title", textContent: "Offline Browser Capabilities vs. Optional Local Python Capabilities" }),
      dom("div", { className: "xm-proj-table-wrap" }, [table]),
    ]));

    if (inspector) {
      inspector.innerHTML = "";
      inspector.appendChild(dom("div", { className: "xm-ed-card" }, [
        dom("div", { className: "xm-ed-card-title", textContent: "Project Quick Summary" }),
        dom("div", { className: "xm-ed-kv-grid" }, [
          dom("div", { className: "xm-ed-kv" }, [
            dom("span", { className: "xm-ed-kv-k", textContent: "Schema" }),
            dom("span", { className: "xm-ed-kv-v", textContent: ".xkcdmc.json v1.0" }),
          ]),
          dom("div", { className: "xm-ed-kv" }, [
            dom("span", { className: "xm-ed-kv-k", textContent: "M3 Edits" }),
            dom("span", { className: "xm-ed-kv-v", textContent: `${sInfo.opCount} ops` }),
          ]),
          dom("div", { className: "xm-ed-kv" }, [
            dom("span", { className: "xm-ed-kv-k", textContent: "Scenes" }),
            dom("span", { className: "xm-ed-kv-v", textContent: `${proj.scenes.length} editable` }),
          ]),
          dom("div", { className: "xm-ed-kv" }, [
            dom("span", { className: "xm-ed-kv-k", textContent: "GUI-Only Ops" }),
            dom("span", { className: "xm-ed-kv-v", textContent: String(guiOps.length) }),
          ]),
        ]),
        dom("p", {
          className: "xm-ed-note",
          textContent: "Load exported .xkcdmc.json files in Python with xm.load_project(path) and xm.project_to_python(project).",
        }),
      ]));
    }
  }

  // -------------------------------------------------------------------------
  // Workspace Switching & Synchronization Orchestrator
  // -------------------------------------------------------------------------
  function refreshWorkspace2() {
    lastBuiltPlotSpec = buildActivePlot2DSpec();
    renderPlot2DToCanvas(lastBuiltPlotSpec);
    renderWorkspace2Inspector();
    bridge.refreshPythonSnippet();
  }

  function syncLiveXrdButton() {
    const btn = document.getElementById("xm-btn-live-xrd");
    if (!btn) return;
    const isStructOrTraj = wsState.activeWorkspace === "structure" || wsState.activeWorkspace === "trajectory";
    const hasPeriodicCell = Boolean(getActiveEditedStructure() && getActiveEditedStructure().cell);
    btn.style.display = (isStructOrTraj && hasPeriodicCell) ? "inline-flex" : "none";
  }

  const externalWorkspaceHooks = [];

  function registerWorkspaceHooks(hookObj) {
    if (hookObj && typeof hookObj === "object") {
      externalWorkspaceHooks.push(hookObj);
    }
  }

  function setActiveWorkspace(wsId) {
    const valid = ["structure", "plots2d", "trajectory", "project", "character", "composer"];
    const next = valid.includes(wsId) ? wsId : "structure";
    if (next !== "trajectory") stopOrbitPreview();
    wsState.activeWorkspace = next;

    const shell = document.getElementById("xm-shell");
    if (shell) shell.dataset.activeWorkspace = next;

    document.querySelectorAll("#xm-workspace-rail .xm-ws-tab").forEach((tab) => {
      const act = tab.dataset.workspace === next;
      tab.classList.toggle("active", act);
      tab.setAttribute("aria-selected", act ? "true" : "false");
    });

    const show = (id, disp) => {
      const el = document.getElementById(id);
      if (el) el.style.display = disp;
    };

    const samples = bridge.getSamples() || [];
    const base = bridge.getBaseData() || {};
    const hasIso = Boolean(base.isosurfaces && base.isosurfaces.length);
    const edUI = getEditorUI();
    const isEditMode = Boolean(edUI && edUI.getUIState && edUI.getUIState().mode === "edit");

    // Stage panels
    show("xm-canvas-wrap", (next === "structure" || next === "trajectory") ? "flex" : "none");
    show("xm-ws-stage-plots2d", next === "plots2d" ? "flex" : "none");
    show("xm-traj-dock", next === "trajectory" ? "flex" : "none");
    show("xm-ws-stage-project", next === "project" ? "flex" : "none");
    show("xm-ws-stage-character", next === "character" ? "flex" : "none");
    show("xm-ws-stage-composer", next === "composer" ? "flex" : "none");

    // Top toolbars
    show("xm-editor-toolbar", next === "structure" ? "" : "none");
    show("xm-scene-bar", ((next === "structure" || next === "trajectory") && samples.length > 1) ? "flex" : "none");
    show("xm-iso-bar", (next === "structure" && hasIso) ? "flex" : "none");
    if (next !== "structure") show("xm-split-diff-badge", "none");
    else if (bridge.getSplitDiffState().enabled) show("xm-split-diff-badge", "block");

    // Sidebar panes
    show("xm-sidebar-mode-bar", next === "structure" ? "" : "none");
    show("xm-sample-group", (next === "structure" && samples.length > 1) ? "block" : "none");
    show("xm-editor-pane", (next === "structure" && isEditMode) ? "flex" : "none");
    show("xm-explore-pane", (next === "structure" && !isEditMode) ? "flex" : "none");
    show("xm-ws-inspector-plots2d", next === "plots2d" ? "flex" : "none");
    show("xm-ws-inspector-trajectory", next === "trajectory" ? "flex" : "none");
    show("xm-ws-inspector-project", next === "project" ? "flex" : "none");
    show("xm-ws-inspector-character", next === "character" ? "flex" : "none");
    show("xm-ws-inspector-composer", next === "composer" ? "flex" : "none");

    // Bottom action buttons
    const show3dAct = next === "structure" || next === "trajectory";
    ["xm-copy-py", "xm-dl-png", "xm-dl-svg", "xm-open-file-btn"].forEach((id) => {
      show(id, show3dAct ? "inline-flex" : "none");
    });
    document.querySelectorAll(".xm-ws2-act").forEach((b) => {
      b.style.display = next === "plots2d" ? "inline-flex" : "none";
    });
    document.querySelectorAll(".xm-ws4-act").forEach((b) => {
      b.style.display = next === "project" ? "inline-flex" : "none";
    });
    document.querySelectorAll(".xm-ws5-act").forEach((b) => {
      b.style.display = next === "character" ? "inline-flex" : "none";
    });
    document.querySelectorAll(".xm-ws6-act").forEach((b) => {
      b.style.display = next === "composer" ? "inline-flex" : "none";
    });
    syncLiveXrdButton();

    if (next === "structure") {
      bridge.requestRender();
    } else if (next === "plots2d") {
      refreshWorkspace2();
    } else if (next === "trajectory") {
      wsState.traj.baseAzimuth = bridge.getState().azimuth;
      renderWorkspace3DockAndInspector();
      renderTrajectorySparkline();
      bridge.requestRender();
    } else if (next === "project") {
      renderWorkspace4Project();
    }
    for (const hk of externalWorkspaceHooks) {
      if (typeof hk.onActivate === "function") hk.onActivate(next, wsState);
    }
    bridge.refreshPythonSnippet();
  }

  // Chain M3 Python snippet provider & file upload interceptor cleanly
  const prevSnippetProvider = typeof bridge.getPythonSnippetProvider === "function"
    ? bridge.getPythonSnippetProvider()
    : null;
  bridge.setPythonSnippetProvider((ctxObj) => {
    if (wsState.activeWorkspace === "plots2d") {
      return buildPlot2DPythonSnippet();
    }
    if (wsState.activeWorkspace === "trajectory") {
      return buildTrajectoryPythonSnippet();
    }
    if (wsState.activeWorkspace === "project") {
      return buildFullProjectPythonScript();
    }
    return typeof prevSnippetProvider === "function" ? prevSnippetProvider(ctxObj) : null;
  });

  const prevUploadInterceptor = typeof bridge.getUploadInterceptor === "function"
    ? bridge.getUploadInterceptor()
    : null;
  bridge.setUploadInterceptor((name, text) => {
    const low = String(name || "").toLowerCase();
    if (low.endsWith(".json")) {
      try {
        const parsed = JSON.parse(text);
        if (parsed && typeof parsed === "object" && parsed.structures && !parsed.pristine_atoms) {
          setTimeout(() => openProjectFromObject(parsed), 0);
          return bridge.getBaseData();
        }
      } catch (_) {
        // Fall through to M3 session handler
      }
    }
    return typeof prevUploadInterceptor === "function" ? prevUploadInterceptor(name, text) : null;
  });

  // Wire Workspace Rail tabs + WAI-ARIA keyboard roving navigation
  const wsTabs = Array.from(document.querySelectorAll("#xm-workspace-rail .xm-ws-tab"));
  wsTabs.forEach((tab, idx) => {
    tab.addEventListener("click", () => setActiveWorkspace(tab.dataset.workspace));
    tab.addEventListener("keydown", (e) => {
      let nextIdx = -1;
      if (e.key === "ArrowRight") nextIdx = (idx + 1) % wsTabs.length;
      else if (e.key === "ArrowLeft") nextIdx = (idx - 1 + wsTabs.length) % wsTabs.length;
      else if (e.key === "Home") nextIdx = 0;
      else if (e.key === "End") nextIdx = wsTabs.length - 1;
      if (nextIdx >= 0) {
        e.preventDefault();
        wsTabs[nextIdx].focus();
        setActiveWorkspace(wsTabs[nextIdx].dataset.workspace);
      }
    });
  });

  // Wire "Live Powder XRD ->" jump button
  document.getElementById("xm-btn-live-xrd")?.addEventListener("click", () => {
    wsState.plot2d.family = "xrd";
    wsState.plot2d.uploadedDataset = null;
    setActiveWorkspace("plots2d");
    announce("Computed live powder XRD pattern from active 3D crystal");
  });

  // Wire Workspace 2 bottom actions & file input
  document.getElementById("xm-plot2d-copy-py")?.addEventListener("click", async () => {
    const code = buildPlot2DPythonSnippet();
    if (navigator.clipboard) await navigator.clipboard.writeText(code);
    announce("Copied 2D Python snippet!");
  });
  document.getElementById("xm-plot2d-dl-png")?.addEventListener("click", () => {
    const c = document.getElementById("xm-plot2d-canvas");
    if (!c) return;
    const link = document.createElement("a");
    link.download = `plot_${wsState.plot2d.family}.png`;
    link.href = c.toDataURL("image/png");
    link.click();
    announce(`Downloaded ${link.download}`);
  });
  document.getElementById("xm-plot2d-dl-svg")?.addEventListener("click", () => {
    const svg = exportActivePlot2DSVG();
    downloadTextFile(`plot_${wsState.plot2d.family}.svg`, svg, "image/svg+xml;charset=utf-8");
    announce(`Downloaded plot_${wsState.plot2d.family}.svg`);
  });
  document.getElementById("xm-plot2d-add-project")?.addEventListener("click", addActivePlotToProject);
  document.getElementById("xm-plot2d-open-btn")?.addEventListener("click", () => {
    document.getElementById("xm-plot2d-file-input")?.click();
  });
  document.getElementById("xm-plot2d-file-input")?.addEventListener("change", async (e) => {
    const file = e.target.files && e.target.files[0];
    if (!file) return;
    try {
      wsState.plot2d.uploadedDataset = parse2DDatasetText(file.name, await file.text());
      refreshWorkspace2();
      announce(`Loaded 2D dataset ${file.name}`);
    } catch (err) {
      announce(`2D parse error: ${err.message}`);
    }
  });

  // Wire Workspace 4 bottom actions & project file input
  document.getElementById("xm-proj-save-action")?.addEventListener("click", saveProjectDownload);
  document.getElementById("xm-proj-open-action")?.addEventListener("click", () => {
    document.getElementById("xm-proj-file-input")?.click();
  });
  document.getElementById("xm-proj-copy-py-action")?.addEventListener("click", async () => {
    const py = buildFullProjectPythonScript();
    if (navigator.clipboard) await navigator.clipboard.writeText(py);
    announce("Copied full project Python script!");
  });
  document.getElementById("xm-proj-dl-py-action")?.addEventListener("click", () => {
    downloadTextFile("reproduce_project.py", buildFullProjectPythonScript(), "text/x-python;charset=utf-8");
    announce("Downloaded reproduce_project.py");
  });
  document.getElementById("xm-proj-file-input")?.addEventListener("change", async (e) => {
    const file = e.target.files && e.target.files[0];
    if (!file) return;
    try {
      const parsed = JSON.parse(await file.text());
      openProjectFromObject(parsed);
    } catch (err) {
      announce(`Project open error: ${err.message}`);
    }
  });

  // React to sample, frame, theme & resize updates
  bridge.onSampleChange(() => {
    syncLiveXrdButton();
    if (wsState.activeWorkspace === "plots2d" && wsState.plot2d.family === "xrd" && !wsState.plot2d.uploadedDataset) {
      refreshWorkspace2();
    } else if (wsState.activeWorkspace === "trajectory") {
      renderWorkspace3DockAndInspector();
      renderTrajectorySparkline();
    } else if (wsState.activeWorkspace === "project") {
      renderWorkspace4Project();
    }
    for (const hk of externalWorkspaceHooks) {
      if (typeof hk.onContextUpdate === "function") hk.onContextUpdate("sample", wsState);
    }
  });
  if (typeof bridge.onFrameChange === "function") {
    bridge.onFrameChange(() => {
      if (wsState.activeWorkspace === "trajectory") {
        syncTrajWidgets();
        renderTrajectorySparkline();
      }
    });
  }
  ["xm-preset", "xm-precise", "xm-bg-color"].forEach((cid) => {
    const el = document.getElementById(cid);
    if (el) {
      el.addEventListener("change", () => {
        if (wsState.activeWorkspace === "plots2d") refreshWorkspace2();
        else if (wsState.activeWorkspace === "trajectory") renderTrajectorySparkline();
        else if (wsState.activeWorkspace === "project") renderWorkspace4Project();
        for (const hk of externalWorkspaceHooks) {
          if (typeof hk.onContextUpdate === "function") hk.onContextUpdate("theme", wsState);
        }
      });
    }
  });
  const winTarget = typeof window !== "undefined" ? window : rootGlobal;
  if (winTarget && typeof winTarget.addEventListener === "function") {
    winTarget.addEventListener("resize", () => {
      if (wsState.activeWorkspace === "plots2d" && lastBuiltPlotSpec) {
        renderPlot2DToCanvas(lastBuiltPlotSpec);
      } else if (wsState.activeWorkspace === "trajectory") {
        renderTrajectorySparkline();
      }
      for (const hk of externalWorkspaceHooks) {
        if (typeof hk.onContextUpdate === "function") hk.onContextUpdate("resize", wsState);
      }
    });
  }

  // Initialize default Workspace 1 state cleanly (preserving 100% M1/M3/M4 startup!)
  const shellInit = document.getElementById("xm-shell");
  if (shellInit) shellInit.dataset.activeWorkspace = "structure";
  syncLiveXrdButton();

  const workspacesAPI = {
    getState: () => wsState,
    getActiveWorkspace: () => wsState.activeWorkspace,
    setActiveWorkspace,
    getPlotFamilies: () => PLOT_FAMILIES.slice(),
    buildActivePlot2DSpec,
    refreshWorkspace2,
    exportActivePlot2DSVG,
    buildPlot2DPythonSnippet,
    parse2DDatasetText,
    computeXRDUnified,
    computeTrajectoryMetrics,
    seekTrajectoryOrOrbitFrame,
    activateSN2ReactionQuickScene,
    buildTrajectoryPythonSnippet,
    addActivePlotToProject,
    buildProjectObject,
    openProjectFromObject,
    openProjectFromJSON: (txt) => openProjectFromObject(JSON.parse(txt)),
    buildFullProjectPythonScript,
    saveProjectDownload,
    registerWorkspaceHooks,
  };
  if (typeof window !== "undefined") window.XMStudioWorkspacesUI = workspacesAPI;
  rootGlobal.XMStudioWorkspacesUI = workspacesAPI;
})();

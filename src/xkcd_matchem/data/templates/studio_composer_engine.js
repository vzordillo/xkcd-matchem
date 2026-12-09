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
 * Milestone 6 Offline WYSIWYG Millimeter Figure, Poster, Comic & Explainer
 * Scene-Graph Engine, Dual Canvas/SVG Renderer & .xkcdmc.json Sync:
 * - ComposerSessionJS: physical millimeter board (width_mm, height_mm,
 *   grid_mm = 5, snap_enabled = true), 7 starter templates, 4 canonical node
 *   kinds ("scientific_panel", "character", "annotation", "raster_import"),
 *   O(1) undo/redo command history, multi-select, marquee, 8-handle resize,
 *   smart alignment snap guides, group/ungroup, lock/visibility, z-ordering,
 *   align/distribute, and reusable character/callout presets.
 * - 1:1 Dual-Backend Composition Renderer (renderCompositionCanvasJS,
 *   exportCompositionSVGJS) interoperating directly with XMCharacterRig,
 *   XMPlots2D, and 3D structure panel bridge callbacks + standalone fallback
 *   projector with unified physical-Angstrom scale across linked panels.
 * - Lossless .xkcdmc.json v1.0 round-trip (toProjectCompositionJS,
 *   fromProjectCompositionJS) with explicit raster_imports &
 *   gui_only_transforms provenance, plus PEP-8 (<= 80-col) Python codegen
 *   (compositionToPythonJS).
 */
(function (root) {
  "use strict";

  const DEG2RAD = Math.PI / 180.0;
  const RAD2DEG = 180.0 / Math.PI;
  const MAX_PY_COL = 78;
  const PROJECT_SCHEMA_VERSION = "1.0";
  const MAX_CANVAS_BACKING_PX = 4096;

  // ---------------------------------------------------------------------------
  // 1. Optional Sibling Module Discovery (Browser globals & Node CommonJS)
  // ---------------------------------------------------------------------------

  function _requireNodeSibling(relPath) {
    /* @xm-standalone-start:return null; */
    if (typeof require === "function") {
      try {
        return require(relPath);
      } catch (_err) {
        return null;
      }
    }
    return null;
    /* @xm-standalone-end */
  }

  let _cachedNodePatrickFontCss = null;
  function _loadNodePatrickHandFontCss() {
    /* @xm-standalone-start:return ""; */
    if (_cachedNodePatrickFontCss !== null) return _cachedNodePatrickFontCss;
    if (typeof require === "function" && typeof __dirname === "string") {
      try {
        const fs = require("fs");
        const path = require("path");
        const fp = path.join(__dirname, "..", "fonts", "PatrickHand-Regular.ttf");
        if (fs.existsSync(fp)) {
          const b64 = fs.readFileSync(fp).toString("base64");
          _cachedNodePatrickFontCss =
            "@font-face { font-family: 'Patrick Hand'; font-style: normal;" +
            " font-weight: 400; src: url('data:font/ttf;base64," +
            b64 +
            "') format('truetype'); }";
          return _cachedNodePatrickFontCss;
        }
      } catch (_err) {
        _cachedNodePatrickFontCss = "";
      }
    }
    _cachedNodePatrickFontCss = "";
    return "";
    /* @xm-standalone-end */
  }

  function resolveCharacterRigModule(opts) {
    if (opts && opts.characterRig) return opts.characterRig;
    if (root && root.XMCharacterRig) return root.XMCharacterRig;
    if (typeof window !== "undefined" && window.XMCharacterRig) {
      return window.XMCharacterRig;
    }
    return _requireNodeSibling("./studio_character_rig.js");
  }

  function resolvePlots2DModule(opts) {
    if (opts && opts.plots2D) return opts.plots2D;
    if (root && root.XMPlots2D) return root.XMPlots2D;
    if (typeof window !== "undefined" && window.XMPlots2D) {
      return window.XMPlots2D;
    }
    return _requireNodeSibling("./studio_plots_2d.js");
  }

  // ---------------------------------------------------------------------------
  // 2. Exact 9 ThemePresets, WCAG 2.1 Contrast & 4-Tier StrokeHierarchy
  // ---------------------------------------------------------------------------

  function mkPreset(name, s, l, r, bg, ink, lw, fs, ts, dpi) {
    return Object.freeze({
      name,
      font: "Patrick Hand",
      sketch_scale: s,
      sketch_length: l,
      sketch_randomness: r,
      figure_facecolor: bg,
      axes_facecolor: bg,
      ink_color: ink,
      linewidth: lw,
      font_size: fs,
      title_size: ts,
      dpi,
    });
  }

  const THEME_PRESETS = Object.freeze({
    classic: mkPreset("classic", 1.0, 100.0, 2.0, "#FFFFFF", "#111111", 1.8, 12.0, 14.0, 160),
    notebook: mkPreset("notebook", 0.85, 110.0, 1.8, "#FFFFFF", "#111111", 1.7, 11.0, 13.0, 140),
    poster: mkPreset("poster", 0.8, 115.0, 1.7, "#FFFFFF", "#111111", 2.2, 13.0, 16.0, 200),
    minimal: mkPreset("minimal", 0.45, 135.0, 1.3, "#FFFFFF", "#111111", 1.5, 11.0, 13.0, 160),
    dark_chalk: mkPreset("dark_chalk", 1.05, 95.0, 2.1, "#181C24", "#F2EFE9", 1.9, 12.0, 14.0, 160),
    blueprint: mkPreset("blueprint", 0.85, 110.0, 1.7, "#163A5F", "#F0F6FC", 1.8, 12.0, 14.0, 160),
    talk_16x9: mkPreset("talk_16x9", 0.85, 115.0, 1.6, "#FFFFFF", "#111111", 2.2, 14.5, 18.0, 180),
    talk_dark: mkPreset("talk_dark", 0.95, 105.0, 1.8, "#181C24", "#F2EFE9", 2.2, 14.5, 18.0, 180),
    graphical_abstract: mkPreset("graphical_abstract", 0.75, 120.0, 1.5, "#FFFFFF", "#111111", 1.6, 10.5, 12.5, 300),
  });

  const COLORMAPS = Object.freeze({
    viridis: Object.freeze(["#440154", "#3B528B", "#21918C", "#5EC962", "#FDE725"]),
    plasma: Object.freeze(["#0D0887", "#7E03A8", "#CC4778", "#F89540", "#F0F921"]),
    coolwarm: Object.freeze(["#3B4CC0", "#8DB0FE", "#F7F7F7", "#F4987A", "#B40426"]),
    cividis: Object.freeze(["#00204D", "#414D6B", "#7C7B78", "#BCAF6F", "#FFEA46"]),
    inferno: Object.freeze(["#000004", "#57106E", "#BB3754", "#F98E09", "#FCFFA4"]),
    magma: Object.freeze(["#000004", "#51127C", "#B73779", "#FC8961", "#FCFDBF"]),
  });

  // Compact covalent radius (Å) + element fill color for standalone 3D/2D projection
  const STANDALONE_ATOM_STYLE = Object.freeze({
    H: [0.32, "#FFFFFF"],
    C: [0.75, "#4A5568"],
    N: [0.71, "#3B82F6"],
    O: [0.63, "#EF4444"],
    F: [0.64, "#22C55E"],
    Na: [1.55, "#A855F7"],
    Mg: [1.39, "#16A34A"],
    Al: [1.26, "#94A3B8"],
    Si: [1.16, "#E69F00"],
    P: [1.11, "#F97316"],
    S: [1.03, "#EAB308"],
    Cl: [0.99, "#10B981"],
    K: [1.96, "#8B5CF6"],
    Ca: [1.71, "#22C55E"],
    Ti: [1.36, "#64748B"],
    Fe: [1.16, "#D97706"],
    Co: [1.11, "#2563EB"],
    Ni: [1.10, "#14B8A6"],
    Cu: [1.12, "#D55E00"],
    Zn: [1.18, "#6366F1"],
    Br: [1.14, "#991B1B"],
    Ag: [1.28, "#CBD5E1"],
    I: [1.33, "#6B21A8"],
    Pt: [1.23, "#94A3B8"],
    Au: [1.24, "#F59E0B"],
  });

  function clamp(val, lo, hi) {
    return Math.max(lo, Math.min(hi, Number(val)));
  }

  function round2(val) {
    return Math.round(Number(val) * 100) / 100;
  }

  function round3(val) {
    return Math.round(Number(val) * 1000) / 1000;
  }

  function deepClone(val) {
    if (val === undefined) return null;
    if (val === null || typeof val !== "object") return val;
    return JSON.parse(JSON.stringify(val));
  }

  function escapeXml(val) {
    return String(val == null ? "" : val)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&apos;");
  }

  function fmtSvg(val) {
    const n = Number(val);
    return Number.isFinite(n) ? n.toFixed(2) : "0.00";
  }

  function parseHexRgb(color) {
    const raw = String(color || "#111111").trim();
    if (raw.startsWith("#")) {
      const hex = raw.slice(1);
      if (hex.length === 3) {
        return [
          parseInt(hex[0] + hex[0], 16) / 255,
          parseInt(hex[1] + hex[1], 16) / 255,
          parseInt(hex[2] + hex[2], 16) / 255,
        ];
      }
      if (hex.length >= 6) {
        return [
          parseInt(hex.slice(0, 2), 16) / 255,
          parseInt(hex.slice(2, 4), 16) / 255,
          parseInt(hex.slice(4, 6), 16) / 255,
        ];
      }
    }
    if (raw.toLowerCase() === "white") return [1, 1, 1];
    if (raw.toLowerCase() === "black") return [0, 0, 0];
    return [0.067, 0.067, 0.067];
  }

  function rgbToHex(rgb) {
    const toByte = (v) =>
      Math.max(0, Math.min(255, Math.round(Number(v) * 255)))
        .toString(16)
        .padStart(2, "0");
    return ("#" + toByte(rgb[0]) + toByte(rgb[1]) + toByte(rgb[2])).toUpperCase();
  }

  function linearizeChannel(val) {
    return val <= 0.04045 ? val / 12.92 : Math.pow((val + 0.055) / 1.055, 2.4);
  }

  function relativeLuminanceJS(color) {
    const rgb = parseHexRgb(color);
    return (
      0.2126 * linearizeChannel(rgb[0]) +
      0.7152 * linearizeChannel(rgb[1]) +
      0.0722 * linearizeChannel(rgb[2])
    );
  }

  function wcagContrastRatioJS(fgColor, bgColor) {
    const lumFg = relativeLuminanceJS(fgColor);
    const lumBg = relativeLuminanceJS(bgColor);
    const hi = Math.max(lumFg, lumBg);
    const lo = Math.min(lumFg, lumBg);
    return (hi + 0.05) / (lo + 0.05);
  }

  function isDarkBackgroundJS(bgColor) {
    return relativeLuminanceJS(bgColor) < 0.18;
  }

  function blendColorsJS(colorA, colorB, weightB) {
    const a = parseHexRgb(colorA);
    const b = parseHexRgb(colorB);
    const w = clamp(weightB, 0.0, 1.0);
    return rgbToHex([
      a[0] + (b[0] - a[0]) * w,
      a[1] + (b[1] - a[1]) * w,
      a[2] + (b[2] - a[2]) * w,
    ]);
  }

  function bestContrastTextJS(bgColor, darkCol, lightCol) {
    const dark = darkCol || "#111111";
    const light = lightCol || "#FFFFFF";
    const darkCr = wcagContrastRatioJS(dark, bgColor);
    const lightCr = wcagContrastRatioJS(light, bgColor);
    const best = darkCr >= lightCr ? dark : light;
    if (Math.max(darkCr, lightCr) >= 4.5) return best;
    return wcagContrastRatioJS("#000000", bgColor) >=
      wcagContrastRatioJS("#FFFFFF", bgColor)
      ? "#000000"
      : "#FFFFFF";
  }

  function ensureWcagColorJS(fgColor, bgColor, minRatio) {
    const ratioReq = minRatio == null ? 4.5 : Number(minRatio);
    const fgHex = rgbToHex(parseHexRgb(fgColor));
    if (wcagContrastRatioJS(fgHex, bgColor) >= ratioReq) return fgHex;
    let target = isDarkBackgroundJS(bgColor) ? "#FFFFFF" : "#111111";
    if (wcagContrastRatioJS(target, bgColor) < ratioReq) {
      target =
        wcagContrastRatioJS("#FFFFFF", bgColor) >=
        wcagContrastRatioJS("#000000", bgColor)
          ? "#FFFFFF"
          : "#000000";
    }
    if (wcagContrastRatioJS(target, bgColor) <= ratioReq) return target;
    let lo = 0.0;
    let hi = 1.0;
    for (let k = 0; k < 18; k += 1) {
      const mid = 0.5 * (lo + hi);
      const cand = blendColorsJS(fgHex, target, mid);
      if (wcagContrastRatioJS(cand, bgColor) >= ratioReq) hi = mid;
      else lo = mid;
    }
    return blendColorsJS(fgHex, target, hi);
  }

  function getThemePresetJS(preset) {
    if (preset && typeof preset === "object" && preset.ink_color) return preset;
    const key = String(preset || "classic").trim().toLowerCase();
    return THEME_PRESETS[key] || THEME_PRESETS.classic;
  }

  function strokeWeightsJS(preset) {
    const p = getThemePresetJS(preset);
    const base = Number(p.linewidth || 1.8);
    return {
      primary: round2(base),
      frame: round2(Math.max(base, base * 1.06)),
      overlay: round2(Math.max(1.05, base * 0.70)),
      guide: round2(Math.max(0.75, base * 0.52)),
      leader: round2(Math.max(0.90, base * 0.60)),
    };
  }

  function resolveComposerThemeJS(optsInput) {
    const opts = optsInput || {};
    const preset = getThemePresetJS(opts.preset || "classic");
    const figBg = String(
      opts.background && String(opts.background).startsWith("#")
        ? opts.background
        : opts.figureFacecolor || preset.figure_facecolor
    );
    const axesBg = String(
      opts.axesFacecolor ||
        (opts.background && String(opts.background).startsWith("#")
          ? opts.background
          : preset.axes_facecolor)
    );
    const dark = isDarkBackgroundJS(figBg);
    const isBlueprint = figBg.toLowerCase() === "#163a5f" || preset.name === "blueprint";
    const ink = ensureWcagColorJS(opts.ink || preset.ink_color, figBg, 4.5);
    const guide = isBlueprint
      ? "#64B5F6"
      : dark
      ? "#94A3B8"
      : "#5A6270";
    const accent = ensureWcagColorJS(
      opts.accent || (dark ? "#56B4E9" : "#0072B2"),
      figBg,
      3.5
    );
    const surface = isBlueprint
      ? "#1E4976"
      : dark
      ? blendColorsJS(axesBg, "#FFFFFF", 0.10)
      : "#F6F3EC";
    const scrollFill = isBlueprint
      ? "#1D4670"
      : dark
      ? "#242A36"
      : "#F6ECD4";
    const scrollRoller = isBlueprint
      ? "#285B8F"
      : dark
      ? "#323B4C"
      : "#E2C896";
    const scrollInk = ensureWcagColorJS(
      dark || isBlueprint ? ink : "#3A2618",
      scrollFill,
      4.5
    );
    const scrollRule = isBlueprint
      ? "#5C9CE6"
      : dark
      ? "#64748B"
      : "#B69562";
    const precise = Boolean(opts.precise || opts.precise_mode);
    const wiggle = precise
      ? 0.0
      : opts.wiggle != null
      ? Math.max(0.0, Number(opts.wiggle))
      : Number(preset.sketch_scale);
    const sw = strokeWeightsJS(preset);
    const fontFamily = String(opts.fontFamily || opts.font_family || preset.font || "Patrick Hand");
    return {
      presetName: preset.name,
      preset,
      figBg,
      bg: axesBg,
      dark,
      isBlueprint,
      ink,
      guide,
      accent,
      surface,
      scrollFill,
      scrollRoller,
      scrollInk,
      scrollRule,
      precise,
      wiggle,
      sketchLength: Number(preset.sketch_length || 100.0),
      sw,
      fontFamily,
      fontSize: Number(opts.fontSize || preset.font_size || 12.0),
      titleSize: Number(opts.titleSize || preset.title_size || 14.0),
    };
  }

  function sampleColormapHex(cmapName, t) {
    const key = String(cmapName || "viridis").trim().toLowerCase();
    const stops = COLORMAPS[key] || COLORMAPS.viridis;
    const u = clamp(t, 0.0, 1.0) * (stops.length - 1);
    const i0 = Math.min(stops.length - 2, Math.max(0, Math.floor(u)));
    const frac = u - i0;
    return blendColorsJS(stops[i0], stops[i0 + 1], frac);
  }

  // ---------------------------------------------------------------------------
  // 3. Long-Wavelength (~100 px) Sketch & Word-Wrapping Utilities
  // ---------------------------------------------------------------------------

  function sketchSegmentPx(p0, p1, wiggleAmp, wavelengthPx, seed) {
    if (wiggleAmp <= 0.01) return [p0, p1];
    const dx = p1[0] - p0[0];
    const dy = p1[1] - p0[1];
    const len = Math.hypot(dx, dy);
    if (len < 4.0) return [p0, p1];
    const waveLen = Math.max(65.0, Number(wavelengthPx || 100.0));
    const steps = Math.max(6, Math.min(18, Math.round(len / 14)));
    const cycles = Math.max(0.55, Math.min(len / waveLen, 2.4));
    const effAmp = wiggleAmp * 0.62 * Math.min(1.0, len / 38.0);
    const nx = -dy / len;
    const ny = dx / len;
    const pts = [];
    for (let i = 0; i <= steps; i += 1) {
      const t = i / steps;
      const env = Math.sin(Math.PI * t);
      const drift =
        0.82 * Math.sin(t * Math.PI * 1.4 * cycles + seed * 2.71) +
        0.18 * Math.sin(t * Math.PI * 2.6 * cycles + seed * 4.37);
      const off = effAmp * env * drift;
      pts.push([p0[0] + dx * t + nx * off, p0[1] + dy * t + ny * off]);
    }
    return pts;
  }

  function sketchRectPointsPx(x, y, w, h, wiggleAmp, wavelengthPx, seed) {
    const corners = [
      [x, y],
      [x + w, y],
      [x + w, y + h],
      [x, y + h],
    ];
    if (wiggleAmp <= 0.01) return corners;
    const out = [];
    for (let i = 0; i < 4; i += 1) {
      const seg = sketchSegmentPx(
        corners[i],
        corners[(i + 1) % 4],
        wiggleAmp,
        wavelengthPx,
        seed + i * 2.3
      );
      for (let k = i === 0 ? 0 : 1; k < seg.length; k += 1) {
        out.push(seg[k]);
      }
    }
    return out;
  }

  function pointsToSvgPath(pts, closed) {
    if (!pts || pts.length === 0) return "";
    const parts = [`M ${fmtSvg(pts[0][0])} ${fmtSvg(pts[0][1])}`];
    for (let i = 1; i < pts.length; i += 1) {
      parts.push(`L ${fmtSvg(pts[i][0])} ${fmtSvg(pts[i][1])}`);
    }
    if (closed) parts.push("Z");
    return parts.join(" ");
  }

  function estimateTextWidthPx(text, fontPx) {
    const s = String(text == null ? "" : text);
    let units = 0;
    for (let i = 0; i < s.length; i += 1) {
      const code = s.charCodeAt(i);
      if ("ilI.,:;|!'` ".includes(s[i])) units += 0.34;
      else if ("MW@#%&⇌→⇔".includes(s[i])) units += 0.72;
      else if (
        (code >= 0x0370 && code <= 0x03FF) ||
        (code >= 0x2020 && code <= 0x22FF) ||
        code === 0x00C5 ||
        code === 0x00B0
      ) units += 0.57;
      else if (code > 0x0370) units += 0.66;
      else units += 0.54;
    }
    return units * Number(fontPx || 12.0);
  }

  function wrapTextLinesPx(text, maxWidthPx, fontPx) {
    const raw = String(text == null ? "" : text);
    if (!raw.trim()) return [];
    const capW = Math.max(24, Number(maxWidthPx || 160));
    const paragraphs = raw.split(/\r?\n/);
    const out = [];
    for (const para of paragraphs) {
      const words = para.trim().split(/\s+/).filter(Boolean);
      if (words.length === 0) {
        out.push("");
        continue;
      }
      let cur = "";
      for (const word of words) {
        const cand = cur ? `${cur} ${word}` : word;
        if (!cur || estimateTextWidthPx(cand, fontPx) <= capW) {
          cur = cand;
        } else {
          out.push(cur);
          cur = word;
        }
      }
      if (cur) out.push(cur);
    }
    return out;
  }

  // ---------------------------------------------------------------------------
  // 4. Clean Mathematical Equation Parser & Dual Canvas/SVG Layout Engine
  // ---------------------------------------------------------------------------

  const MATH_SYMBOL_MAP = Object.freeze({
    alpha: "\u03B1",
    beta: "\u03B2",
    gamma: "\u03B3",
    delta: "\u03B4",
    epsilon: "\u03F5",
    varepsilon: "\u03B5",
    zeta: "\u03B6",
    eta: "\u03B7",
    theta: "\u03B8",
    vartheta: "\u03D1",
    iota: "\u03B9",
    kappa: "\u03BA",
    lambda: "\u03BB",
    mu: "\u03BC",
    nu: "\u03BD",
    xi: "\u03BE",
    pi: "\u03C0",
    rho: "\u03C1",
    sigma: "\u03C3",
    varsigma: "\u03C2",
    tau: "\u03C4",
    upsilon: "\u03C5",
    phi: "\u03D5",
    varphi: "\u03C6",
    chi: "\u03C7",
    psi: "\u03C8",
    omega: "\u03C9",
    Gamma: "\u0393",
    Delta: "\u0394",
    Theta: "\u0398",
    Lambda: "\u039B",
    Xi: "\u039E",
    Pi: "\u03A0",
    Sigma: "\u03A3",
    Upsilon: "\u03A5",
    Phi: "\u03A6",
    Psi: "\u03A8",
    Omega: "\u03A9",
    nabla: "\u2207",
    hbar: "\u210F",
    partial: "\u2202",
    infty: "\u221E",
    AA: "\u00C5",
    angstrom: "\u00C5",
    circ: "\u00B0",
    deg: "\u00B0",
    to: " \u2192 ",
    rightarrow: " \u2192 ",
    leftarrow: " \u2190 ",
    leftrightarrow: " \u2194 ",
    Rightarrow: " \u21D2 ",
    Leftarrow: " \u21D0 ",
    Leftrightarrow: " \u21D4 ",
    rightleftharpoons: " \u21CC ",
    pm: " \u00B1 ",
    mp: " \u2213 ",
    times: " \u00D7 ",
    cdot: "\u00B7",
    approx: " \u2248 ",
    sim: " \u223C ",
    equiv: " \u2261 ",
    neq: " \u2260 ",
    ne: " \u2260 ",
    le: " \u2264 ",
    leq: " \u2264 ",
    ge: " \u2265 ",
    geq: " \u2265 ",
    ll: " \u226A ",
    gg: " \u226B ",
    propto: " \u221D ",
    in: " \u2208 ",
    sum: "\u2211",
    prod: "\u220F",
    int: "\u222B",
    ddagger: "\u2021",
    dagger: "\u2020",
    ell: "\u2113",
    quad: "  ",
    qquad: "    ",
  });

  function stripMathDelimiters(raw) {
    let s = String(raw == null ? "" : raw).trim();
    if (s.startsWith("$$") && s.endsWith("$$") && s.length >= 4) {
      s = s.slice(2, -2).trim();
    } else if (s.startsWith("$") && s.endsWith("$") && s.length >= 2) {
      s = s.slice(1, -1).trim();
    }
    return s;
  }

  function parseMathLatexJS(latexInput) {
    const src = stripMathDelimiters(latexInput);
    let pos = 0;

    function skipSpaces() {
      while (pos < src.length && src[pos] === " ") pos += 1;
    }

    function parseGroupOrAtom(stopAtCloseBrace) {
      if (pos >= src.length) return { kind: "text", value: "" };
      if (src[pos] === "{") {
        pos += 1;
        const inner = parseSequence(true);
        if (pos < src.length && src[pos] === "}") pos += 1;
        return inner;
      }
      if (src[pos] === "\\") {
        pos += 1;
        if (pos >= src.length) return { kind: "text", value: "" };
        if (!/[A-Za-z]/.test(src[pos])) {
          const ch = src[pos];
          pos += 1;
          if (ch === "," || ch === ";" || ch === " ") {
            return { kind: "text", value: " " };
          }
          return { kind: "text", value: ch };
        }
        const startCmd = pos;
        while (pos < src.length && /[A-Za-z]/.test(src[pos])) pos += 1;
        const cmd = src.slice(startCmd, pos);
        skipSpaces();
        if (cmd === "frac") {
          skipSpaces();
          const num = parseGroupOrAtom(false);
          skipSpaces();
          const den = parseGroupOrAtom(false);
          return { kind: "frac", num, den };
        }
        if (cmd === "sqrt") {
          skipSpaces();
          const body = parseGroupOrAtom(false);
          return { kind: "sqrt", body };
        }
        if (
          cmd === "text" ||
          cmd === "mathrm" ||
          cmd === "mathbf" ||
          cmd === "mathit" ||
          cmd === "operatorname"
        ) {
          skipSpaces();
          return parseGroupOrAtom(false);
        }
        if (cmd === "left" || cmd === "right") {
          if (pos < src.length) {
            const delim = src[pos];
            pos += 1;
            return { kind: "text", value: delim === "." ? "" : delim };
          }
          return { kind: "text", value: "" };
        }
        if (Object.prototype.hasOwnProperty.call(MATH_SYMBOL_MAP, cmd)) {
          return { kind: "text", value: MATH_SYMBOL_MAP[cmd] };
        }
        return { kind: "text", value: cmd };
      }
      if (stopAtCloseBrace && src[pos] === "}") {
        return { kind: "text", value: "" };
      }
      const ch = src[pos];
      pos += 1;
      if (ch === "-") return { kind: "text", value: "\u2212" };
      return { kind: "text", value: ch };
    }

    function parseSequence(stopAtCloseBrace) {
      const items = [];
      while (pos < src.length) {
        if (stopAtCloseBrace && src[pos] === "}") break;
        if (src[pos] === "^" || src[pos] === "_") {
          const prev =
            items.length > 0 ? items.pop() : { kind: "text", value: "" };
          let sup = prev.kind === "scripts" ? prev.sup : null;
          let sub = prev.kind === "scripts" ? prev.sub : null;
          const base = prev.kind === "scripts" ? prev.base : prev;
          while (pos < src.length && (src[pos] === "^" || src[pos] === "_")) {
            const op = src[pos];
            pos += 1;
            const arg = parseGroupOrAtom(false);
            if (op === "^") sup = arg;
            else sub = arg;
          }
          items.push({ kind: "scripts", base, sub, sup });
          continue;
        }
        const atom = parseGroupOrAtom(stopAtCloseBrace);
        if (
          atom.kind === "text" &&
          items.length > 0 &&
          items[items.length - 1].kind === "text" &&
          pos < src.length &&
          src[pos] !== "^" &&
          src[pos] !== "_"
        ) {
          items[items.length - 1].value += atom.value;
        } else {
          items.push(atom);
        }
      }
      if (items.length === 1) return items[0];
      return { kind: "row", items };
    }

    return parseSequence(false);
  }

  function measureMathNode(node, fontPx) {
    if (!node) return { kind: "empty", width: 0, ascent: 0, descent: 0, fontPx };
    if (node.kind === "text") {
      const val = String(node.value || "");
      const w = estimateTextWidthPx(val, fontPx);
      return {
        kind: "text",
        value: val,
        fontPx,
        width: w,
        ascent: fontPx * 0.74,
        descent: fontPx * 0.24,
      };
    }
    if (node.kind === "row") {
      const children = (node.items || []).map((it) => measureMathNode(it, fontPx));
      let width = 0;
      let ascent = fontPx * 0.72;
      let descent = fontPx * 0.22;
      for (const ch of children) {
        width += ch.width;
        ascent = Math.max(ascent, ch.ascent);
        descent = Math.max(descent, ch.descent);
      }
      return { kind: "row", children, fontPx, width, ascent, descent };
    }
    if (node.kind === "scripts") {
      const baseM = measureMathNode(node.base, fontPx);
      const subFs = Math.max(7.5, fontPx * 0.68);
      const subM = node.sub ? measureMathNode(node.sub, subFs) : null;
      const supM = node.sup ? measureMathNode(node.sup, subFs) : null;
      const scriptW = Math.max(subM ? subM.width : 0, supM ? supM.width : 0);
      const supShift = supM ? Math.max(fontPx * 0.36, baseM.ascent * 0.55) : 0;
      const subShift = subM ? Math.max(fontPx * 0.24, baseM.descent + subFs * 0.28) : 0;
      const ascent = Math.max(baseM.ascent, supM ? supShift + supM.ascent : 0);
      const descent = Math.max(baseM.descent, subM ? subShift + subM.descent : 0);
      return {
        kind: "scripts",
        baseM,
        subM,
        supM,
        supShift,
        subShift,
        fontPx,
        width: baseM.width + scriptW + fontPx * 0.06,
        ascent,
        descent,
      };
    }
    if (node.kind === "frac") {
      const subFs = Math.max(8.5, fontPx * 0.82);
      const numM = measureMathNode(node.num, subFs);
      const denM = measureMathNode(node.den, subFs);
      const padX = fontPx * 0.22;
      const axisLift = fontPx * 0.28;
      const gap = Math.max(2.2, fontPx * 0.14);
      const width = Math.max(numM.width, denM.width) + 2 * padX;
      const ascent = axisLift + gap + numM.ascent + numM.descent;
      const descent = Math.max(fontPx * 0.24, denM.ascent + denM.descent + gap - axisLift);
      return {
        kind: "frac",
        numM,
        denM,
        axisLift,
        gap,
        fontPx,
        width,
        ascent,
        descent,
      };
    }
    if (node.kind === "sqrt") {
      const bodyM = measureMathNode(node.body, fontPx);
      const hookW = fontPx * 0.56;
      const topPad = Math.max(2.5, fontPx * 0.16);
      return {
        kind: "sqrt",
        bodyM,
        hookW,
        topPad,
        fontPx,
        width: bodyM.width + hookW + fontPx * 0.12,
        ascent: bodyM.ascent + topPad,
        descent: bodyM.descent,
      };
    }
    return { kind: "empty", width: 0, ascent: 0, descent: 0, fontPx };
  }

  function collectMathPrimitives(measured, xLeft, yBaseline, out) {
    if (!measured || measured.kind === "empty") return;
    if (measured.kind === "text") {
      if (measured.value) {
        out.texts.push({
          text: measured.value,
          x: xLeft,
          y: yBaseline,
          fontPx: measured.fontPx,
        });
      }
      return;
    }
    if (measured.kind === "row") {
      let cx = xLeft;
      for (const ch of measured.children) {
        collectMathPrimitives(ch, cx, yBaseline, out);
        cx += ch.width;
      }
      return;
    }
    if (measured.kind === "scripts") {
      collectMathPrimitives(measured.baseM, xLeft, yBaseline, out);
      const sx = xLeft + measured.baseM.width + measured.fontPx * 0.03;
      if (measured.supM) {
        collectMathPrimitives(
          measured.supM,
          sx,
          yBaseline - measured.supShift,
          out
        );
      }
      if (measured.subM) {
        collectMathPrimitives(
          measured.subM,
          sx,
          yBaseline + measured.subShift,
          out
        );
      }
      return;
    }
    if (measured.kind === "frac") {
      const barY = yBaseline - measured.axisLift;
      const numX = xLeft + 0.5 * (measured.width - measured.numM.width);
      const denX = xLeft + 0.5 * (measured.width - measured.denM.width);
      const numBase = barY - measured.gap - measured.numM.descent;
      const denBase = barY + measured.gap + measured.denM.ascent;
      out.lines.push({
        x1: xLeft + measured.fontPx * 0.08,
        y1: barY,
        x2: xLeft + measured.width - measured.fontPx * 0.08,
        y2: barY,
        lw: Math.max(1.05, measured.fontPx * 0.075),
      });
      collectMathPrimitives(measured.numM, numX, numBase, out);
      collectMathPrimitives(measured.denM, denX, denBase, out);
      return;
    }
    if (measured.kind === "sqrt") {
      const topY = yBaseline - measured.bodyM.ascent - measured.topPad * 0.65;
      const botY = yBaseline + measured.bodyM.descent * 0.7;
      const bx = xLeft + measured.hookW;
      const lw = Math.max(1.05, measured.fontPx * 0.075);
      out.polylines.push({
        lw,
        points: [
          [xLeft + measured.hookW * 0.1, yBaseline - measured.fontPx * 0.25],
          [xLeft + measured.hookW * 0.42, botY],
          [bx, topY],
          [xLeft + measured.width, topY],
        ],
      });
      collectMathPrimitives(measured.bodyM, bx, yBaseline, out);
    }
  }

  function layoutMathEquationJS(latexInput, fontPx, cx, cy) {
    const ast = parseMathLatexJS(latexInput);
    const fs = Math.max(9.0, Number(fontPx || 14.0));
    const rootM = measureMathNode(ast, fs);
    const totalH = rootM.ascent + rootM.descent;
    const xLeft = Number(cx || 0) - 0.5 * rootM.width;
    const yBaseline = Number(cy || 0) - 0.5 * totalH + rootM.ascent;
    const out = {
      ast,
      width: rootM.width,
      height: totalH,
      ascent: rootM.ascent,
      descent: rootM.descent,
      texts: [],
      lines: [],
      polylines: [],
    };
    collectMathPrimitives(rootM, xLeft, yBaseline, out);
    return out;
  }

  // ---------------------------------------------------------------------------
  // 5. Built-In Starter Sample Structures, Datasets & 7 Turnkey Templates
  // ---------------------------------------------------------------------------

  // Unified physical-Å SN2 reaction triad (Cl- + CH3Br -> [Cl...CH3...Br]‡ -> ClCH3 + Br-)
  const SAMPLE_SN2_STRUCTURES = Object.freeze({
    sn2_reactant: Object.freeze({
      symbols: ["C", "H", "H", "H", "Br", "Cl"],
      positions: [
        [0.0, 0.0, 0.0],
        [-0.36, 1.03, 0.0],
        [-0.36, -0.515, 0.892],
        [-0.36, -0.515, -0.892],
        [1.94, 0.0, 0.0],
        [-3.35, 0.0, 0.0],
      ],
      cell: null,
      pbc: [false, false, false],
    }),
    sn2_ts: Object.freeze({
      symbols: ["C", "H", "H", "H", "Br", "Cl"],
      positions: [
        [0.0, 0.0, 0.0],
        [0.0, 1.08, 0.0],
        [0.0, -0.54, 0.935],
        [0.0, -0.54, -0.935],
        [2.38, 0.0, 0.0],
        [-2.26, 0.0, 0.0],
      ],
      cell: null,
      pbc: [false, false, false],
    }),
    sn2_product: Object.freeze({
      symbols: ["C", "H", "H", "H", "Br", "Cl"],
      positions: [
        [0.0, 0.0, 0.0],
        [0.36, 1.03, 0.0],
        [0.36, -0.515, 0.892],
        [0.36, -0.515, -0.892],
        [3.52, 0.0, 0.0],
        [-1.78, 0.0, 0.0],
      ],
      cell: null,
      pbc: [false, false, false],
    }),
    nacl_unit: Object.freeze({
      symbols: ["Na", "Na", "Na", "Na", "Cl", "Cl", "Cl", "Cl"],
      positions: [
        [0.0, 0.0, 0.0],
        [0.0, 2.82, 2.82],
        [2.82, 0.0, 2.82],
        [2.82, 2.82, 0.0],
        [2.82, 2.82, 2.82],
        [2.82, 0.0, 0.0],
        [0.0, 2.82, 0.0],
        [0.0, 0.0, 2.82],
      ],
      cell: [
        [5.64, 0.0, 0.0],
        [0.0, 5.64, 0.0],
        [0.0, 0.0, 5.64],
      ],
      pbc: [true, true, true],
    }),
  });

  const SAMPLE_2D_DATASETS = Object.freeze({
    neb_sn2: Object.freeze({
      kind: "reaction_profile",
      name: "SN2 Energy Profile",
      units: { x: "step", y: "eV" },
      data: {
        energies: [0.0, 0.24, 0.68, 0.19, -0.34],
        labels: ["Reactants", "Pre-TS", "TS‡", "Post-TS", "Products"],
        unit: "eV",
      },
    }),
    nacl_xrd: Object.freeze({
      kind: "xrd",
      name: "NaCl Powder XRD (Cu Kα)",
      units: { x: "deg", y: "%" },
      data: {
        two_theta_range: [20.0, 80.0],
        peaks: [
          { position: 27.36, intensity: 14.0, label: "(111)" },
          { position: 31.70, intensity: 100.0, label: "(200)" },
          { position: 45.45, intensity: 62.0, label: "(220)" },
          { position: 56.47, intensity: 21.0, label: "(222)" },
          { position: 66.22, intensity: 17.0, label: "(400)" },
          { position: 75.30, intensity: 24.0, label: "(420)" },
        ],
      },
    }),
    her_volcano: Object.freeze({
      kind: "volcano",
      name: "Sabatier HER Volcano",
      units: { x: "eV", y: "log10(j0)" },
      data: {
        descriptors: [-0.48, -0.28, -0.09, -0.04, 0.14, 0.42],
        activities: [-4.6, -3.2, -1.5, -1.2, -2.4, -4.9],
        labels: ["Mo", "Ni", "Pd", "Pt", "Au", "Ag"],
      },
    }),
  });

  const COMPOSER_TEMPLATES = Object.freeze({
    graphical_abstract: Object.freeze({
      id: "graphical_abstract",
      label: "Graphical Abstract (160×90 mm)",
      width_mm: 160,
      height_mm: 90,
      default_preset: "graphical_abstract",
      description: "Journal Table-of-Contents figure pairing 3D structure, arrow & 2D plot.",
    }),
    talk_slide_16x9: Object.freeze({
      id: "talk_slide_16x9",
      label: "16:9 Talk Slide (254×143 mm)",
      width_mm: 254,
      height_mm: 143,
      default_preset: "talk_16x9",
      description: "Widescreen 16:9 lecture/conference slide with data, ScrollCard & presenter.",
    }),
    conference_poster: Object.freeze({
      id: "conference_poster",
      label: "Conference Poster Board (297×210 mm)",
      width_mm: 297,
      height_mm: 210,
      default_preset: "poster",
      description: "Multi-panel landscape scientific poster with structure, spectra, takeaways & colorbar.",
    }),
    comic_strip_3p: Object.freeze({
      id: "comic_strip_3p",
      label: "3-Panel Comic Strip (240×88 mm)",
      width_mm: 240,
      height_mm: 88,
      default_preset: "classic",
      description: "Configurable rows/cols comic strip with variable column ratios & frameless punchline.",
    }),
    vertical_explainer: Object.freeze({
      id: "vertical_explainer",
      label: "Vertical Scientific Explainer (170×260 mm)",
      width_mm: 170,
      height_mm: 260,
      default_preset: "classic",
      description: "Numbered vertical teaching walkthrough with equations, ScrollCard notes & dialogue.",
    }),
    mechanism_storyboard: Object.freeze({
      id: "mechanism_storyboard",
      label: "Unified-Å Mechanism Storyboard (220×150 mm)",
      width_mm: 220,
      height_mm: 150,
      default_preset: "classic",
      description: "Reactant → TS‡ → Product storyboard preserving unified physical Angstrom scale.",
    }),
    lab_workflow: Object.freeze({
      id: "lab_workflow",
      label: "Lab & Computational Workflow (240×135 mm)",
      width_mm: 240,
      height_mm: 135,
      default_preset: "classic",
      description: "Synthesis → Characterization → HPC modeling workflow with lab/cluster backdrops.",
    }),
  });

  function getComposerTemplatesJS() {
    return Object.values(COMPOSER_TEMPLATES).map((t) => Object.assign({}, t));
  }

  const DEFAULT_COMPONENT_PRESETS = Object.freeze([
    Object.freeze({
      preset_id: "preset_char_presenter",
      name: "Megan Pointer Presenter",
      category: "character",
      node_spec: {
        kind: "character",
        name: "Megan Presenter",
        w_mm: 26,
        h_mm: 36,
        character: "megan",
        pose: "point",
        expression: "neutral",
        right_prop: "pointer",
        facing: "right",
        speech: "Notice the peak shift at E_F = 0 eV!",
        bubble_kind: "line",
      },
    }),
    Object.freeze({
      preset_id: "preset_char_safety",
      name: "Safety Lead with Flask",
      category: "character",
      node_spec: {
        kind: "character",
        name: "Safety Scientist",
        w_mm: 26,
        h_mm: 36,
        character: "goggles",
        pose: "present",
        emote: "idea",
        left_prop: "flask",
        facing: "left",
        speech: "Geometric sanity ≠ DFT hull stability!",
        bubble_kind: "line",
      },
    }),
    Object.freeze({
      preset_id: "preset_ann_arrhenius",
      name: "Arrhenius Rate Equation",
      category: "annotation",
      node_spec: {
        kind: "annotation",
        subkind: "equation",
        name: "Arrhenius Equation",
        w_mm: 56,
        h_mm: 16,
        latex: "k = A \\exp\\left(-\\frac{E_a}{k_B T}\\right)",
        font_size_pt: 12.5,
        boxed: true,
      },
    }),
    Object.freeze({
      preset_id: "preset_ann_scroll",
      name: "Key Takeaways ScrollCard",
      category: "annotation",
      node_spec: {
        kind: "annotation",
        subkind: "scroll_card",
        name: "Takeaways Scroll",
        w_mm: 68,
        h_mm: 50,
        title: "Key Takeaways",
        bullet: "check",
        background_grid: "ruled",
        items: [
          "4-tier stroke hierarchy keeps overlays subordinate.",
          "Unified physical Å scale avoids per-panel auto-zoom distortion.",
        ],
      },
    }),
  ]);

  function buildTemplateSceneNodes(templateId, cfgInput) {
    const cfg = Object.assign({}, cfgInput || {});
    const activeStructId = String(cfg.structure_id || "nacl_unit");
    const activeDatasetId = String(cfg.dataset_id || "nacl_xrd");

    if (templateId === "graphical_abstract") {
      return {
        title: cfg.title != null ? String(cfg.title) : "Lattice Doping & Diffraction Signature",
        subtitle: cfg.subtitle != null ? String(cfg.subtitle) : "",
        width_mm: 160,
        height_mm: 90,
        template_config: { unify_physical_scale: true },
        nodes: [
          {
            node_id: "panel_ga_struct",
            kind: "scientific_panel",
            name: "Crystal Structure (a)",
            x_mm: 8,
            y_mm: 16,
            w_mm: 60,
            h_mm: 58,
            scene_kind: "structure_3d",
            structure_id: activeStructId,
            structure_data: SAMPLE_SN2_STRUCTURES.nacl_unit,
            preserve_physical_scale: true,
            framed: true,
            panel_label: "(a)",
            title: "3D Unit Cell",
            backdrop: "clean",
          },
          {
            node_id: "ann_ga_arrow",
            kind: "annotation",
            subkind: "arrow",
            name: "Workflow Arrow",
            x_mm: 70,
            y_mm: 39,
            w_mm: 18,
            h_mm: 12,
            start_mm: [71, 45],
            end_mm: [87, 45],
            curvature: 0.0,
            label: "Cu K\u03B1",
          },
          {
            node_id: "panel_ga_plot",
            kind: "scientific_panel",
            name: "Powder XRD (b)",
            x_mm: 90,
            y_mm: 16,
            w_mm: 62,
            h_mm: 58,
            scene_kind: "plot_2d",
            dataset_id: activeDatasetId,
            dataset_data: SAMPLE_2D_DATASETS.nacl_xrd,
            framed: true,
            panel_label: "(b)",
            title: "Powder XRD",
            show_legend: false,
          },
          {
            node_id: "ann_ga_takeaway",
            kind: "annotation",
            subkind: "text",
            name: "Takeaway Banner",
            x_mm: 8,
            y_mm: 78,
            w_mm: 144,
            h_mm: 8,
            text: "Takeaway: Lattice expansion shifts Bragg peaks toward lower 2\u03B8.",
            boxed: true,
          },
        ],
      };
    }

    if (templateId === "talk_slide_16x9") {
      return {
        title: cfg.title != null ? String(cfg.title) : "Catalyst Descriptor & Volcano Trends",
        subtitle: cfg.subtitle != null ? String(cfg.subtitle) : "16:9 Presentation Layout",
        width_mm: 254,
        height_mm: 143,
        template_config: { unify_physical_scale: true },
        nodes: [
          {
            node_id: "panel_slide_plot",
            kind: "scientific_panel",
            name: "Sabatier Volcano (a)",
            x_mm: 10,
            y_mm: 24,
            w_mm: 142,
            h_mm: 108,
            scene_kind: "plot_2d",
            dataset_id: "her_volcano",
            dataset_data: SAMPLE_2D_DATASETS.her_volcano,
            framed: true,
            panel_label: "(a)",
            title: "HER Activity Volcano",
          },
          {
            node_id: "ann_slide_scroll",
            kind: "annotation",
            subkind: "scroll_card",
            name: "Slide Summary Scroll",
            x_mm: 160,
            y_mm: 22,
            w_mm: 84,
            h_mm: 52,
            title: "Design Principles",
            bullet: "check",
            background_grid: "ruled",
            items: [
              "Optimal binding sits near \u0394G_H* \u2248 0 eV.",
              "Pt & Pd balance adsorption and desorption.",
            ],
          },
          {
            node_id: "ann_slide_eq",
            kind: "annotation",
            subkind: "equation",
            name: "Free Energy Equation",
            x_mm: 164,
            y_mm: 78,
            w_mm: 76,
            h_mm: 15,
            latex: "\\Delta G_{H^*} = \\Delta E_H + \\Delta E_{ZPE} - T\\Delta S",
            font_size_pt: 11.5,
            boxed: true,
          },
          {
            node_id: "char_slide_speaker",
            kind: "character",
            name: "Slide Presenter",
            x_mm: 214,
            y_mm: 103,
            w_mm: 26,
            h_mm: 34,
            character: "ponytail",
            pose: "point",
            facing: "left",
            left_prop: "pointer",
            speech: "Pt hits the Sabatier apex!",
            speech_offset: [-0.88, -0.04],
            bubble_kind: "line",
          },
        ],
      };
    }

    if (templateId === "conference_poster") {
      return {
        title: cfg.title != null ? String(cfg.title) : "Atomistic Structure-Property Relationships",
        subtitle: cfg.subtitle != null ? String(cfg.subtitle) : "xkcd-matchem Reproducible Poster",
        width_mm: 297,
        height_mm: 210,
        template_config: { unify_physical_scale: true },
        nodes: [
          {
            node_id: "panel_poster_a",
            kind: "scientific_panel",
            name: "Crystal Structure (a)",
            x_mm: 10,
            y_mm: 26,
            w_mm: 88,
            h_mm: 82,
            scene_kind: "structure_3d",
            structure_id: activeStructId,
            structure_data: SAMPLE_SN2_STRUCTURES.nacl_unit,
            preserve_physical_scale: true,
            framed: true,
            panel_label: "(a)",
            title: "1. Atomic Structure",
          },
          {
            node_id: "panel_poster_b",
            kind: "scientific_panel",
            name: "Diffraction Pattern (b)",
            x_mm: 104,
            y_mm: 26,
            w_mm: 94,
            h_mm: 82,
            scene_kind: "plot_2d",
            dataset_id: activeDatasetId,
            dataset_data: SAMPLE_2D_DATASETS.nacl_xrd,
            framed: true,
            panel_label: "(b)",
            title: "2. Powder Diffraction",
          },
          {
            node_id: "ann_poster_scroll",
            kind: "annotation",
            subkind: "scroll_card",
            name: "Poster Conclusions",
            x_mm: 204,
            y_mm: 26,
            w_mm: 83,
            h_mm: 82,
            title: "Conclusions",
            bullet: "check",
            background_grid: "ruled",
            items: [
              "Cromer-Mann structure factors match experiment.",
              "Barrier & volcano trends guide alloy screening.",
              "Full .xkcdmc.json project exports <=80-col Python.",
            ],
          },
          {
            node_id: "panel_poster_c",
            kind: "scientific_panel",
            name: "Catalytic Volcano (c)",
            x_mm: 10,
            y_mm: 116,
            w_mm: 136,
            h_mm: 82,
            scene_kind: "plot_2d",
            dataset_id: "her_volcano",
            dataset_data: SAMPLE_2D_DATASETS.her_volcano,
            framed: true,
            panel_label: "(c)",
            title: "3. Catalytic Scaling & Volcano",
          },
          {
            node_id: "ann_poster_cbar",
            kind: "annotation",
            subkind: "colorbar",
            name: "Charge Transfer Colorbar",
            x_mm: 156,
            y_mm: 122,
            w_mm: 72,
            h_mm: 18,
            colormap: "coolwarm",
            vmin: -1.0,
            vmax: 1.0,
            label: "Bader Charge \u0394q (e)",
            orientation: "horizontal",
          },
          {
            node_id: "char_poster_author",
            kind: "character",
            name: "Poster Presenter",
            x_mm: 240,
            y_mm: 140,
            w_mm: 32,
            h_mm: 52,
            character: "beret",
            pose: "present",
            right_prop: "coffee",
            facing: "left",
            speech: "Questions? Grab a coffee and scan the repo!",
            bubble_kind: "line",
          },
        ],
      };
    }

    if (templateId === "comic_strip_3p") {
      const rows = Math.max(1, Math.round(Number(cfg.rows || 1)));
      const cols = Math.max(1, Math.round(Number(cfg.cols || 3)));
      const rawRatios =
        Array.isArray(cfg.col_ratios) && cfg.col_ratios.length === cols
          ? cfg.col_ratios.map((r) => Math.max(0.2, Number(r)))
          : Array.from({ length: cols }, () => 1.0);
      const framelessPunchline = Boolean(
        cfg.frameless_punchline != null
          ? cfg.frameless_punchline
          : cfg.framelessPunchline
      );
      const boardW = Number(cfg.width_mm || 240);
      const boardH = Number(cfg.height_mm || (rows > 1 ? 84 * rows : 88));
      const padX = 8;
      const topY = 14;
      const botPad = 8;
      const gapX = 6;
      const gapY = 8;
      const usableW = boardW - 2 * padX - (cols - 1) * gapX;
      const usableH = boardH - topY - botPad - (rows - 1) * gapY;
      const sumRatios = rawRatios.reduce((a, b) => a + b, 0);
      const rowH = usableH / rows;

      const nodes = [];
      const totalPanels = rows * cols;
      const backdrops = ["lab_bench", "whiteboard_room", "hpc_cluster", "lecture_hall"];
      let panelIdx = 0;
      for (let r = 0; r < rows; r += 1) {
        let curX = padX;
        const curY = topY + r * (rowH + gapY);
        for (let c = 0; c < cols; c += 1) {
          const pw = round2((usableW * rawRatios[c]) / sumRatios);
          const isLast = panelIdx === totalPanels - 1;
          const isFramed = !(isLast && framelessPunchline);
          const pId = `comic_panel_${panelIdx + 1}`;
          nodes.push({
            node_id: pId,
            kind: "scientific_panel",
            name: `Comic Panel ${panelIdx + 1}`,
            x_mm: round2(curX),
            y_mm: round2(curY),
            w_mm: pw,
            h_mm: round2(rowH),
            scene_kind: "structure_2d",
            structure_id: "",
            framed: isFramed,
            panel_label: `${panelIdx + 1}.`,
            narration:
              panelIdx === 0
                ? "Meanwhile, in the DFT queue..."
                : isLast
                ? "48 wall-hours later..."
                : "",
            backdrop: isFramed ? backdrops[panelIdx % backdrops.length] : "clean",
          });

          if (panelIdx === 0) {
            nodes.push({
              node_id: `comic_char_${panelIdx + 1}_a`,
              kind: "character",
              name: "Theorist",
              x_mm: round2(curX + pw * 0.24),
              y_mm: round2(curY + rowH * 0.44),
              w_mm: Math.min(22, round2(pw * 0.32)),
              h_mm: round2(rowH * 0.48),
              character: "cueball",
              pose: "think",
              facing: "right",
              speech: "Did the slab dipole converge?",
              bubble_kind: "line",
              target_panel_id: pId,
            });
          } else if (isLast) {
            nodes.push(
              {
                node_id: `comic_char_${panelIdx + 1}_a`,
                kind: "character",
                name: "Megan",
                x_mm: round2(curX + pw * 0.14),
                y_mm: round2(curY + rowH * 0.46),
                w_mm: Math.min(20, round2(pw * 0.28)),
                h_mm: round2(rowH * 0.46),
                character: "megan",
                pose: "shrug",
                facing: "right",
                speech: "GGA says metallic!",
                bubble_kind: "line",
                target_panel_id: pId,
              },
              {
                node_id: `comic_char_${panelIdx + 1}_b`,
                kind: "character",
                name: "Experimentalist",
                x_mm: round2(curX + pw * 0.56),
                y_mm: round2(curY + rowH * 0.46),
                w_mm: Math.min(20, round2(pw * 0.28)),
                h_mm: round2(rowH * 0.46),
                character: "goggles",
                pose: "present",
                left_prop: "crystal_model",
                facing: "left",
                speech: "The crystal is literally transparent.",
                bubble_kind: "line",
                target_panel_id: pId,
              }
            );
          } else {
            nodes.push({
              node_id: `comic_char_${panelIdx + 1}_a`,
              kind: "character",
              name: "Computationalist",
              x_mm: round2(curX + pw * 0.32),
              y_mm: round2(curY + rowH * 0.42),
              w_mm: Math.min(22, round2(pw * 0.32)),
              h_mm: round2(rowH * 0.50),
              character: "ponytail",
              pose: "whiteboard",
              right_prop: "chalk",
              facing: "right",
              speech: "Adding Hubbard +U now...",
              bubble_kind: "line",
              target_panel_id: pId,
            });
          }

          curX += pw + gapX;
          panelIdx += 1;
        }
      }

      return {
        title: cfg.title != null ? String(cfg.title) : "Band-Gap Reality Check",
        subtitle: "",
        width_mm: boardW,
        height_mm: boardH,
        template_config: {
          rows,
          cols,
          col_ratios: rawRatios,
          frameless_punchline: framelessPunchline,
          number_panels: true,
        },
        nodes,
      };
    }

    if (templateId === "vertical_explainer") {
      return {
        title: cfg.title != null ? String(cfg.title) : "Why Bragg's Law Picks Crystal Planes",
        subtitle: cfg.subtitle != null ? String(cfg.subtitle) : "Step-by-Step Visual Explainer",
        width_mm: 170,
        height_mm: 260,
        template_config: { number_panels: true, unify_physical_scale: true },
        nodes: [
          {
            node_id: "exp_step_1_panel",
            kind: "scientific_panel",
            name: "Step 1: Periodic Lattice",
            x_mm: 10,
            y_mm: 24,
            w_mm: 76,
            h_mm: 68,
            scene_kind: "structure_3d",
            structure_id: activeStructId,
            structure_data: SAMPLE_SN2_STRUCTURES.nacl_unit,
            preserve_physical_scale: true,
            framed: true,
            panel_label: "1.",
            title: "Atomic Planes d_hkl",
            backdrop: "clean",
          },
          {
            node_id: "exp_step_1_scroll",
            kind: "annotation",
            subkind: "scroll_card",
            name: "Step 1 Explanation",
            x_mm: 92,
            y_mm: 24,
            w_mm: 68,
            h_mm: 66,
            title: "1. Path Difference",
            bullet: "dot",
            background_grid: "ruled",
            items: [
              "Parallel (hkl) planes separated by spacing d scatter incident X-rays.",
              "Constructive interference requires integer wavelengths.",
            ],
          },
          {
            node_id: "exp_step_2_eq",
            kind: "annotation",
            subkind: "equation",
            name: "Bragg Equation",
            x_mm: 12,
            y_mm: 108,
            w_mm: 84,
            h_mm: 24,
            latex: "n\\lambda = 2 d_{hkl} \\sin\\theta",
            font_size_pt: 15.0,
            boxed: true,
          },
          {
            node_id: "exp_step_2_char",
            kind: "character",
            name: "Explainer Guide",
            x_mm: 120,
            y_mm: 112,
            w_mm: 28,
            h_mm: 36,
            character: "megan",
            pose: "point",
            left_prop: "pointer",
            facing: "left",
            speech: "Shorter \u03BB shifts peaks to smaller 2\u03B8!",
            bubble_kind: "line",
          },
          {
            node_id: "exp_step_3_plot",
            kind: "scientific_panel",
            name: "Step 3: Resulting Diffractogram",
            x_mm: 10,
            y_mm: 154,
            w_mm: 150,
            h_mm: 94,
            scene_kind: "plot_2d",
            dataset_id: activeDatasetId,
            dataset_data: SAMPLE_2D_DATASETS.nacl_xrd,
            framed: true,
            panel_label: "3.",
            title: "Observed Powder XRD Pattern",
          },
        ],
      };
    }

    if (templateId === "mechanism_storyboard") {
      const scaleGroup = "sn2_unified_angstrom";
      return {
        title: cfg.title != null ? String(cfg.title) : "SN2 Waldensian Inversion Storyboard (Unified \u00C5 Scale)",
        subtitle: cfg.subtitle != null ? String(cfg.subtitle) : "1 \u00C5 is identical across Reactant, TS\u2021, and Product panels",
        width_mm: 220,
        height_mm: 150,
        template_config: {
          rows: 2,
          cols: 3,
          unify_physical_scale: true,
          number_panels: true,
        },
        nodes: [
          {
            node_id: "mech_panel_reactant",
            kind: "scientific_panel",
            name: "Reactant Complex",
            x_mm: 8,
            y_mm: 24,
            w_mm: 62,
            h_mm: 62,
            scene_kind: "structure_3d",
            structure_id: "sn2_reactant",
            structure_data: SAMPLE_SN2_STRUCTURES.sn2_reactant,
            preserve_physical_scale: true,
            unified_scale_group: scaleGroup,
            framed: true,
            panel_label: "(a)",
            title: "Reactants",
            caption: "Cl\u2212 approaches backside",
          },
          {
            node_id: "mech_arrow_1",
            kind: "annotation",
            subkind: "arrow",
            name: "To TS Arrow",
            x_mm: 71,
            y_mm: 50,
            w_mm: 8,
            h_mm: 10,
            start_mm: [71, 55],
            end_mm: [78, 55],
            label: "+E_a",
          },
          {
            node_id: "mech_panel_ts",
            kind: "scientific_panel",
            name: "Trigonal Bipyramidal TS‡",
            x_mm: 79,
            y_mm: 24,
            w_mm: 62,
            h_mm: 62,
            scene_kind: "structure_3d",
            structure_id: "sn2_ts",
            structure_data: SAMPLE_SN2_STRUCTURES.sn2_ts,
            preserve_physical_scale: true,
            unified_scale_group: scaleGroup,
            framed: true,
            panel_label: "(b)",
            title: "Transition State\u2021",
            caption: "Planar [Cl\u00B7\u00B7\u00B7CH3\u00B7\u00B7\u00B7Br]\u2021",
          },
          {
            node_id: "mech_arrow_2",
            kind: "annotation",
            subkind: "arrow",
            name: "To Product Arrow",
            x_mm: 142,
            y_mm: 50,
            w_mm: 8,
            h_mm: 10,
            start_mm: [142, 55],
            end_mm: [149, 55],
            label: "\u2212\u0394E",
          },
          {
            node_id: "mech_panel_product",
            kind: "scientific_panel",
            name: "Inverted Product",
            x_mm: 150,
            y_mm: 24,
            w_mm: 62,
            h_mm: 62,
            scene_kind: "structure_3d",
            structure_id: "sn2_product",
            structure_data: SAMPLE_SN2_STRUCTURES.sn2_product,
            preserve_physical_scale: true,
            unified_scale_group: scaleGroup,
            framed: true,
            panel_label: "(c)",
            title: "Products",
            caption: "Umbrella inversion + Br\u2212",
          },
          {
            node_id: "mech_panel_profile",
            kind: "scientific_panel",
            name: "Minimum Energy Path",
            x_mm: 8,
            y_mm: 94,
            w_mm: 124,
            h_mm: 48,
            scene_kind: "plot_2d",
            dataset_id: "neb_sn2",
            dataset_data: SAMPLE_2D_DATASETS.neb_sn2,
            framed: true,
            panel_label: "(d)",
            title: "CI-NEB Barrier Profile",
          },
          {
            node_id: "mech_eq_barrier",
            kind: "annotation",
            subkind: "equation",
            name: "Barrier Equation",
            x_mm: 138,
            y_mm: 94,
            w_mm: 74,
            h_mm: 14,
            latex: "E_a = E_{TS^\\ddagger} - E_R = 0.68\\,\\text{eV}",
            font_size_pt: 11.0,
            boxed: true,
          },
          {
            node_id: "mech_char_narrator",
            kind: "character",
            name: "Mechanism Narrator",
            x_mm: 186,
            y_mm: 115,
            w_mm: 24,
            h_mm: 30,
            character: "cueball",
            pose: "eureka",
            emote: "sparkles",
            facing: "left",
            speech: "C-H stays 1.09 \u00C5 in all 3 panels!",
            speech_offset: [-0.88, -0.04],
            bubble_kind: "line",
          },
        ],
      };
    }

    // "lab_workflow" (240 x 135 mm)
    return {
      title: cfg.title != null ? String(cfg.title) : "Integrated Synthesis \u2192 Diffraction \u2192 DFT Workflow",
      subtitle: cfg.subtitle != null ? String(cfg.subtitle) : "",
      width_mm: 240,
      height_mm: 135,
      template_config: { rows: 1, cols: 3, unify_physical_scale: true, number_panels: true },
      nodes: [
        {
          node_id: "wf_panel_synth",
          kind: "scientific_panel",
          name: "1. Wet-Lab Synthesis",
          x_mm: 8,
          y_mm: 22,
          w_mm: 68,
          h_mm: 102,
          scene_kind: "structure_2d",
          structure_id: "",
          framed: true,
          panel_label: "1.",
          title: "Synthesis",
          backdrop: "lab_bench",
        },
        {
          node_id: "wf_char_exp",
          kind: "character",
          name: "Experimentalist",
          x_mm: 28,
          y_mm: 66,
          w_mm: 28,
          h_mm: 50,
          character: "goggles",
          pose: "hold_both",
          left_prop: "flask",
          right_prop: "beaker",
          facing: "right",
          speech: "Annealed at 900 K!",
          bubble_kind: "line",
          target_panel_id: "wf_panel_synth",
        },
        {
          node_id: "wf_arrow_1",
          kind: "annotation",
          subkind: "arrow",
          name: "To XRD",
          x_mm: 77,
          y_mm: 68,
          w_mm: 8,
          h_mm: 10,
          start_mm: [77, 73],
          end_mm: [84, 73],
        },
        {
          node_id: "wf_panel_xrd",
          kind: "scientific_panel",
          name: "2. Powder XRD",
          x_mm: 86,
          y_mm: 22,
          w_mm: 68,
          h_mm: 102,
          scene_kind: "plot_2d",
          dataset_id: activeDatasetId,
          dataset_data: SAMPLE_2D_DATASETS.nacl_xrd,
          framed: true,
          panel_label: "2.",
          title: "Characterization",
        },
        {
          node_id: "wf_arrow_2",
          kind: "annotation",
          subkind: "arrow",
          name: "To HPC",
          x_mm: 155,
          y_mm: 68,
          w_mm: 8,
          h_mm: 10,
          start_mm: [155, 73],
          end_mm: [162, 73],
        },
        {
          node_id: "wf_panel_hpc",
          kind: "scientific_panel",
          name: "3. DFT Modeling",
          x_mm: 164,
          y_mm: 22,
          w_mm: 68,
          h_mm: 102,
          scene_kind: "structure_3d",
          structure_id: activeStructId,
          structure_data: SAMPLE_SN2_STRUCTURES.nacl_unit,
          preserve_physical_scale: true,
          framed: true,
          panel_label: "3.",
          title: "HPC Relax & Phonons",
          backdrop: "hpc_cluster",
        },
      ],
    };
  }

  // ---------------------------------------------------------------------------
  // 6. Canonical Node Normalization & Geometry Helpers
  // ---------------------------------------------------------------------------

  const RESIZE_HANDLES = Object.freeze([
    "nw",
    "n",
    "ne",
    "e",
    "se",
    "s",
    "sw",
    "w",
  ]);

  const HANDLE_CURSORS = Object.freeze({
    nw: "nwse-resize",
    se: "nwse-resize",
    ne: "nesw-resize",
    sw: "nesw-resize",
    n: "ns-resize",
    s: "ns-resize",
    e: "ew-resize",
    w: "ew-resize",
    rotate: "grab",
  });

  function normalizeNodeSpec(rawInput, idx, nextIdFn) {
    const raw = Object.assign({}, rawInput || {});
    const kind = String(raw.kind || "scientific_panel").trim().toLowerCase();
    if (
      kind !== "scientific_panel" &&
      kind !== "character" &&
      kind !== "annotation" &&
      kind !== "raster_import"
    ) {
      throw new Error(`Unsupported composer node kind "${raw.kind}".`);
    }
    const nodeId = String(raw.node_id || raw.id || nextIdFn(kind));
    const base = {
      node_id: nodeId,
      kind,
      name: String(raw.name || raw.title || nodeId),
      x_mm: round3(raw.x_mm != null ? raw.x_mm : 10.0),
      y_mm: round3(raw.y_mm != null ? raw.y_mm : 10.0),
      w_mm: round3(Math.max(4.0, Number(raw.w_mm != null ? raw.w_mm : 50.0))),
      h_mm: round3(Math.max(4.0, Number(raw.h_mm != null ? raw.h_mm : 40.0))),
      rotation_deg: round2(raw.rotation_deg != null ? raw.rotation_deg : 0.0),
      z_index: raw.z_index != null ? Math.round(Number(raw.z_index)) : idx,
      visible: raw.visible !== false,
      locked: Boolean(raw.locked),
      group_id: raw.group_id ? String(raw.group_id) : null,
    };

    if (kind === "scientific_panel") {
      const sceneKind = String(raw.scene_kind || "structure_3d").trim().toLowerCase();
      if (
        sceneKind !== "structure_3d" &&
        sceneKind !== "structure_2d" &&
        sceneKind !== "plot_2d"
      ) {
        throw new Error(`Unsupported scientific_panel scene_kind "${raw.scene_kind}".`);
      }
      const visualStretch = Boolean(raw.visual_stretch);
      const preservePhysicalScale = visualStretch
        ? false
        : raw.preserve_physical_scale !== false;
      return Object.assign(base, {
        scene_id: String(raw.scene_id || `scene_${nodeId}`),
        scene_kind: sceneKind,
        structure_id: String(raw.structure_id || ""),
        structure_data: raw.structure_data ? deepClone(raw.structure_data) : null,
        camera: Object.assign(
          { elev: 18, azim: -55, zoom: 1.0, pan_x: 0.0, pan_y: 0.0 },
          raw.camera || {}
        ),
        style: Object.assign(
          {
            mode: sceneKind === "structure_2d" ? "2d" : "ball_and_stick",
            show_cell: true,
            show_bonds: true,
            shading: "cel",
            atom_scale: 1.0,
          },
          raw.style || {}
        ),
        preserve_physical_scale: preservePhysicalScale,
        visual_stretch: !preservePhysicalScale,
        unified_scale_group: raw.unified_scale_group
          ? String(raw.unified_scale_group)
          : null,
        dataset_id: String(raw.dataset_id || ""),
        dataset_data: raw.dataset_data ? deepClone(raw.dataset_data) : null,
        plot_type: String(raw.plot_type || ""),
        plot_params:
          raw.plot_params && typeof raw.plot_params === "object"
            ? deepClone(raw.plot_params)
            : {},
        framed: raw.framed !== false,
        panel_label: String(raw.panel_label != null ? raw.panel_label : ""),
        title: String(raw.title || ""),
        caption: String(raw.caption || ""),
        narration: String(raw.narration || ""),
        backdrop: String(raw.backdrop || "clean"),
        show_legend: raw.show_legend !== false,
        show_colorbar: Boolean(raw.show_colorbar),
      });
    }

    if (kind === "character") {
      return Object.assign(base, {
        character: String(raw.character || "cueball"),
        pose: String(raw.pose || "stand"),
        expression: String(raw.expression || "neutral"),
        emote: raw.emote ? String(raw.emote) : null,
        hair: raw.hair ? String(raw.hair) : null,
        accessory: raw.accessory ? String(raw.accessory) : null,
        clothing: raw.clothing ? String(raw.clothing) : null,
        prop: raw.prop ? String(raw.prop) : null,
        left_prop: raw.left_prop ? String(raw.left_prop) : null,
        right_prop: raw.right_prop ? String(raw.right_prop) : null,
        joints: raw.joints && typeof raw.joints === "object" ? deepClone(raw.joints) : null,
        facing: String(raw.facing || "right").toLowerCase() === "left" ? "left" : "right",
        scale: Number(raw.scale != null ? raw.scale : 1.0),
        speech: String(raw.speech || ""),
        bubble_kind: String(raw.bubble_kind || raw.bubbleKind || "line").toLowerCase(),
        speech_offset: Array.isArray(raw.speech_offset)
          ? [Number(raw.speech_offset[0]), Number(raw.speech_offset[1])]
          : null,
        target_panel_id: raw.target_panel_id ? String(raw.target_panel_id) : null,
      });
    }

    if (kind === "annotation") {
      const subkind = String(raw.subkind || "text").trim().toLowerCase();
      const allowedSub = [
        "text",
        "equation",
        "arrow",
        "callout",
        "scroll_card",
        "icon_prop",
        "colorbar",
        "legend",
      ];
      if (!allowedSub.includes(subkind)) {
        throw new Error(`Unsupported annotation subkind "${raw.subkind}".`);
      }
      const startMM = Array.isArray(raw.start_mm)
        ? [round3(raw.start_mm[0]), round3(raw.start_mm[1])]
        : [base.x_mm, round3(base.y_mm + base.h_mm * 0.5)];
      const endMM = Array.isArray(raw.end_mm)
        ? [round3(raw.end_mm[0]), round3(raw.end_mm[1])]
        : [round3(base.x_mm + base.w_mm), round3(base.y_mm + base.h_mm * 0.5)];

      return Object.assign(base, {
        subkind,
        text: String(raw.text || ""),
        latex: String(raw.latex || raw.equation || raw.text || ""),
        title: String(raw.title || ""),
        subtitle: String(raw.subtitle || ""),
        items: Array.isArray(raw.items)
          ? raw.items.map(String)
          : raw.text
          ? String(raw.text).split(/\r?\n/).filter(Boolean)
          : [],
        bullet: String(raw.bullet || "check"),
        orientation: String(
          raw.orientation || (subkind === "colorbar" ? "horizontal" : "portrait")
        ),
        background_grid: String(raw.background_grid || "ruled"),
        auto_wrap: raw.auto_wrap !== false,
        font_size_pt: Number(raw.font_size_pt || 11.5),
        align: String(raw.align || "center"),
        halo: raw.halo !== false,
        boxed: Boolean(raw.boxed),
        badge: Boolean(raw.badge),
        badge_color: String(raw.badge_color || "#F0E442"),
        start_mm: startMM,
        end_mm: endMM,
        curvature: Number(raw.curvature || 0.0),
        double_headed: Boolean(raw.double_headed),
        dashed: Boolean(raw.dashed),
        label: String(raw.label || ""),
        icon_name: String(raw.icon_name || "flask"),
        prop_name: String(raw.prop_name || ""),
        backdrop_kind: String(raw.backdrop_kind || ""),
        colormap: String(raw.colormap || "viridis"),
        vmin: Number(raw.vmin != null ? raw.vmin : 0.0),
        vmax: Number(raw.vmax != null ? raw.vmax : 1.0),
        ticks: Array.isArray(raw.ticks) ? raw.ticks.map(Number) : null,
        units: String(raw.units || ""),
        entries: Array.isArray(raw.entries) ? deepClone(raw.entries) : [],
      });
    }

    // "raster_import" — locked_aspect is strictly enforced true!
    if (raw.locked_aspect === false) {
      throw new Error(
        "Raster import nodes require locked_aspect=true to prevent scientific image distortion."
      );
    }
    const natW = Math.max(1, Math.round(Number(raw.natural_w || raw.width_px || 320)));
    const natH = Math.max(1, Math.round(Number(raw.natural_h || raw.height_px || 240)));
    const aspect = natW / natH;
    let wMM = base.w_mm;
    let hMM = base.h_mm;
    if (raw.w_mm != null && raw.h_mm == null) {
      hMM = round3(wMM / aspect);
    } else if (raw.h_mm != null && raw.w_mm == null) {
      wMM = round3(hMM * aspect);
    } else {
      hMM = round3(wMM / aspect);
    }
    return Object.assign(base, {
      w_mm: Math.max(4.0, wMM),
      h_mm: Math.max(4.0, hMM),
      asset_id: String(raw.asset_id || `asset_${nodeId}`),
      mime_type: String(raw.mime_type || "image/png"),
      data_uri: String(raw.data_uri || raw.data_uri_or_path || ""),
      natural_w: natW,
      natural_h: natH,
      locked_aspect: true,
    });
  }

  function getHandlePositionsMM(bounds) {
    const x = bounds.x_mm;
    const y = bounds.y_mm;
    const w = bounds.w_mm;
    const h = bounds.h_mm;
    const cx = x + 0.5 * w;
    const cy = y + 0.5 * h;
    return {
      nw: [x, y],
      n: [cx, y],
      ne: [x + w, y],
      e: [x + w, cy],
      se: [x + w, y + h],
      s: [cx, y + h],
      sw: [x, y + h],
      w: [x, cy],
      rotate: [cx, y - 6.0],
    };
  }

  function computeUnionBoundsMM(nodes) {
    if (!nodes || nodes.length === 0) return null;
    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    for (const n of nodes) {
      minX = Math.min(minX, n.x_mm);
      minY = Math.min(minY, n.y_mm);
      maxX = Math.max(maxX, n.x_mm + n.w_mm);
      maxY = Math.max(maxY, n.y_mm + n.h_mm);
    }
    return {
      x_mm: round3(minX),
      y_mm: round3(minY),
      w_mm: round3(maxX - minX),
      h_mm: round3(maxY - minY),
    };
  }

  // ---------------------------------------------------------------------------
  // 7. ComposerSessionJS (Millimeter Scene Graph + O(1) Undo/Redo + Commands)
  // ---------------------------------------------------------------------------

  class ComposerSessionJS {
    constructor(optsInput) {
      const opts = Object.assign({}, optsInput || {});
      this._idCounter = 1;
      this._undoStack = [];
      this._redoStack = [];
      this._inTransaction = false;
      this._txSnapshot = null;
      this.active_guides = [];
      this.component_presets = DEFAULT_COMPONENT_PRESETS.map((p) => deepClone(p));
      if (Array.isArray(opts.component_presets)) {
        for (const cp of opts.component_presets) {
          if (!cp || !cp.preset_id || !cp.node_spec) continue;
          const idx = this.component_presets.findIndex(
            (p) => p.preset_id === cp.preset_id
          );
          if (idx >= 0) this.component_presets[idx] = deepClone(cp);
          else this.component_presets.push(deepClone(cp));
        }
      }

      this.template = String(opts.template || "graphical_abstract");
      this.title = String(opts.title || "");
      this.subtitle = String(opts.subtitle || "");
      this.width_mm = Number(opts.width_mm || 160.0);
      this.height_mm = Number(opts.height_mm || 90.0);
      this.grid_mm = Math.max(0.5, Number(opts.grid_mm != null ? opts.grid_mm : 5.0));
      this.snap_enabled = opts.snap_enabled !== false;
      this.background_style = String(opts.background_style || "none");
      this.preset = String(opts.preset || "classic");
      this.font_family = String(opts.font_family || "Patrick Hand");
      this.precise_mode = Boolean(opts.precise_mode || opts.precise);
      this.template_config = Object.assign({}, opts.template_config || {});

      this.nodes = [];
      this.selected_ids = [];
      this.raster_imports = [];
      this.gui_only_transforms = [];

      if (Array.isArray(opts.nodes)) {
        opts.nodes.forEach((n, idx) => {
          const norm = normalizeNodeSpec(n, idx, (k) => this._nextId(k));
          this.nodes.push(norm);
        });
        this._normalizeZIndices();
        this._syncProvenanceRecords(opts.raster_imports, opts.gui_only_transforms);
      } else if (
        opts.empty === true ||
        opts.template === "empty" ||
        opts.template === "custom"
      ) {
        this.template = String(opts.template || "custom");
      } else {
        this._loadTemplateInternal(this.template, opts);
      }
    }

    _nextId(prefix) {
      const clean = String(prefix || "node").replace(/[^a-z0-9_]/gi, "_");
      while (true) {
        const cand = `${clean}_${this._idCounter}`;
        this._idCounter += 1;
        if (!this.nodes.some((n) => n.node_id === cand)) return cand;
      }
    }

    _captureSnapshot() {
      // Share immutable heavy data refs (data_uri, structure_data, dataset_data)
      // so undo/redo snapshots remain O(1) fast and lightweight in memory.
      const clonedNodes = this.nodes.map((n) => {
        const shallow = Object.assign({}, n);
        if (n.camera) shallow.camera = Object.assign({}, n.camera);
        if (n.style) shallow.style = Object.assign({}, n.style);
        if (n.plot_params) shallow.plot_params = deepClone(n.plot_params);
        if (n.joints) shallow.joints = deepClone(n.joints);
        if (Array.isArray(n.speech_offset)) shallow.speech_offset = n.speech_offset.slice();
        if (Array.isArray(n.start_mm)) shallow.start_mm = n.start_mm.slice();
        if (Array.isArray(n.end_mm)) shallow.end_mm = n.end_mm.slice();
        if (Array.isArray(n.items)) shallow.items = n.items.slice();
        if (Array.isArray(n.ticks)) shallow.ticks = n.ticks.slice();
        if (Array.isArray(n.entries)) shallow.entries = deepClone(n.entries);
        return shallow;
      });
      return {
        template: this.template,
        title: this.title,
        subtitle: this.subtitle,
        width_mm: this.width_mm,
        height_mm: this.height_mm,
        grid_mm: this.grid_mm,
        snap_enabled: this.snap_enabled,
        background_style: this.background_style,
        preset: this.preset,
        font_family: this.font_family,
        precise_mode: this.precise_mode,
        template_config: deepClone(this.template_config),
        nodes: clonedNodes,
        selected_ids: this.selected_ids.slice(),
        raster_imports: this.raster_imports.map((r) => Object.assign({}, r)),
        gui_only_transforms: deepClone(this.gui_only_transforms),
      };
    }

    _restoreSnapshot(snap) {
      this.template = snap.template;
      this.title = snap.title;
      this.subtitle = snap.subtitle;
      this.width_mm = snap.width_mm;
      this.height_mm = snap.height_mm;
      this.grid_mm = snap.grid_mm;
      this.snap_enabled = snap.snap_enabled;
      this.background_style = snap.background_style;
      this.preset = snap.preset;
      this.font_family = snap.font_family;
      this.precise_mode = snap.precise_mode;
      this.template_config = deepClone(snap.template_config);
      this.nodes = snap.nodes.map((n) => Object.assign({}, n));
      this.selected_ids = snap.selected_ids.slice();
      this.raster_imports = snap.raster_imports.map((r) => Object.assign({}, r));
      this.gui_only_transforms = deepClone(snap.gui_only_transforms);
      this.active_guides = [];
    }

    _pushUndoSnapshot() {
      if (this._inTransaction) return;
      this._undoStack.push(this._captureSnapshot());
      if (this._undoStack.length > 200) this._undoStack.shift();
      this._redoStack.length = 0;
    }

    beginTransaction() {
      if (!this._inTransaction) {
        this._txSnapshot = this._captureSnapshot();
        this._inTransaction = true;
      }
      return this;
    }

    commitTransaction() {
      if (this._inTransaction) {
        this._inTransaction = false;
        if (this._txSnapshot) {
          this._undoStack.push(this._txSnapshot);
          if (this._undoStack.length > 200) this._undoStack.shift();
          this._redoStack.length = 0;
          this._txSnapshot = null;
        }
      }
      return this;
    }

    canUndo() {
      return this._undoStack.length > 0;
    }

    canRedo() {
      return this._redoStack.length > 0;
    }

    undo() {
      if (this._inTransaction) this.commitTransaction();
      if (this._undoStack.length === 0) return false;
      const cur = this._captureSnapshot();
      const prev = this._undoStack.pop();
      this._redoStack.push(cur);
      this._restoreSnapshot(prev);
      return true;
    }

    redo() {
      if (this._inTransaction) this.commitTransaction();
      if (this._redoStack.length === 0) return false;
      const cur = this._captureSnapshot();
      const next = this._redoStack.pop();
      this._undoStack.push(cur);
      this._restoreSnapshot(next);
      return true;
    }

    _normalizeZIndices() {
      this.nodes.sort((a, b) => a.z_index - b.z_index);
      this.nodes.forEach((n, idx) => {
        n.z_index = idx;
      });
    }

    _recordGuiOnlyTransform(targetId, operation, reason, params) {
      const idx = this.gui_only_transforms.findIndex(
        (g) => g.target_id === targetId && g.operation === operation
      );
      const entry = {
        target_id: String(targetId),
        operation: String(operation),
        reason: String(reason),
        params: deepClone(params || {}),
      };
      if (idx >= 0) {
        this.gui_only_transforms[idx] = entry;
      } else {
        this.gui_only_transforms.push(entry);
      }
    }

    _removeGuiOnlyTransform(targetId, operation) {
      this.gui_only_transforms = this.gui_only_transforms.filter(
        (g) =>
          !(
            g.target_id === targetId &&
            (operation == null || g.operation === operation)
          )
      );
    }

    _syncProvenanceRecords(extraRasters, extraTransforms) {
      const rastersById = new Map();
      if (Array.isArray(extraRasters)) {
        for (const r of extraRasters) {
          if (r && r.asset_id) rastersById.set(String(r.asset_id), Object.assign({}, r));
        }
      }
      if (Array.isArray(extraTransforms)) {
        for (const gt of extraTransforms) {
          if (gt && gt.target_id && gt.operation) {
            this._recordGuiOnlyTransform(
              gt.target_id,
              gt.operation,
              gt.reason || "GUI-only visual override without Python API",
              gt.params || {}
            );
          }
        }
      }

      const activeRasterIds = new Set();
      for (const n of this.nodes) {
        if (n.kind === "raster_import") {
          activeRasterIds.add(n.asset_id);
          rastersById.set(n.asset_id, {
            asset_id: n.asset_id,
            name: n.name || `${n.asset_id}.png`,
            mime_type: n.mime_type || "image/png",
            width_px: n.natural_w,
            height_px: n.natural_h,
            locked_aspect: true,
            data_uri_or_path: n.data_uri || "",
          });
          this._recordGuiOnlyTransform(
            n.asset_id,
            "raster_import",
            `Flattened external raster asset "${n.name}" (${n.natural_w}x${n.natural_h}px, locked_aspect=true) is distinct from editable scientific panels.`,
            {
              node_id: n.node_id,
              x_mm: n.x_mm,
              y_mm: n.y_mm,
              w_mm: n.w_mm,
              h_mm: n.h_mm,
              locked_aspect: true,
            }
          );
        } else if (n.kind === "scientific_panel") {
          if (!n.preserve_physical_scale || n.visual_stretch) {
            this._recordGuiOnlyTransform(
              n.node_id,
              "disable_physical_scale",
              "User disabled preserve_physical_scale (visual_stretch=true); non-uniform viewport stretching cannot be reproduced 1:1 in physical Angstrom/data units.",
              {
                scene_id: n.scene_id,
                preserve_physical_scale: false,
                visual_stretch: true,
                w_mm: n.w_mm,
                h_mm: n.h_mm,
              }
            );
          } else {
            this._removeGuiOnlyTransform(n.node_id, "disable_physical_scale");
          }
        }
      }

      this.raster_imports = Array.from(rastersById.values()).filter((r) =>
        activeRasterIds.has(r.asset_id)
      );
    }

    _loadTemplateInternal(templateId, cfgOpts) {
      const key = Object.prototype.hasOwnProperty.call(COMPOSER_TEMPLATES, templateId)
        ? templateId
        : "graphical_abstract";
      const built = buildTemplateSceneNodes(key, cfgOpts);
      this.template = key;
      this.title = built.title;
      this.subtitle = built.subtitle;
      this.width_mm = built.width_mm;
      this.height_mm = built.height_mm;
      if (cfgOpts && cfgOpts.preset) {
        this.preset = String(cfgOpts.preset);
      }
      this.template_config = Object.assign({}, built.template_config);
      this.nodes = built.nodes.map((n, idx) =>
        normalizeNodeSpec(n, idx, (k) => this._nextId(k))
      );
      this._normalizeZIndices();
      this.selected_ids = [];
      this.raster_imports = [];
      this.gui_only_transforms = [];
      this.active_guides = [];
      this._syncProvenanceRecords();
    }

    applyTemplate(templateId, cfgOpts) {
      if (!Object.prototype.hasOwnProperty.call(COMPOSER_TEMPLATES, templateId)) {
        throw new Error(
          `Unknown composer template "${templateId}". Supported: ${Object.keys(
            COMPOSER_TEMPLATES
          ).join(", ")}`
        );
      }
      this._pushUndoSnapshot();
      this._loadTemplateInternal(templateId, cfgOpts);
      return this;
    }

    setBoardDimensions(widthMM, heightMM, opts) {
      this._pushUndoSnapshot();
      this.width_mm = round3(Math.max(30.0, Number(widthMM || this.width_mm)));
      this.height_mm = round3(Math.max(30.0, Number(heightMM || this.height_mm)));
      if (opts && opts.grid_mm != null) {
        this.grid_mm = Math.max(0.5, Number(opts.grid_mm));
      }
      if (opts && opts.snap_enabled != null) {
        this.snap_enabled = Boolean(opts.snap_enabled);
      }
      if (opts && opts.title != null) this.title = String(opts.title);
      if (opts && opts.subtitle != null) this.subtitle = String(opts.subtitle);
      if (opts && opts.background_style != null) {
        this.background_style = String(opts.background_style);
      }
      return this;
    }

    getNodes() {
      this._normalizeZIndices();
      return this.nodes.slice();
    }

    getNode(nodeId) {
      return this.nodes.find((n) => n.node_id === nodeId) || null;
    }

    getSelectedIds() {
      return this.selected_ids.slice();
    }

    getSelectedNodes() {
      const set = new Set(this.selected_ids);
      return this.nodes.filter((n) => set.has(n.node_id));
    }

    _expandGroupIds(rawIds, exact) {
      const idSet = new Set(Array.isArray(rawIds) ? rawIds.map(String) : [String(rawIds)]);
      const valid = this.nodes.filter((n) => idSet.has(n.node_id));
      if (exact) return valid.map((n) => n.node_id);
      const groupSet = new Set();
      for (const n of valid) {
        if (n.group_id) groupSet.add(n.group_id);
      }
      if (groupSet.size === 0) return valid.map((n) => n.node_id);
      const out = [];
      for (const n of this.nodes) {
        if (idSet.has(n.node_id) || (n.group_id && groupSet.has(n.group_id))) {
          out.push(n.node_id);
        }
      }
      return out;
    }

    addNode(nodeSpec, opts) {
      this._pushUndoSnapshot();
      const norm = normalizeNodeSpec(
        nodeSpec,
        this.nodes.length,
        (k) => this._nextId(k)
      );
      norm.z_index = this.nodes.length;
      this.nodes.push(norm);
      this._normalizeZIndices();
      this._syncProvenanceRecords();
      if (!opts || opts.select !== false) {
        this.selected_ids = [norm.node_id];
      }
      return norm;
    }

    updateNode(nodeId, patch) {
      const idx = this.nodes.findIndex((n) => n.node_id === nodeId);
      if (idx < 0) return null;
      const cur = this.nodes[idx];
      if (cur.locked && !(patch && Object.prototype.hasOwnProperty.call(patch, "locked"))) {
        return cur;
      }
      this._pushUndoSnapshot();
      const merged = Object.assign({}, cur, patch || {}, {
        node_id: cur.node_id,
        kind: cur.kind,
      });
      if (
        cur.kind === "scientific_panel" &&
        patch &&
        patch.visual_stretch === undefined &&
        patch.preserve_physical_scale !== undefined
      ) {
        merged.visual_stretch = !patch.preserve_physical_scale;
      }
      const norm = normalizeNodeSpec(merged, cur.z_index, (k) => this._nextId(k));
      this.nodes[idx] = norm;
      this._normalizeZIndices();
      this._syncProvenanceRecords();
      return norm;
    }

    selectNodes(nodeIds, optsInput) {
      const opts = Object.assign({}, optsInput || {});
      const incoming = Array.isArray(nodeIds)
        ? nodeIds
        : nodeIds == null
        ? []
        : [nodeIds];
      const expanded = this._expandGroupIds(incoming, Boolean(opts.exact));
      if (opts.recordUndo) this._pushUndoSnapshot();

      if (opts.toggle) {
        const curSet = new Set(this.selected_ids);
        for (const id of expanded) {
          if (curSet.has(id)) curSet.delete(id);
          else curSet.add(id);
        }
        this.selected_ids = Array.from(curSet);
      } else if (opts.additive) {
        const curSet = new Set(this.selected_ids);
        for (const id of expanded) curSet.add(id);
        this.selected_ids = Array.from(curSet);
      } else {
        this.selected_ids = expanded;
      }
      return this.getSelectedIds();
    }

    clearSelection() {
      this.selected_ids = [];
      this.active_guides = [];
      return [];
    }

    cycleSelection(direction) {
      const visible = this.getNodes().filter((n) => n.visible);
      if (visible.length === 0) return null;
      const step = Number(direction) < 0 ? -1 : 1;
      const curId = this.selected_ids[0] || null;
      const curIdx = visible.findIndex((n) => n.node_id === curId);
      const nextIdx =
        curIdx < 0
          ? step > 0
            ? 0
            : visible.length - 1
          : (curIdx + step + visible.length) % visible.length;
      const chosen = visible[nextIdx];
      this.selectNodes([chosen.node_id]);
      return chosen;
    }

    hitTestNodeMM(xMM, yMM, optsInput) {
      const opts = Object.assign({ includeLocked: true }, optsInput || {});
      const px = Number(xMM);
      const py = Number(yMM);
      const ordered = this.getNodes();
      for (let i = ordered.length - 1; i >= 0; i -= 1) {
        const n = ordered[i];
        if (!n.visible) continue;
        if (!opts.includeLocked && n.locked) continue;
        if (n.kind === "annotation" && (n.subkind === "arrow" || n.subkind === "callout")) {
          const pad = 2.5;
          const minX = Math.min(n.x_mm, n.start_mm[0], n.end_mm[0]) - pad;
          const maxX = Math.max(n.x_mm + n.w_mm, n.start_mm[0], n.end_mm[0]) + pad;
          const minY = Math.min(n.y_mm, n.start_mm[1], n.end_mm[1]) - pad;
          const maxY = Math.max(n.y_mm + n.h_mm, n.start_mm[1], n.end_mm[1]) + pad;
          if (px >= minX && px <= maxX && py >= minY && py <= maxY) return n;
          continue;
        }
        const cx = n.x_mm + 0.5 * n.w_mm;
        const cy = n.y_mm + 0.5 * n.h_mm;
        let lx = px - cx;
        let ly = py - cy;
        if (Math.abs(n.rotation_deg) > 1e-4) {
          const rad = -n.rotation_deg * DEG2RAD;
          const cr = Math.cos(rad);
          const sr = Math.sin(rad);
          const rx = lx * cr - ly * sr;
          const ry = lx * sr + ly * cr;
          lx = rx;
          ly = ry;
        }
        if (Math.abs(lx) <= 0.5 * n.w_mm && Math.abs(ly) <= 0.5 * n.h_mm) {
          return n;
        }
      }
      return null;
    }

    marqueeSelectMM(rectInput, optsInput) {
      const opts = Object.assign({ mode: "intersect", additive: false }, optsInput || {});
      const rx1 = Number(
        rectInput.x_mm != null
          ? rectInput.x_mm
          : rectInput.x1 != null
          ? rectInput.x1
          : 0
      );
      const ry1 = Number(
        rectInput.y_mm != null
          ? rectInput.y_mm
          : rectInput.y1 != null
          ? rectInput.y1
          : 0
      );
      const rx2 =
        rectInput.w_mm != null
          ? rx1 + Number(rectInput.w_mm)
          : Number(rectInput.x2 != null ? rectInput.x2 : rx1);
      const ry2 =
        rectInput.h_mm != null
          ? ry1 + Number(rectInput.h_mm)
          : Number(rectInput.y2 != null ? rectInput.y2 : ry1);
      const minX = Math.min(rx1, rx2);
      const maxX = Math.max(rx1, rx2);
      const minY = Math.min(ry1, ry2);
      const maxY = Math.max(ry1, ry2);

      const hits = [];
      for (const n of this.getNodes()) {
        if (!n.visible || n.locked) continue;
        const nx1 = n.x_mm;
        const ny1 = n.y_mm;
        const nx2 = n.x_mm + n.w_mm;
        const ny2 = n.y_mm + n.h_mm;
        if (opts.mode === "contain") {
          if (nx1 >= minX && nx2 <= maxX && ny1 >= minY && ny2 <= maxY) {
            hits.push(n.node_id);
          }
        } else if (nx2 >= minX && nx1 <= maxX && ny2 >= minY && ny1 <= maxY) {
          hits.push(n.node_id);
        }
      }
      return this.selectNodes(hits, { additive: Boolean(opts.additive) });
    }

    hitTestResizeHandleMM(xMM, yMM, toleranceMM) {
      const tol = Number(toleranceMM != null ? toleranceMM : 3.2);
      const selected = this.getSelectedNodes().filter((n) => n.visible && !n.locked);
      if (selected.length === 0) return null;
      const targetNode = selected.length === 1 ? selected[0] : null;
      const bounds = targetNode || computeUnionBoundsMM(selected);
      if (!bounds) return null;

      let px = Number(xMM);
      let py = Number(yMM);
      if (targetNode && Math.abs(targetNode.rotation_deg) > 1e-4) {
        const cx = targetNode.x_mm + 0.5 * targetNode.w_mm;
        const cy = targetNode.y_mm + 0.5 * targetNode.h_mm;
        const rad = -targetNode.rotation_deg * DEG2RAD;
        const dx = px - cx;
        const dy = py - cy;
        px = cx + dx * Math.cos(rad) - dy * Math.sin(rad);
        py = cy + dx * Math.sin(rad) + dy * Math.cos(rad);
      }

      const handles = getHandlePositionsMM(bounds);
      for (const hName of [...RESIZE_HANDLES, "rotate"]) {
        if (hName === "rotate" && !targetNode) continue;
        const hp = handles[hName];
        if (Math.hypot(px - hp[0], py - hp[1]) <= tol) {
          return {
            node_id: targetNode ? targetNode.node_id : selected[0].node_id,
            handle: hName,
            cursor: HANDLE_CURSORS[hName] || "pointer",
            position_mm: hp,
          };
        }
      }
      return null;
    }

    snapToGrid(valMM, customGridMM) {
      if (!this.snap_enabled) return round3(valMM);
      const g = Math.max(0.5, Number(customGridMM != null ? customGridMM : this.grid_mm));
      return round3(Math.round(Number(valMM) / g) * g);
    }

    computeSmartGuides(movingIdsOrBounds, optsInput) {
      const opts = Object.assign({ tolerance_mm: 2.0 }, optsInput || {});
      const tol = Math.max(0.1, Number(opts.tolerance_mm));
      let movingSet = new Set();
      let bounds = null;

      if (
        movingIdsOrBounds &&
        typeof movingIdsOrBounds === "object" &&
        !Array.isArray(movingIdsOrBounds) &&
        movingIdsOrBounds.w_mm != null
      ) {
        bounds = movingIdsOrBounds;
        if (Array.isArray(opts.excludeIds)) {
          movingSet = new Set(opts.excludeIds.map(String));
        }
      } else {
        const ids = this._expandGroupIds(
          movingIdsOrBounds || this.selected_ids,
          false
        );
        movingSet = new Set(ids);
        const movingNodes = this.nodes.filter((n) => movingSet.has(n.node_id));
        bounds = computeUnionBoundsMM(movingNodes);
      }
      if (!bounds) {
        return { dx_mm: 0, dy_mm: 0, snapped_x_mm: 0, snapped_y_mm: 0, guides: [] };
      }

      const dxProp = Number(opts.dx_mm || 0);
      const dyProp = Number(opts.dy_mm || 0);
      const bx = bounds.x_mm + dxProp;
      const by = bounds.y_mm + dyProp;
      const bw = bounds.w_mm;
      const bh = bounds.h_mm;

      const candX = [
        { val: bx, tag: "left" },
        { val: bx + 0.5 * bw, tag: "center" },
        { val: bx + bw, tag: "right" },
      ];
      const candY = [
        { val: by, tag: "top" },
        { val: by + 0.5 * bh, tag: "middle" },
        { val: by + bh, tag: "bottom" },
      ];

      const refX = [
        { pos: 0, kind: "board_edge", ref_id: "board", y0: 0, y1: this.height_mm },
        {
          pos: 0.5 * this.width_mm,
          kind: "board_center",
          ref_id: "board",
          y0: 0,
          y1: this.height_mm,
        },
        {
          pos: this.width_mm,
          kind: "board_edge",
          ref_id: "board",
          y0: 0,
          y1: this.height_mm,
        },
      ];
      const refY = [
        { pos: 0, kind: "board_edge", ref_id: "board", x0: 0, x1: this.width_mm },
        {
          pos: 0.5 * this.height_mm,
          kind: "board_center",
          ref_id: "board",
          x0: 0,
          x1: this.width_mm,
        },
        {
          pos: this.height_mm,
          kind: "board_edge",
          ref_id: "board",
          x0: 0,
          x1: this.width_mm,
        },
      ];

      for (const peer of this.nodes) {
        if (!peer.visible || movingSet.has(peer.node_id)) continue;
        refX.push(
          { pos: peer.x_mm, kind: "edge", ref_id: peer.node_id, y0: peer.y_mm, y1: peer.y_mm + peer.h_mm },
          {
            pos: peer.x_mm + 0.5 * peer.w_mm,
            kind: "center",
            ref_id: peer.node_id,
            y0: peer.y_mm,
            y1: peer.y_mm + peer.h_mm,
          },
          {
            pos: peer.x_mm + peer.w_mm,
            kind: "edge",
            ref_id: peer.node_id,
            y0: peer.y_mm,
            y1: peer.y_mm + peer.h_mm,
          }
        );
        refY.push(
          { pos: peer.y_mm, kind: "edge", ref_id: peer.node_id, x0: peer.x_mm, x1: peer.x_mm + peer.w_mm },
          {
            pos: peer.y_mm + 0.5 * peer.h_mm,
            kind: "center",
            ref_id: peer.node_id,
            x0: peer.x_mm,
            x1: peer.x_mm + peer.w_mm,
          },
          {
            pos: peer.y_mm + peer.h_mm,
            kind: "edge",
            ref_id: peer.node_id,
            x0: peer.x_mm,
            x1: peer.x_mm + peer.w_mm,
          }
        );
      }

      let bestX = null;
      let bestDistX = tol + 1e-9;
      for (const cx of candX) {
        for (const rx of refX) {
          const d = rx.pos - cx.val;
          if (Math.abs(d) <= tol && Math.abs(d) < bestDistX) {
            bestDistX = Math.abs(d);
            bestX = { delta: d, ref: rx, targetTag: cx.tag };
          }
        }
      }

      let bestY = null;
      let bestDistY = tol + 1e-9;
      for (const cy of candY) {
        for (const ry of refY) {
          const d = ry.pos - cy.val;
          if (Math.abs(d) <= tol && Math.abs(d) < bestDistY) {
            bestDistY = Math.abs(d);
            bestY = { delta: d, ref: ry, targetTag: cy.tag };
          }
        }
      }

      const snapDx = bestX ? bestX.delta : 0;
      const snapDy = bestY ? bestY.delta : 0;
      const finalX = round3(bx + snapDx);
      const finalY = round3(by + snapDy);
      const guides = [];

      if (bestX) {
        guides.push({
          axis: "x",
          pos_mm: round3(bestX.ref.pos),
          kind: bestX.ref.kind,
          target_anchor: bestX.targetTag,
          ref_node_id: bestX.ref.ref_id,
          from_mm: round3(Math.min(finalY, bestX.ref.y0)),
          to_mm: round3(Math.max(finalY + bh, bestX.ref.y1)),
        });
      }
      if (bestY) {
        guides.push({
          axis: "y",
          pos_mm: round3(bestY.ref.pos),
          kind: bestY.ref.kind,
          target_anchor: bestY.targetTag,
          ref_node_id: bestY.ref.ref_id,
          from_mm: round3(Math.min(finalX, bestY.ref.x0)),
          to_mm: round3(Math.max(finalX + bw, bestY.ref.x1)),
        });
      }

      return {
        dx_mm: round3(dxProp + snapDx),
        dy_mm: round3(dyProp + snapDy),
        snapped_x_mm: finalX,
        snapped_y_mm: finalY,
        guides,
      };
    }

    moveNodes(nodeIdsOrNull, dxMM, dyMM, optsInput) {
      const opts = Object.assign(
        { snap: this.snap_enabled, smartGuides: true, tolerance_mm: 2.0 },
        optsInput || {}
      );
      const ids = this._expandGroupIds(
        nodeIdsOrNull || this.selected_ids,
        Boolean(opts.exact)
      );
      const movable = this.nodes.filter(
        (n) => ids.includes(n.node_id) && !n.locked
      );
      if (movable.length === 0) return { moved_ids: [], guides: [] };

      let effDx = Number(dxMM || 0);
      let effDy = Number(dyMM || 0);
      let guides = [];

      const union = computeUnionBoundsMM(movable);
      if (opts.smartGuides && union) {
        const sg = this.computeSmartGuides(
          movable.map((n) => n.node_id),
          {
            dx_mm: effDx,
            dy_mm: effDy,
            tolerance_mm: opts.tolerance_mm,
          }
        );
        guides = sg.guides;
        const hasXGuide = guides.some((g) => g.axis === "x");
        const hasYGuide = guides.some((g) => g.axis === "y");
        effDx = hasXGuide
          ? sg.dx_mm
          : opts.snap && this.snap_enabled
          ? this.snapToGrid(union.x_mm + effDx) - union.x_mm
          : effDx;
        effDy = hasYGuide
          ? sg.dy_mm
          : opts.snap && this.snap_enabled
          ? this.snapToGrid(union.y_mm + effDy) - union.y_mm
          : effDy;
      } else if (opts.snap && this.snap_enabled && union) {
        effDx = this.snapToGrid(union.x_mm + effDx) - union.x_mm;
        effDy = this.snapToGrid(union.y_mm + effDy) - union.y_mm;
      }

      this._pushUndoSnapshot();
      for (const n of movable) {
        n.x_mm = round3(n.x_mm + effDx);
        n.y_mm = round3(n.y_mm + effDy);
        if (
          n.kind === "annotation" &&
          Array.isArray(n.start_mm) &&
          Array.isArray(n.end_mm)
        ) {
          n.start_mm = [round3(n.start_mm[0] + effDx), round3(n.start_mm[1] + effDy)];
          n.end_mm = [round3(n.end_mm[0] + effDx), round3(n.end_mm[1] + effDy)];
        }
      }
      this.active_guides = guides;
      this._syncProvenanceRecords();
      return {
        moved_ids: movable.map((n) => n.node_id),
        dx_mm: round3(effDx),
        dy_mm: round3(effDy),
        guides,
      };
    }

    resizeNode(nodeId, boundsOrHandleSpec, optsInput) {
      const node = this.getNode(nodeId);
      if (!node || node.locked) return node;
      const opts = Object.assign(
        { min_w_mm: 6.0, min_h_mm: 6.0, snap: false },
        optsInput || {}
      );
      const minW = Math.max(3.0, Number(opts.min_w_mm));
      const minH = Math.max(3.0, Number(opts.min_h_mm));

      let nextX = node.x_mm;
      let nextY = node.y_mm;
      let nextW = node.w_mm;
      let nextH = node.h_mm;
      let handle = null;

      if (boundsOrHandleSpec && boundsOrHandleSpec.handle) {
        handle = String(boundsOrHandleSpec.handle).toLowerCase();
        const dx = Number(boundsOrHandleSpec.dx_mm || 0);
        const dy = Number(boundsOrHandleSpec.dy_mm || 0);
        if (handle.includes("e")) nextW = Math.max(minW, node.w_mm + dx);
        if (handle.includes("s")) nextH = Math.max(minH, node.h_mm + dy);
        if (handle.includes("w")) {
          const candW = Math.max(minW, node.w_mm - dx);
          nextX = node.x_mm + (node.w_mm - candW);
          nextW = candW;
        }
        if (handle.includes("n")) {
          const candH = Math.max(minH, node.h_mm - dy);
          nextY = node.y_mm + (node.h_mm - candH);
          nextH = candH;
        }
      } else if (boundsOrHandleSpec && typeof boundsOrHandleSpec === "object") {
        if (boundsOrHandleSpec.x_mm != null) nextX = Number(boundsOrHandleSpec.x_mm);
        if (boundsOrHandleSpec.y_mm != null) nextY = Number(boundsOrHandleSpec.y_mm);
        if (boundsOrHandleSpec.w_mm != null) {
          nextW = Math.max(minW, Number(boundsOrHandleSpec.w_mm));
        }
        if (boundsOrHandleSpec.h_mm != null) {
          nextH = Math.max(minH, Number(boundsOrHandleSpec.h_mm));
        }
      }

      if (opts.snap && this.snap_enabled) {
        nextX = this.snapToGrid(nextX);
        nextY = this.snapToGrid(nextY);
        nextW = Math.max(minW, this.snapToGrid(nextW));
        nextH = Math.max(minH, this.snapToGrid(nextH));
      }

      this._pushUndoSnapshot();

      const origAspect = node.w_mm / Math.max(1e-6, node.h_mm);
      if (node.kind === "raster_import") {
        // Strictly lock aspect ratio to natural_w / natural_h
        const natAspect = node.natural_w / Math.max(1, node.natural_h);
        if (handle === "n" || handle === "s") {
          nextW = Math.max(minW, nextH * natAspect);
        } else {
          nextH = Math.max(minH, nextW / natAspect);
        }
      } else if (
        node.kind === "scientific_panel" &&
        (node.scene_kind === "structure_3d" || node.scene_kind === "structure_2d")
      ) {
        const allowStretch =
          Boolean(opts.allowVisualStretch) ||
          Boolean(opts.visual_stretch) ||
          opts.preserve_physical_scale === false ||
          !node.preserve_physical_scale;
        if (allowStretch) {
          const changedAspect =
            Math.abs(nextW / Math.max(1e-6, nextH) - origAspect) > 1e-3 ||
            Boolean(opts.allowVisualStretch) ||
            opts.preserve_physical_scale === false;
          if (changedAspect) {
            node.preserve_physical_scale = false;
            node.visual_stretch = true;
          }
        } else if (handle === "n" || handle === "s") {
          nextW = Math.max(minW, nextH * origAspect);
        } else {
          nextH = Math.max(minH, nextW / origAspect);
        }
      }

      if (
        node.kind === "annotation" &&
        (node.subkind === "arrow" || node.subkind === "callout") &&
        Array.isArray(node.start_mm) &&
        Array.isArray(node.end_mm)
      ) {
        const sx = (node.start_mm[0] - node.x_mm) / Math.max(1e-6, node.w_mm);
        const sy = (node.start_mm[1] - node.y_mm) / Math.max(1e-6, node.h_mm);
        const ex = (node.end_mm[0] - node.x_mm) / Math.max(1e-6, node.w_mm);
        const ey = (node.end_mm[1] - node.y_mm) / Math.max(1e-6, node.h_mm);
        node.start_mm = [round3(nextX + sx * nextW), round3(nextY + sy * nextH)];
        node.end_mm = [round3(nextX + ex * nextW), round3(nextY + ey * nextH)];
      }

      node.x_mm = round3(nextX);
      node.y_mm = round3(nextY);
      node.w_mm = round3(nextW);
      node.h_mm = round3(nextH);
      this._syncProvenanceRecords();
      return node;
    }

    rotateNode(nodeId, rotationDeg, optsInput) {
      const node = this.getNode(nodeId);
      if (!node || node.locked) return node;
      const opts = Object.assign({ relative: false }, optsInput || {});
      this._pushUndoSnapshot();
      const base = opts.relative ? node.rotation_deg + Number(rotationDeg || 0) : Number(rotationDeg || 0);
      let norm = base % 360;
      if (norm > 180) norm -= 360;
      if (norm <= -180) norm += 360;
      node.rotation_deg = round2(norm);
      if (
        node.kind === "scientific_panel" &&
        Math.abs(node.rotation_deg) > 1e-3
      ) {
        this._recordGuiOnlyTransform(
          node.node_id,
          "rotate_panel",
          "Rotated scientific panel axes cannot be rotated arbitrarily in Matplotlib Figure add_axes.",
          { rotation_deg: node.rotation_deg }
        );
      } else if (node.kind === "scientific_panel") {
        this._removeGuiOnlyTransform(node.node_id, "rotate_panel");
      }
      return node;
    }

    duplicateNodes(nodeIdsOrNull, optsInput) {
      const opts = Object.assign({ offset_x_mm: 5.0, offset_y_mm: 5.0 }, optsInput || {});
      const ids = this._expandGroupIds(
        nodeIdsOrNull || this.selected_ids,
        Boolean(opts.exact)
      );
      const targets = this.getNodes().filter((n) => ids.includes(n.node_id));
      if (targets.length === 0) return [];

      this._pushUndoSnapshot();
      const groupMap = new Map();
      const created = [];

      for (const src of targets) {
        const copyRaw = deepClone(src);
        delete copyRaw.node_id;
        if (src.kind === "scientific_panel") delete copyRaw.scene_id;
        if (src.kind === "raster_import") {
          copyRaw.asset_id = this._nextId("asset");
        }
        copyRaw.name = `${src.name} (Copy)`;
        copyRaw.locked = false;
        copyRaw.x_mm = round3(src.x_mm + Number(opts.offset_x_mm));
        copyRaw.y_mm = round3(src.y_mm + Number(opts.offset_y_mm));
        if (Array.isArray(copyRaw.start_mm) && Array.isArray(copyRaw.end_mm)) {
          copyRaw.start_mm = [
            round3(copyRaw.start_mm[0] + Number(opts.offset_x_mm)),
            round3(copyRaw.start_mm[1] + Number(opts.offset_y_mm)),
          ];
          copyRaw.end_mm = [
            round3(copyRaw.end_mm[0] + Number(opts.offset_x_mm)),
            round3(copyRaw.end_mm[1] + Number(opts.offset_y_mm)),
          ];
        }
        if (src.group_id) {
          if (!groupMap.has(src.group_id)) {
            groupMap.set(src.group_id, this._nextId("group"));
          }
          copyRaw.group_id = groupMap.get(src.group_id);
        }
        const norm = normalizeNodeSpec(
          copyRaw,
          this.nodes.length,
          (k) => this._nextId(k)
        );
        this.nodes.push(norm);
        created.push(norm);
      }

      this._normalizeZIndices();
      this._syncProvenanceRecords();
      this.selected_ids = created.map((n) => n.node_id);
      return created;
    }

    deleteNodes(nodeIdsOrNull) {
      const ids = this._expandGroupIds(nodeIdsOrNull || this.selected_ids, false);
      const idSet = new Set(ids);
      const deletable = this.nodes.filter(
        (n) => idSet.has(n.node_id) && !n.locked
      );
      if (deletable.length === 0) return [];

      this._pushUndoSnapshot();
      const delSet = new Set(deletable.map((n) => n.node_id));
      for (const n of deletable) {
        this._removeGuiOnlyTransform(n.node_id, null);
        if (n.kind === "raster_import") {
          this._removeGuiOnlyTransform(n.asset_id, null);
        }
      }
      this.nodes = this.nodes.filter((n) => !delSet.has(n.node_id));
      this.selected_ids = this.selected_ids.filter((id) => !delSet.has(id));
      this._normalizeZIndices();
      this._syncProvenanceRecords();
      return Array.from(delSet);
    }

    groupNodes(nodeIdsOrNull) {
      const ids = this._expandGroupIds(nodeIdsOrNull || this.selected_ids, false);
      const targets = this.nodes.filter((n) => ids.includes(n.node_id) && !n.locked);
      if (targets.length < 2) return null;
      this._pushUndoSnapshot();
      const groupId = this._nextId("group");
      for (const n of targets) {
        n.group_id = groupId;
      }
      this.selected_ids = targets.map((n) => n.node_id);
      return groupId;
    }

    ungroupNodes(nodeIdsOrGroupId) {
      let targets = [];
      if (typeof nodeIdsOrGroupId === "string" && nodeIdsOrGroupId.startsWith("group_")) {
        targets = this.nodes.filter((n) => n.group_id === nodeIdsOrGroupId && !n.locked);
      } else {
        const ids = this._expandGroupIds(
          nodeIdsOrGroupId || this.selected_ids,
          false
        );
        targets = this.nodes.filter(
          (n) => ids.includes(n.node_id) && n.group_id && !n.locked
        );
      }
      if (targets.length === 0) return [];
      this._pushUndoSnapshot();
      const cleared = [];
      for (const n of targets) {
        n.group_id = null;
        cleared.push(n.node_id);
      }
      return cleared;
    }

    setLocked(nodeIdsOrNull, locked) {
      const raw = nodeIdsOrNull || this.selected_ids;
      const ids = Array.isArray(raw) ? raw.map(String) : [String(raw)];
      const targets = this.nodes.filter((n) => ids.includes(n.node_id));
      if (targets.length === 0) return [];
      this._pushUndoSnapshot();
      const flag = Boolean(locked);
      for (const n of targets) n.locked = flag;
      return targets.map((n) => n.node_id);
    }

    setVisible(nodeIdsOrNull, visible) {
      const raw = nodeIdsOrNull || this.selected_ids;
      const ids = Array.isArray(raw) ? raw.map(String) : [String(raw)];
      const targets = this.nodes.filter((n) => ids.includes(n.node_id));
      if (targets.length === 0) return [];
      this._pushUndoSnapshot();
      const flag = Boolean(visible);
      for (const n of targets) n.visible = flag;
      return targets.map((n) => n.node_id);
    }

    reorderLayer(nodeIdsOrNull, action) {
      const act = String(action || "front").trim().toLowerCase();
      const raw = nodeIdsOrNull || this.selected_ids;
      const ids = new Set(Array.isArray(raw) ? raw.map(String) : [String(raw)]);
      this._normalizeZIndices();
      const moving = this.nodes.filter((n) => ids.has(n.node_id) && !n.locked);
      if (moving.length === 0) return this.getNodes();

      this._pushUndoSnapshot();
      const moveSet = new Set(moving.map((n) => n.node_id));
      const ordered = this.nodes.slice();

      if (act === "front") {
        const rest = ordered.filter((n) => !moveSet.has(n.node_id));
        this.nodes = [...rest, ...moving];
      } else if (act === "back") {
        const rest = ordered.filter((n) => !moveSet.has(n.node_id));
        this.nodes = [...moving, ...rest];
      } else if (act === "forward") {
        for (let i = ordered.length - 2; i >= 0; i -= 1) {
          if (moveSet.has(ordered[i].node_id) && !moveSet.has(ordered[i + 1].node_id)) {
            const tmp = ordered[i];
            ordered[i] = ordered[i + 1];
            ordered[i + 1] = tmp;
          }
        }
        this.nodes = ordered;
      } else if (act === "backward") {
        for (let i = 1; i < ordered.length; i += 1) {
          if (moveSet.has(ordered[i].node_id) && !moveSet.has(ordered[i - 1].node_id)) {
            const tmp = ordered[i];
            ordered[i] = ordered[i - 1];
            ordered[i - 1] = tmp;
          }
        }
        this.nodes = ordered;
      } else {
        throw new Error(
          `Unsupported reorderLayer action "${action}". Expected "front", "forward", "backward", or "back".`
        );
      }

      this.nodes.forEach((n, idx) => {
        n.z_index = idx;
      });
      return this.getNodes();
    }

    alignNodes(nodeIdsOrNull, alignment) {
      const mode = String(alignment || "left").trim().toLowerCase();
      const ids = this._expandGroupIds(nodeIdsOrNull || this.selected_ids, true);
      const targets = this.nodes.filter((n) => ids.includes(n.node_id) && !n.locked);
      if (targets.length === 0) return [];

      const refBounds =
        targets.length === 1
          ? { x_mm: 0, y_mm: 0, w_mm: this.width_mm, h_mm: this.height_mm }
          : computeUnionBoundsMM(targets);
      if (!refBounds) return [];

      this._pushUndoSnapshot();
      for (const n of targets) {
        let dx = 0;
        let dy = 0;
        if (mode === "left") dx = refBounds.x_mm - n.x_mm;
        else if (mode === "center") {
          dx = refBounds.x_mm + 0.5 * refBounds.w_mm - (n.x_mm + 0.5 * n.w_mm);
        } else if (mode === "right") {
          dx = refBounds.x_mm + refBounds.w_mm - (n.x_mm + n.w_mm);
        } else if (mode === "top") dy = refBounds.y_mm - n.y_mm;
        else if (mode === "middle") {
          dy = refBounds.y_mm + 0.5 * refBounds.h_mm - (n.y_mm + 0.5 * n.h_mm);
        } else if (mode === "bottom") {
          dy = refBounds.y_mm + refBounds.h_mm - (n.y_mm + n.h_mm);
        } else {
          throw new Error(
            `Unsupported alignment "${alignment}". Expected left, center, right, top, middle, or bottom.`
          );
        }
        n.x_mm = round3(n.x_mm + dx);
        n.y_mm = round3(n.y_mm + dy);
        if (Array.isArray(n.start_mm) && Array.isArray(n.end_mm)) {
          n.start_mm = [round3(n.start_mm[0] + dx), round3(n.start_mm[1] + dy)];
          n.end_mm = [round3(n.end_mm[0] + dx), round3(n.end_mm[1] + dy)];
        }
      }
      this._syncProvenanceRecords();
      return targets.map((n) => n.node_id);
    }

    distributeNodes(nodeIdsOrNull, axis) {
      const ax = String(axis || "horizontal").trim().toLowerCase();
      const ids = this._expandGroupIds(nodeIdsOrNull || this.selected_ids, true);
      const targets = this.nodes.filter((n) => ids.includes(n.node_id) && !n.locked);
      if (targets.length < 3) return targets.map((n) => n.node_id);

      this._pushUndoSnapshot();
      if (ax === "horizontal" || ax === "x") {
        targets.sort((a, b) => a.x_mm + 0.5 * a.w_mm - (b.x_mm + 0.5 * b.w_mm));
        const firstC = targets[0].x_mm + 0.5 * targets[0].w_mm;
        const lastC =
          targets[targets.length - 1].x_mm +
          0.5 * targets[targets.length - 1].w_mm;
        const step = (lastC - firstC) / (targets.length - 1);
        for (let i = 1; i < targets.length - 1; i += 1) {
          const targetCenter = firstC + i * step;
          const dx = targetCenter - (targets[i].x_mm + 0.5 * targets[i].w_mm);
          targets[i].x_mm = round3(targets[i].x_mm + dx);
          if (Array.isArray(targets[i].start_mm) && Array.isArray(targets[i].end_mm)) {
            targets[i].start_mm[0] = round3(targets[i].start_mm[0] + dx);
            targets[i].end_mm[0] = round3(targets[i].end_mm[0] + dx);
          }
        }
      } else if (ax === "vertical" || ax === "y") {
        targets.sort((a, b) => a.y_mm + 0.5 * a.h_mm - (b.y_mm + 0.5 * b.h_mm));
        const firstC = targets[0].y_mm + 0.5 * targets[0].h_mm;
        const lastC =
          targets[targets.length - 1].y_mm +
          0.5 * targets[targets.length - 1].h_mm;
        const step = (lastC - firstC) / (targets.length - 1);
        for (let i = 1; i < targets.length - 1; i += 1) {
          const targetCenter = firstC + i * step;
          const dy = targetCenter - (targets[i].y_mm + 0.5 * targets[i].h_mm);
          targets[i].y_mm = round3(targets[i].y_mm + dy);
          if (Array.isArray(targets[i].start_mm) && Array.isArray(targets[i].end_mm)) {
            targets[i].start_mm[1] = round3(targets[i].start_mm[1] + dy);
            targets[i].end_mm[1] = round3(targets[i].end_mm[1] + dy);
          }
        }
      } else {
        throw new Error(`Unsupported distributeNodes axis "${axis}".`);
      }
      this._syncProvenanceRecords();
      return targets.map((n) => n.node_id);
    }

    listComponentPresets() {
      return deepClone(this.component_presets);
    }

    saveComponentPreset(name, nodeIdOrSpec, optsInput) {
      const opts = Object.assign({}, optsInput || {});
      let srcNode = null;
      if (typeof nodeIdOrSpec === "string") {
        srcNode = this.getNode(nodeIdOrSpec);
      } else if (nodeIdOrSpec && typeof nodeIdOrSpec === "object") {
        srcNode = normalizeNodeSpec(nodeIdOrSpec, 0, (k) => this._nextId(k));
      } else if (this.selected_ids.length > 0) {
        srcNode = this.getNode(this.selected_ids[0]);
      }
      if (!srcNode) {
        throw new Error("saveComponentPreset requires a valid node ID, node spec, or active selection.");
      }
      const cleanSpec = deepClone(srcNode);
      delete cleanSpec.node_id;
      delete cleanSpec.z_index;
      delete cleanSpec.group_id;
      cleanSpec.locked = false;

      const presetId = String(
        opts.preset_id || `preset_user_${this.component_presets.length + 1}`
      );
      const entry = {
        preset_id: presetId,
        name: String(name || srcNode.name || presetId),
        category: srcNode.kind,
        node_spec: cleanSpec,
      };
      const existingIdx = this.component_presets.findIndex(
        (p) => p.preset_id === presetId || p.name === entry.name
      );
      if (existingIdx >= 0) this.component_presets[existingIdx] = entry;
      else this.component_presets.push(entry);
      return deepClone(entry);
    }

    insertComponentPreset(presetIdOrName, positionOpts) {
      const key = String(presetIdOrName || "").trim();
      const found = this.component_presets.find(
        (p) => p.preset_id === key || p.name === key
      );
      if (!found) {
        throw new Error(`Unknown component preset "${presetIdOrName}".`);
      }
      const pos = Object.assign({}, positionOpts || {});
      const spec = deepClone(found.node_spec);
      spec.x_mm = round3(
        pos.x_mm != null ? pos.x_mm : 0.5 * (this.width_mm - (spec.w_mm || 30))
      );
      spec.y_mm = round3(
        pos.y_mm != null ? pos.y_mm : 0.5 * (this.height_mm - (spec.h_mm || 30))
      );
      if (pos.name) spec.name = String(pos.name);
      return this.addNode(spec);
    }

    toJSON() {
      return toProjectCompositionJS(this);
    }
  }

  function createComposerSessionJS(opts) {
    return new ComposerSessionJS(opts);
  }

  // ---------------------------------------------------------------------------
  // 8. Standalone 3D/2D Structure Projector & Unified Physical-Å Scale Solver
  // ---------------------------------------------------------------------------

  function resolvePanelStructureAtoms(panel, opts) {
    if (opts && opts.structures && panel.structure_id && opts.structures[panel.structure_id]) {
      const entry = opts.structures[panel.structure_id];
      if (entry.current_atoms) return entry.current_atoms;
      if (entry.pristine_atoms) return entry.pristine_atoms;
      if (Array.isArray(entry.symbols) && Array.isArray(entry.positions)) return entry;
    }
    if (panel.structure_data && Array.isArray(panel.structure_data.symbols)) {
      return panel.structure_data;
    }
    if (panel.structure_id && SAMPLE_SN2_STRUCTURES[panel.structure_id]) {
      return SAMPLE_SN2_STRUCTURES[panel.structure_id];
    }
    return null;
  }

  function resolvePanelDataset(panel, opts) {
    if (opts && opts.datasets && panel.dataset_id && opts.datasets[panel.dataset_id]) {
      return opts.datasets[panel.dataset_id];
    }
    if (panel.dataset_data && panel.dataset_data.kind) {
      return panel.dataset_data;
    }
    if (panel.dataset_id && SAMPLE_2D_DATASETS[panel.dataset_id]) {
      return SAMPLE_2D_DATASETS[panel.dataset_id];
    }
    return SAMPLE_2D_DATASETS.nacl_xrd;
  }

  function projectAtoms3DGeometry(atoms, camera) {
    if (!atoms || !Array.isArray(atoms.positions) || atoms.positions.length === 0) {
      return null;
    }
    const cam = Object.assign({ elev: 18, azim: -55, zoom: 1.0 }, camera || {});
    const elev = Number(cam.elev || 0) * DEG2RAD;
    const azim = Number(cam.azim || 0) * DEG2RAD;
    const ce = Math.cos(elev);
    const se = Math.sin(elev);
    const ca = Math.cos(azim);
    const sa = Math.sin(azim);

    // Camera basis matching Matplotlib mplot3d convention
    const right = [-sa, ca, 0.0];
    const up = [-se * ca, -se * sa, ce];
    const view = [ce * ca, ce * sa, se];

    let syms = (atoms.symbols || []).map(String);
    let allPts = atoms.positions.map((p) => [Number(p[0]), Number(p[1]), Number(p[2])]);
    let cellCorners = null;
    if (Array.isArray(atoms.cell) && atoms.cell.length === 3) {
      const a = atoms.cell[0].map(Number);
      const b = atoms.cell[1].map(Number);
      const c = atoms.cell[2].map(Number);
      const addV = (u, v) => [u[0] + v[0], u[1] + v[1], u[2] + v[2]];
      cellCorners = [
        [0, 0, 0],
        a,
        b,
        c,
        addV(a, b),
        addV(a, c),
        addV(b, c),
        addV(addV(a, b), c),
      ];
      const pbc = Array.isArray(atoms.pbc) ? atoms.pbc : [true, true, true];
      const det =
        a[0] * (b[1] * c[2] - b[2] * c[1]) -
        a[1] * (b[0] * c[2] - b[2] * c[0]) +
        a[2] * (b[0] * c[1] - b[1] * c[0]);
      if (Math.abs(det) > 1e-8 && (pbc[0] || pbc[1] || pbc[2]) && allPts.length <= 64) {
        const invT = [
          [(b[1] * c[2] - b[2] * c[1]) / det, (b[2] * c[0] - b[0] * c[2]) / det, (b[0] * c[1] - b[1] * c[0]) / det],
          [(c[1] * a[2] - c[2] * a[1]) / det, (c[2] * a[0] - c[0] * a[2]) / det, (c[0] * a[1] - c[1] * a[0]) / det],
          [(a[1] * b[2] - a[2] * b[1]) / det, (a[2] * b[0] - a[0] * b[2]) / det, (a[0] * b[1] - a[1] * b[0]) / det],
        ];
        const bSyms = [];
        const bPts = [];
        const tol = 1e-3;
        for (let k = 0; k < allPts.length; k += 1) {
          const p = allPts[k];
          const fr = [0, 1, 2].map((ax) => {
            let v = invT[ax][0] * p[0] + invT[ax][1] * p[1] + invT[ax][2] * p[2];
            if (!pbc[ax]) return v;
            v -= Math.floor(v);
            if (Math.abs(v - 1) <= tol || Math.abs(v) <= tol) v = 0;
            return v;
          });
          const choices = [0, 1, 2].map((ax) => (pbc[ax] && fr[ax] <= tol ? [0, 1] : [fr[ax]]));
          for (const fx of choices[0]) {
            for (const fy of choices[1]) {
              for (const fz of choices[2]) {
                bSyms.push(syms[k]);
                bPts.push([
                  fx * a[0] + fy * b[0] + fz * c[0],
                  fx * a[1] + fy * b[1] + fz * c[1],
                  fx * a[2] + fy * b[2] + fz * c[2],
                ]);
              }
            }
          }
        }
        syms = bSyms;
        allPts = bPts;
      }
    }

    const refPts = cellCorners ? cellCorners : allPts;
    let cx = 0;
    let cy = 0;
    let cz = 0;
    for (const p of refPts) {
      cx += p[0];
      cy += p[1];
      cz += p[2];
    }
    cx /= refPts.length;
    cy /= refPts.length;
    cz /= refPts.length;

    const projPt = (p) => {
      const dx = p[0] - cx;
      const dy = p[1] - cy;
      const dz = p[2] - cz;
      return [
        dx * right[0] + dy * right[1] + dz * right[2],
        dx * up[0] + dy * up[1] + dz * up[2],
        dx * view[0] + dy * view[1] + dz * view[2],
      ];
    };

    const projAtoms = allPts.map(projPt);
    const projCorners = cellCorners ? cellCorners.map(projPt) : null;

    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (let i = 0; i < projAtoms.length; i += 1) {
      const sym = String(syms[i] || "C");
      const rCov = (STANDALONE_ATOM_STYLE[sym] || [0.8])[0] * 0.55;
      minX = Math.min(minX, projAtoms[i][0] - rCov);
      maxX = Math.max(maxX, projAtoms[i][0] + rCov);
      minY = Math.min(minY, projAtoms[i][1] - rCov);
      maxY = Math.max(maxY, projAtoms[i][1] + rCov);
    }
    if (projCorners) {
      for (const pc of projCorners) {
        minX = Math.min(minX, pc[0]);
        maxX = Math.max(maxX, pc[0]);
        minY = Math.min(minY, pc[1]);
        maxY = Math.max(maxY, pc[1]);
      }
    }

    const bonds = [];
    if (Array.isArray(atoms.bonds) && atoms.bonds.length > 0 && syms.length === (atoms.symbols || []).length) {
      for (const b of atoms.bonds) {
        const i = Number(Array.isArray(b) ? b[0] : b.i);
        const j = Number(Array.isArray(b) ? b[1] : b.j);
        if (i >= 0 && j >= 0 && i < allPts.length && j < allPts.length && i !== j) {
          bonds.push([i, j]);
        }
      }
    } else {
      for (let i = 0; i < allPts.length; i += 1) {
        const ri = (STANDALONE_ATOM_STYLE[syms[i]] || [0.85])[0];
        for (let j = i + 1; j < allPts.length; j += 1) {
          const rj = (STANDALONE_ATOM_STYLE[syms[j]] || [0.85])[0];
          const d = Math.hypot(
            allPts[i][0] - allPts[j][0],
            allPts[i][1] - allPts[j][1],
            allPts[i][2] - allPts[j][2]
          );
          if (d > 0.35 && d <= 1.24 * (ri + rj)) {
            bonds.push([i, j]);
          }
        }
      }
    }

    return {
      symbols: syms,
      projAtoms,
      projCorners,
      bonds,
      minX,
      maxX,
      minY,
      maxY,
      spanX_A: Math.max(1.2, maxX - minX),
      spanY_A: Math.max(1.2, maxY - minY),
      zoom: Math.max(0.25, Number(cam.zoom || 1.0)),
    };
  }

  function computePanelInnerViewportPx(panel, boardMapper) {
    const pRect = boardMapper.rectToPx(panel);
    const topPad =
      (panel.title ? 18 : 6) + (panel.narration ? 18 : 0);
    const botPad = panel.caption ? 16 : 6;
    const sidePad = 6;
    return {
      outer: pRect,
      inner: {
        x: pRect.x + sidePad,
        y: pRect.y + topPad,
        w: Math.max(16, pRect.w - 2 * sidePad),
        h: Math.max(16, pRect.h - topPad - botPad),
      },
    };
  }

  function computeUnifiedAngstromScales(nodes, boardMapper, session, opts) {
    const panelMetrics = {};
    const groupCandidates = new Map();
    const globalUnify = Boolean(
      session.template_config && session.template_config.unify_physical_scale
    );

    for (const node of nodes) {
      if (!node.visible || node.kind !== "scientific_panel") continue;
      if (node.scene_kind !== "structure_3d" && node.scene_kind !== "structure_2d") {
        continue;
      }
      const atoms = resolvePanelStructureAtoms(node, opts);
      if (!atoms) continue;
      const cam =
        node.scene_kind === "structure_2d"
          ? Object.assign({}, node.camera, { elev: 90, azim: -90 })
          : node.camera;
      const proj = projectAtoms3DGeometry(atoms, cam);
      if (!proj) continue;
      const vp = computePanelInnerViewportPx(node, boardMapper);
      const fitX = (vp.inner.w * 0.80) / proj.spanX_A;
      const fitY = (vp.inner.h * 0.80) / proj.spanY_A;
      const soloPxPerA = Math.min(fitX, fitY) * proj.zoom;

      const groupKey =
        node.preserve_physical_scale && !node.visual_stretch
          ? node.unified_scale_group || (globalUnify ? "__board_unified_angstrom__" : null)
          : null;

      panelMetrics[node.node_id] = {
        atoms,
        proj,
        viewport: vp,
        soloPxPerA,
        pxPerAngstrom: soloPxPerA,
        pxPerAngstromX: node.visual_stretch ? fitX * proj.zoom : soloPxPerA,
        pxPerAngstromY: node.visual_stretch ? fitY * proj.zoom : soloPxPerA,
        mmPerAngstrom: soloPxPerA / boardMapper.pxPerMM,
        unifiedScaleGroup: groupKey,
        preservePhysicalScale: Boolean(node.preserve_physical_scale && !node.visual_stretch),
      };

      if (groupKey) {
        if (!groupCandidates.has(groupKey)) groupCandidates.set(groupKey, []);
        groupCandidates.get(groupKey).push(soloPxPerA);
      }
    }

    for (const m of Object.values(panelMetrics)) {
      if (m.unifiedScaleGroup && groupCandidates.has(m.unifiedScaleGroup)) {
        const shared = Math.min(...groupCandidates.get(m.unifiedScaleGroup));
        m.pxPerAngstrom = shared;
        m.pxPerAngstromX = shared;
        m.pxPerAngstromY = shared;
        m.mmPerAngstrom = shared / boardMapper.pxPerMM;
      }
    }
    return panelMetrics;
  }

  // ---------------------------------------------------------------------------
  // 9. Reusable Lab Scene Backdrops & Multi-Character Speech Anti-Collision
  // ---------------------------------------------------------------------------

  function buildSceneBackdropPrimitives(kindRaw, rectPx, tc) {
    const kind = String(kindRaw || "clean").trim().toLowerCase();
    if (!kind || kind === "clean" || kind === "none") return { lines: [], rects: [], circles: [] };
    const { x, y, w, h } = rectPx;
    const lines = [];
    const rects = [];
    const circles = [];

    if (kind === "lab_bench") {
      const benchY = y + h * 0.78;
      const shelfY = y + h * 0.28;
      lines.push({ x1: x + 4, y1: benchY, x2: x + w - 4, y2: benchY, dashed: false });
      lines.push({ x1: x + w * 0.12, y1: shelfY, x2: x + w * 0.88, y2: shelfY, dashed: false });
      // Flask silhouette on shelf
      const fx = x + w * 0.24;
      const fs = Math.min(w, h) * 0.12;
      lines.push(
        { x1: fx - fs * 0.2, y1: shelfY - fs, x2: fx - fs * 0.2, y2: shelfY - fs * 0.55 },
        { x1: fx + fs * 0.2, y1: shelfY - fs, x2: fx + fs * 0.2, y2: shelfY - fs * 0.55 },
        { x1: fx - fs * 0.2, y1: shelfY - fs * 0.55, x2: fx - fs * 0.55, y2: shelfY },
        { x1: fx + fs * 0.2, y1: shelfY - fs * 0.55, x2: fx + fs * 0.55, y2: shelfY }
      );
      // Beaker silhouette on shelf
      rects.push({
        x: x + w * 0.68,
        y: shelfY - fs * 0.82,
        w: fs * 0.7,
        h: fs * 0.82,
        r: 1.5,
      });
    } else if (kind === "whiteboard_room") {
      const bx = x + w * 0.14;
      const by = y + h * 0.14;
      const bw = w * 0.72;
      const bh = h * 0.44;
      rects.push({ x: bx, y: by, w: bw, h: bh, r: 3 });
      lines.push(
        { x1: bx + bw * 0.1, y1: by + bh * 0.35, x2: bx + bw * 0.52, y2: by + bh * 0.35, dashed: true },
        { x1: bx + bw * 0.1, y1: by + bh * 0.62, x2: bx + bw * 0.75, y2: by + bh * 0.62, dashed: true }
      );
    } else if (kind === "hpc_cluster") {
      for (let k = 0; k < 2; k += 1) {
        const rx = x + w * (0.60 + k * 0.18);
        const ry = y + h * 0.16;
        const rw = w * 0.15;
        const rh = h * 0.64;
        rects.push({ x: rx, y: ry, w: rw, h: rh, r: 2 });
        for (let b = 1; b <= 4; b += 1) {
          const ly = ry + (rh * b) / 5;
          lines.push({ x1: rx + 2, y1: ly, x2: rx + rw - 2, y2: ly });
          circles.push({ cx: rx + rw - 4, cy: ly - rh * 0.08, r: 1.4 });
        }
      }
    } else if (kind === "lecture_hall") {
      rects.push({
        x: x + w * 0.10,
        y: y + h * 0.10,
        w: w * 0.80,
        h: h * 0.46,
        r: 2,
      });
      // Podium silhouette
      rects.push({
        x: x + w * 0.74,
        y: y + h * 0.64,
        w: w * 0.16,
        h: h * 0.24,
        r: 1.5,
      });
    }
    return { lines, rects, circles, color: tc.guide };
  }

  function boxesOverlapPx(a, b, pad) {
    const p = Number(pad || 0);
    return (
      a.x - p < b.x + b.w &&
      a.x + a.w + p > b.x &&
      a.y - p < b.y + b.h &&
      a.y + a.h + p > b.y
    );
  }

  function resolveCharacterPlacementsAndAntiCollision(
    charNodes,
    boardMapper,
    rigMod,
    tc,
    allNodes
  ) {
    if (!rigMod || charNodes.length === 0) return [];
    const catalog = rigMod.getCatalogJS();
    const solved = [];

    for (const node of charNodes) {
      const rect = boardMapper.rectToPx(node);
      const rig = rigMod.solveCharacterKinematicsJS(
        {
          character: node.character,
          pose: node.pose,
          expression: node.expression,
          emote: node.emote,
          hair: node.hair,
          accessory: node.accessory,
          clothing: node.clothing,
          prop: node.prop,
          left_prop: node.left_prop,
          right_prop: node.right_prop,
          joints: node.joints,
          facing: node.facing,
        },
        catalog
      );

      const rigH = Math.max(0.6, rig.boundingBox.height || 1.0);
      const heightPx = Math.max(24, (rect.h / rigH) * 0.88 * Number(node.scale || 1.0));
      const anchorX = rect.x + 0.5 * rect.w;
      const anchorY = rect.y + rect.h - Math.max(3, rect.h * 0.05) + rig.boundingBox.minY * heightPx;

      let callout = null;
      let screenSpeechBox = null;
      if (node.speech && String(node.speech).trim()) {
        callout = rigMod.routeSpeechCalloutJS(rig, {
          text: node.speech,
          kind: node.bubble_kind || "line",
          offset: node.speech_offset || undefined,
        });
        screenSpeechBox = {
          x: anchorX + callout.box.minX * heightPx,
          y: anchorY - callout.box.maxY * heightPx,
          w: callout.box.width * heightPx,
          h: callout.box.height * heightPx,
        };
      }

      const bodyScreenBox = {
        x: anchorX + rig.boundingBox.minX * heightPx,
        y: anchorY - rig.boundingBox.maxY * heightPx,
        w: rig.boundingBox.width * heightPx,
        h: rig.boundingBox.height * heightPx,
      };
      const headCenterPx = [
        anchorX + rig.joints.head_center[0] * heightPx,
        anchorY - rig.joints.head_center[1] * heightPx,
      ];
      const headRadiusPx = (rig.headRadius || 0.12) * heightPx;

      solved.push({
        node,
        rig,
        anchorX,
        anchorY,
        heightPx,
        rotationDeg: node.rotation_deg || 0,
        callout,
        screenSpeechBox,
        bodyScreenBox,
        headCenterPx,
        headRadiusPx,
        themeCtx: tc,
      });
    }

    // Peer-speech & obstacle anti-collision: separate overlapping speech boxes,
    // avoid peer heads, and clear equation / ScrollCard / narration bars.
    const boardBox = boardMapper.boardPx;
    const minMargin = 4;
    const obstacleBoxes = [];
    if (Array.isArray(allNodes)) {
      for (const nd of allNodes) {
        if (!nd || nd.visible === false) continue;
        if (
          nd.kind === "annotation" &&
          ["equation", "scroll_card", "text", "colorbar", "legend"].includes(
            String(nd.subkind || "")
          )
        ) {
          obstacleBoxes.push(boardMapper.rectToPx(nd));
        } else if (nd.kind === "scientific_panel") {
          const pr = boardMapper.rectToPx(nd);
          const hasNar = Boolean(nd.narration && String(nd.narration).trim());
          const hasTit = Boolean(nd.title && String(nd.title).trim());
          if (hasNar || hasTit) {
            const barH = Math.min(30, Math.max(18, pr.h * (hasNar ? 0.19 : 0.12)));
            obstacleBoxes.push({ x: pr.x, y: pr.y, w: pr.w, h: barH });
          }
        }
      }
    }
    for (let pass = 0; pass < 4; pass += 1) {
      for (let i = 0; i < solved.length; i += 1) {
        const si = solved[i];
        if (!si.screenSpeechBox) continue;
        const bi = si.screenSpeechBox;
        const ownHeadBox = {
          x: si.headCenterPx[0] - si.headRadiusPx * 1.25,
          y: si.headCenterPx[1] - si.headRadiusPx * 1.35,
          w: si.headRadiusPx * 2.5,
          h: si.headRadiusPx * 2.7,
        };

        for (const obs of obstacleBoxes) {
          if (!boxesOverlapPx(bi, obs, 3)) continue;
          const cands = [
            { x: bi.x, y: obs.y + obs.h + 4 },
            { x: obs.x - bi.w - 5, y: bi.y },
            { x: obs.x + obs.w + 5, y: bi.y },
            { x: bi.x, y: obs.y - bi.h - 4 },
          ];
          let best = null;
          let bestDist = Infinity;
          for (const c of cands) {
            const cx = clamp(
              c.x,
              boardBox.x + minMargin,
              Math.max(boardBox.x + minMargin, boardBox.x + boardBox.w - bi.w - minMargin)
            );
            const cy = clamp(
              c.y,
              boardBox.y + minMargin,
              Math.max(boardBox.y + minMargin, boardBox.y + boardBox.h - bi.h - minMargin)
            );
            const testB = { x: cx, y: cy, w: bi.w, h: bi.h };
            if (boxesOverlapPx(testB, obs, 2) || boxesOverlapPx(testB, ownHeadBox, 2)) {
              continue;
            }
            const dist = Math.hypot(cx - bi.x, cy - bi.y);
            if (dist < bestDist) {
              bestDist = dist;
              best = testB;
            }
          }
          if (best) {
            bi.x = best.x;
            bi.y = best.y;
          }
        }

        // Clamp inside board bounds first
        bi.x = clamp(
          bi.x,
          boardBox.x + minMargin,
          Math.max(boardBox.x + minMargin, boardBox.x + boardBox.w - bi.w - minMargin)
        );
        bi.y = clamp(
          bi.y,
          boardBox.y + minMargin,
          Math.max(boardBox.y + minMargin, boardBox.y + boardBox.h - bi.h - minMargin)
        );

        for (let j = 0; j < solved.length; j += 1) {
          if (i === j) continue;
          const sj = solved[j];
          // Avoid overlapping peer character's head/upper torso
          const peerHeadBox = {
            x: sj.headCenterPx[0] - sj.headRadiusPx * 1.4,
            y: sj.headCenterPx[1] - sj.headRadiusPx * 1.5,
            w: sj.headRadiusPx * 2.8,
            h: sj.headRadiusPx * 3.0,
          };
          if (boxesOverlapPx(bi, peerHeadBox, 4)) {
            bi.y = Math.max(boardBox.y + minMargin, peerHeadBox.y - bi.h - 6);
          }

          if (i < j && sj.screenSpeechBox && boxesOverlapPx(bi, sj.screenSpeechBox, 5)) {
            const bj = sj.screenSpeechBox;
            const leftFirst = si.anchorX <= sj.anchorX;
            const upper = leftFirst ? bi : bj;
            const lower = leftFirst ? bj : bi;
            const overlapY = upper.y + upper.h + 6 - lower.y;
            if (overlapY > 0) {
              const shiftUp = Math.min(overlapY * 0.55, upper.y - (boardBox.y + minMargin));
              upper.y -= shiftUp;
              lower.y = Math.min(
                boardBox.y + boardBox.h - lower.h - minMargin,
                lower.y + (overlapY - shiftUp)
              );
            }
            if (boxesOverlapPx(bi, bj, 4)) {
              const leftBox = leftFirst ? bi : bj;
              const rightBox = leftFirst ? bj : bi;
              const mid = 0.5 * (leftBox.x + leftBox.w + rightBox.x);
              leftBox.x = Math.max(boardBox.x + minMargin, mid - leftBox.w - 4);
              rightBox.x = Math.min(
                boardBox.x + boardBox.w - rightBox.w - minMargin,
                mid + 4
              );
            }
          }
        }
      }
    }

    // Sync adjusted screenSpeechBox back into rig-local callout coordinates & re-aim leader
    for (const s of solved) {
      if (!s.callout || !s.screenSpeechBox) continue;
      const S = s.heightPx;
      const sb = s.screenSpeechBox;
      const minX = (sb.x - s.anchorX) / S;
      const maxX = (sb.x + sb.w - s.anchorX) / S;
      const maxY = (s.anchorY - sb.y) / S;
      const minY = (s.anchorY - (sb.y + sb.h)) / S;
      const cx = 0.5 * (minX + maxX);
      const cy = 0.5 * (minY + maxY);
      s.callout.box = {
        minX,
        maxX,
        minY,
        maxY,
        cx,
        cy,
        width: maxX - minX,
        height: maxY - minY,
      };
      if (s.callout.leader) {
        const hx = s.rig.joints.head_center[0];
        const hy = s.rig.joints.head_center[1];
        const startX = clamp(hx, minX + 0.04, maxX - 0.04);
        const startY = cy >= hy ? minY : maxY;
        const dx = hx - startX;
        const dy = hy - startY;
        const dist = Math.max(1e-6, Math.hypot(dx, dy));
        const clearR = (s.rig.headRadius || 0.12) + 0.045;
        const endX = hx - (dx / dist) * clearR;
        const endY = hy - (dy / dist) * clearR;
        s.callout.leader.start = [startX, startY];
        s.callout.leader.end = [endX, endY];
      }
    }

    return solved;
  }

  // ---------------------------------------------------------------------------
  // 10. Dual-Backend Composition Renderer (Canvas 2D & Standalone Vector SVG)
  // ---------------------------------------------------------------------------

  function coerceSessionForRender(sessionOrState) {
    if (sessionOrState instanceof ComposerSessionJS) return sessionOrState;
    if (sessionOrState && Array.isArray(sessionOrState.nodes)) {
      return new ComposerSessionJS(sessionOrState);
    }
    if (sessionOrState && sessionOrState.composition) {
      return fromProjectCompositionJS(sessionOrState);
    }
    return new ComposerSessionJS();
  }

  function buildBoardViewportMapper(session, widthPx, heightPx, padPxInput) {
    const padPx = Number(padPxInput != null ? padPxInput : 12);
    const availW = Math.max(40, widthPx - 2 * padPx);
    const availH = Math.max(40, heightPx - 2 * padPx);
    const pxPerMM = Math.min(
      availW / Math.max(10, session.width_mm),
      availH / Math.max(10, session.height_mm)
    );
    const boardW = session.width_mm * pxPerMM;
    const boardH = session.height_mm * pxPerMM;
    const originX = 0.5 * (widthPx - boardW);
    const originY = 0.5 * (heightPx - boardH);

    return {
      widthPx,
      heightPx,
      pxPerMM,
      boardPx: { x: originX, y: originY, w: boardW, h: boardH },
      mmToPx(xMM, yMM) {
        return [originX + Number(xMM) * pxPerMM, originY + Number(yMM) * pxPerMM];
      },
      pxToMM(px, py) {
        return [
          round3((Number(px) - originX) / pxPerMM),
          round3((Number(py) - originY) / pxPerMM),
        ];
      },
      rectToPx(nodeOrRect) {
        return {
          x: originX + Number(nodeOrRect.x_mm) * pxPerMM,
          y: originY + Number(nodeOrRect.y_mm) * pxPerMM,
          w: Number(nodeOrRect.w_mm) * pxPerMM,
          h: Number(nodeOrRect.h_mm) * pxPerMM,
        };
      },
    };
  }

  function drawRoundedRectCanvas(ctx, x, y, w, h, r) {
    const rad = Math.max(0, Math.min(r, 0.5 * Math.min(w, h)));
    ctx.beginPath();
    ctx.moveTo(x + rad, y);
    ctx.lineTo(x + w - rad, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + rad);
    ctx.lineTo(x + w, y + h - rad);
    ctx.quadraticCurveTo(x + w, y + h, x + w - rad, y + h);
    ctx.lineTo(x + rad, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - rad);
    ctx.lineTo(x, y + rad);
    ctx.quadraticCurveTo(x, y, x + rad, y);
    ctx.closePath();
  }

  function renderStandaloneStructureCanvas(ctx, panel, metric, tc) {
    const vp = metric.viewport.inner;
    const proj = metric.proj;
    const midX_A = 0.5 * (proj.minX + proj.maxX);
    const midY_A = 0.5 * (proj.minY + proj.maxY);
    const cx = vp.x + 0.5 * vp.w;
    const cy = vp.y + 0.5 * vp.h;
    const sx = metric.pxPerAngstromX;
    const sy = metric.pxPerAngstromY;
    const toScreen = (pt) => [
      cx + (pt[0] - midX_A) * sx,
      cy - (pt[1] - midY_A) * sy,
      pt[2],
    ];

    ctx.save();
    ctx.beginPath();
    ctx.rect(vp.x, vp.y, vp.w, vp.h);
    ctx.clip();

    // Unit-cell wireframe edges (back dashed sw.guide, front solid sw.overlay)
    const cellEdges = [
      [0, 1], [0, 2], [0, 3],
      [1, 4], [1, 5], [2, 4],
      [2, 6], [3, 5], [3, 6],
      [4, 7], [5, 7], [6, 7],
    ];
    if (proj.projCorners && (!panel.style || panel.style.show_cell !== false)) {
      const scCorners = proj.projCorners.map(toScreen);
      let minZ = Infinity;
      for (const c of scCorners) minZ = Math.min(minZ, c[2]);
      for (const [i, j] of cellEdges) {
        const a = scCorners[i];
        const b = scCorners[j];
        const isBack = Math.min(a[2], b[2]) <= minZ + 0.15;
        ctx.save();
        ctx.strokeStyle = isBack ? tc.guide : tc.ink;
        ctx.lineWidth = isBack ? tc.sw.guide : tc.sw.overlay;
        if (isBack && typeof ctx.setLineDash === "function") ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.moveTo(a[0], a[1]);
        ctx.lineTo(b[0], b[1]);
        ctx.stroke();
        ctx.restore();
      }
    }

    // Depth-sorted painter queue for bonds & atoms (Pillar 5 occlusion)
    const screenAtoms = proj.projAtoms.map(toScreen);
    const items = [];
    if (!panel.style || panel.style.show_bonds !== false) {
      for (const [i, j] of proj.bonds) {
        items.push({
          depth: 0.5 * (screenAtoms[i][2] + screenAtoms[j][2]) - 0.05,
          kind: "bond",
          i,
          j,
        });
      }
    }
    for (let i = 0; i < screenAtoms.length; i += 1) {
      items.push({ depth: screenAtoms[i][2], kind: "atom", i });
    }
    items.sort((a, b) => a.depth - b.depth);

    const avgScale = 0.5 * (sx + sy);
    const is2D = panel.scene_kind === "structure_2d";
    for (const it of items) {
      if (it.kind === "bond") {
        const a = screenAtoms[it.i];
        const b = screenAtoms[it.j];
        ctx.strokeStyle = tc.ink;
        ctx.lineWidth = is2D
          ? tc.sw.primary
          : clamp(avgScale * 0.16, tc.sw.overlay, tc.sw.primary * 2.2);
        ctx.lineCap = "round";
        ctx.beginPath();
        ctx.moveTo(a[0], a[1]);
        ctx.lineTo(b[0], b[1]);
        ctx.stroke();
      } else {
        const sym = proj.symbols[it.i] || "C";
        const st = STANDALONE_ATOM_STYLE[sym] || [0.85, "#60A5FA"];
        const pt = screenAtoms[it.i];
        if (is2D) {
          if (sym !== "C") {
            const fs = clamp(avgScale * 0.52, 9, 15);
            ctx.fillStyle = tc.bg;
            ctx.beginPath();
            ctx.arc(pt[0], pt[1], fs * 0.56, 0, Math.PI * 2);
            ctx.fill();
            ctx.fillStyle = sym === "H" ? tc.ink : ensureWcagColorJS(st[1], tc.bg, 4.5);
            ctx.font = `${fs.toFixed(1)}px '${tc.fontFamily}', sans-serif`;
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(sym, pt[0], pt[1]);
          }
        } else {
          const rad = clamp(st[0] * avgScale * 0.36, 3.2, 22.0);
          ctx.fillStyle = st[1];
          ctx.strokeStyle = tc.ink;
          ctx.lineWidth = tc.sw.primary;
          ctx.beginPath();
          ctx.arc(pt[0], pt[1], rad, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
        }
      }
    }
    ctx.restore();
  }

  function renderStandaloneStructureSVG(panel, metric, tc, safeId) {
    const vp = metric.viewport.inner;
    const proj = metric.proj;
    const midX_A = 0.5 * (proj.minX + proj.maxX);
    const midY_A = 0.5 * (proj.minY + proj.maxY);
    const cx = vp.x + 0.5 * vp.w;
    const cy = vp.y + 0.5 * vp.h;
    const sx = metric.pxPerAngstromX;
    const sy = metric.pxPerAngstromY;
    const toScreen = (pt) => [
      cx + (pt[0] - midX_A) * sx,
      cy - (pt[1] - midY_A) * sy,
      pt[2],
    ];
    const clipId = `xm-comp-struct-clip-${safeId}`;
    const els = [
      `<defs><clipPath id="${clipId}"><rect x="${fmtSvg(vp.x)}" y="${fmtSvg(
        vp.y
      )}" width="${fmtSvg(vp.w)}" height="${fmtSvg(vp.h)}"/></clipPath></defs>`,
      `<g class="xm-structure-viewport" clip-path="url(#${clipId})" data-px-per-angstrom="${fmtSvg(
        metric.pxPerAngstrom
      )}">`,
    ];

    const cellEdges = [
      [0, 1], [0, 2], [0, 3],
      [1, 4], [1, 5], [2, 4],
      [2, 6], [3, 5], [3, 6],
      [4, 7], [5, 7], [6, 7],
    ];
    if (proj.projCorners && (!panel.style || panel.style.show_cell !== false)) {
      const scCorners = proj.projCorners.map(toScreen);
      let minZ = Infinity;
      for (const c of scCorners) minZ = Math.min(minZ, c[2]);
      for (const [i, j] of cellEdges) {
        const a = scCorners[i];
        const b = scCorners[j];
        const isBack = Math.min(a[2], b[2]) <= minZ + 0.15;
        els.push(
          `<line x1="${fmtSvg(a[0])}" y1="${fmtSvg(a[1])}" x2="${fmtSvg(
            b[0]
          )}" y2="${fmtSvg(b[1])}" stroke="${escapeXml(
            isBack ? tc.guide : tc.ink
          )}" stroke-width="${fmtSvg(isBack ? tc.sw.guide : tc.sw.overlay)}"${
            isBack ? ' stroke-dasharray="4 3"' : ""
          }/>`
        );
      }
    }

    const screenAtoms = proj.projAtoms.map(toScreen);
    const items = [];
    if (!panel.style || panel.style.show_bonds !== false) {
      for (const [i, j] of proj.bonds) {
        items.push({
          depth: 0.5 * (screenAtoms[i][2] + screenAtoms[j][2]) - 0.05,
          kind: "bond",
          i,
          j,
        });
      }
    }
    for (let i = 0; i < screenAtoms.length; i += 1) {
      items.push({ depth: screenAtoms[i][2], kind: "atom", i });
    }
    items.sort((a, b) => a.depth - b.depth);

    const avgScale = 0.5 * (sx + sy);
    const is2D = panel.scene_kind === "structure_2d";
    const fontAttr = escapeXml(`'${tc.fontFamily}', 'Comic Neue', sans-serif`);
    for (const it of items) {
      if (it.kind === "bond") {
        const a = screenAtoms[it.i];
        const b = screenAtoms[it.j];
        const lw = is2D
          ? tc.sw.primary
          : clamp(avgScale * 0.16, tc.sw.overlay, tc.sw.primary * 2.2);
        els.push(
          `<line x1="${fmtSvg(a[0])}" y1="${fmtSvg(a[1])}" x2="${fmtSvg(
            b[0]
          )}" y2="${fmtSvg(b[1])}" stroke="${escapeXml(
            tc.ink
          )}" stroke-width="${fmtSvg(lw)}" stroke-linecap="round"/>`
        );
      } else {
        const sym = proj.symbols[it.i] || "C";
        const st = STANDALONE_ATOM_STYLE[sym] || [0.85, "#60A5FA"];
        const pt = screenAtoms[it.i];
        if (is2D) {
          if (sym !== "C") {
            const fs = clamp(avgScale * 0.52, 9, 15);
            const col = sym === "H" ? tc.ink : ensureWcagColorJS(st[1], tc.bg, 4.5);
            els.push(
              `<circle cx="${fmtSvg(pt[0])}" cy="${fmtSvg(
                pt[1]
              )}" r="${fmtSvg(fs * 0.56)}" fill="${escapeXml(tc.bg)}"/>`,
              `<text x="${fmtSvg(pt[0])}" y="${fmtSvg(
                pt[1]
              )}" fill="${escapeXml(col)}" font-family="${fontAttr}" font-size="${fmtSvg(
                fs
              )}" text-anchor="middle" dominant-baseline="central">${escapeXml(
                sym
              )}</text>`
            );
          }
        } else {
          const rad = clamp(st[0] * avgScale * 0.36, 3.2, 22.0);
          els.push(
            `<circle class="xm-atom-sphere" data-symbol="${escapeXml(
              sym
            )}" cx="${fmtSvg(pt[0])}" cy="${fmtSvg(pt[1])}" r="${fmtSvg(
              rad
            )}" fill="${escapeXml(st[1])}" stroke="${escapeXml(
              tc.ink
            )}" stroke-width="${fmtSvg(tc.sw.primary)}"/>`
          );
        }
      }
    }

    els.push("</g>");
    return els.join("\n");
  }

  function layoutScrollCardBox(node, rectPx, tc) {
    const isLandscape = String(node.orientation || "portrait").toLowerCase() === "landscape";
    const rollerT = clamp(Math.min(rectPx.w, rectPx.h) * 0.085, 5, 11);
    const body = isLandscape
      ? {
          x: rectPx.x + rollerT,
          y: rectPx.y + 2,
          w: Math.max(16, rectPx.w - 2 * rollerT),
          h: Math.max(16, rectPx.h - 4),
        }
      : {
          x: rectPx.x + 2,
          y: rectPx.y + rollerT,
          w: Math.max(16, rectPx.w - 4),
          h: Math.max(16, rectPx.h - 2 * rollerT),
        };
    const rollers = isLandscape
      ? [
          { x: rectPx.x, y: rectPx.y, w: rollerT, h: rectPx.h },
          { x: rectPx.x + rectPx.w - rollerT, y: rectPx.y, w: rollerT, h: rectPx.h },
        ]
      : [
          { x: rectPx.x, y: rectPx.y, w: rectPx.w, h: rollerT },
          { x: rectPx.x, y: rectPx.y + rectPx.h - rollerT, w: rectPx.w, h: rollerT },
        ];

    const fontPx = clamp(rectPx.h * 0.085, 8.5, 13.5);
    const titlePx = clamp(fontPx * 1.14, 9.5, 15.0);
    const padX = 8;
    const headerH = node.title ? titlePx + 8 : 6;
    const bulletKind = String(node.bullet || "check").toLowerCase();
    const bulletPrefix = (idx) => {
      if (bulletKind === "none" || !bulletKind) return "";
      if (bulletKind === "number") return `${idx + 1}. `;
      if (bulletKind === "dot") return "\u2022 ";
      return "\u2713 ";
    };

    const rawItems =
      Array.isArray(node.items) && node.items.length > 0
        ? node.items
        : node.text
        ? [node.text]
        : [];
    const wrappedLines = [];
    const maxLineW = Math.max(24, body.w - 2 * padX);
    rawItems.forEach((item, idx) => {
      const pref = bulletPrefix(idx);
      const lines =
        node.auto_wrap === false
          ? [`${pref}${item}`]
          : wrapTextLinesPx(`${pref}${item}`, maxLineW, fontPx);
      for (const ln of lines) wrappedLines.push(ln);
    });

    const lineStep = fontPx * 1.32;
    const maxVisible = Math.max(1, Math.floor((body.h - headerH - 4) / lineStep));
    return {
      body,
      rollers,
      fontPx,
      titlePx,
      headerH,
      padX,
      lineStep,
      lines: wrappedLines.slice(0, maxVisible),
      showRuled: String(node.background_grid || "ruled").toLowerCase() !== "none",
      fill: tc.scrollFill,
      rollerFill: tc.scrollRoller,
      ink: tc.scrollInk,
      ruleColor: tc.scrollRule,
    };
  }

  function computeArrowGeometryPx(node, boardMapper) {
    const p0 = boardMapper.mmToPx(node.start_mm[0], node.start_mm[1]);
    const p1 = boardMapper.mmToPx(node.end_mm[0], node.end_mm[1]);
    const dx = p1[0] - p0[0];
    const dy = p1[1] - p0[1];
    const len = Math.max(1.0, Math.hypot(dx, dy));
    const nx = -dy / len;
    const ny = dx / len;
    const bend = Number(node.curvature || 0) * len * 0.35;
    const ctrl = [0.5 * (p0[0] + p1[0]) + nx * bend, 0.5 * (p0[1] + p1[1]) + ny * bend];
    const mid = [
      0.25 * p0[0] + 0.5 * ctrl[0] + 0.25 * p1[0],
      0.25 * p0[1] + 0.5 * ctrl[1] + 0.25 * p1[1],
    ];
    // End tangent from ctrl -> p1
    const tx = p1[0] - ctrl[0];
    const ty = p1[1] - ctrl[1];
    const tLen = Math.max(1e-6, Math.hypot(tx, ty));
    const ux = tx / tLen;
    const uy = ty / tLen;
    const headLen = clamp(len * 0.22, 6.0, 12.0);
    const headHalfW = headLen * 0.45;
    const wing1 = [
      p1[0] - ux * headLen - uy * headHalfW,
      p1[1] - uy * headLen + ux * headHalfW,
    ];
    const wing2 = [
      p1[0] - ux * headLen + uy * headHalfW,
      p1[1] - uy * headLen - ux * headHalfW,
    ];
    return { p0, p1, ctrl, mid, bend, wing1, wing2, nx, ny };
  }

  function computeColorbarTicks(node) {
    const vmin = Number(node.vmin != null ? node.vmin : 0.0);
    const vmax = Number(node.vmax != null ? node.vmax : 1.0);
    if (Array.isArray(node.ticks) && node.ticks.length >= 2) {
      return node.ticks.map(Number);
    }
    return [vmin, 0.5 * (vmin + vmax), vmax];
  }

  function renderCompositionCanvasJS(canvasOrCtx, sessionOrState, optsInput) {
    if (!canvasOrCtx) {
      throw new Error("renderCompositionCanvasJS requires a <canvas> element or 2D context.");
    }
    const session = coerceSessionForRender(sessionOrState);
    const opts = Object.assign({}, optsInput || {});
    const tc = resolveComposerThemeJS({
      preset: opts.preset || session.preset,
      precise: opts.precise != null ? opts.precise : session.precise_mode,
      fontFamily: opts.fontFamily || session.font_family,
      background: opts.background,
    });
    const rigMod = resolveCharacterRigModule(opts);
    const plotsMod = resolvePlots2DModule(opts);

    let ctx;
    let width = Number(opts.width || 0);
    let height = Number(opts.height || 0);

    if (typeof canvasOrCtx.getContext === "function") {
      const canvas = canvasOrCtx;
      const cssW =
        width > 0
          ? width
          : canvas.clientWidth > 0
          ? canvas.clientWidth
          : canvas.width > 0
          ? canvas.width
          : Math.round(session.width_mm * 3.8);
      const cssH =
        height > 0
          ? height
          : canvas.clientHeight > 0
          ? canvas.clientHeight
          : canvas.height > 0
          ? canvas.height
          : Math.round(session.height_mm * 3.8);
      width = Math.max(64, Math.round(cssW));
      height = Math.max(64, Math.round(cssH));
      const rawDpr =
        opts.dpr != null
          ? Number(opts.dpr)
          : typeof window !== "undefined" && window.devicePixelRatio
          ? Math.min(2.0, Number(window.devicePixelRatio))
          : 1.0;
      // Cap backing Canvas dimensions <= 4096x4096 px for mobile GPU memory safety
      const maxDprW = MAX_CANVAS_BACKING_PX / width;
      const maxDprH = MAX_CANVAS_BACKING_PX / height;
      const effDpr = Math.max(0.5, Math.min(rawDpr, maxDprW, maxDprH));
      if (opts.autoResize !== false) {
        canvas.width = Math.min(MAX_CANVAS_BACKING_PX, Math.round(width * effDpr));
        canvas.height = Math.min(MAX_CANVAS_BACKING_PX, Math.round(height * effDpr));
      }
      ctx = canvas.getContext("2d");
      if (!ctx) throw new Error("Unable to acquire 2D context for composition canvas.");
      if (typeof ctx.setTransform === "function") {
        ctx.setTransform(effDpr, 0, 0, effDpr, 0, 0);
      }
    } else {
      ctx = canvasOrCtx;
      if (width <= 0) {
        width = (ctx.canvas && ctx.canvas.width) || Math.round(session.width_mm * 3.8);
      }
      if (height <= 0) {
        height = (ctx.canvas && ctx.canvas.height) || Math.round(session.height_mm * 3.8);
      }
    }

    const padPx = opts.padPx != null ? Number(opts.padPx) : opts.exportClean ? 0 : 12;
    const mapper = buildBoardViewportMapper(session, width, height, padPx);
    const bPx = mapper.boardPx;
    const fontCss = (px) =>
      `${Math.round(px * 10) / 10}px '${tc.fontFamily}', 'Comic Neue', sans-serif`;
    const visibleNodes = session.getNodes().filter((n) => n.visible);
    const panelMetrics = computeUnifiedAngstromScales(
      visibleNodes,
      mapper,
      session,
      opts
    );
    const charPlacements = resolveCharacterPlacementsAndAntiCollision(
      visibleNodes.filter((n) => n.kind === "character"),
      mapper,
      rigMod,
      tc,
      visibleNodes
    );
    const charMap = new Map(charPlacements.map((cp) => [cp.node.node_id, cp]));

    ctx.save();
    // Outer stage background & millimeter sheet
    ctx.fillStyle = opts.stageBg || (tc.dark ? "#0F131A" : "#E5E7EB");
    ctx.fillRect(0, 0, width, height);
    ctx.fillStyle = tc.figBg;
    ctx.fillRect(bPx.x, bPx.y, bPx.w, bPx.h);

    // Optional board background pattern (grid / dots / blueprint)
    const bgStyle = String(session.background_style || "none").toLowerCase();
    const showEditGrid =
      !opts.exportClean && opts.showInteractiveOverlays !== false && opts.showGrid;
    if (bgStyle !== "none" || showEditGrid) {
      const stepPx = Math.max(8, session.grid_mm * mapper.pxPerMM);
      ctx.save();
      ctx.strokeStyle = tc.guide;
      ctx.fillStyle = tc.guide;
      ctx.globalAlpha = bgStyle === "blueprint" ? 0.22 : 0.16;
      ctx.lineWidth = 0.75;
      for (let gx = bPx.x + stepPx; gx < bPx.x + bPx.w - 1; gx += stepPx) {
        if (bgStyle === "dots" || (showEditGrid && bgStyle === "none")) {
          for (let gy = bPx.y + stepPx; gy < bPx.y + bPx.h - 1; gy += stepPx) {
            ctx.beginPath();
            ctx.arc(gx, gy, 0.9, 0, Math.PI * 2);
            ctx.fill();
          }
        } else {
          ctx.beginPath();
          ctx.moveTo(gx, bPx.y);
          ctx.lineTo(gx, bPx.y + bPx.h);
          ctx.stroke();
        }
      }
      if (bgStyle === "grid" || bgStyle === "ruled" || bgStyle === "blueprint") {
        for (let gy = bPx.y + stepPx; gy < bPx.y + bPx.h - 1; gy += stepPx) {
          ctx.beginPath();
          ctx.moveTo(bPx.x, gy);
          ctx.lineTo(bPx.x + bPx.w, gy);
          ctx.stroke();
        }
      }
      ctx.restore();
    }

    // Board title & subtitle
    if (session.title) {
      const tFs = clamp(mapper.pxPerMM * 4.4, 12, 22);
      ctx.fillStyle = tc.ink;
      ctx.font = fontCss(tFs);
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText(session.title, bPx.x + 0.5 * bPx.w, bPx.y + 4);
      if (session.subtitle) {
        const sFs = clamp(tFs * 0.65, 9, 14);
        ctx.fillStyle = tc.guide;
        ctx.font = fontCss(sFs);
        ctx.fillText(session.subtitle, bPx.x + 0.5 * bPx.w, bPx.y + 6 + tFs);
      }
    }

    // Render scene-graph nodes in strict z_index order
    for (let idx = 0; idx < visibleNodes.length; idx += 1) {
      const node = visibleNodes[idx];
      const rPx = mapper.rectToPx(node);

      ctx.save();
      if (
        Math.abs(node.rotation_deg) > 1e-3 &&
        node.kind !== "character"
      ) {
        const rcx = rPx.x + 0.5 * rPx.w;
        const rcy = rPx.y + 0.5 * rPx.h;
        ctx.translate(rcx, rcy);
        ctx.rotate(node.rotation_deg * DEG2RAD);
        ctx.translate(-rcx, -rcy);
      }

      if (node.kind === "scientific_panel") {
        if (node.framed) {
          ctx.fillStyle = tc.bg;
          ctx.fillRect(rPx.x, rPx.y, rPx.w, rPx.h);
        }

        // Lab / computational backdrop (sw.guide, muted)
        if (node.backdrop && node.backdrop !== "clean") {
          const bd = buildSceneBackdropPrimitives(node.backdrop, rPx, tc);
          ctx.save();
          ctx.strokeStyle = tc.guide;
          ctx.fillStyle = tc.guide;
          ctx.lineWidth = tc.sw.guide;
          ctx.globalAlpha = 0.46;
          for (const rc of bd.rects) {
            drawRoundedRectCanvas(ctx, rc.x, rc.y, rc.w, rc.h, rc.r || 2);
            ctx.stroke();
          }
          for (const ln of bd.lines) {
            if (typeof ctx.setLineDash === "function") {
              ctx.setLineDash(ln.dashed ? [3.5, 3] : []);
            }
            ctx.beginPath();
            ctx.moveTo(ln.x1, ln.y1);
            ctx.lineTo(ln.x2, ln.y2);
            ctx.stroke();
          }
          if (typeof ctx.setLineDash === "function") ctx.setLineDash([]);
          for (const cc of bd.circles) {
            ctx.beginPath();
            ctx.arc(cc.cx, cc.cy, cc.r, 0, Math.PI * 2);
            ctx.fill();
          }
          ctx.restore();
        }

        // Live panel content
        if (node.scene_kind === "plot_2d" && plotsMod) {
          const ds = resolvePanelDataset(node, opts);
          const vp = computePanelInnerViewportPx(node, mapper).inner;
          const virtW = Math.max(380, Math.round(vp.w));
          const virtH = Math.max(
            250,
            Math.round(virtW * (vp.h / Math.max(1, vp.w)))
          );
          ctx.save();
          ctx.beginPath();
          ctx.rect(vp.x, vp.y, vp.w, vp.h);
          ctx.clip();
          ctx.translate(vp.x, vp.y);
          ctx.scale(vp.w / virtW, vp.h / virtH);
          plotsMod.renderPlot2DCanvasJS(
            ctx,
            Object.assign({}, ds, {
              title: "",
              params: Object.assign({}, ds.params || {}, node.plot_params || {}),
            }),
            {
              width: virtW,
              height: virtH,
              title: "",
              preset: tc.presetName,
              precise: tc.precise,
              fontFamily: tc.fontFamily,
              showLegend: node.show_legend !== false,
            }
          );
          ctx.restore();
        } else if (
          node.scene_kind === "structure_3d" ||
          node.scene_kind === "structure_2d"
        ) {
          const metric = panelMetrics[node.node_id];
          if (typeof opts.renderStructurePanelCanvas === "function") {
            const vp = metric
              ? metric.viewport.inner
              : computePanelInnerViewportPx(node, mapper).inner;
            opts.renderStructurePanelCanvas(ctx, node, vp, {
              pxPerAngstrom: metric ? metric.pxPerAngstrom : null,
              preservePhysicalScale: node.preserve_physical_scale,
              unifiedScaleGroup: metric ? metric.unifiedScaleGroup : null,
              theme: tc,
            });
          } else if (metric) {
            renderStandaloneStructureCanvas(ctx, node, metric, tc);
          }
        }

        // Panel frame border (sw.frame)
        if (node.framed) {
          const framePts = sketchRectPointsPx(
            rPx.x,
            rPx.y,
            rPx.w,
            rPx.h,
            tc.wiggle,
            tc.sketchLength,
            idx + 11
          );
          ctx.strokeStyle = tc.ink;
          ctx.lineWidth = tc.sw.frame;
          ctx.lineJoin = "round";
          ctx.beginPath();
          ctx.moveTo(framePts[0][0], framePts[0][1]);
          for (let k = 1; k < framePts.length; k += 1) {
            ctx.lineTo(framePts[k][0], framePts[k][1]);
          }
          ctx.closePath();
          ctx.stroke();
        }

        // Narration top strip
        if (node.narration) {
          const nh = clamp(rPx.h * 0.13, 14, 22);
          const barFill = tc.dark
            ? blendColorsJS(tc.bg, tc.ink, 0.14)
            : blendColorsJS(tc.surface, "#F0E442", 0.16);
          ctx.fillStyle = barFill;
          ctx.strokeStyle = tc.ink;
          ctx.lineWidth = tc.sw.overlay;
          drawRoundedRectCanvas(ctx, rPx.x + 3, rPx.y + 3, rPx.w - 6, nh, 3);
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = ensureWcagColorJS(tc.ink, barFill, 4.5);
          ctx.font = fontCss(clamp(nh * 0.62, 8.5, 12));
          ctx.textAlign = "left";
          ctx.textBaseline = "middle";
          ctx.fillText(node.narration, rPx.x + 8, rPx.y + 3 + 0.5 * nh);
        }

        // Panel title & bottom caption
        if (node.title) {
          const tY = rPx.y + (node.narration ? 24 : 9);
          ctx.fillStyle = tc.ink;
          ctx.font = fontCss(clamp(mapper.pxPerMM * 3.1, 9.5, 14));
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(node.title, rPx.x + 0.5 * rPx.w, tY);
        }
        if (node.caption) {
          ctx.fillStyle = tc.ink;
          ctx.font = fontCss(clamp(mapper.pxPerMM * 2.5, 8.5, 11.5));
          ctx.textAlign = "center";
          ctx.textBaseline = "bottom";
          ctx.fillText(node.caption, rPx.x + 0.5 * rPx.w, rPx.y + rPx.h - 3);
        }

        // Un-sketched (a)/(b)/1. figure corner badge
        if (node.panel_label) {
          const lblFs = clamp(mapper.pxPerMM * 2.9, 9.5, 13.5);
          const bw = Math.max(16, estimateTextWidthPx(node.panel_label, lblFs) + 8);
          const bh = lblFs + 5;
          const bx = rPx.x + 4;
          const by = rPx.y + (node.narration ? 22 : 4);
          ctx.fillStyle = tc.surface;
          ctx.strokeStyle = tc.ink;
          ctx.lineWidth = tc.sw.guide;
          drawRoundedRectCanvas(ctx, bx, by, bw, bh, 3.5);
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = ensureWcagColorJS(tc.ink, tc.surface, 4.5);
          ctx.font = fontCss(lblFs);
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(node.panel_label, bx + 0.5 * bw, by + 0.5 * bh);
        }
      } else if (node.kind === "character") {
        const cp = charMap.get(node.node_id);
        if (cp && rigMod) {
          rigMod.renderCharacterCanvasJS(
            ctx,
            cp.rig,
            {
              x: cp.anchorX,
              y: cp.anchorY,
              heightPx: cp.heightPx,
              rotationDeg: cp.rotationDeg,
              speech: cp.callout,
            },
            {
              preset: tc.presetName,
              precise: tc.precise,
              fontFamily: tc.fontFamily,
              background: tc.figBg,
              axesFacecolor: tc.bg,
            }
          );
        }
      } else if (node.kind === "annotation") {
        if (node.subkind === "scroll_card") {
          const sc = layoutScrollCardBox(node, rPx, tc);
          ctx.fillStyle = sc.fill;
          ctx.strokeStyle = tc.ink;
          ctx.lineWidth = tc.sw.overlay;
          drawRoundedRectCanvas(ctx, sc.body.x, sc.body.y, sc.body.w, sc.body.h, 3);
          ctx.fill();
          ctx.stroke();

          if (sc.showRuled) {
            ctx.save();
            ctx.strokeStyle = sc.ruleColor;
            ctx.globalAlpha = 0.35;
            ctx.lineWidth = tc.sw.guide;
            for (
              let ly = sc.body.y + sc.headerH + sc.lineStep;
              ly < sc.body.y + sc.body.h - 3;
              ly += sc.lineStep
            ) {
              ctx.beginPath();
              ctx.moveTo(sc.body.x + 5, ly);
              ctx.lineTo(sc.body.x + sc.body.w - 5, ly);
              ctx.stroke();
            }
            ctx.restore();
          }

          for (const rl of sc.rollers) {
            ctx.fillStyle = sc.rollerFill;
            ctx.strokeStyle = tc.ink;
            ctx.lineWidth = tc.sw.overlay;
            drawRoundedRectCanvas(ctx, rl.x, rl.y, rl.w, rl.h, 3.5);
            ctx.fill();
            ctx.stroke();
          }

          if (node.title) {
            ctx.fillStyle = sc.ink;
            ctx.font = fontCss(sc.titlePx);
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(
              node.title,
              sc.body.x + 0.5 * sc.body.w,
              sc.body.y + 0.5 * sc.headerH
            );
          }

          ctx.fillStyle = sc.ink;
          ctx.font = fontCss(sc.fontPx);
          ctx.textAlign = "left";
          ctx.textBaseline = "alphabetic";
          sc.lines.forEach((ln, lIdx) => {
            const baseY = sc.body.y + sc.headerH + (lIdx + 0.84) * sc.lineStep;
            ctx.fillText(ln, sc.body.x + sc.padX, baseY);
          });
        } else if (node.subkind === "equation") {
          const fs = clamp(node.font_size_pt * (mapper.pxPerMM / 2.8), 10, 24);
          const eqLayout = layoutMathEquationJS(
            node.latex || node.text,
            fs,
            rPx.x + 0.5 * rPx.w,
            rPx.y + 0.5 * rPx.h
          );
          if (node.boxed || node.halo) {
            ctx.fillStyle = tc.bg;
            ctx.globalAlpha = node.boxed ? 0.96 : 0.88;
            drawRoundedRectCanvas(ctx, rPx.x, rPx.y, rPx.w, rPx.h, 4.5);
            ctx.fill();
            ctx.globalAlpha = 1.0;
            if (node.boxed) {
              ctx.strokeStyle = tc.ink;
              ctx.lineWidth = tc.sw.overlay;
              ctx.stroke();
            }
          }
          ctx.fillStyle = tc.ink;
          ctx.strokeStyle = tc.ink;
          ctx.textAlign = "left";
          ctx.textBaseline = "alphabetic";
          for (const ln of eqLayout.lines) {
            ctx.lineWidth = ln.lw;
            ctx.beginPath();
            ctx.moveTo(ln.x1, ln.y1);
            ctx.lineTo(ln.x2, ln.y2);
            ctx.stroke();
          }
          for (const pl of eqLayout.polylines) {
            ctx.lineWidth = pl.lw;
            ctx.beginPath();
            ctx.moveTo(pl.points[0][0], pl.points[0][1]);
            for (let k = 1; k < pl.points.length; k += 1) {
              ctx.lineTo(pl.points[k][0], pl.points[k][1]);
            }
            ctx.stroke();
          }
          for (const tk of eqLayout.texts) {
            ctx.font = fontCss(tk.fontPx);
            ctx.fillText(tk.text, tk.x, tk.y);
          }
        } else if (node.subkind === "arrow" || node.subkind === "callout") {
          const ag = computeArrowGeometryPx(node, mapper);
          ctx.save();
          ctx.strokeStyle = tc.ink;
          ctx.fillStyle = tc.ink;
          ctx.lineWidth = tc.sw.leader;
          ctx.lineCap = "round";
          if (node.dashed && typeof ctx.setLineDash === "function") {
            ctx.setLineDash([4.5, 3.5]);
          }
          ctx.beginPath();
          ctx.moveTo(ag.p0[0], ag.p0[1]);
          if (Math.abs(ag.bend) > 0.5) {
            ctx.quadraticCurveTo(ag.ctrl[0], ag.ctrl[1], ag.p1[0], ag.p1[1]);
          } else {
            ctx.lineTo(ag.p1[0], ag.p1[1]);
          }
          ctx.stroke();
          if (typeof ctx.setLineDash === "function") ctx.setLineDash([]);
          ctx.beginPath();
          ctx.moveTo(ag.p1[0], ag.p1[1]);
          ctx.lineTo(ag.wing1[0], ag.wing1[1]);
          ctx.lineTo(ag.wing2[0], ag.wing2[1]);
          ctx.closePath();
          ctx.fill();

          const lbl = node.label || node.text;
          if (lbl) {
            const lFs = clamp(mapper.pxPerMM * 2.7, 9, 13);
            const lw = estimateTextWidthPx(lbl, lFs) + 8;
            const lh = lFs + 4;
            const lx = ag.mid[0] - 0.5 * lw;
            const ly = ag.mid[1] - lh - 3;
            ctx.fillStyle = tc.figBg;
            ctx.globalAlpha = 0.92;
            drawRoundedRectCanvas(ctx, lx, ly, lw, lh, 3);
            ctx.fill();
            ctx.globalAlpha = 1.0;
            ctx.fillStyle = tc.ink;
            ctx.font = fontCss(lFs);
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(lbl, ag.mid[0], ly + 0.5 * lh);
          }
          ctx.restore();
        } else if (node.subkind === "colorbar") {
          const isVert = String(node.orientation || "").toLowerCase() === "vertical";
          const barRect = isVert
            ? { x: rPx.x + 4, y: rPx.y + 8, w: Math.min(18, rPx.w * 0.36), h: Math.max(16, rPx.h - 24) }
            : { x: rPx.x + 8, y: rPx.y + 4, w: Math.max(16, rPx.w - 16), h: Math.min(16, rPx.h * 0.38) };
          const steps = 32;
          for (let s = 0; s < steps; s += 1) {
            const t = s / (steps - 1);
            ctx.fillStyle = sampleColormapHex(node.colormap, isVert ? 1.0 - t : t);
            if (isVert) {
              ctx.fillRect(
                barRect.x,
                barRect.y + (barRect.h * s) / steps,
                barRect.w,
                barRect.h / steps + 0.8
              );
            } else {
              ctx.fillRect(
                barRect.x + (barRect.w * s) / steps,
                barRect.y,
                barRect.w / steps + 0.8,
                barRect.h
              );
            }
          }
          ctx.strokeStyle = tc.ink;
          ctx.lineWidth = tc.sw.frame;
          ctx.strokeRect(barRect.x, barRect.y, barRect.w, barRect.h);

          const ticks = computeColorbarTicks(node);
          const span = Math.max(1e-9, node.vmax - node.vmin);
          const tFs = clamp(mapper.pxPerMM * 2.4, 8, 11);
          ctx.fillStyle = tc.ink;
          ctx.strokeStyle = tc.ink;
          ctx.lineWidth = tc.sw.guide;
          ctx.font = fontCss(tFs);
          for (const tv of ticks) {
            const u = clamp((tv - node.vmin) / span, 0, 1);
            if (isVert) {
              const ty = barRect.y + (1 - u) * barRect.h;
              ctx.beginPath();
              ctx.moveTo(barRect.x + barRect.w, ty);
              ctx.lineTo(barRect.x + barRect.w + 4, ty);
              ctx.stroke();
              ctx.textAlign = "left";
              ctx.textBaseline = "middle";
              ctx.fillText(String(round2(tv)), barRect.x + barRect.w + 6, ty);
            } else {
              const tx = barRect.x + u * barRect.w;
              ctx.beginPath();
              ctx.moveTo(tx, barRect.y + barRect.h);
              ctx.lineTo(tx, barRect.y + barRect.h + 4);
              ctx.stroke();
              ctx.textAlign = "center";
              ctx.textBaseline = "top";
              ctx.fillText(String(round2(tv)), tx, barRect.y + barRect.h + 5);
            }
          }
          const cbLabel = [node.label || node.title, node.units ? `(${node.units})` : ""]
            .filter(Boolean)
            .join(" ");
          if (cbLabel) {
            ctx.textAlign = "center";
            ctx.textBaseline = "bottom";
            ctx.fillText(cbLabel, rPx.x + 0.5 * rPx.w, rPx.y + rPx.h - 1);
          }
        } else if (node.subkind === "icon_prop") {
          if (node.backdrop_kind) {
            const bd = buildSceneBackdropPrimitives(node.backdrop_kind, rPx, tc);
            ctx.strokeStyle = tc.guide;
            ctx.lineWidth = tc.sw.guide;
            for (const rc of bd.rects) {
              drawRoundedRectCanvas(ctx, rc.x, rc.y, rc.w, rc.h, rc.r || 2);
              ctx.stroke();
            }
            for (const ln of bd.lines) {
              ctx.beginPath();
              ctx.moveTo(ln.x1, ln.y1);
              ctx.lineTo(ln.x2, ln.y2);
              ctx.stroke();
            }
          } else if (rigMod && node.icon_name) {
            try {
              rigMod.renderIconCanvasJS(
                ctx,
                node.icon_name,
                {
                  x: rPx.x + 0.5 * rPx.w,
                  y: rPx.y + 0.5 * rPx.h,
                  sizePx: Math.min(rPx.w, rPx.h) * 0.88,
                },
                {
                  preset: tc.presetName,
                  precise: tc.precise,
                  fontFamily: tc.fontFamily,
                  background: tc.figBg,
                }
              );
            } catch (_err) {
              // Ignore unknown icon name gracefully
            }
          }
        } else if (node.subkind === "legend") {
          ctx.fillStyle = tc.bg;
          ctx.strokeStyle = tc.ink;
          ctx.lineWidth = tc.sw.guide;
          drawRoundedRectCanvas(ctx, rPx.x, rPx.y, rPx.w, rPx.h, 4);
          ctx.fill();
          ctx.stroke();
          const entries =
            node.entries.length > 0
              ? node.entries
              : [{ label: node.text || "Series 1", color: tc.accent }];
          const lFs = clamp(mapper.pxPerMM * 2.5, 8.5, 12);
          const rowH = lFs * 1.35;
          entries.forEach((ent, eIdx) => {
            const ry = rPx.y + 8 + (eIdx + 0.5) * rowH;
            ctx.strokeStyle = ensureWcagColorJS(ent.color || tc.accent, tc.bg, 3.0);
            ctx.lineWidth = tc.sw.primary;
            ctx.beginPath();
            ctx.moveTo(rPx.x + 6, ry);
            ctx.lineTo(rPx.x + 20, ry);
            ctx.stroke();
            ctx.fillStyle = tc.ink;
            ctx.font = fontCss(lFs);
            ctx.textAlign = "left";
            ctx.textBaseline = "middle";
            ctx.fillText(String(ent.label || ""), rPx.x + 25, ry);
          });
        } else {
          // subkind === "text" (with optional halo or badge)
          const tFs = clamp(node.font_size_pt * (mapper.pxPerMM / 2.8), 9, 24);
          const lines = wrapTextLinesPx(node.text || node.name, rPx.w - 6, tFs);
          if (node.badge) {
            const bFill = node.badge_color || "#F0E442";
            ctx.fillStyle = bFill;
            ctx.strokeStyle = tc.ink;
            ctx.lineWidth = tc.sw.overlay;
            drawRoundedRectCanvas(ctx, rPx.x, rPx.y, rPx.w, rPx.h, 5);
            ctx.fill();
            ctx.stroke();
            ctx.fillStyle = bestContrastTextJS(bFill);
          } else {
            if (node.halo) {
              ctx.fillStyle = tc.figBg;
              ctx.globalAlpha = 0.88;
              drawRoundedRectCanvas(ctx, rPx.x, rPx.y, rPx.w, rPx.h, 3);
              ctx.fill();
              ctx.globalAlpha = 1.0;
            }
            ctx.fillStyle = tc.ink;
          }
          ctx.font = fontCss(tFs);
          ctx.textAlign =
            node.align === "left" ? "left" : node.align === "right" ? "right" : "center";
          ctx.textBaseline = "middle";
          const tx =
            node.align === "left"
              ? rPx.x + 4
              : node.align === "right"
              ? rPx.x + rPx.w - 4
              : rPx.x + 0.5 * rPx.w;
          const step = tFs * 1.25;
          const startY = rPx.y + 0.5 * rPx.h - 0.5 * (lines.length - 1) * step;
          lines.forEach((ln, lIdx) => {
            ctx.fillText(ln, tx, startY + lIdx * step);
          });
        }
      } else if (node.kind === "raster_import") {
        ctx.fillStyle = tc.surface;
        ctx.strokeStyle = tc.guide;
        ctx.lineWidth = tc.sw.overlay;
        drawRoundedRectCanvas(ctx, rPx.x, rPx.y, rPx.w, rPx.h, 3);
        ctx.fill();
        ctx.stroke();

        const imgObj =
          opts.imageCache &&
          (opts.imageCache[node.asset_id] || opts.imageCache[node.data_uri]);
        if (imgObj && typeof ctx.drawImage === "function") {
          try {
            ctx.drawImage(imgObj, rPx.x, rPx.y, rPx.w, rPx.h);
          } catch (_err) {
            // Fallback badge below
          }
        }
        const bFs = clamp(mapper.pxPerMM * 2.3, 8, 11);
        ctx.fillStyle = tc.bg;
        ctx.globalAlpha = 0.88;
        ctx.fillRect(rPx.x + 3, rPx.y + 3, Math.min(rPx.w - 6, 152), bFs + 6);
        ctx.globalAlpha = 1.0;
        ctx.fillStyle = tc.ink;
        ctx.font = fontCss(bFs);
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText(
          "[Imported Raster \u2014 Locked Aspect]",
          rPx.x + 6,
          rPx.y + 6 + 0.5 * bFs
        );
      }
      ctx.restore();
    }

    // Interactive WYSIWYG selection handles, smart alignment guides & marquee
    // (Drawn ONLY on interactive Canvas preview; strictly omitted on exportClean!)
    const drawOverlays =
      !opts.exportClean && opts.showInteractiveOverlays !== false;
    if (drawOverlays) {
      // Active smart alignment snap lines
      const guides = opts.smartGuides || session.active_guides || [];
      if (guides.length > 0) {
        ctx.save();
        ctx.strokeStyle = "#D55E00";
        ctx.lineWidth = 1.25;
        if (typeof ctx.setLineDash === "function") ctx.setLineDash([4, 3]);
        for (const g of guides) {
          ctx.beginPath();
          if (g.axis === "x") {
            const [gx, y0] = mapper.mmToPx(g.pos_mm, g.from_mm != null ? g.from_mm : 0);
            const [, y1] = mapper.mmToPx(
              g.pos_mm,
              g.to_mm != null ? g.to_mm : session.height_mm
            );
            ctx.moveTo(gx, y0);
            ctx.lineTo(gx, y1);
          } else {
            const [x0, gy] = mapper.mmToPx(g.from_mm != null ? g.from_mm : 0, g.pos_mm);
            const [x1] = mapper.mmToPx(
              g.to_mm != null ? g.to_mm : session.width_mm,
              g.pos_mm
            );
            ctx.moveTo(x0, gy);
            ctx.lineTo(x1, gy);
          }
          ctx.stroke();
        }
        ctx.restore();
      }

      // Selection bounding boxes & 8 resize handles
      const selectedNodes = session.getSelectedNodes().filter((n) => n.visible);
      if (selectedNodes.length > 0) {
        ctx.save();
        const selColor = tc.dark ? "#56B4E9" : "#0072B2";
        for (const sn of selectedNodes) {
          const sr = mapper.rectToPx(sn);
          ctx.strokeStyle = sn.locked ? "#E69F00" : selColor;
          ctx.lineWidth = 1.5;
          if (typeof ctx.setLineDash === "function") {
            ctx.setLineDash(sn.group_id ? [5, 3] : []);
          }
          ctx.strokeRect(sr.x, sr.y, sr.w, sr.h);
        }
        if (typeof ctx.setLineDash === "function") ctx.setLineDash([]);

        const unlockedSel = selectedNodes.filter((n) => !n.locked);
        if (unlockedSel.length > 0) {
          const hBounds =
            unlockedSel.length === 1
              ? unlockedSel[0]
              : computeUnionBoundsMM(unlockedSel);
          const handlesMM = getHandlePositionsMM(hBounds);
          const hSize = 7;
          for (const hKey of RESIZE_HANDLES) {
            const [hx, hy] = mapper.mmToPx(handlesMM[hKey][0], handlesMM[hKey][1]);
            ctx.fillStyle = "#FFFFFF";
            ctx.strokeStyle = selColor;
            ctx.lineWidth = 1.5;
            ctx.fillRect(hx - 0.5 * hSize, hy - 0.5 * hSize, hSize, hSize);
            ctx.strokeRect(hx - 0.5 * hSize, hy - 0.5 * hSize, hSize, hSize);
          }
        }
        ctx.restore();
      }

      // Marquee rubber-band box
      if (opts.marqueeRectMM) {
        const mr = mapper.rectToPx(opts.marqueeRectMM);
        ctx.save();
        ctx.fillStyle = "rgba(0, 114, 178, 0.12)";
        ctx.strokeStyle = "#0072B2";
        ctx.lineWidth = 1.2;
        if (typeof ctx.setLineDash === "function") ctx.setLineDash([4, 3]);
        ctx.fillRect(mr.x, mr.y, mr.w, mr.h);
        ctx.strokeRect(mr.x, mr.y, mr.w, mr.h);
        ctx.restore();
      }
    }

    ctx.restore();

    return {
      width,
      height,
      width_mm: session.width_mm,
      height_mm: session.height_mm,
      pxPerMM: mapper.pxPerMM,
      boardPx: mapper.boardPx,
      mmToPx: mapper.mmToPx,
      pxToMM: mapper.pxToMM,
      theme: tc,
      panelMetrics,
      overlayDrawn: drawOverlays,
    };
  }

  function sanitizeSubSvgForEmbed(rawSvg, safeId) {
    let inner = String(rawSvg || "").trim();
    if (!inner) return "";
    // Remove nested base64 @font-face style block so top-level SVG holds single font copy
    inner = inner.replace(
      /@font-face\s*\{[^}]*\}/g,
      ""
    );
    // Namespace internal clipPath IDs so multiple 2D plots never collide in one SVG
    inner = inner
      .replace(/id="xm-plot2d-clip-(\d+)"/g, `id="xm-plot2d-${safeId}-clip-$1"`)
      .replace(
        /url\(#xm-plot2d-clip-(\d+)\)/g,
        `url(#xm-plot2d-${safeId}-clip-$1)`
      );
    // Strip outer <svg ...> and </svg> tags so we can wrap cleanly in positioned <svg>
    inner = inner.replace(/^<svg[^>]*>/i, "").replace(/<\/svg>\s*$/i, "");
    return inner;
  }

  function exportCompositionSVGJS(sessionOrState, optsInput) {
    const session = coerceSessionForRender(sessionOrState);
    const opts = Object.assign({}, optsInput || {});
    const tc = resolveComposerThemeJS({
      preset: opts.preset || session.preset,
      precise: opts.precise != null ? opts.precise : session.precise_mode,
      fontFamily: opts.fontFamily || session.font_family,
      background: opts.background,
    });
    const rigMod = resolveCharacterRigModule(opts);
    const plotsMod = resolvePlots2DModule(opts);

    const pxPerMM = Number(opts.pxPerMM || 3.7795275591); // 96 DPI: 1 mm = 3.7795 px
    const W = Math.max(64, Math.round(Number(opts.width || session.width_mm * pxPerMM)));
    const H = Math.max(64, Math.round(Number(opts.height || session.height_mm * pxPerMM)));
    const mapper = buildBoardViewportMapper(session, W, H, 0);
    const bPx = mapper.boardPx;
    const fontAttr = escapeXml(`'${tc.fontFamily}', 'Comic Neue', 'DejaVu Sans', sans-serif`);

    const fontCssBlocks = [];
    if (opts.fontCss) {
      fontCssBlocks.push(String(opts.fontCss));
    } else if (root && root.XM_FONT_CSS) {
      fontCssBlocks.push(String(root.XM_FONT_CSS));
    } else if (
      typeof document !== "undefined" &&
      typeof document.querySelectorAll === "function"
    ) {
      for (const stEl of Array.from(document.querySelectorAll("style"))) {
        const matches = String(stEl.textContent || "").match(
          /@font-face\s*\{[^}]*\}/g
        );
        if (matches) fontCssBlocks.push(...matches);
      }
    }
    if (fontCssBlocks.length === 0) {
      const nodeFont = _loadNodePatrickHandFontCss();
      if (nodeFont) fontCssBlocks.push(nodeFont);
    }
    const styleCss = [
      ...fontCssBlocks,
      `svg { font-family: '${tc.fontFamily}', 'Comic Neue', sans-serif; }`,
    ].join("\n");

    const visibleNodes = session.getNodes().filter((n) => n.visible);
    const panelMetrics = computeUnifiedAngstromScales(
      visibleNodes,
      mapper,
      session,
      opts
    );
    const charPlacements = resolveCharacterPlacementsAndAntiCollision(
      visibleNodes.filter((n) => n.kind === "character"),
      mapper,
      rigMod,
      tc,
      visibleNodes
    );
    const charMap = new Map(charPlacements.map((cp) => [cp.node.node_id, cp]));

    const ariaLabel =
      session.title ||
      `xkcd-matchem ${session.template} composition (${session.width_mm}x${session.height_mm} mm)`;

    const els = [
      `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="${escapeXml(
        ariaLabel
      )}" data-template="${escapeXml(session.template)}" data-preset="${escapeXml(
        tc.presetName
      )}" data-width-mm="${fmtSvg(session.width_mm)}" data-height-mm="${fmtSvg(
        session.height_mm
      )}">`,
      `  <defs>`,
      `    <style type="text/css"><![CDATA[\n${styleCss}\n    ]]></style>`,
      `  </defs>`,
    ];

    if (!opts.transparent) {
      els.push(
        `  <rect class="xm-board-bg" x="${fmtSvg(bPx.x)}" y="${fmtSvg(
          bPx.y
        )}" width="${fmtSvg(bPx.w)}" height="${fmtSvg(bPx.h)}" fill="${escapeXml(
          tc.figBg
        )}"/>`
      );
    }

    const bgStyle = String(session.background_style || "none").toLowerCase();
    if (bgStyle !== "none") {
      const stepPx = Math.max(8, session.grid_mm * mapper.pxPerMM);
      const op = bgStyle === "blueprint" ? "0.22" : "0.16";
      els.push(`  <g class="xm-board-pattern" opacity="${op}">`);
      for (let gx = bPx.x + stepPx; gx < bPx.x + bPx.w - 1; gx += stepPx) {
        if (bgStyle === "dots") {
          for (let gy = bPx.y + stepPx; gy < bPx.y + bPx.h - 1; gy += stepPx) {
            els.push(
              `    <circle cx="${fmtSvg(gx)}" cy="${fmtSvg(
                gy
              )}" r="0.9" fill="${escapeXml(tc.guide)}"/>`
            );
          }
        } else {
          els.push(
            `    <line x1="${fmtSvg(gx)}" y1="${fmtSvg(bPx.y)}" x2="${fmtSvg(
              gx
            )}" y2="${fmtSvg(bPx.y + bPx.h)}" stroke="${escapeXml(
              tc.guide
            )}" stroke-width="0.75"/>`
          );
        }
      }
      if (bgStyle === "grid" || bgStyle === "ruled" || bgStyle === "blueprint") {
        for (let gy = bPx.y + stepPx; gy < bPx.y + bPx.h - 1; gy += stepPx) {
          els.push(
            `    <line x1="${fmtSvg(bPx.x)}" y1="${fmtSvg(gy)}" x2="${fmtSvg(
              bPx.x + bPx.w
            )}" y2="${fmtSvg(gy)}" stroke="${escapeXml(
              tc.guide
            )}" stroke-width="0.75"/>`
          );
        }
      }
      els.push(`  </g>`);
    }

    if (session.title) {
      const tFs = clamp(mapper.pxPerMM * 4.4, 12, 22);
      els.push(
        `  <text class="xm-board-title" x="${fmtSvg(
          bPx.x + 0.5 * bPx.w
        )}" y="${fmtSvg(bPx.y + 4 + 0.5 * tFs)}" fill="${escapeXml(
          tc.ink
        )}" font-family="${fontAttr}" font-size="${fmtSvg(
          tFs
        )}" text-anchor="middle" dominant-baseline="central">${escapeXml(
          session.title
        )}</text>`
      );
      if (session.subtitle) {
        const sFs = clamp(tFs * 0.65, 9, 14);
        els.push(
          `  <text class="xm-board-subtitle" x="${fmtSvg(
            bPx.x + 0.5 * bPx.w
          )}" y="${fmtSvg(bPx.y + 7 + tFs + 0.5 * sFs)}" fill="${escapeXml(
            tc.guide
          )}" font-family="${fontAttr}" font-size="${fmtSvg(
            sFs
          )}" text-anchor="middle" dominant-baseline="central">${escapeXml(
            session.subtitle
          )}</text>`
        );
      }
    }

    for (let idx = 0; idx < visibleNodes.length; idx += 1) {
      const node = visibleNodes[idx];
      const rPx = mapper.rectToPx(node);
      const safeId = node.node_id.replace(/[^A-Za-z0-9_-]/g, "_");
      const tfAttr =
        Math.abs(node.rotation_deg) > 1e-3 && node.kind !== "character"
          ? ` transform="rotate(${fmtSvg(node.rotation_deg)} ${fmtSvg(
              rPx.x + 0.5 * rPx.w
            )} ${fmtSvg(rPx.y + 0.5 * rPx.h)})"`
          : "";

      els.push(
        `  <g class="xm-composer-node" data-node-id="${escapeXml(
          node.node_id
        )}" data-kind="${escapeXml(node.kind)}"${tfAttr}>`
      );

      if (node.kind === "scientific_panel") {
        if (node.framed) {
          els.push(
            `    <rect class="xm-panel-bg" x="${fmtSvg(rPx.x)}" y="${fmtSvg(
              rPx.y
            )}" width="${fmtSvg(rPx.w)}" height="${fmtSvg(
              rPx.h
            )}" fill="${escapeXml(tc.bg)}"/>`
          );
        }

        if (node.backdrop && node.backdrop !== "clean") {
          const bd = buildSceneBackdropPrimitives(node.backdrop, rPx, tc);
          els.push(
            `    <g class="xm-scene-backdrop" data-backdrop="${escapeXml(
              node.backdrop
            )}" opacity="0.46">`
          );
          for (const rc of bd.rects) {
            els.push(
              `      <rect x="${fmtSvg(rc.x)}" y="${fmtSvg(
                rc.y
              )}" width="${fmtSvg(rc.w)}" height="${fmtSvg(
                rc.h
              )}" rx="${fmtSvg(rc.r || 2)}" fill="none" stroke="${escapeXml(
                tc.guide
              )}" stroke-width="${fmtSvg(tc.sw.guide)}"/>`
            );
          }
          for (const ln of bd.lines) {
            els.push(
              `      <line x1="${fmtSvg(ln.x1)}" y1="${fmtSvg(
                ln.y1
              )}" x2="${fmtSvg(ln.x2)}" y2="${fmtSvg(
                ln.y2
              )}" stroke="${escapeXml(tc.guide)}" stroke-width="${fmtSvg(
                tc.sw.guide
              )}"${ln.dashed ? ' stroke-dasharray="3.5 3"' : ""}/>`
            );
          }
          for (const cc of bd.circles) {
            els.push(
              `      <circle cx="${fmtSvg(cc.cx)}" cy="${fmtSvg(
                cc.cy
              )}" r="${fmtSvg(cc.r)}" fill="${escapeXml(tc.guide)}"/>`
            );
          }
          els.push(`    </g>`);
        }

        if (node.scene_kind === "plot_2d" && plotsMod) {
          const ds = resolvePanelDataset(node, opts);
          const vp = computePanelInnerViewportPx(node, mapper).inner;
          const virtW = Math.max(380, Math.round(vp.w));
          const virtH = Math.max(
            250,
            Math.round(virtW * (vp.h / Math.max(1, vp.w)))
          );
          const subSvg = plotsMod.exportPlot2DSVGJS(
            Object.assign({}, ds, {
              title: "",
              params: Object.assign({}, ds.params || {}, node.plot_params || {}),
            }),
            {
              width: virtW,
              height: virtH,
              title: "",
              preset: tc.presetName,
              precise: tc.precise,
              fontFamily: tc.fontFamily,
              fontCss: "/* inherited */",
              transparent: true,
              showLegend: node.show_legend !== false,
            }
          );
          const cleanInner = sanitizeSubSvgForEmbed(subSvg, safeId);
          els.push(
            `    <svg class="xm-embedded-plot2d" x="${fmtSvg(vp.x)}" y="${fmtSvg(
              vp.y
            )}" width="${fmtSvg(vp.w)}" height="${fmtSvg(
              vp.h
            )}" viewBox="0 0 ${virtW} ${virtH}">`,
            cleanInner,
            `    </svg>`
          );
        } else if (
          node.scene_kind === "structure_3d" ||
          node.scene_kind === "structure_2d"
        ) {
          const metric = panelMetrics[node.node_id];
          if (typeof opts.renderStructurePanelSVG === "function") {
            const vp = metric
              ? metric.viewport.inner
              : computePanelInnerViewportPx(node, mapper).inner;
            const customFrag = opts.renderStructurePanelSVG(node, vp, {
              pxPerAngstrom: metric ? metric.pxPerAngstrom : null,
              preservePhysicalScale: node.preserve_physical_scale,
              unifiedScaleGroup: metric ? metric.unifiedScaleGroup : null,
              theme: tc,
            });
            if (customFrag) els.push(String(customFrag));
          } else if (metric) {
            els.push(renderStandaloneStructureSVG(node, metric, tc, safeId));
          }
        }

        if (node.framed) {
          const framePts = sketchRectPointsPx(
            rPx.x,
            rPx.y,
            rPx.w,
            rPx.h,
            tc.wiggle,
            tc.sketchLength,
            idx + 11
          );
          els.push(
            `    <path class="xm-panel-frame" d="${pointsToSvgPath(
              framePts,
              true
            )}" fill="none" stroke="${escapeXml(tc.ink)}" stroke-width="${fmtSvg(
              tc.sw.frame
            )}" stroke-linejoin="round"/>`
          );
        }

        if (node.narration) {
          const nh = clamp(rPx.h * 0.13, 14, 22);
          const barFill = tc.dark
            ? blendColorsJS(tc.bg, tc.ink, 0.14)
            : blendColorsJS(tc.surface, "#F0E442", 0.16);
          const barInk = ensureWcagColorJS(tc.ink, barFill, 4.5);
          els.push(
            `    <rect class="xm-narration-bar" x="${fmtSvg(
              rPx.x + 3
            )}" y="${fmtSvg(rPx.y + 3)}" width="${fmtSvg(
              rPx.w - 6
            )}" height="${fmtSvg(nh)}" rx="3" fill="${escapeXml(
              barFill
            )}" stroke="${escapeXml(tc.ink)}" stroke-width="${fmtSvg(
              tc.sw.overlay
            )}"/>`,
            `    <text x="${fmtSvg(rPx.x + 8)}" y="${fmtSvg(
              rPx.y + 3 + 0.5 * nh
            )}" fill="${escapeXml(barInk)}" font-family="${fontAttr}" font-size="${fmtSvg(
              clamp(nh * 0.62, 8.5, 12)
            )}" text-anchor="start" dominant-baseline="central">${escapeXml(
              node.narration
            )}</text>`
          );
        }

        if (node.title) {
          const tY = rPx.y + (node.narration ? 24 : 9);
          els.push(
            `    <text class="xm-panel-title" x="${fmtSvg(
              rPx.x + 0.5 * rPx.w
            )}" y="${fmtSvg(tY)}" fill="${escapeXml(
              tc.ink
            )}" font-family="${fontAttr}" font-size="${fmtSvg(
              clamp(mapper.pxPerMM * 3.1, 9.5, 14)
            )}" text-anchor="middle" dominant-baseline="central">${escapeXml(
              node.title
            )}</text>`
          );
        }

        if (node.caption) {
          els.push(
            `    <text class="xm-panel-caption" x="${fmtSvg(
              rPx.x + 0.5 * rPx.w
            )}" y="${fmtSvg(rPx.y + rPx.h - 6)}" fill="${escapeXml(
              tc.ink
            )}" font-family="${fontAttr}" font-size="${fmtSvg(
              clamp(mapper.pxPerMM * 2.5, 8.5, 11.5)
            )}" text-anchor="middle" dominant-baseline="central">${escapeXml(
              node.caption
            )}</text>`
          );
        }

        if (node.panel_label) {
          const lblFs = clamp(mapper.pxPerMM * 2.9, 9.5, 13.5);
          const bw = Math.max(16, estimateTextWidthPx(node.panel_label, lblFs) + 8);
          const bh = lblFs + 5;
          const bx = rPx.x + 4;
          const by = rPx.y + (node.narration ? 22 : 4);
          const bInk = ensureWcagColorJS(tc.ink, tc.surface, 4.5);
          els.push(
            `    <rect class="xm-panel-label-badge" x="${fmtSvg(bx)}" y="${fmtSvg(
              by
            )}" width="${fmtSvg(bw)}" height="${fmtSvg(
              bh
            )}" rx="3.5" fill="${escapeXml(tc.surface)}" stroke="${escapeXml(
              tc.ink
            )}" stroke-width="${fmtSvg(tc.sw.guide)}"/>`,
            `    <text class="xm-panel-label" x="${fmtSvg(
              bx + 0.5 * bw
            )}" y="${fmtSvg(by + 0.5 * bh)}" fill="${escapeXml(
              bInk
            )}" font-family="${fontAttr}" font-size="${fmtSvg(
              lblFs
            )}" text-anchor="middle" dominant-baseline="central">${escapeXml(
              node.panel_label
            )}</text>`
          );
        }
      } else if (node.kind === "character") {
        const cp = charMap.get(node.node_id);
        if (cp && rigMod) {
          els.push(
            rigMod.renderCharacterSVGJS(
              cp.rig,
              {
                x: cp.anchorX,
                y: cp.anchorY,
                heightPx: cp.heightPx,
                rotationDeg: cp.rotationDeg,
                speech: cp.callout,
              },
              {
                preset: tc.presetName,
                precise: tc.precise,
                fontFamily: tc.fontFamily,
                background: tc.figBg,
                axesFacecolor: tc.bg,
              }
            )
          );
        }
      } else if (node.kind === "annotation") {
        if (node.subkind === "scroll_card") {
          const sc = layoutScrollCardBox(node, rPx, tc);
          els.push(
            `    <rect class="xm-scroll-body" x="${fmtSvg(sc.body.x)}" y="${fmtSvg(
              sc.body.y
            )}" width="${fmtSvg(sc.body.w)}" height="${fmtSvg(
              sc.body.h
            )}" rx="3" fill="${escapeXml(sc.fill)}" stroke="${escapeXml(
              tc.ink
            )}" stroke-width="${fmtSvg(tc.sw.overlay)}"/>`
          );
          if (sc.showRuled) {
            for (
              let ly = sc.body.y + sc.headerH + sc.lineStep;
              ly < sc.body.y + sc.body.h - 3;
              ly += sc.lineStep
            ) {
              els.push(
                `    <line class="xm-scroll-rule" x1="${fmtSvg(
                  sc.body.x + 5
                )}" y1="${fmtSvg(ly)}" x2="${fmtSvg(
                  sc.body.x + sc.body.w - 5
                )}" y2="${fmtSvg(ly)}" stroke="${escapeXml(
                  sc.ruleColor
                )}" stroke-opacity="0.35" stroke-width="${fmtSvg(tc.sw.guide)}"/>`
              );
            }
          }
          for (const rl of sc.rollers) {
            els.push(
              `    <rect class="xm-scroll-roller" x="${fmtSvg(rl.x)}" y="${fmtSvg(
                rl.y
              )}" width="${fmtSvg(rl.w)}" height="${fmtSvg(
                rl.h
              )}" rx="3.5" fill="${escapeXml(sc.rollerFill)}" stroke="${escapeXml(
                tc.ink
              )}" stroke-width="${fmtSvg(tc.sw.overlay)}"/>`
            );
          }
          if (node.title) {
            els.push(
              `    <text class="xm-scroll-title" x="${fmtSvg(
                sc.body.x + 0.5 * sc.body.w
              )}" y="${fmtSvg(sc.body.y + 0.5 * sc.headerH)}" fill="${escapeXml(
                sc.ink
              )}" font-family="${fontAttr}" font-size="${fmtSvg(
                sc.titlePx
              )}" text-anchor="middle" dominant-baseline="central">${escapeXml(
                node.title
              )}</text>`
            );
          }
          sc.lines.forEach((ln, lIdx) => {
            const baseY = sc.body.y + sc.headerH + (lIdx + 0.84) * sc.lineStep;
            els.push(
              `    <text class="xm-scroll-line" x="${fmtSvg(
                sc.body.x + sc.padX
              )}" y="${fmtSvg(baseY)}" fill="${escapeXml(
                sc.ink
              )}" font-family="${fontAttr}" font-size="${fmtSvg(
                sc.fontPx
              )}" text-anchor="start">${escapeXml(ln)}</text>`
            );
          });
        } else if (node.subkind === "equation") {
          const fs = clamp(node.font_size_pt * (mapper.pxPerMM / 2.8), 10, 24);
          const eqLayout = layoutMathEquationJS(
            node.latex || node.text,
            fs,
            rPx.x + 0.5 * rPx.w,
            rPx.y + 0.5 * rPx.h
          );
          if (node.boxed || node.halo) {
            els.push(
              `    <rect class="xm-equation-box" x="${fmtSvg(rPx.x)}" y="${fmtSvg(
                rPx.y
              )}" width="${fmtSvg(rPx.w)}" height="${fmtSvg(
                rPx.h
              )}" rx="4.5" fill="${escapeXml(tc.bg)}" fill-opacity="${
                node.boxed ? "0.96" : "0.88"
              }"${
                node.boxed
                  ? ` stroke="${escapeXml(tc.ink)}" stroke-width="${fmtSvg(
                      tc.sw.overlay
                    )}"`
                  : ""
              }/>`
            );
          }
          for (const ln of eqLayout.lines) {
            els.push(
              `    <line class="xm-math-bar" x1="${fmtSvg(ln.x1)}" y1="${fmtSvg(
                ln.y1
              )}" x2="${fmtSvg(ln.x2)}" y2="${fmtSvg(
                ln.y2
              )}" stroke="${escapeXml(tc.ink)}" stroke-width="${fmtSvg(ln.lw)}"/>`
            );
          }
          for (const pl of eqLayout.polylines) {
            els.push(
              `    <path class="xm-math-sqrt" d="${pointsToSvgPath(
                pl.points,
                false
              )}" fill="none" stroke="${escapeXml(
                tc.ink
              )}" stroke-width="${fmtSvg(pl.lw)}" stroke-linecap="round" stroke-linejoin="round"/>`
            );
          }
          for (const tk of eqLayout.texts) {
            els.push(
              `    <text class="xm-math-token" x="${fmtSvg(tk.x)}" y="${fmtSvg(
                tk.y
              )}" fill="${escapeXml(tc.ink)}" font-family="${fontAttr}" font-size="${fmtSvg(
                tk.fontPx
              )}" text-anchor="start">${escapeXml(tk.text)}</text>`
            );
          }
        } else if (node.subkind === "arrow" || node.subkind === "callout") {
          const ag = computeArrowGeometryPx(node, mapper);
          const dStr =
            Math.abs(ag.bend) > 0.5
              ? `M ${fmtSvg(ag.p0[0])} ${fmtSvg(ag.p0[1])} Q ${fmtSvg(
                  ag.ctrl[0]
                )} ${fmtSvg(ag.ctrl[1])} ${fmtSvg(ag.p1[0])} ${fmtSvg(ag.p1[1])}`
              : `M ${fmtSvg(ag.p0[0])} ${fmtSvg(ag.p0[1])} L ${fmtSvg(
                  ag.p1[0]
                )} ${fmtSvg(ag.p1[1])}`;
          els.push(
            `    <path class="xm-callout-arrow" d="${dStr}" fill="none" stroke="${escapeXml(
              tc.ink
            )}" stroke-width="${fmtSvg(tc.sw.leader)}" stroke-linecap="round"${
              node.dashed ? ' stroke-dasharray="4.5 3.5"' : ""
            }/>`,
            `    <polygon class="xm-callout-head" points="${fmtSvg(
              ag.p1[0]
            )},${fmtSvg(ag.p1[1])} ${fmtSvg(ag.wing1[0])},${fmtSvg(
              ag.wing1[1]
            )} ${fmtSvg(ag.wing2[0])},${fmtSvg(ag.wing2[1])}" fill="${escapeXml(
              tc.ink
            )}"/>`
          );
          const lbl = node.label || node.text;
          if (lbl) {
            const lFs = clamp(mapper.pxPerMM * 2.7, 9, 13);
            const lw = estimateTextWidthPx(lbl, lFs) + 8;
            const lh = lFs + 4;
            const lx = ag.mid[0] - 0.5 * lw;
            const ly = ag.mid[1] - lh - 3;
            els.push(
              `    <rect x="${fmtSvg(lx)}" y="${fmtSvg(ly)}" width="${fmtSvg(
                lw
              )}" height="${fmtSvg(lh)}" rx="3" fill="${escapeXml(
                tc.figBg
              )}" fill-opacity="0.92"/>`,
              `    <text x="${fmtSvg(ag.mid[0])}" y="${fmtSvg(
                ly + 0.5 * lh
              )}" fill="${escapeXml(tc.ink)}" font-family="${fontAttr}" font-size="${fmtSvg(
                lFs
              )}" text-anchor="middle" dominant-baseline="central">${escapeXml(
                lbl
              )}</text>`
            );
          }
        } else if (node.subkind === "colorbar") {
          const isVert = String(node.orientation || "").toLowerCase() === "vertical";
          const barRect = isVert
            ? { x: rPx.x + 4, y: rPx.y + 8, w: Math.min(18, rPx.w * 0.36), h: Math.max(16, rPx.h - 24) }
            : { x: rPx.x + 8, y: rPx.y + 4, w: Math.max(16, rPx.w - 16), h: Math.min(16, rPx.h * 0.38) };
          const gradId = `xm-cbar-grad-${safeId}`;
          const stops = COLORMAPS[String(node.colormap || "viridis").toLowerCase()] || COLORMAPS.viridis;
          const stopTags = stops
            .map(
              (col, sIdx) =>
                `<stop offset="${Math.round(
                  (sIdx / (stops.length - 1)) * 100
                )}%" stop-color="${escapeXml(col)}"/>`
            )
            .join("");
          els.push(
            `    <defs><linearGradient id="${gradId}" x1="0%" y1="${
              isVert ? "100%" : "0%"
            }" x2="${isVert ? "0%" : "100%"}" y2="0%">${stopTags}</linearGradient></defs>`,
            `    <rect class="xm-colorbar-fill" x="${fmtSvg(
              barRect.x
            )}" y="${fmtSvg(barRect.y)}" width="${fmtSvg(
              barRect.w
            )}" height="${fmtSvg(barRect.h)}" fill="url(#${gradId})" stroke="${escapeXml(
              tc.ink
            )}" stroke-width="${fmtSvg(tc.sw.frame)}"/>`
          );
          const ticks = computeColorbarTicks(node);
          const span = Math.max(1e-9, node.vmax - node.vmin);
          const tFs = clamp(mapper.pxPerMM * 2.4, 8, 11);
          for (const tv of ticks) {
            const u = clamp((tv - node.vmin) / span, 0, 1);
            if (isVert) {
              const ty = barRect.y + (1 - u) * barRect.h;
              els.push(
                `    <line x1="${fmtSvg(barRect.x + barRect.w)}" y1="${fmtSvg(
                  ty
                )}" x2="${fmtSvg(barRect.x + barRect.w + 4)}" y2="${fmtSvg(
                  ty
                )}" stroke="${escapeXml(tc.ink)}" stroke-width="${fmtSvg(
                  tc.sw.guide
                )}"/>`,
                `    <text x="${fmtSvg(
                  barRect.x + barRect.w + 6
                )}" y="${fmtSvg(ty)}" fill="${escapeXml(
                  tc.ink
                )}" font-family="${fontAttr}" font-size="${fmtSvg(
                  tFs
                )}" text-anchor="start" dominant-baseline="central">${escapeXml(
                  round2(tv)
                )}</text>`
              );
            } else {
              const tx = barRect.x + u * barRect.w;
              els.push(
                `    <line x1="${fmtSvg(tx)}" y1="${fmtSvg(
                  barRect.y + barRect.h
                )}" x2="${fmtSvg(tx)}" y2="${fmtSvg(
                  barRect.y + barRect.h + 4
                )}" stroke="${escapeXml(tc.ink)}" stroke-width="${fmtSvg(
                  tc.sw.guide
                )}"/>`,
                `    <text x="${fmtSvg(tx)}" y="${fmtSvg(
                  barRect.y + barRect.h + 11
                )}" fill="${escapeXml(tc.ink)}" font-family="${fontAttr}" font-size="${fmtSvg(
                  tFs
                )}" text-anchor="middle" dominant-baseline="central">${escapeXml(
                  round2(tv)
                )}</text>`
              );
            }
          }
          const cbLabel = [node.label || node.title, node.units ? `(${node.units})` : ""]
            .filter(Boolean)
            .join(" ");
          if (cbLabel) {
            els.push(
              `    <text class="xm-colorbar-label" x="${fmtSvg(
                rPx.x + 0.5 * rPx.w
              )}" y="${fmtSvg(rPx.y + rPx.h - 4)}" fill="${escapeXml(
                tc.ink
              )}" font-family="${fontAttr}" font-size="${fmtSvg(
                tFs
              )}" text-anchor="middle" dominant-baseline="central">${escapeXml(
                cbLabel
              )}</text>`
            );
          }
        } else if (node.subkind === "icon_prop") {
          if (rigMod && node.icon_name) {
            try {
              els.push(
                rigMod.renderIconSVGJS(
                  node.icon_name,
                  {
                    x: rPx.x + 0.5 * rPx.w,
                    y: rPx.y + 0.5 * rPx.h,
                    sizePx: Math.min(rPx.w, rPx.h) * 0.88,
                  },
                  {
                    preset: tc.presetName,
                    precise: tc.precise,
                    fontFamily: tc.fontFamily,
                    background: tc.figBg,
                  }
                )
              );
            } catch (_err) {
              // Ignore unknown icon gracefully
            }
          }
        } else if (node.subkind === "legend") {
          els.push(
            `    <rect class="xm-legend-card" x="${fmtSvg(rPx.x)}" y="${fmtSvg(
              rPx.y
            )}" width="${fmtSvg(rPx.w)}" height="${fmtSvg(
              rPx.h
            )}" rx="4" fill="${escapeXml(tc.bg)}" stroke="${escapeXml(
              tc.ink
            )}" stroke-width="${fmtSvg(tc.sw.guide)}"/>`
          );
          const entries =
            node.entries.length > 0
              ? node.entries
              : [{ label: node.text || "Series 1", color: tc.accent }];
          const lFs = clamp(mapper.pxPerMM * 2.5, 8.5, 12);
          const rowH = lFs * 1.35;
          entries.forEach((ent, eIdx) => {
            const ry = rPx.y + 8 + (eIdx + 0.5) * rowH;
            const sCol = ensureWcagColorJS(ent.color || tc.accent, tc.bg, 3.0);
            els.push(
              `    <line x1="${fmtSvg(rPx.x + 6)}" y1="${fmtSvg(ry)}" x2="${fmtSvg(
                rPx.x + 20
              )}" y2="${fmtSvg(ry)}" stroke="${escapeXml(
                sCol
              )}" stroke-width="${fmtSvg(tc.sw.primary)}"/>`,
              `    <text x="${fmtSvg(rPx.x + 25)}" y="${fmtSvg(
                ry
              )}" fill="${escapeXml(tc.ink)}" font-family="${fontAttr}" font-size="${fmtSvg(
                lFs
              )}" text-anchor="start" dominant-baseline="central">${escapeXml(
                ent.label || ""
              )}</text>`
            );
          });
        } else {
          const tFs = clamp(node.font_size_pt * (mapper.pxPerMM / 2.8), 9, 24);
          const lines = wrapTextLinesPx(node.text || node.name, rPx.w - 6, tFs);
          let textFill = tc.ink;
          if (node.badge) {
            const bFill = node.badge_color || "#F0E442";
            textFill = bestContrastTextJS(bFill);
            els.push(
              `    <rect class="xm-badge-rect" x="${fmtSvg(rPx.x)}" y="${fmtSvg(
                rPx.y
              )}" width="${fmtSvg(rPx.w)}" height="${fmtSvg(
                rPx.h
              )}" rx="5" fill="${escapeXml(bFill)}" stroke="${escapeXml(
                tc.ink
              )}" stroke-width="${fmtSvg(tc.sw.overlay)}"/>`
            );
          } else if (node.halo) {
            els.push(
              `    <rect class="xm-text-halo" x="${fmtSvg(rPx.x)}" y="${fmtSvg(
                rPx.y
              )}" width="${fmtSvg(rPx.w)}" height="${fmtSvg(
                rPx.h
              )}" rx="3" fill="${escapeXml(tc.figBg)}" fill-opacity="0.88"/>`
            );
          }
          const anchor =
            node.align === "left"
              ? "start"
              : node.align === "right"
              ? "end"
              : "middle";
          const tx =
            node.align === "left"
              ? rPx.x + 4
              : node.align === "right"
              ? rPx.x + rPx.w - 4
              : rPx.x + 0.5 * rPx.w;
          const step = tFs * 1.25;
          const startY = rPx.y + 0.5 * rPx.h - 0.5 * (lines.length - 1) * step;
          lines.forEach((ln, lIdx) => {
            els.push(
              `    <text x="${fmtSvg(tx)}" y="${fmtSvg(
                startY + lIdx * step
              )}" fill="${escapeXml(textFill)}" font-family="${fontAttr}" font-size="${fmtSvg(
                tFs
              )}" text-anchor="${anchor}" dominant-baseline="central">${escapeXml(
                ln
              )}</text>`
            );
          });
        }
      } else if (node.kind === "raster_import") {
        els.push(
          `    <rect class="xm-raster-frame" x="${fmtSvg(rPx.x)}" y="${fmtSvg(
            rPx.y
          )}" width="${fmtSvg(rPx.w)}" height="${fmtSvg(
            rPx.h
          )}" rx="3" fill="${escapeXml(tc.surface)}" stroke="${escapeXml(
            tc.guide
          )}" stroke-width="${fmtSvg(tc.sw.overlay)}"/>`
        );
        if (node.data_uri) {
          els.push(
            `    <image class="xm-raster-image" href="${escapeXml(
              node.data_uri
            )}" x="${fmtSvg(rPx.x)}" y="${fmtSvg(rPx.y)}" width="${fmtSvg(
              rPx.w
            )}" height="${fmtSvg(rPx.h)}" preserveAspectRatio="xMidYMid meet"/>`
          );
        }
      }

      els.push(`  </g>`);
    }

    els.push("</svg>");
    return els.join("\n");
  }

  // ---------------------------------------------------------------------------
  // 11. .xkcdmc.json v1.0 Integration (toProjectCompositionJS / fromProject...)
  // ---------------------------------------------------------------------------

  function toProjectCompositionJS(sessionOrState, existingProjectInput) {
    const session = coerceSessionForRender(sessionOrState);
    session._syncProvenanceRecords();
    const baseProj =
      existingProjectInput && typeof existingProjectInput === "object"
        ? deepClone(existingProjectInput)
        : null;

    const orderedNodes = session.getNodes();
    const panels = [];
    const characters = [];
    const annotations = [];
    const scenes = baseProj && Array.isArray(baseProj.scenes) ? baseProj.scenes.slice() : [];
    const structures =
      baseProj && baseProj.structures && typeof baseProj.structures === "object"
        ? Object.assign({}, baseProj.structures)
        : {};
    const datasets =
      baseProj && baseProj.datasets && typeof baseProj.datasets === "object"
        ? Object.assign({}, baseProj.datasets)
        : {};

    const upsertScene = (sc) => {
      const idx = scenes.findIndex((s) => s.scene_id === sc.scene_id);
      if (idx >= 0) scenes[idx] = sc;
      else scenes.push(sc);
    };

    for (const n of orderedNodes) {
      if (n.kind === "scientific_panel") {
        let sourceId =
          n.scene_kind === "plot_2d" ? n.dataset_id : n.structure_id;
        if (n.scene_kind === "plot_2d") {
          const fallbackDs =
            n.dataset_data || (sourceId && SAMPLE_2D_DATASETS[sourceId]) || null;
          if (!sourceId && fallbackDs) {
            sourceId = `ds_${n.node_id}`;
          }
          if (sourceId && !datasets[sourceId] && fallbackDs) {
            datasets[sourceId] = {
              kind: String(fallbackDs.kind || "spectrum"),
              name: String(fallbackDs.name || n.title || sourceId),
              units: deepClone(fallbackDs.units || {}),
              provenance: String(fallbackDs.provenance || ""),
              data: deepClone(fallbackDs.data || {}),
            };
          }
        } else {
          const fallbackSt =
            n.structure_data ||
            (sourceId && SAMPLE_SN2_STRUCTURES[sourceId]) ||
            null;
          if (!sourceId && fallbackSt) {
            sourceId = `struct_${n.node_id}`;
          }
          if (sourceId && !structures[sourceId] && fallbackSt) {
            structures[sourceId] = {
              schema_version: "1.0",
              pristine_atoms: deepClone(fallbackSt),
              operations: [],
              redo_operations: [],
            };
          }
        }

        const plotType =
          n.plot_type ||
          (n.scene_kind === "structure_3d"
            ? "plot_crystal"
            : n.scene_kind === "structure_2d"
            ? "plot_molecule"
            : (sourceId && datasets[sourceId] && datasets[sourceId].kind) || "");

        if (sourceId) {
          upsertScene({
            scene_id: n.scene_id,
            kind: n.scene_kind,
            title: n.title || "",
            source_id: sourceId,
            plot_type: plotType,
            params: deepClone(
              n.scene_kind === "plot_2d"
                ? n.plot_params || {}
                : { camera: n.camera, style: n.style }
            ),
            preserve_physical_scale: Boolean(n.preserve_physical_scale),
          });
        }

        panels.push({
          panel_id: n.node_id,
          node_id: n.node_id,
          name: n.name,
          x_mm: n.x_mm,
          y_mm: n.y_mm,
          w_mm: n.w_mm,
          h_mm: n.h_mm,
          z_index: n.z_index,
          visible: n.visible,
          locked: n.locked,
          group_id: n.group_id,
          scene_id: sourceId ? n.scene_id : "",
          scene_kind: n.scene_kind,
          structure_id: n.structure_id,
          dataset_id: n.dataset_id,
          preserve_physical_scale: n.preserve_physical_scale,
          visual_stretch: n.visual_stretch,
          unified_scale_group: n.unified_scale_group,
          framed: n.framed,
          label: n.panel_label,
          panel_label: n.panel_label,
          title: n.title,
          caption: n.caption,
          narration: n.narration,
          backdrop: n.backdrop,
          show_legend: n.show_legend,
          show_colorbar: n.show_colorbar,
        });
      } else if (n.kind === "character") {
        // Compute normalized [0..1] xy inside target panel or full board
        const tgtPanel = n.target_panel_id
          ? orderedNodes.find((p) => p.node_id === n.target_panel_id)
          : null;
        const refX = tgtPanel ? tgtPanel.x_mm : 0;
        const refY = tgtPanel ? tgtPanel.y_mm : 0;
        const refW = tgtPanel ? tgtPanel.w_mm : session.width_mm;
        const refH = tgtPanel ? tgtPanel.h_mm : session.height_mm;
        const normX = clamp((n.x_mm + 0.5 * n.w_mm - refX) / Math.max(1, refW), 0.05, 0.95);
        const normY = clamp(
          1.0 - (n.y_mm + n.h_mm - refY) / Math.max(1, refH),
          0.04,
          0.92
        );

        characters.push({
          node_id: n.node_id,
          name: n.name,
          x_mm: n.x_mm,
          y_mm: n.y_mm,
          w_mm: n.w_mm,
          h_mm: n.h_mm,
          rotation_deg: n.rotation_deg,
          z_index: n.z_index,
          visible: n.visible,
          locked: n.locked,
          group_id: n.group_id,
          panel_id: n.target_panel_id || "",
          target_scene_id: tgtPanel && tgtPanel.scene_id ? tgtPanel.scene_id : "",
          xy: [round3(normX), round3(normY)],
          size: round3(clamp(n.h_mm / Math.max(20, refH), 0.16, 0.55)),
          character: n.character,
          pose: n.pose,
          expression: n.expression,
          emote: n.emote,
          hair: n.hair,
          accessory: n.accessory,
          clothing: n.clothing,
          prop: n.prop,
          left_prop: n.left_prop,
          right_prop: n.right_prop,
          joints: deepClone(n.joints),
          facing: n.facing,
          speech: n.speech,
          bubble_kind: n.bubble_kind || "line",
          speech_offset: n.speech_offset ? n.speech_offset.slice() : null,
        });
      } else if (n.kind === "annotation") {
        annotations.push(deepClone(n));
      }
    }

    const explainerSteps =
      session.template === "vertical_explainer"
        ? panels.map((p, idx) => ({
            title: p.title || `Step ${idx + 1}`,
            badge: p.panel_label || `${idx + 1}.`,
            scene_id: p.scene_id,
            backdrop: p.backdrop,
          }))
        : [];

    const composition = {
      template: session.template,
      title: session.title,
      subtitle: session.subtitle,
      width_mm: session.width_mm,
      height_mm: session.height_mm,
      grid_mm: session.grid_mm,
      snap_enabled: session.snap_enabled,
      background_style: session.background_style,
      template_config: deepClone(session.template_config),
      panels,
      characters,
      annotations,
      explainer_steps: explainerSteps,
      component_presets: deepClone(session.component_presets),
      nodes: deepClone(orderedNodes),
    };

    const mergedRasters = [];
    const seenAssets = new Set();
    for (const r of session.raster_imports) {
      seenAssets.add(r.asset_id);
      mergedRasters.push(deepClone(r));
    }
    if (baseProj && Array.isArray(baseProj.raster_imports)) {
      for (const r of baseProj.raster_imports) {
        if (r && r.asset_id && !seenAssets.has(r.asset_id)) {
          mergedRasters.push(deepClone(r));
        }
      }
    }

    const mergedTransforms = [];
    const seenGt = new Set();
    for (const gt of session.gui_only_transforms) {
      const k = `${gt.target_id}::${gt.operation}`;
      seenGt.add(k);
      mergedTransforms.push(deepClone(gt));
    }
    if (baseProj && Array.isArray(baseProj.gui_only_transforms)) {
      for (const gt of baseProj.gui_only_transforms) {
        if (!gt) continue;
        const k = `${gt.target_id}::${gt.operation}`;
        if (!seenGt.has(k)) mergedTransforms.push(deepClone(gt));
      }
    }

    const isNonCommercialFont = session.font_family.toLowerCase().includes("xkcd");
    const projectObj = {
      schema_version: (baseProj && baseProj.schema_version) || PROJECT_SCHEMA_VERSION,
      metadata: Object.assign(
        {
          title: session.title || "xkcd-matchem Composition Project",
          created_utc: new Date().toISOString().replace(/\.\d{3}Z$/, "Z"),
          xkcd_matchem_version: "0.2.0",
          commercial_safe: !isNonCommercialFont,
          description: session.subtitle || "",
          provenance: { generator: "xkcd-matchem WYSIWYG Composer" },
        },
        (baseProj && baseProj.metadata) || {}
      ),
      theme: Object.assign(
        {
          preset: session.preset,
          font_family: session.font_family,
          precise_mode: session.precise_mode,
          palette: "okabe_ito",
          element_palette: "xkcd",
          background: "none",
        },
        (baseProj && baseProj.theme) || {},
        {
          preset: session.preset,
          font_family: session.font_family,
          precise_mode: session.precise_mode,
        }
      ),
      structures,
      datasets,
      scenes,
      raster_imports: mergedRasters,
      composition,
      gui_only_transforms: mergedTransforms,
    };

    return projectObj;
  }

  function fromProjectCompositionJS(projectOrCompInput, optsInput) {
    let raw = projectOrCompInput;
    if (typeof raw === "string") {
      raw = JSON.parse(raw);
    }
    if (!raw || typeof raw !== "object") {
      throw new Error("fromProjectCompositionJS requires a StudioProject or composition object.");
    }

    const isFullProject = Boolean(
      raw.schema_version || raw.composition || raw.structures || raw.datasets
    );
    const comp = isFullProject ? raw.composition || {} : raw;
    const theme = (isFullProject && raw.theme) || {};
    const scenesById = new Map();
    if (isFullProject && Array.isArray(raw.scenes)) {
      for (const sc of raw.scenes) {
        if (sc && sc.scene_id) scenesById.set(String(sc.scene_id), sc);
      }
    }
    const structures = (isFullProject && raw.structures) || {};
    const datasets = (isFullProject && raw.datasets) || {};
    const rasters = (isFullProject && raw.raster_imports) || [];
    const transforms = (isFullProject && raw.gui_only_transforms) || [];

    let reconstructedNodes = [];
    if (Array.isArray(comp.nodes) && comp.nodes.length > 0) {
      reconstructedNodes = deepClone(comp.nodes).map((n) => {
        if (n.kind === "scientific_panel") {
          if (n.structure_id && structures[n.structure_id] && !n.structure_data) {
            const se = structures[n.structure_id];
            n.structure_data = deepClone(se.current_atoms || se.pristine_atoms || se);
          }
          if (n.dataset_id && datasets[n.dataset_id] && !n.dataset_data) {
            n.dataset_data = deepClone(datasets[n.dataset_id]);
          }
        }
        return n;
      });
    } else {
      // Reconstruct scene-graph nodes from Python StudioProject.composition arrays
      for (const p of comp.panels || []) {
        const sc = p.scene_id ? scenesById.get(String(p.scene_id)) : null;
        const sceneKind =
          p.scene_kind || (sc ? sc.kind : "plot_2d");
        const structId =
          p.structure_id || (sc && sceneKind !== "plot_2d" ? sc.source_id : "");
        const dsId =
          p.dataset_id || (sc && sceneKind === "plot_2d" ? sc.source_id : "");
        reconstructedNodes.push({
          node_id: p.node_id || p.panel_id,
          kind: "scientific_panel",
          name: p.name || p.title || p.panel_id || "Panel",
          x_mm: p.x_mm != null ? p.x_mm : 10,
          y_mm: p.y_mm != null ? p.y_mm : 16,
          w_mm: p.w_mm != null ? p.w_mm : 70,
          h_mm: p.h_mm != null ? p.h_mm : 60,
          z_index: p.z_index,
          visible: p.visible !== false,
          locked: Boolean(p.locked),
          group_id: p.group_id || null,
          scene_id: p.scene_id || undefined,
          scene_kind: sceneKind === "trajectory" ? "structure_3d" : sceneKind,
          structure_id: structId,
          structure_data:
            structId && structures[structId]
              ? deepClone(
                  structures[structId].current_atoms ||
                    structures[structId].pristine_atoms ||
                    structures[structId]
                )
              : null,
          dataset_id: dsId,
          dataset_data: dsId && datasets[dsId] ? deepClone(datasets[dsId]) : null,
          preserve_physical_scale:
            p.preserve_physical_scale != null
              ? Boolean(p.preserve_physical_scale)
              : sc
              ? sc.preserve_physical_scale !== false
              : true,
          visual_stretch: Boolean(p.visual_stretch),
          unified_scale_group: p.unified_scale_group || null,
          framed: p.framed !== false,
          panel_label: p.panel_label || p.label || "",
          title: p.title || (sc ? sc.title : ""),
          caption: p.caption || "",
          narration: p.narration || "",
          backdrop: p.backdrop || "clean",
        });
      }

      for (const c of comp.characters || []) {
        const wMM = c.w_mm != null ? c.w_mm : 26;
        const hMM = c.h_mm != null ? c.h_mm : 36;
        const boardW = Number(comp.width_mm || 180);
        const boardH = Number(comp.height_mm || 120);
        const xy = Array.isArray(c.xy) ? c.xy : [0.5, 0.2];
        const xMM = c.x_mm != null ? c.x_mm : xy[0] * boardW - 0.5 * wMM;
        const yMM = c.y_mm != null ? c.y_mm : (1.0 - xy[1]) * boardH - hMM;
        reconstructedNodes.push(
          Object.assign({}, c, {
            kind: "character",
            x_mm: xMM,
            y_mm: yMM,
            w_mm: wMM,
            h_mm: hMM,
            target_panel_id: c.panel_id || c.target_panel_id || null,
          })
        );
      }

      for (const a of comp.annotations || []) {
        reconstructedNodes.push(
          Object.assign(
            {
              subkind: a.subkind || (a.latex ? "equation" : "callout"),
              x_mm: a.x_mm != null ? a.x_mm : 20,
              y_mm: a.y_mm != null ? a.y_mm : 20,
              w_mm: a.w_mm != null ? a.w_mm : 50,
              h_mm: a.h_mm != null ? a.h_mm : 18,
            },
            a,
            { kind: "annotation" }
          )
        );
      }

      rasters.forEach((ra, idx) => {
        reconstructedNodes.push({
          node_id: `raster_node_${idx + 1}`,
          kind: "raster_import",
          name: ra.name || ra.asset_id,
          asset_id: ra.asset_id,
          mime_type: ra.mime_type || "image/png",
          natural_w: ra.width_px || 256,
          natural_h: ra.height_px || 256,
          data_uri: ra.data_uri_or_path || "",
          x_mm: 16 + idx * 10,
          y_mm: 16 + idx * 10,
          w_mm: 48,
          locked_aspect: true,
        });
      });
    }

    return new ComposerSessionJS(
      Object.assign(
        {
          template: comp.template || "custom",
          title:
            comp.title != null
              ? comp.title
              : (isFullProject && raw.metadata && raw.metadata.title) || "",
          subtitle: comp.subtitle || "",
          width_mm: comp.width_mm != null ? comp.width_mm : 180.0,
          height_mm: comp.height_mm != null ? comp.height_mm : 120.0,
          grid_mm: comp.grid_mm != null ? comp.grid_mm : 5.0,
          snap_enabled: comp.snap_enabled !== false,
          background_style: comp.background_style || "none",
          preset: theme.preset || comp.preset || "classic",
          font_family: theme.font_family || "Patrick Hand",
          precise_mode: Boolean(theme.precise_mode),
          template_config: comp.template_config || {},
          component_presets: Array.isArray(comp.component_presets)
            ? comp.component_presets
            : undefined,
          nodes: reconstructedNodes,
          raster_imports: rasters,
          gui_only_transforms: transforms,
          empty: reconstructedNodes.length === 0,
        },
        optsInput || {}
      )
    );
  }

  // ---------------------------------------------------------------------------
  // 12. PEP-8 (<= 80-Col, ruff E,W,F-Clean) Python Codegen
  // ---------------------------------------------------------------------------

  function pyQuote(str) {
    return (
      '"' +
      String(str == null ? "" : str)
        .replace(/\\/g, "\\\\")
        .replace(/"/g, '\\"')
        .replace(/\r/g, "")
        .replace(/\n/g, "\\n") +
      '"'
    );
  }

  function fmtPyFloat(val, dec) {
    const n = Number(val);
    if (!Number.isFinite(n) || Object.is(n, -0) || n === 0) return "0.0";
    const d = dec == null ? 3 : dec;
    let s = n.toFixed(d).replace(/(\.\d*?[1-9])0+$/, "$1").replace(/\.0+$/, ".0");
    if (!s.includes(".") && !s.includes("e")) s += ".0";
    return s;
  }

  function wrapPyComment(tag, msg, indent) {
    const pad = indent || "";
    const maxW = MAX_PY_COL - pad.length - 2;
    const words = `${tag}${msg}`.split(/\s+/).filter(Boolean);
    const out = [];
    let cur = "";
    for (const rawWord of words) {
      // Split any ultra-long single token (e.g. data URI or long ID) so <= MAX_PY_COL holds strictly
      const chunks = [];
      let rem = rawWord;
      while (rem.length > maxW - 4) {
        chunks.push(rem.slice(0, maxW - 4));
        rem = rem.slice(maxW - 4);
      }
      if (rem) chunks.push(rem);

      for (const w of chunks) {
        const cand = cur ? `${cur} ${w}` : w;
        if (cand.length <= maxW || !cur) {
          cur = cand;
        } else {
          out.push(`${pad}# ${cur}`);
          cur = w;
        }
      }
    }
    if (cur) out.push(`${pad}# ${cur}`);
    return out;
  }

  function formatPyStrArg(indent, kwOrPrefix, val, trailingComma) {
    const sep = kwOrPrefix ? (kwOrPrefix.endsWith(": ") ? "" : "=") : "";
    const head = kwOrPrefix ? `${kwOrPrefix}${sep}` : "";
    const trail = trailingComma ? "," : "";
    const single = `${indent}${head}${pyQuote(val)}${trail}`;
    if (single.length <= MAX_PY_COL) return [single];

    const inner = indent + "    ";
    const chunkMax = Math.max(14, MAX_PY_COL - inner.length - 4);
    const clean = String(val == null ? "" : val).replace(/\r/g, "");
    const chunks = [];
    let rest = clean;
    while (rest.length > 0) {
      if (rest.length <= chunkMax) {
        chunks.push(rest);
        break;
      }
      let cut = rest.lastIndexOf(" ", chunkMax);
      if (cut < Math.floor(chunkMax * 0.35)) cut = chunkMax;
      else cut += 1;
      chunks.push(rest.slice(0, cut));
      rest = rest.slice(cut);
    }
    const lines = [`${indent}${head}(`];
    for (const c of chunks) lines.push(`${inner}${pyQuote(c)}`);
    lines.push(`${indent})${trail}`);
    return lines;
  }

  function emitPyAtomsConstructor(indent, varName, atoms) {
    const inner = indent + "    ";
    const inner2 = inner + "    ";
    const lines = [`${indent}${varName} = xm.AtomsData(`];
    const syms = (atoms.symbols || ["C"]).map((s) => pyQuote(s));
    const symInline = `${inner}symbols=[${syms.join(", ")}],`;
    if (symInline.length <= MAX_PY_COL) {
      lines.push(symInline);
    } else {
      lines.push(`${inner}symbols=[`);
      let cur = "";
      for (const tok of syms) {
        const item = `${tok},`;
        const cand = cur ? `${cur} ${item}` : item;
        if (inner2.length + cand.length <= MAX_PY_COL) cur = cand;
        else {
          if (cur) lines.push(`${inner2}${cur}`);
          cur = item;
        }
      }
      if (cur) lines.push(`${inner2}${cur}`);
      lines.push(`${inner}],`);
    }

    lines.push(`${inner}positions=[`);
    for (const row of atoms.positions || [[0, 0, 0]]) {
      lines.push(
        `${inner2}[${fmtPyFloat(row[0], 4)}, ${fmtPyFloat(row[1], 4)}, ${fmtPyFloat(
          row[2],
          4
        )}],`
      );
    }
    lines.push(`${inner}],`);

    if (Array.isArray(atoms.cell) && atoms.cell.length === 3) {
      lines.push(`${inner}cell=[`);
      for (const row of atoms.cell) {
        lines.push(
          `${inner2}[${fmtPyFloat(row[0], 4)}, ${fmtPyFloat(row[1], 4)}, ${fmtPyFloat(
            row[2],
            4
          )}],`
        );
      }
      lines.push(`${inner}],`);
      const pbc = Array.isArray(atoms.pbc) ? atoms.pbc : [true, true, true];
      lines.push(
        `${inner}pbc=(${pbc[0] ? "True" : "False"}, ${pbc[1] ? "True" : "False"}, ${
          pbc[2] ? "True" : "False"
        }),`
      );
    }
    lines.push(`${indent})`);
    return lines;
  }

  function emitPyPlotOnTargetAxes(
    indent,
    axExpr,
    dataset,
    presetStr,
    sfx
  ) {
    const inner = indent + "    ";
    const kind = String((dataset && dataset.kind) || "spectrum").toLowerCase();
    const d = (dataset && dataset.data) || {};
    const lines = [];

    if (kind === "xrd" || kind === "spectrum") {
      const pks = Array.isArray(d.peaks) && d.peaks.length > 0
        ? d.peaks
        : [{ position: 31.7, intensity: 100.0, label: "(200)" }];
      const pPos = pks.map((p) => Number(p.position != null ? p.position : p.two_theta || 30.0));
      const pInt = pks.map((p) => Number(p.intensity != null ? p.intensity : 50.0));
      const xMin = Number(
        d.two_theta_range ? d.two_theta_range[0] : Math.min(...pPos) - 5.0
      );
      const xMax = Number(
        d.two_theta_range ? d.two_theta_range[1] : Math.max(...pPos) + 5.0
      );
      lines.push(
        `${indent}gx${sfx} = np.linspace(${fmtPyFloat(xMin, 2)}, ${fmtPyFloat(
          xMax,
          2
        )}, 240)`,
        `${indent}gy${sfx} = xm.broaden_peaks(`,
        `${inner}[${pPos.slice(0, 8).map((v) => fmtPyFloat(v, 2)).join(", ")}],`,
        `${inner}[${pInt.slice(0, 8).map((v) => fmtPyFloat(v, 1)).join(", ")}],`,
        `${inner}gx${sfx},`,
        `${inner}fwhm=${fmtPyFloat(kind === "xrd" ? 0.55 : 16.0, 2)},`,
        `${indent})`,
        `${indent}pks${sfx} = [`
      );
      for (const pk of pks.slice(0, 8)) {
        const posS = fmtPyFloat(
          pk.position != null ? pk.position : pk.two_theta || 30.0,
          2
        );
        const intS = fmtPyFloat(pk.intensity != null ? pk.intensity : 50.0, 1);
        const lbl = String(pk.label || "").slice(0, 14);
        lines.push(`${inner}xm.Peak(${posS}, ${intS}, ${pyQuote(lbl)}),`);
      }
      lines.push(
        `${indent}]`,
        `${indent}spec${sfx} = xm.Spectrum(`,
        `${inner}x=gx${sfx},`,
        `${inner}y=gy${sfx},`,
        `${inner}kind=${pyQuote(kind === "xrd" ? "xrd" : "ir")},`,
        `${inner}peaks=pks${sfx},`,
        `${indent})`
      );
      const plotFn = kind === "xrd" ? "xm.plot_xrd" : "xm.plot_spectrum";
      lines.push(
        `${indent}${plotFn}(`,
        `${inner}spec${sfx},`,
        `${inner}ax=${axExpr},`,
        `${inner}preset=${pyQuote(presetStr)},`,
        `${indent})`
      );
    } else if (kind === "volcano") {
      const dg = (d.descriptors || [-0.4, -0.1, 0.2]).map((v) => fmtPyFloat(v, 2));
      const act = (d.activities || [-3.5, -1.2, -3.0]).map((v) => fmtPyFloat(v, 2));
      const lbls = (d.labels || ["Ni", "Pt", "Au"]).map((s) => pyQuote(String(s).slice(0, 8)));
      lines.push(
        `${indent}dg${sfx} = [${dg.join(", ")}]`,
        `${indent}act${sfx} = [${act.join(", ")}]`,
        `${indent}ml${sfx} = [${lbls.join(", ")}]`,
        `${indent}xm.plot_volcano(`,
        `${inner}dg${sfx},`,
        `${inner}act${sfx},`,
        `${inner}ax=${axExpr},`,
        `${inner}labels=ml${sfx},`,
        `${inner}preset=${pyQuote(presetStr)},`,
        `${indent})`
      );
    } else if (kind === "reaction_profile" || kind === "neb") {
      const en = (d.energies || [0.0, 0.65, -0.3]).map((v) => fmtPyFloat(v, 3));
      lines.push(
        `${indent}re${sfx} = [${en.join(", ")}]`,
        `${indent}xm.plot_reaction_profile(`,
        `${inner}re${sfx},`,
        `${inner}ax=${axExpr},`,
        `${inner}preset=${pyQuote(presetStr)},`,
        `${indent})`
      );
    } else {
      const xs = (d.x || [0.0, 1.0, 2.0]).slice(0, 12).map((v) => fmtPyFloat(v, 3));
      const ys = (d.y || [0.2, 0.9, 0.4]).slice(0, 12).map((v) => fmtPyFloat(v, 3));
      lines.push(
        `${indent}sx${sfx} = [${xs.join(", ")}]`,
        `${indent}sy${sfx} = [${ys.join(", ")}]`,
        `${indent}sp${sfx} = xm.Spectrum(x=sx${sfx}, y=sy${sfx}, kind="ir")`,
        `${indent}xm.plot_spectrum(`,
        `${inner}sp${sfx},`,
        `${inner}ax=${axExpr},`,
        `${inner}preset=${pyQuote(presetStr)},`,
        `${indent})`
      );
    }
    return lines;
  }

  function emitPyStickScientistCall(indent, axExpr, charEntry, presetStr) {
    const inner = indent + "    ";
    const xy = Array.isArray(charEntry.xy) ? charEntry.xy : [0.5, 0.14];
    const lines = [
      `${indent}xm.draw_stick_scientist(`,
      `${inner}${axExpr},`,
      `${inner}xy=(${fmtPyFloat(xy[0], 2)}, ${fmtPyFloat(xy[1], 2)}),`,
      `${inner}character=${pyQuote(charEntry.character || "cueball")},`,
      `${inner}pose=${pyQuote(charEntry.pose || "stand")},`,
    ];
    if (charEntry.size != null) {
      lines.push(`${inner}size=${fmtPyFloat(charEntry.size, 2)},`);
    }
    if (charEntry.facing && charEntry.facing !== "right") {
      lines.push(`${inner}facing=${pyQuote(charEntry.facing)},`);
    }
    if (charEntry.emote) {
      lines.push(`${inner}emote=${pyQuote(charEntry.emote)},`);
    }
    if (charEntry.left_prop) {
      lines.push(`${inner}left_prop=${pyQuote(charEntry.left_prop)},`);
    }
    if (charEntry.right_prop) {
      lines.push(`${inner}right_prop=${pyQuote(charEntry.right_prop)},`);
    } else if (charEntry.prop) {
      lines.push(`${inner}prop=${pyQuote(charEntry.prop)},`);
    }
    if (charEntry.speech) {
      lines.push(...formatPyStrArg(inner, "speech", charEntry.speech, true));
      const bk = charEntry.bubble_kind || "line";
      lines.push(`${inner}bubble_kind=${pyQuote(bk)},`);
    }
    lines.push(`${inner}preset=${pyQuote(presetStr)},`, `${indent})`);
    return lines;
  }

  function compositionToPythonJS(sessionOrProjectInput, optsInput) {
    const opts = Object.assign({}, optsInput || {});
    const session =
      sessionOrProjectInput instanceof ComposerSessionJS
        ? sessionOrProjectInput
        : fromProjectCompositionJS(sessionOrProjectInput);
    const proj = toProjectCompositionJS(
      session,
      !(sessionOrProjectInput instanceof ComposerSessionJS) &&
        sessionOrProjectInput &&
        sessionOrProjectInput.schema_version
        ? sessionOrProjectInput
        : null
    );

    const presetStr = String(opts.preset || proj.theme.preset || "classic");
    const preciseFlag =
      opts.precise != null
        ? Boolean(opts.precise)
        : Boolean(proj.theme.precise_mode);
    const targetApi = String(opts.targetApi || "auto").toLowerCase();
    const tmpl = String(proj.composition.template || "custom").toLowerCase();

    const header = [
      ...wrapPyComment(
        "Reproducible xkcd-matchem composition: ",
        `${proj.metadata.title} (${proj.composition.width_mm}x${proj.composition.height_mm} mm)`,
        ""
      ),
    ];

    if (proj.gui_only_transforms.length > 0) {
      header.push("");
      for (const gt of proj.gui_only_transforms) {
        header.push(
          ...wrapPyComment(
            "NOTE [GUI-ONLY OPERATION]: ",
            `target=${gt.target_id} op=${gt.operation} (${gt.reason})`,
            ""
          )
        );
      }
    }
    if (proj.raster_imports.length > 0) {
      header.push("");
      for (const ri of proj.raster_imports) {
        header.push(
          ...wrapPyComment(
            "NOTE [GUI-ONLY RASTER IMPORT]: ",
            `asset=${ri.asset_id} (${ri.name}, ${ri.width_px}x${ri.height_px}px, locked_aspect=True)`,
            ""
          )
        );
      }
    }

    const styleArgs = [`preset=${pyQuote(presetStr)}`];
    if (preciseFlag) styleArgs.push("precise=True");
    const body = [`with xm.xkcd_style(${styleArgs.join(", ")}):`];

    // Emit referenced structure definitions
    const structVarById = {};
    const structEntries = Object.entries(proj.structures);
    structEntries.forEach(([sid, sEntry], idx) => {
      const vName = `atoms_${idx + 1}`;
      structVarById[sid] = vName;
      const atomsObj = sEntry.current_atoms || sEntry.pristine_atoms || sEntry;
      body.push(...emitPyAtomsConstructor("    ", vName, atomsObj));
    });

    const useComicApi =
      (targetApi === "auto" && tmpl === "comic_strip_3p") ||
      targetApi === "comic";
    const useExplainerApi =
      (targetApi === "auto" && tmpl === "vertical_explainer") ||
      targetApi === "vertical_explainer";
    const useStoryboardApi =
      (targetApi === "auto" &&
        (tmpl === "mechanism_storyboard" || tmpl === "lab_workflow")) ||
      targetApi === "storyboard";

    if (useComicApi && proj.composition.panels.length > 0) {
      const panels = proj.composition.panels;
      const tCfg = proj.composition.template_config || {};
      const ncols = Math.max(1, Number(tCfg.cols || Math.min(3, panels.length)));
      const colRatios =
        Array.isArray(tCfg.col_ratios) && tCfg.col_ratios.length === ncols
          ? tCfg.col_ratios
          : null;
      const framelessIdx = [];
      body.push("    comic_panels = [");
      panels.forEach((p, idx) => {
        if (p.framed === false) framelessIdx.push(idx);
        body.push("        xm.ComicPanel(");
        if (p.title) {
          body.push(...formatPyStrArg("            ", "title", p.title, true));
        }
        if (p.caption) {
          body.push(...formatPyStrArg("            ", "caption", p.caption, true));
        }
        if (p.narration) {
          body.push(
            ...formatPyStrArg("            ", "narration", p.narration, true)
          );
        }
        body.push(
          `            framed=${p.framed === false ? "False" : "True"},`,
          "        ),"
        );
      });
      body.push("    ]");
      if (colRatios) {
        body.push(
          `    c_ratios = (${colRatios
            .map((r) => fmtPyFloat(r, 2))
            .join(", ")}${colRatios.length === 1 ? "," : ""})`
        );
      }
      body.push("    strip = xm.plot_comic_strip(", "        comic_panels,");
      body.push(`        ncols=${ncols},`);
      if (colRatios) body.push("        col_ratios=c_ratios,");
      if (framelessIdx.length > 0) {
        body.push(`        frameless_panels=[${framelessIdx.join(", ")}],`);
      }
      body.push(
        `        number_panels=${tCfg.number_panels ? "True" : "False"},`,
        `        preset=${pyQuote(presetStr)},`
      );
      if (proj.composition.title) {
        body.push(
          ...formatPyStrArg("        ", "title", proj.composition.title, true)
        );
      }
      body.push("    )");

      const panelIndexById = new Map(
        panels.map((p, i) => [p.node_id, i])
      );
      proj.composition.characters.forEach((ch, cIdx) => {
        const pIdx = panelIndexById.has(ch.panel_id)
          ? panelIndexById.get(ch.panel_id)
          : cIdx % panels.length;
        body.push(
          ...emitPyStickScientistCall(
            "    ",
            `strip.panel(${pIdx})`,
            ch,
            presetStr
          )
        );
      });
    } else if (useExplainerApi) {
      const panels = proj.composition.panels;
      const eqNodes = proj.composition.annotations.filter(
        (a) => a.subkind === "equation"
      );
      const scrollNodes = proj.composition.annotations.filter(
        (a) => a.subkind === "scroll_card"
      );
      const stepCount = Math.max(1, panels.length, scrollNodes.length);
      body.push("    steps = [");
      for (let i = 0; i < stepCount; i += 1) {
        const p = panels[i] || null;
        const sc = scrollNodes[i] || null;
        const eq = eqNodes[i] || null;
        body.push("        {");
        body.push(
          ...formatPyStrArg(
            "            ",
            '"title": ',
            (p && p.title) || (sc && sc.title) || `Step ${i + 1}`,
            true
          )
        );
        if (sc && Array.isArray(sc.items) && sc.items.length > 0) {
          body.push(
            ...formatPyStrArg("            ", '"body": ', sc.items.join(" "), true)
          );
        }
        if (eq && eq.latex) {
          body.push(
            ...formatPyStrArg(
              "            ",
              '"equation": ',
              `$${stripMathDelimiters(eq.latex)}$`,
              true
            )
          );
        }
        if (p && p.panel_label) {
          body.push(
            ...formatPyStrArg("            ", '"badge": ', p.panel_label, true)
          );
        }
        if (p && p.backdrop && p.backdrop !== "clean") {
          body.push(
            ...formatPyStrArg("            ", '"backdrop": ', p.backdrop, true)
          );
        }
        if (p && p.structure_id && structVarById[p.structure_id]) {
          body.push(
            `            "atoms": ${structVarById[p.structure_id]},`
          );
        }
        if (i === 0 && proj.composition.characters.length > 0) {
          const ch0 = proj.composition.characters[0];
          body.push("            \"characters\": [");
          body.push("                {");
          body.push(
            `                    "character": ${pyQuote(
              ch0.character || "megan"
            )},`,
            `                    "pose": ${pyQuote(ch0.pose || "point")},`
          );
          if (ch0.speech) {
            body.push(
              ...formatPyStrArg(
                "                    ",
                '"speech": ',
                ch0.speech,
                true
              )
            );
          }
          body.push("                },", "            ],");
        }
        body.push("        },");
      }
      body.push("    ]");
      body.push(
        "    fig = xm.create_vertical_explainer(",
        "        steps,",
        ...formatPyStrArg(
          "        ",
          "title",
          proj.composition.title || "Scientific Explainer",
          true
        ),
        `        preset=${pyQuote(presetStr)},`,
        "        number_steps=True,",
        "    )"
      );
    } else if (useStoryboardApi && proj.composition.panels.length > 0) {
      const panels = proj.composition.panels;
      const tCfg = proj.composition.template_config || {};
      const cols = Math.max(1, Number(tCfg.cols || Math.min(3, panels.length)));
      const rows = Math.max(1, Math.ceil(panels.length / cols));
      const charsByPanel = new Map();
      proj.composition.characters.forEach((ch, idx) => {
        const key = ch.panel_id || panels[idx % panels.length].node_id;
        if (!charsByPanel.has(key)) charsByPanel.set(key, []);
        charsByPanel.get(key).push(ch);
      });

      body.push("    story_panels = [");
      for (const p of panels) {
        body.push("        {");
        if (p.title) {
          body.push(...formatPyStrArg("            ", '"title": ', p.title, true));
        }
        if (p.caption) {
          body.push(
            ...formatPyStrArg("            ", '"caption": ', p.caption, true)
          );
        }
        if (p.narration) {
          body.push(
            ...formatPyStrArg("            ", '"narration": ', p.narration, true)
          );
        }
        body.push(
          `            "framed": ${p.framed === false ? "False" : "True"},`
        );
        if (p.backdrop && p.backdrop !== "clean") {
          body.push(
            ...formatPyStrArg("            ", '"backdrop": ', p.backdrop, true)
          );
        }
        if (p.structure_id && structVarById[p.structure_id]) {
          body.push(
            `            "atoms": ${structVarById[p.structure_id]},`
          );
        }
        const pChars = charsByPanel.get(p.node_id) || [];
        if (pChars.length > 0) {
          body.push('            "characters": [');
          for (const ch of pChars) {
            body.push("                {");
            body.push(
              `                    "character": ${pyQuote(
                ch.character || "cueball"
              )},`,
              `                    "pose": ${pyQuote(ch.pose || "stand")},`
            );
            if (ch.speech) {
              body.push(
                ...formatPyStrArg(
                  "                    ",
                  '"speech": ',
                  ch.speech,
                  true
                )
              );
            }
            body.push("                },");
          }
          body.push("            ],");
        }
        body.push("        },");
      }
      body.push("    ]");
      body.push(
        "    fig = xm.create_storyboard(",
        "        story_panels,",
        `        rows=${rows},`,
        `        cols=${cols},`,
        `        preset=${pyQuote(presetStr)},`,
        "        unify_physical_scale=True,"
      );
      if (proj.composition.title) {
        body.push(
          ...formatPyStrArg("        ", "title", proj.composition.title, true)
        );
      }
      body.push("    )");
    } else {
      // Millimeter xm.Board composition (Graphical Abstract, Talk Slide, Poster, Custom)
      body.push(
        "    board = xm.Board(",
        `        width_mm=${fmtPyFloat(proj.composition.width_mm, 1)},`,
        `        height_mm=${fmtPyFloat(proj.composition.height_mm, 1)},`,
        `        preset=${pyQuote(presetStr)},`
      );
      if (proj.composition.title) {
        body.push(
          ...formatPyStrArg("        ", "title", proj.composition.title, true)
        );
      }
      if (proj.composition.subtitle) {
        body.push(
          ...formatPyStrArg(
            "        ",
            "subtitle",
            proj.composition.subtitle,
            true
          )
        );
      }
      if (
        proj.composition.background_style &&
        proj.composition.background_style !== "none"
      ) {
        body.push(
          `        background_style=${pyQuote(
            proj.composition.background_style
          )},`
        );
      }
      body.push("    )");

      const cardAxByPanelId = {};
      proj.composition.panels.forEach((p, idx) => {
        const cVar = `card_${idx + 1}`;
        cardAxByPanelId[p.node_id] = `${cVar}.axes`;
        body.push(
          `    ${cVar} = board.add_card(`,
          `        ${fmtPyFloat(p.x_mm, 2)},`,
          `        ${fmtPyFloat(p.y_mm, 2)},`,
          `        ${fmtPyFloat(p.w_mm, 2)},`,
          `        ${fmtPyFloat(p.h_mm, 2)},`
        );
        if (p.title) {
          body.push(...formatPyStrArg("        ", "title", p.title, true));
        }
        body.push("    )");

        if (p.panel_label) {
          body.push(
            "    board.add_badge(",
            `        ${fmtPyFloat(p.x_mm + 4.0, 2)},`,
            `        ${fmtPyFloat(p.y_mm + 4.0, 2)},`,
            `        ${pyQuote(p.panel_label)},`,
            "    )"
          );
        }

        if (
          (p.scene_kind === "structure_3d" || p.scene_kind === "structure_2d") &&
          p.structure_id &&
          structVarById[p.structure_id]
        ) {
          const stVar = structVarById[p.structure_id];
          if (p.scene_kind === "structure_2d") {
            body.push(
              "    xm.plot_molecule(",
              `        ${stVar},`,
              `        ax=${cVar}.axes,`,
              '        mode="2d",',
              `        preset=${pyQuote(presetStr)},`,
              "    )"
            );
          } else {
            const stEntry = proj.structures[p.structure_id] || {};
            const stAtoms = stEntry.current_atoms || stEntry.pristine_atoms || stEntry;
            if (Array.isArray(stAtoms.cell) && stAtoms.cell.length === 3) {
              body.push(
                "    xm.plot_crystal(",
                `        ${stVar},`,
                `        ax=${cVar}.axes,`,
                `        show_legend=${p.show_legend === false ? "False" : "True"},`,
                `        preset=${pyQuote(presetStr)},`,
                "    )"
              );
            } else {
              body.push(
                "    xm.plot_molecule(",
                `        ${stVar},`,
                `        ax=${cVar}.axes,`,
                `        show_legend=${p.show_legend === false ? "False" : "True"},`,
                `        preset=${pyQuote(presetStr)},`,
                "    )"
              );
            }
          }
        } else if (p.scene_kind === "plot_2d") {
          const ds =
            (p.dataset_id && proj.datasets[p.dataset_id]) ||
            proj.datasets[`ds_${p.node_id}`] ||
            SAMPLE_2D_DATASETS.nacl_xrd;
          body.push(
            ...emitPyPlotOnTargetAxes(
              "    ",
              `${cVar}.axes`,
              ds,
              presetStr,
              `_${idx + 1}`
            )
          );
        } else {
          body.push(`    ${cVar}.axes.set_axis_off()`);
        }
      });

      // ScrollCards, Equations, Arrows & Badges on board.overlay
      proj.composition.annotations.forEach((ann, idx) => {
        if (ann.subkind === "scroll_card") {
          const itemsVar = `sc_items_${idx + 1}`;
          if (Array.isArray(ann.items) && ann.items.length > 0) {
            body.push(`    ${itemsVar} = [`);
            for (const it of ann.items) {
              body.push(...formatPyStrArg("        ", "", it, true));
            }
            body.push("    ]");
          } else {
            body.push(`    ${itemsVar} = []`);
          }
          body.push(
            "    board.add_scroll_card(",
            `        ${fmtPyFloat(ann.x_mm, 2)},`,
            `        ${fmtPyFloat(ann.y_mm, 2)},`,
            `        ${fmtPyFloat(ann.w_mm, 2)},`,
            `        ${fmtPyFloat(ann.h_mm, 2)},`
          );
          if (ann.title) {
            body.push(...formatPyStrArg("        ", "title", ann.title, true));
          }
          body.push(
            `        items=${itemsVar},`,
            `        bullet=${pyQuote(ann.bullet || "check")},`,
            "    )"
          );
        } else if (ann.subkind === "equation") {
          const rawEq = stripMathDelimiters(ann.latex || ann.text || "E = mc^2");
          body.push(
            "    board.overlay.text(",
            `        ${fmtPyFloat(ann.x_mm + 0.5 * ann.w_mm, 2)},`,
            `        ${fmtPyFloat(ann.y_mm + 0.5 * ann.h_mm, 2)},`,
            ...formatPyStrArg("        ", "", `$${rawEq}$`, true),
            '        ha="center",',
            '        va="center",',
            "    )"
          );
        } else if (ann.subkind === "arrow" || ann.subkind === "callout") {
          const s = Array.isArray(ann.start_mm)
            ? ann.start_mm
            : [ann.x_mm, ann.y_mm + 0.5 * ann.h_mm];
          const e = Array.isArray(ann.end_mm)
            ? ann.end_mm
            : [ann.x_mm + ann.w_mm, ann.y_mm + 0.5 * ann.h_mm];
          body.push(
            "    board.overlay.annotate(",
            ...formatPyStrArg("        ", "", ann.label || ann.text || "", true),
            `        xy=(${fmtPyFloat(e[0], 2)}, ${fmtPyFloat(e[1], 2)}),`,
            `        xytext=(${fmtPyFloat(s[0], 2)}, ${fmtPyFloat(s[1], 2)}),`,
            '        arrowprops={"arrowstyle": "->"},',
            "    )"
          );
        } else if (ann.badge) {
          body.push(
            "    board.add_badge(",
            `        ${fmtPyFloat(ann.x_mm + 0.5 * ann.w_mm, 2)},`,
            `        ${fmtPyFloat(ann.y_mm + 0.5 * ann.h_mm, 2)},`,
            ...formatPyStrArg("        ", "", ann.text || ann.name, true),
            "    )"
          );
        } else if (ann.text || ann.label) {
          body.push(
            "    board.overlay.text(",
            `        ${fmtPyFloat(ann.x_mm + 0.5 * ann.w_mm, 2)},`,
            `        ${fmtPyFloat(ann.y_mm + 0.5 * ann.h_mm, 2)},`,
            ...formatPyStrArg("        ", "", ann.text || ann.label, true),
            '        ha="center",',
            '        va="center",',
            "    )"
          );
        }
      });

      // Characters on target card axes or board.overlay
      for (const ch of proj.composition.characters) {
        const axTarget =
          (ch.panel_id && cardAxByPanelId[ch.panel_id]) || "board.overlay";
        body.push(
          ...emitPyStickScientistCall("    ", axTarget, ch, presetStr)
        );
      }
    }

    const bodyStr = body.join("\n");
    const imports = [];
    if (bodyStr.includes("np.")) imports.push("import numpy as np");
    imports.push("import xkcd_matchem as xm");

    return [...header, "", ...imports, "", ...body].join("\n").trimEnd() + "\n";
  }

  // ---------------------------------------------------------------------------
  // 13. Public Export Surface (globalThis / window / CommonJS)
  // ---------------------------------------------------------------------------

  const XMComposerEngine = {
    PROJECT_SCHEMA_VERSION,
    MAX_CANVAS_BACKING_PX,
    THEME_PRESETS,
    COLORMAPS,
    COMPOSER_TEMPLATES,
    RESIZE_HANDLES,
    HANDLE_CURSORS,
    SAMPLE_SN2_STRUCTURES,
    SAMPLE_2D_DATASETS,
    DEFAULT_COMPONENT_PRESETS,
    ComposerSessionJS,
    createComposerSessionJS,
    getComposerTemplatesJS,
    getThemePresetJS,
    strokeWeightsJS,
    relativeLuminanceJS,
    wcagContrastRatioJS,
    isDarkBackgroundJS,
    bestContrastTextJS,
    ensureWcagColorJS,
    resolveComposerThemeJS,
    parseMathLatexJS,
    layoutMathEquationJS,
    computeUnifiedAngstromScales,
    renderCompositionCanvasJS,
    exportCompositionSVGJS,
    toProjectCompositionJS,
    fromProjectCompositionJS,
    compositionToPythonJS,
  };

  root.XMComposerEngine = XMComposerEngine;
  if (typeof window !== "undefined") {
    window.XMComposerEngine = XMComposerEngine;
  }
  if (typeof module !== "undefined" && module.exports) {
    module.exports = XMComposerEngine;
  }
})(typeof globalThis !== "undefined" ? globalThis : this);

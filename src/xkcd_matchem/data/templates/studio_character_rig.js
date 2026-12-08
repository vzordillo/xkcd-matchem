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
 * Milestone 4 Shared Browser JS Vector Character, Prop & Icon Engine:
 * - Consumes single-source storytelling_catalog.json (or window.XM_STORYTELLING_CATALOG)
 *   with a complete built-in Apache-2.0 procedural bootstrap fallback.
 * - 7-joint 2D forward-kinematics solver (solveCharacterKinematicsJS) with facing
 *   mirror, +28 deg grip-angled prop sockets, exterior emotes, and tight contours.
 * - Pillar 6 contour-aware speech callout router (routeSpeechCalloutJS) supporting
 *   "line" (default 0.18H-0.40H sw.leader tick), "speech", "thought", "narration".
 * - Dual-backend isotropic Canvas 2D & standalone XML-valid SVG vector renderers
 *   with all 9 light/dark ThemePresets, WCAG 2.1 contrast, 4-tier StrokeHierarchy,
 *   and long-wavelength xkcd hand drift vs precise=true zero-wiggle mode.
 * - PEP-8 (<= 80 col) xm.draw_stick_scientist(...) Python snippet generator.
 */
(function (root) {
  "use strict";

  const DEG2RAD = Math.PI / 180.0;
  const MAX_PY_COL = 78;

  // ---------------------------------------------------------------------------
  // 1. Exact 9 ThemePresets, WCAG 2.1 Contrast & 4-Tier StrokeHierarchy
  // ---------------------------------------------------------------------------

  const THEME_PRESETS = Object.freeze({
    classic: Object.freeze({
      name: "classic",
      font: "Patrick Hand",
      sketch_scale: 1.0,
      sketch_length: 100.0,
      sketch_randomness: 2.0,
      figure_facecolor: "#FFFFFF",
      axes_facecolor: "#FFFFFF",
      ink_color: "#111111",
      linewidth: 1.8,
      font_size: 12.0,
      title_size: 14.0,
      dpi: 160,
    }),
    notebook: Object.freeze({
      name: "notebook",
      font: "Patrick Hand",
      sketch_scale: 0.85,
      sketch_length: 110.0,
      sketch_randomness: 1.8,
      figure_facecolor: "#FFFFFF",
      axes_facecolor: "#FFFFFF",
      ink_color: "#111111",
      linewidth: 1.7,
      font_size: 11.0,
      title_size: 13.0,
      dpi: 140,
    }),
    poster: Object.freeze({
      name: "poster",
      font: "Patrick Hand",
      sketch_scale: 0.8,
      sketch_length: 115.0,
      sketch_randomness: 1.7,
      figure_facecolor: "#FFFFFF",
      axes_facecolor: "#FFFFFF",
      ink_color: "#111111",
      linewidth: 2.2,
      font_size: 13.0,
      title_size: 16.0,
      dpi: 200,
    }),
    minimal: Object.freeze({
      name: "minimal",
      font: "Patrick Hand",
      sketch_scale: 0.45,
      sketch_length: 135.0,
      sketch_randomness: 1.3,
      figure_facecolor: "#FFFFFF",
      axes_facecolor: "#FFFFFF",
      ink_color: "#111111",
      linewidth: 1.5,
      font_size: 11.0,
      title_size: 13.0,
      dpi: 160,
    }),
    dark_chalk: Object.freeze({
      name: "dark_chalk",
      font: "Patrick Hand",
      sketch_scale: 1.05,
      sketch_length: 95.0,
      sketch_randomness: 2.1,
      figure_facecolor: "#181C24",
      axes_facecolor: "#181C24",
      ink_color: "#F2EFE9",
      linewidth: 1.9,
      font_size: 12.0,
      title_size: 14.0,
      dpi: 160,
    }),
    blueprint: Object.freeze({
      name: "blueprint",
      font: "Patrick Hand",
      sketch_scale: 0.85,
      sketch_length: 110.0,
      sketch_randomness: 1.7,
      figure_facecolor: "#163A5F",
      axes_facecolor: "#163A5F",
      ink_color: "#F0F6FC",
      linewidth: 1.8,
      font_size: 12.0,
      title_size: 14.0,
      dpi: 160,
    }),
    talk_16x9: Object.freeze({
      name: "talk_16x9",
      font: "Patrick Hand",
      sketch_scale: 0.85,
      sketch_length: 115.0,
      sketch_randomness: 1.6,
      figure_facecolor: "#FFFFFF",
      axes_facecolor: "#FFFFFF",
      ink_color: "#111111",
      linewidth: 2.2,
      font_size: 14.5,
      title_size: 18.0,
      dpi: 180,
    }),
    talk_dark: Object.freeze({
      name: "talk_dark",
      font: "Patrick Hand",
      sketch_scale: 0.95,
      sketch_length: 105.0,
      sketch_randomness: 1.8,
      figure_facecolor: "#181C24",
      axes_facecolor: "#181C24",
      ink_color: "#F2EFE9",
      linewidth: 2.2,
      font_size: 14.5,
      title_size: 18.0,
      dpi: 180,
    }),
    graphical_abstract: Object.freeze({
      name: "graphical_abstract",
      font: "Patrick Hand",
      sketch_scale: 0.75,
      sketch_length: 120.0,
      sketch_randomness: 1.5,
      figure_facecolor: "#FFFFFF",
      axes_facecolor: "#FFFFFF",
      ink_color: "#111111",
      linewidth: 1.6,
      font_size: 10.5,
      title_size: 12.5,
      dpi: 300,
    }),
  });

  function round2(val) {
    return Math.round(Number(val) * 100) / 100;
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
    const w = Math.max(0.0, Math.min(1.0, Number(weightB)));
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
    const bestCol = darkCr >= lightCr ? dark : light;
    const bestCr = Math.max(darkCr, lightCr);
    if (bestCr >= 4.5) return bestCol;
    return wcagContrastRatioJS("#000000", bgColor) >=
      wcagContrastRatioJS("#FFFFFF", bgColor)
      ? "#000000"
      : "#FFFFFF";
  }

  function ensureWcagColorJS(fgColor, bgColor, minRatio) {
    const ratio = minRatio == null ? 4.5 : Number(minRatio);
    const fgHex = rgbToHex(parseHexRgb(fgColor));
    if (wcagContrastRatioJS(fgHex, bgColor) >= ratio) {
      return fgHex;
    }
    let target = isDarkBackgroundJS(bgColor) ? "#FFFFFF" : "#111111";
    if (wcagContrastRatioJS(target, bgColor) < ratio) {
      target =
        wcagContrastRatioJS("#FFFFFF", bgColor) >=
        wcagContrastRatioJS("#000000", bgColor)
          ? "#FFFFFF"
          : "#000000";
    }
    if (wcagContrastRatioJS(target, bgColor) <= ratio) {
      return target;
    }
    let lo = 0.0;
    let hi = 1.0;
    for (let i = 0; i < 18; i += 1) {
      const mid = 0.5 * (lo + hi);
      const cand = blendColorsJS(fgHex, target, mid);
      if (wcagContrastRatioJS(cand, bgColor) >= ratio) {
        hi = mid;
      } else {
        lo = mid;
      }
    }
    return blendColorsJS(fgHex, target, hi);
  }

  function getThemePresetJS(presetNameOrObj) {
    if (
      presetNameOrObj &&
      typeof presetNameOrObj === "object" &&
      presetNameOrObj.ink_color
    ) {
      return presetNameOrObj;
    }
    const key = String(presetNameOrObj || "classic")
      .trim()
      .toLowerCase();
    if (Object.prototype.hasOwnProperty.call(THEME_PRESETS, key)) {
      return THEME_PRESETS[key];
    }
    const payloadPresets =
      (root && root.XM_PAYLOAD && root.XM_PAYLOAD.presets_table) ||
      (typeof window !== "undefined" &&
        window.XM_PAYLOAD &&
        window.XM_PAYLOAD.presets_table);
    if (payloadPresets && payloadPresets[key]) {
      return payloadPresets[key];
    }
    throw new Error(
      `Unknown theme preset "${presetNameOrObj}". Available: ${Object.keys(
        THEME_PRESETS
      ).join(", ")}`
    );
  }

  function strokeWeightsJS(presetOrLinewidth) {
    const base =
      typeof presetOrLinewidth === "number"
        ? Number(presetOrLinewidth)
        : Number(getThemePresetJS(presetOrLinewidth).linewidth);
    return {
      primary: round2(base),
      frame: round2(Math.max(base, base * 1.06)),
      overlay: round2(Math.max(1.05, base * 0.7)),
      guide: round2(Math.max(0.75, base * 0.52)),
      leader: round2(Math.max(0.9, base * 0.6)),
    };
  }

  function resolveThemeContextJS(themeOpts) {
    const opts = themeOpts || {};
    const preset = getThemePresetJS(opts.preset || "classic");
    const bg = String(
      opts.background || opts.axesFacecolor || preset.axes_facecolor
    );
    const figBg = String(
      opts.figureFacecolor || opts.background || preset.figure_facecolor
    );
    const dark = isDarkBackgroundJS(bg);
    const rawInk = String(opts.ink || opts.color || preset.ink_color);
    const ink = ensureWcagColorJS(rawInk, bg, 4.5);
    const defaultAccent = dark ? "#56B4E9" : "#0072B2";
    const accent = ensureWcagColorJS(
      String(opts.accent || defaultAccent),
      bg,
      3.5
    );
    const surface = String(
      opts.surface ||
        (bg.toLowerCase() === "#163a5f"
          ? "#1E4976"
          : dark
          ? blendColorsJS(bg, ink, 0.12)
          : "#F5F2EB")
    );
    const guide =
      bg.toLowerCase() === "#163a5f"
        ? "#64B5F6"
        : dark
        ? "#94A3B8"
        : "#5A6270";
    const sw = strokeWeightsJS(
      opts.linewidth != null ? Number(opts.linewidth) : preset
    );
    const precise = Boolean(opts.precise) || opts.wiggle === 0;
    const wiggle = precise
      ? 0.0
      : opts.wiggle != null
      ? Math.max(0.0, Number(opts.wiggle))
      : Number(preset.sketch_scale);
    const fontFamily = String(
      opts.fontFamily || preset.font || "Patrick Hand"
    );
    return {
      presetName: preset.name,
      preset,
      bg,
      figBg,
      dark,
      ink,
      accent,
      surface,
      guide,
      sw,
      precise,
      wiggle,
      sketchLength: Number(preset.sketch_length || 100.0),
      fontFamily,
      fontSize: Number(opts.fontSize || preset.font_size || 12.0),
    };
  }

  function resolveColorRoleJS(role, themeCtx, fillRefColor) {
    if (role == null) return "none";
    const key = String(role).trim();
    const low = key.toLowerCase();
    if (!key || low === "none" || low === "transparent") return "none";
    if (low === "ink" || low === "primary") return themeCtx.ink;
    if (low === "bg" || low === "background" || low === "paper") {
      return themeCtx.bg;
    }
    if (low === "surface" || low === "card") return themeCtx.surface;
    if (low === "accent" || low === "series") return themeCtx.accent;
    if (low === "accent_warm" || low === "warm" || low === "orange") {
      return ensureWcagColorJS("#E69F00", themeCtx.bg, 3.5);
    }
    if (low === "accent_secondary" || low === "vermilion") {
      return ensureWcagColorJS("#D55E00", themeCtx.bg, 3.5);
    }
    if (low === "accent_green" || low === "emerald") {
      return ensureWcagColorJS("#009E73", themeCtx.bg, 3.5);
    }
    if (low === "guide" || low === "muted") return themeCtx.guide;
    if (low === "contrast_text") {
      const ref =
        fillRefColor && fillRefColor !== "none" ? fillRefColor : themeCtx.bg;
      return bestContrastTextJS(ref, themeCtx.ink, "#FFFFFF");
    }
    if (key.startsWith("#")) {
      if (themeCtx.dark) {
        if (low === "#000000" || low === "#111111") return themeCtx.ink;
        if (low === "#ffffff" || low === "#f5f5f5") return themeCtx.surface;
        return ensureWcagColorJS(key, themeCtx.bg, 3.5);
      }
      return key;
    }
    return themeCtx.ink;
  }

  function resolveStrokeWidthJS(tier, themeCtx, scaleFactor) {
    const key = String(tier || "primary")
      .trim()
      .toLowerCase();
    const sw = themeCtx.sw;
    let base = sw.primary;
    if (key === "frame") base = sw.frame;
    else if (key === "overlay" || key === "secondary") base = sw.overlay;
    else if (key === "leader" || key === "annotation") base = sw.leader;
    else if (key === "guide" || key === "reference") base = sw.guide;
    else if (key === "none") return 0.0;
    const mult = scaleFactor == null ? 1.0 : Number(scaleFactor);
    return round2(base * mult);
  }

  // ---------------------------------------------------------------------------
  // 2. Built-In Procedural Apache-2.0 Bootstrap Catalog (1:1 Schema Fallback)
  // ---------------------------------------------------------------------------

  const BOOTSTRAP_STORYTELLING_CATALOG = /* @xm-standalone-start:null */ {
    schema_version: "1.0",
    license: "Apache-2.0",
    provenance:
      "100% original procedural 2D geometric coordinates authored for xkcd-matchem.",
    skeleton: {
      ground_y: 0.0,
      top_y: 1.0,
      hip: [0.0, 0.38],
      neck: [0.0, 0.76],
      head_center: [0.0, 0.88],
      head_radius: 0.12,
      upper_arm: 0.17,
      lower_arm: 0.16,
      upper_leg: 0.2,
      lower_leg: 0.19,
    },
    angle_convention: {
      limb_zero: "downward",
      positive_direction: "forward_ccw",
      distal_mode: "relative",
      torso_zero: "upward",
      head_tilt_mode: "relative_to_torso",
      facing_default: "right",
    },
    character_aliases: {
      theorist: "computationalist",
      experimentalist: "spectroscopist",
    },
    characters: {
      cueball: {
        label: "Cueball",
        category: "classic",
        hair: "none",
        accessory: "none",
        clothing: "none",
      },
      ponytail: {
        label: "Ponytail",
        category: "classic",
        hair: "ponytail",
        accessory: "none",
        clothing: "none",
      },
      megan: {
        label: "Megan",
        category: "classic",
        hair: "short_bob",
        accessory: "none",
        clothing: "none",
      },
      beret: {
        label: "Beret",
        category: "classic",
        hair: "none",
        accessory: "beret",
        clothing: "none",
      },
      goggles: {
        label: "Goggles",
        category: "classic",
        hair: "none",
        accessory: "safety_goggles",
        clothing: "lab_coat",
      },
      researcher: {
        label: "Researcher",
        category: "scientific_role",
        hair: "wavy_shoulder",
        accessory: "round_glasses",
        clothing: "lab_coat",
      },
      professor: {
        label: "Professor",
        category: "scientific_role",
        hair: "side_part",
        accessory: "rect_glasses",
        clothing: "collar_tie",
      },
      grad_student: {
        label: "Grad Student",
        category: "scientific_role",
        hair: "spiky",
        accessory: "round_glasses",
        clothing: "id_badge",
      },
      lab_scientist: {
        label: "Lab Scientist",
        category: "scientific_role",
        hair: "top_bun",
        accessory: "safety_goggles",
        clothing: "lab_coat",
      },
      computationalist: {
        label: "Computationalist",
        aliases: ["theorist"],
        category: "scientific_role",
        hair: "curly_crown",
        accessory: "rect_glasses",
        clothing: "none",
      },
      engineer: {
        label: "Engineer",
        category: "scientific_role",
        hair: "short_bob",
        accessory: "hard_hat",
        clothing: "id_badge",
      },
      technician: {
        label: "Technician",
        category: "scientific_role",
        hair: "side_part",
        accessory: "face_shield",
        clothing: "lab_apron",
      },
      reviewer: {
        label: "Reviewer",
        category: "scientific_role",
        hair: "none",
        accessory: "rect_glasses",
        clothing: "collar_tie",
      },
      presenter: {
        label: "Presenter",
        category: "scientific_role",
        hair: "ponytail",
        accessory: "headset",
        clothing: "id_badge",
      },
      audience_member: {
        label: "Audience Member",
        category: "scientific_role",
        hair: "curly_crown",
        accessory: "none",
        clothing: "none",
      },
      spectroscopist: {
        label: "Spectroscopist",
        aliases: ["experimentalist"],
        category: "scientific_role",
        hair: "wavy_shoulder",
        accessory: "safety_goggles",
        clothing: "gloves",
      },
      safety_lead: {
        label: "Safety Lead",
        category: "scientific_role",
        hair: "top_bun",
        accessory: "hard_hat",
        clothing: "lab_coat",
      },
    },
    hairstyles: {
      none: { coord_space: "head_local", primitives: [] },
      ponytail: {
        coord_space: "head_local",
        primitives: [
          {
            kind: "polyline",
            points: [
              [0.085, 0.068],
              [0.012, 0.118],
              [-0.104, 0.042],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "primary",
          },
          {
            kind: "polyline",
            points: [
              [-0.104, 0.038],
              [-0.176, 0.028],
              [-0.205, -0.038],
              [-0.16, -0.104],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "primary",
          },
        ],
      },
      short_bob: {
        coord_space: "head_local",
        primitives: [
          {
            kind: "polyline",
            points: [
              [0.095, 0.056],
              [0.03, 0.124],
              [-0.058, 0.122],
              [-0.118, 0.058],
              [-0.132, -0.065],
              [-0.095, -0.112],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "primary",
          },
        ],
      },
      curly_crown: {
        coord_space: "head_local",
        primitives: [
          {
            kind: "arc",
            cx: -0.075,
            cy: 0.105,
            rx: 0.036,
            ry: 0.036,
            theta1: 20,
            theta2: 245,
            color_role: "ink",
            stroke_tier: "primary",
          },
          {
            kind: "arc",
            cx: -0.015,
            cy: 0.126,
            rx: 0.038,
            ry: 0.038,
            theta1: 0,
            theta2: 210,
            color_role: "ink",
            stroke_tier: "primary",
          },
          {
            kind: "arc",
            cx: 0.052,
            cy: 0.112,
            rx: 0.035,
            ry: 0.035,
            theta1: -20,
            theta2: 185,
            color_role: "ink",
            stroke_tier: "primary",
          },
        ],
      },
      top_bun: {
        coord_space: "head_local",
        primitives: [
          {
            kind: "circle",
            cx: -0.078,
            cy: 0.128,
            r: 0.042,
            fill_role: "bg",
            stroke_role: "ink",
            color_role: "ink",
            stroke_tier: "primary",
          },
          {
            kind: "polyline",
            points: [
              [0.076, 0.076],
              [0.0, 0.122],
              [-0.088, 0.086],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "overlay",
          },
        ],
      },
      spiky: {
        coord_space: "head_local",
        primitives: [
          {
            kind: "polyline",
            points: [
              [-0.095, 0.072],
              [-0.125, 0.138],
              [-0.055, 0.108],
              [-0.042, 0.165],
              [0.012, 0.116],
              [0.046, 0.162],
              [0.074, 0.104],
              [0.115, 0.128],
              [0.092, 0.068],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "primary",
          },
        ],
      },
      wavy_shoulder: {
        coord_space: "head_local",
        primitives: [
          {
            kind: "polyline",
            points: [
              [0.094, 0.062],
              [0.018, 0.125],
              [-0.078, 0.114],
              [-0.126, 0.045],
              [-0.146, -0.036],
              [-0.122, -0.098],
              [-0.15, -0.155],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "primary",
          },
        ],
      },
      side_part: {
        coord_space: "head_local",
        primitives: [
          {
            kind: "polyline",
            points: [
              [-0.104, 0.052],
              [-0.048, 0.124],
              [0.036, 0.126],
              [0.102, 0.078],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "primary",
          },
          {
            kind: "polyline",
            points: [
              [-0.038, 0.12],
              [0.015, 0.088],
              [0.088, 0.09],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "overlay",
          },
        ],
      },
    },
    accessories: {
      none: { coord_space: "head_local", primitives: [] },
      beret: {
        coord_space: "head_local",
        primitives: [
          {
            kind: "ellipse",
            cx: -0.016,
            cy: 0.114,
            rx: 0.132,
            ry: 0.048,
            angle_deg: 11,
            fill_role: "ink",
            stroke_role: "ink",
            color_role: "ink",
            stroke_tier: "primary",
          },
          {
            kind: "polyline",
            points: [
              [-0.026, 0.156],
              [-0.044, 0.188],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "primary",
          },
        ],
      },
      safety_goggles: {
        coord_space: "head_local",
        primitives: [
          {
            kind: "polyline",
            points: [
              [-0.116, 0.018],
              [-0.018, 0.018],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "polyline",
            points: [
              [-0.018, 0.04],
              [0.112, 0.04],
              [0.112, -0.014],
              [-0.018, -0.014],
            ],
            closed: true,
            fill_role: "surface",
            stroke_role: "ink",
            color_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "polyline",
            points: [
              [0.046, 0.04],
              [0.046, -0.014],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "guide",
          },
        ],
      },
      round_glasses: {
        coord_space: "head_local",
        primitives: [
          {
            kind: "circle",
            cx: 0.022,
            cy: 0.014,
            r: 0.028,
            fill_role: "none",
            stroke_role: "ink",
            color_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "circle",
            cx: 0.084,
            cy: 0.014,
            r: 0.026,
            fill_role: "none",
            stroke_role: "ink",
            color_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "polyline",
            points: [
              [0.05, 0.016],
              [0.058, 0.016],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "polyline",
            points: [
              [-0.042, 0.02],
              [-0.006, 0.016],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "guide",
          },
        ],
      },
      rect_glasses: {
        coord_space: "head_local",
        primitives: [
          {
            kind: "polyline",
            points: [
              [-0.004, 0.032],
              [0.048, 0.032],
              [0.048, -0.006],
              [-0.004, -0.006],
            ],
            closed: true,
            fill_role: "none",
            stroke_role: "ink",
            color_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "polyline",
            points: [
              [0.06, 0.032],
              [0.108, 0.032],
              [0.108, -0.006],
              [0.06, -0.006],
            ],
            closed: true,
            fill_role: "none",
            stroke_role: "ink",
            color_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "polyline",
            points: [
              [0.048, 0.016],
              [0.06, 0.016],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "overlay",
          },
        ],
      },
      hard_hat: {
        coord_space: "head_local",
        primitives: [
          {
            kind: "arc",
            cx: 0.0,
            cy: 0.068,
            rx: 0.128,
            ry: 0.095,
            theta1: 0,
            theta2: 180,
            fill_role: "surface",
            stroke_role: "ink",
            color_role: "ink",
            stroke_tier: "primary",
          },
          {
            kind: "polyline",
            points: [
              [-0.142, 0.068],
              [0.158, 0.068],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "primary",
          },
        ],
      },
      face_shield: {
        coord_space: "head_local",
        primitives: [
          {
            kind: "polyline",
            points: [
              [-0.118, 0.064],
              [0.128, 0.064],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "polyline",
            points: [
              [0.118, 0.064],
              [0.136, -0.095],
              [0.052, -0.112],
            ],
            closed: false,
            color_role: "guide",
            stroke_tier: "overlay",
          },
        ],
      },
      headset: {
        coord_space: "head_local",
        primitives: [
          {
            kind: "arc",
            cx: -0.008,
            cy: 0.02,
            rx: 0.126,
            ry: 0.126,
            theta1: 35,
            theta2: 175,
            color_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "circle",
            cx: -0.016,
            cy: -0.008,
            r: 0.022,
            fill_role: "ink",
            stroke_role: "ink",
            color_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "polyline",
            points: [
              [-0.006, -0.018],
              [0.048, -0.062],
              [0.088, -0.058],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "leader",
          },
        ],
      },
    },
    clothing: {
      none: { coord_space: "torso_figure", primitives: [] },
      lab_coat: {
        coord_space: "torso_figure",
        primitives: [
          {
            kind: "polyline",
            points: [
              [0.0, 0.73],
              [-0.082, 0.42],
              [-0.045, 0.31],
              [0.056, 0.31],
              [0.084, 0.42],
              [0.0, 0.73],
            ],
            closed: true,
            fill_role: "surface",
            stroke_role: "ink",
            color_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "polyline",
            points: [
              [0.0, 0.73],
              [0.018, 0.31],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "guide",
          },
        ],
      },
      gloves: {
        coord_space: "hands",
        primitives: [
          {
            kind: "circle",
            socket: "left_hand",
            cx: 0.0,
            cy: 0.0,
            r: 0.022,
            fill_role: "accent",
            stroke_role: "ink",
            color_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "circle",
            socket: "right_hand",
            cx: 0.0,
            cy: 0.0,
            r: 0.022,
            fill_role: "accent",
            stroke_role: "ink",
            color_role: "ink",
            stroke_tier: "overlay",
          },
        ],
      },
      id_badge: {
        coord_space: "torso_figure",
        primitives: [
          {
            kind: "polyline",
            points: [
              [-0.024, 0.74],
              [0.018, 0.64],
              [0.032, 0.74],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "leader",
          },
          {
            kind: "polyline",
            points: [
              [0.002, 0.64],
              [0.038, 0.64],
              [0.038, 0.585],
              [0.002, 0.585],
            ],
            closed: true,
            fill_role: "surface",
            stroke_role: "ink",
            color_role: "ink",
            stroke_tier: "overlay",
          },
        ],
      },
      collar_tie: {
        coord_space: "torso_figure",
        primitives: [
          {
            kind: "polyline",
            points: [
              [0.0, 0.735],
              [0.024, 0.61],
              [0.008, 0.555],
              [-0.008, 0.61],
            ],
            closed: true,
            fill_role: "accent",
            stroke_role: "ink",
            color_role: "ink",
            stroke_tier: "overlay",
          },
        ],
      },
      lab_apron: {
        coord_space: "torso_figure",
        primitives: [
          {
            kind: "polyline",
            points: [
              [-0.052, 0.66],
              [0.058, 0.66],
              [0.072, 0.28],
              [-0.064, 0.28],
            ],
            closed: true,
            fill_role: "surface",
            stroke_role: "ink",
            color_role: "ink",
            stroke_tier: "overlay",
          },
        ],
      },
    },
    poses: {
      stand: {
        torso_lean_deg: 0,
        head_tilt_deg: 0,
        left_arm: [-24, 6],
        right_arm: [24, -6],
        left_leg: [-13, 0],
        right_leg: [13, 0],
      },
      sit: {
        hip_offset: [0.0, -0.09],
        torso_lean_deg: 2,
        head_tilt_deg: 0,
        left_arm: [18, 42],
        right_arm: [26, 48],
        left_leg: [82, -80],
        right_leg: [88, -86],
      },
      walk: {
        torso_lean_deg: 4,
        head_tilt_deg: 0,
        left_arm: [28, 16],
        right_arm: [-24, 14],
        left_leg: [-22, -10],
        right_leg: [26, -12],
      },
      run: {
        torso_lean_deg: 14,
        head_tilt_deg: -4,
        left_arm: [54, 62],
        right_arm: [-46, 58],
        left_leg: [-38, -42],
        right_leg: [48, -28],
      },
      think: {
        torso_lean_deg: 2,
        head_tilt_deg: 6,
        left_arm: [-22, 48],
        right_arm: [28, 152],
        left_leg: [-12, 0],
        right_leg: [12, 0],
      },
      explain: {
        torso_lean_deg: 2,
        head_tilt_deg: 2,
        left_arm: [-26, 36],
        right_arm: [56, 32],
        left_leg: [-13, 0],
        right_leg: [14, 0],
      },
      read: {
        torso_lean_deg: 5,
        head_tilt_deg: -12,
        left_arm: [34, 48],
        right_arm: [42, 46],
        left_leg: [-12, 0],
        right_leg: [12, 0],
      },
      write: {
        torso_lean_deg: 6,
        head_tilt_deg: -8,
        left_arm: [26, 42],
        right_arm: [48, 44],
        left_leg: [-12, 0],
        right_leg: [13, 0],
      },
      point: {
        torso_lean_deg: 2,
        head_tilt_deg: 2,
        left_arm: [-24, 6],
        right_arm: [78, 18],
        left_leg: [-13, 0],
        right_leg: [14, 0],
      },
      point_up: {
        torso_lean_deg: 0,
        head_tilt_deg: 10,
        left_arm: [-24, 6],
        right_arm: [108, 28],
        left_leg: [-13, 0],
        right_leg: [13, 0],
      },
      point_down: {
        torso_lean_deg: 4,
        head_tilt_deg: -10,
        left_arm: [-24, 6],
        right_arm: [42, 8],
        left_leg: [-13, 0],
        right_leg: [14, 0],
      },
      present: {
        torso_lean_deg: 1,
        head_tilt_deg: 3,
        left_arm: [-34, 24],
        right_arm: [74, 24],
        left_leg: [-14, 0],
        right_leg: [15, 0],
      },
      whiteboard: {
        torso_lean_deg: 4,
        head_tilt_deg: 6,
        left_arm: [-24, 8],
        right_arm: [96, 26],
        left_leg: [-12, 0],
        right_leg: [15, 0],
      },
      operate_lab: {
        torso_lean_deg: 4,
        head_tilt_deg: -6,
        left_arm: [36, 44],
        right_arm: [52, 38],
        left_leg: [-13, 0],
        right_leg: [13, 0],
      },
      computer: {
        torso_lean_deg: 5,
        head_tilt_deg: -4,
        left_arm: [36, 52],
        right_arm: [42, 48],
        left_leg: [-12, 0],
        right_leg: [12, 0],
      },
      hold_one: {
        torso_lean_deg: 1,
        head_tilt_deg: 0,
        left_arm: [-24, 6],
        right_arm: [46, 48],
        left_leg: [-13, 0],
        right_leg: [13, 0],
      },
      hold_both: {
        torso_lean_deg: 1,
        head_tilt_deg: 0,
        left_arm: [-44, -46],
        right_arm: [44, 46],
        left_leg: [-14, 0],
        right_leg: [14, 0],
      },
      discuss: {
        torso_lean_deg: 3,
        head_tilt_deg: 2,
        left_arm: [24, 44],
        right_arm: [48, 36],
        left_leg: [-13, 0],
        right_leg: [14, 0],
      },
      argue: {
        torso_lean_deg: 8,
        head_tilt_deg: 4,
        left_arm: [-36, 46],
        right_arm: [88, 22],
        left_leg: [-16, 0],
        right_leg: [18, 0],
      },
      inspect: {
        torso_lean_deg: 10,
        head_tilt_deg: -10,
        left_arm: [-24, 8],
        right_arm: [54, 58],
        left_leg: [-14, 0],
        right_leg: [15, 0],
      },
      cheer: {
        torso_lean_deg: 0,
        head_tilt_deg: 6,
        left_arm: [-112, -24],
        right_arm: [112, 24],
        left_leg: [-16, 0],
        right_leg: [16, 0],
      },
      celebrate: {
        alias_of: "cheer",
        torso_lean_deg: 0,
        head_tilt_deg: 6,
        left_arm: [-112, -24],
        right_arm: [112, 24],
        left_leg: [-16, 0],
        right_leg: [16, 0],
      },
      frustrated: {
        torso_lean_deg: 6,
        head_tilt_deg: -8,
        left_arm: [-56, -82],
        right_arm: [56, 82],
        left_leg: [-15, 0],
        right_leg: [15, 0],
      },
      shrug: {
        torso_lean_deg: 0,
        head_tilt_deg: 4,
        left_arm: [-58, -56],
        right_arm: [58, 56],
        left_leg: [-14, 0],
        right_leg: [14, 0],
      },
      wave: {
        torso_lean_deg: 0,
        head_tilt_deg: 3,
        left_arm: [-24, 6],
        right_arm: [132, 28],
        left_leg: [-13, 0],
        right_leg: [13, 0],
      },
      facepalm: {
        torso_lean_deg: 8,
        head_tilt_deg: -14,
        left_arm: [-24, 6],
        right_arm: [40, 146],
        left_leg: [-13, 0],
        right_leg: [13, 0],
      },
      carry: {
        torso_lean_deg: -3,
        head_tilt_deg: 2,
        left_arm: [38, 52],
        right_arm: [44, 50],
        left_leg: [-14, -4],
        right_leg: [16, -4],
      },
      microscope: {
        torso_lean_deg: 12,
        head_tilt_deg: -14,
        left_arm: [34, 42],
        right_arm: [44, 40],
        left_leg: [-13, 0],
        right_leg: [14, 0],
      },
      teach: {
        torso_lean_deg: 2,
        head_tilt_deg: 4,
        left_arm: [26, 40],
        right_arm: [104, 20],
        left_leg: [-13, 0],
        right_leg: [14, 0],
      },
      eureka: {
        torso_lean_deg: -2,
        head_tilt_deg: 8,
        left_arm: [-38, 28],
        right_arm: [112, 26],
        left_leg: [-15, 0],
        right_leg: [16, 0],
      },
    },
    expression_aliases: {
      "?": "curious",
      "??": "confused",
      "!": "surprised",
      sparkles: "excited",
      sweat: "worried",
      zzz: "exhausted",
      anger: "frustrated",
      idea: "eureka",
    },
    expressions: {
      neutral: {
        coord_space: "head_local",
        head_tilt_delta_deg: 0,
        torso_lean_delta_deg: 0,
        primitives: [],
      },
      curious: {
        coord_space: "head_local",
        head_tilt_delta_deg: 7,
        torso_lean_delta_deg: 0,
        primitives: [
          {
            kind: "text",
            x: 0.165,
            y: 0.145,
            text: "?",
            size_scale: 0.125,
            color_role: "ink",
          },
        ],
      },
      confused: {
        coord_space: "head_local",
        head_tilt_delta_deg: -8,
        torso_lean_delta_deg: 0,
        primitives: [
          {
            kind: "text",
            x: 0.18,
            y: 0.15,
            text: "??",
            size_scale: 0.115,
            color_role: "ink",
          },
        ],
      },
      excited: {
        coord_space: "head_local",
        head_tilt_delta_deg: 5,
        torso_lean_delta_deg: 0,
        primitives: [
          {
            kind: "polyline",
            points: [
              [0.155, 0.135],
              [0.195, 0.175],
            ],
            closed: false,
            color_role: "accent",
            stroke_tier: "leader",
          },
          {
            kind: "polyline",
            points: [
              [0.142, 0.172],
              [0.178, 0.215],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "leader",
          },
          {
            kind: "polyline",
            points: [
              [0.172, 0.108],
              [0.216, 0.124],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "leader",
          },
        ],
      },
      skeptical: {
        coord_space: "head_local",
        head_tilt_delta_deg: -5,
        torso_lean_delta_deg: -2,
        primitives: [
          {
            kind: "polyline",
            points: [
              [0.025, 0.048],
              [0.072, 0.064],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "overlay",
          },
        ],
      },
      surprised: {
        coord_space: "head_local",
        head_tilt_delta_deg: 4,
        torso_lean_delta_deg: -3,
        primitives: [
          {
            kind: "text",
            x: 0.162,
            y: 0.155,
            text: "!",
            size_scale: 0.135,
            color_role: "ink",
          },
        ],
      },
      worried: {
        coord_space: "head_local",
        head_tilt_delta_deg: -4,
        torso_lean_delta_deg: 3,
        primitives: [
          {
            kind: "polyline",
            points: [
              [-0.148, 0.095],
              [-0.168, 0.042],
              [-0.132, 0.042],
            ],
            closed: true,
            fill_role: "accent",
            stroke_role: "ink",
            color_role: "ink",
            stroke_tier: "leader",
          },
        ],
      },
      exhausted: {
        coord_space: "head_local",
        head_tilt_delta_deg: -12,
        torso_lean_delta_deg: 9,
        primitives: [
          {
            kind: "text",
            x: 0.175,
            y: 0.145,
            text: "zzz",
            size_scale: 0.095,
            color_role: "guide",
          },
        ],
      },
      frustrated: {
        coord_space: "head_local",
        head_tilt_delta_deg: -3,
        torso_lean_delta_deg: 4,
        primitives: [
          {
            kind: "polyline",
            points: [
              [0.145, 0.145],
              [0.168, 0.162],
              [0.152, 0.186],
            ],
            closed: false,
            color_role: "accent_secondary",
            stroke_tier: "leader",
          },
          {
            kind: "polyline",
            points: [
              [0.196, 0.145],
              [0.174, 0.162],
              [0.188, 0.186],
            ],
            closed: false,
            color_role: "accent_secondary",
            stroke_tier: "leader",
          },
        ],
      },
      eureka: {
        coord_space: "head_local",
        head_tilt_delta_deg: 6,
        torso_lean_delta_deg: -2,
        primitives: [
          {
            kind: "circle",
            cx: 0.168,
            cy: 0.185,
            r: 0.036,
            fill_role: "accent_warm",
            stroke_role: "ink",
            color_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "polyline",
            points: [
              [0.156, 0.148],
              [0.18, 0.148],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "leader",
          },
          {
            kind: "polyline",
            points: [
              [0.168, 0.232],
              [0.168, 0.256],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "leader",
          },
        ],
      },
    },
    prop_aliases: {
      coffee: "coffee_mug",
      crystal_model: "molecular_model",
    },
    props: {
      pointer: {
        grip_mode: "forearm",
        grip_offset_deg: 28.0,
        primitives: [
          {
            kind: "polyline",
            points: [
              [-0.02, 0.0],
              [0.035, 0.0],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "frame",
          },
          {
            kind: "polyline",
            points: [
              [0.035, 0.0],
              [0.275, 0.0],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "circle",
            cx: 0.282,
            cy: 0.0,
            r: 0.012,
            fill_role: "accent",
            stroke_role: "ink",
            color_role: "ink",
            stroke_tier: "leader",
          },
        ],
      },
      laser_pointer: {
        grip_mode: "forearm",
        grip_offset_deg: 28.0,
        primitives: [
          {
            kind: "polyline",
            points: [
              [-0.015, -0.012],
              [0.068, -0.012],
              [0.068, 0.012],
              [-0.015, 0.012],
            ],
            closed: true,
            fill_role: "surface",
            stroke_role: "ink",
            color_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "polyline",
            points: [
              [0.072, 0.0],
              [0.245, 0.0],
            ],
            closed: false,
            dashed: true,
            color_role: "accent_secondary",
            stroke_tier: "leader",
          },
          {
            kind: "circle",
            cx: 0.252,
            cy: 0.0,
            r: 0.014,
            fill_role: "accent_secondary",
            stroke_role: "ink",
            color_role: "ink",
            stroke_tier: "leader",
          },
        ],
      },
      flask: {
        grip_mode: "upright",
        grip_offset_deg: 0.0,
        primitives: [
          {
            kind: "polyline",
            points: [
              [-0.042, -0.02],
              [-0.056, -0.078],
              [0.056, -0.078],
              [0.042, -0.02],
            ],
            closed: true,
            fill_role: "accent",
            stroke_role: "none",
            alpha: 0.75,
            stroke_tier: "overlay",
          },
          {
            kind: "polyline",
            points: [
              [-0.018, 0.062],
              [-0.018, 0.02],
              [-0.058, -0.078],
              [0.058, -0.078],
              [0.018, 0.02],
              [0.018, 0.062],
            ],
            closed: true,
            fill_role: "none",
            stroke_role: "ink",
            color_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "polyline",
            points: [
              [-0.026, 0.062],
              [0.026, 0.062],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "primary",
          },
        ],
      },
      beaker: {
        grip_mode: "upright",
        grip_offset_deg: 0.0,
        primitives: [
          {
            kind: "polyline",
            points: [
              [-0.044, -0.008],
              [-0.044, -0.074],
              [0.044, -0.074],
              [0.044, -0.008],
            ],
            closed: true,
            fill_role: "accent",
            stroke_role: "none",
            alpha: 0.72,
            stroke_tier: "overlay",
          },
          {
            kind: "polyline",
            points: [
              [-0.052, 0.054],
              [-0.046, 0.046],
              [-0.046, -0.076],
              [0.046, -0.076],
              [0.046, 0.054],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "overlay",
          },
        ],
      },
      test_tube: {
        grip_mode: "upright",
        grip_offset_deg: 14.0,
        primitives: [
          {
            kind: "polyline",
            points: [
              [-0.016, 0.056],
              [-0.016, -0.062],
              [0.0, -0.078],
              [0.016, -0.062],
              [0.016, 0.056],
            ],
            closed: false,
            fill_role: "surface",
            stroke_role: "ink",
            color_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "polyline",
            points: [
              [-0.024, 0.056],
              [0.024, 0.056],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "primary",
          },
        ],
      },
      pipette: {
        grip_mode: "forearm",
        grip_offset_deg: -52.0,
        primitives: [
          {
            kind: "polyline",
            points: [
              [-0.014, 0.052],
              [0.014, 0.052],
              [0.012, -0.018],
              [0.003, -0.088],
              [-0.003, -0.088],
              [-0.012, -0.018],
            ],
            closed: true,
            fill_role: "surface",
            stroke_role: "ink",
            color_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "polyline",
            points: [
              [-0.018, 0.068],
              [0.018, 0.068],
            ],
            closed: false,
            color_role: "accent",
            stroke_tier: "primary",
          },
        ],
      },
      sample_vial: {
        grip_mode: "upright",
        grip_offset_deg: 0.0,
        primitives: [
          {
            kind: "polyline",
            points: [
              [-0.024, 0.036],
              [0.024, 0.036],
              [0.024, -0.056],
              [-0.024, -0.056],
            ],
            closed: true,
            fill_role: "surface",
            stroke_role: "ink",
            color_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "polyline",
            points: [
              [-0.026, 0.052],
              [0.026, 0.052],
              [0.026, 0.036],
              [-0.026, 0.036],
            ],
            closed: true,
            fill_role: "accent",
            stroke_role: "ink",
            color_role: "ink",
            stroke_tier: "overlay",
          },
        ],
      },
      microscope: {
        grip_mode: "upright",
        grip_offset_deg: 0.0,
        primitives: [
          {
            kind: "polyline",
            points: [
              [-0.055, -0.085],
              [0.055, -0.085],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "primary",
          },
          {
            kind: "arc",
            cx: -0.012,
            cy: -0.015,
            rx: 0.046,
            ry: 0.062,
            theta1: 75,
            theta2: 270,
            color_role: "ink",
            stroke_tier: "primary",
          },
          {
            kind: "polyline",
            points: [
              [-0.008, 0.048],
              [0.028, 0.092],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "polyline",
            points: [
              [-0.026, -0.034],
              [0.036, -0.034],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "overlay",
          },
        ],
      },
      molecular_model: {
        grip_mode: "upright",
        grip_offset_deg: 0.0,
        primitives: [
          {
            kind: "polyline",
            points: [
              [-0.048, -0.034],
              [0.0, 0.018],
              [0.052, -0.028],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "circle",
            cx: 0.0,
            cy: 0.018,
            r: 0.024,
            fill_role: "accent",
            stroke_role: "ink",
            color_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "circle",
            cx: -0.048,
            cy: -0.034,
            r: 0.017,
            fill_role: "surface",
            stroke_role: "ink",
            color_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "circle",
            cx: 0.052,
            cy: -0.028,
            r: 0.017,
            fill_role: "surface",
            stroke_role: "ink",
            color_role: "ink",
            stroke_tier: "overlay",
          },
        ],
      },
      crystal_sample: {
        grip_mode: "upright",
        grip_offset_deg: 0.0,
        primitives: [
          {
            kind: "polyline",
            points: [
              [0.0, 0.068],
              [0.052, 0.008],
              [0.0, -0.056],
              [-0.052, 0.008],
            ],
            closed: true,
            fill_role: "accent",
            stroke_role: "ink",
            alpha: 0.8,
            color_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "polyline",
            points: [
              [0.0, 0.068],
              [0.0, -0.056],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "guide",
          },
        ],
      },
      laptop: {
        grip_mode: "upright",
        grip_offset_deg: 0.0,
        primitives: [
          {
            kind: "polyline",
            points: [
              [-0.062, -0.024],
              [0.032, -0.024],
              [0.068, 0.058],
              [-0.012, 0.058],
            ],
            closed: true,
            fill_role: "surface",
            stroke_role: "ink",
            color_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "polyline",
            points: [
              [-0.072, -0.024],
              [0.044, -0.024],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "primary",
          },
        ],
      },
      monitor: {
        grip_mode: "upright",
        grip_offset_deg: 0.0,
        primitives: [
          {
            kind: "polyline",
            points: [
              [-0.072, 0.074],
              [0.072, 0.074],
              [0.072, -0.022],
              [-0.072, -0.022],
            ],
            closed: true,
            fill_role: "surface",
            stroke_role: "ink",
            color_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "polyline",
            points: [
              [-0.048, 0.006],
              [-0.012, 0.042],
              [0.018, 0.02],
              [0.05, 0.054],
            ],
            closed: false,
            color_role: "accent",
            stroke_tier: "leader",
          },
          {
            kind: "polyline",
            points: [
              [0.0, -0.022],
              [0.0, -0.054],
              [-0.036, -0.054],
              [0.036, -0.054],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "overlay",
          },
        ],
      },
      paper: {
        grip_mode: "upright",
        grip_offset_deg: -8.0,
        primitives: [
          {
            kind: "polyline",
            points: [
              [-0.048, 0.064],
              [0.048, 0.064],
              [0.048, -0.064],
              [-0.048, -0.064],
            ],
            closed: true,
            fill_role: "bg",
            stroke_role: "ink",
            color_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "polyline",
            points: [
              [-0.032, 0.032],
              [0.032, 0.032],
            ],
            closed: false,
            color_role: "guide",
            stroke_tier: "guide",
          },
          {
            kind: "polyline",
            points: [
              [-0.032, 0.004],
              [0.028, 0.004],
            ],
            closed: false,
            color_role: "guide",
            stroke_tier: "guide",
          },
          {
            kind: "polyline",
            points: [
              [-0.032, -0.024],
              [0.022, -0.024],
            ],
            closed: false,
            color_role: "guide",
            stroke_tier: "guide",
          },
        ],
      },
      notebook: {
        grip_mode: "upright",
        grip_offset_deg: -6.0,
        primitives: [
          {
            kind: "polyline",
            points: [
              [-0.048, 0.062],
              [0.048, 0.062],
              [0.048, -0.062],
              [-0.048, -0.062],
            ],
            closed: true,
            fill_role: "surface",
            stroke_role: "ink",
            color_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "polyline",
            points: [
              [-0.034, 0.062],
              [-0.034, -0.062],
            ],
            closed: false,
            color_role: "accent",
            stroke_tier: "guide",
          },
        ],
      },
      clipboard: {
        grip_mode: "upright",
        grip_offset_deg: -6.0,
        primitives: [
          {
            kind: "polyline",
            points: [
              [-0.052, 0.068],
              [0.052, 0.068],
              [0.052, -0.072],
              [-0.052, -0.072],
            ],
            closed: true,
            fill_role: "surface",
            stroke_role: "ink",
            color_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "polyline",
            points: [
              [-0.024, 0.078],
              [0.024, 0.078],
              [0.024, 0.06],
              [-0.024, 0.06],
            ],
            closed: true,
            fill_role: "ink",
            stroke_role: "ink",
            color_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "polyline",
            points: [
              [-0.034, 0.028],
              [0.034, 0.028],
            ],
            closed: false,
            color_role: "guide",
            stroke_tier: "guide",
          },
          {
            kind: "polyline",
            points: [
              [-0.034, -0.004],
              [0.03, -0.004],
            ],
            closed: false,
            color_role: "guide",
            stroke_tier: "guide",
          },
          {
            kind: "polyline",
            points: [
              [-0.034, -0.036],
              [0.024, -0.036],
            ],
            closed: false,
            color_role: "guide",
            stroke_tier: "guide",
          },
        ],
      },
      whiteboard: {
        grip_mode: "upright",
        grip_offset_deg: 0.0,
        primitives: [
          {
            kind: "polyline",
            points: [
              [0.02, 0.16],
              [0.24, 0.16],
              [0.24, -0.04],
              [0.02, -0.04],
            ],
            closed: true,
            fill_role: "bg",
            stroke_role: "ink",
            color_role: "ink",
            stroke_tier: "frame",
          },
          {
            kind: "polyline",
            points: [
              [0.048, 0.012],
              [0.098, 0.095],
              [0.155, 0.048],
              [0.212, 0.125],
            ],
            closed: false,
            color_role: "accent",
            stroke_tier: "overlay",
          },
        ],
      },
      presentation_screen: {
        grip_mode: "upright",
        grip_offset_deg: 0.0,
        primitives: [
          {
            kind: "polyline",
            points: [
              [0.02, 0.19],
              [0.26, 0.19],
              [0.26, -0.02],
              [0.02, -0.02],
            ],
            closed: true,
            fill_role: "surface",
            stroke_role: "ink",
            color_role: "ink",
            stroke_tier: "frame",
          },
          {
            kind: "polyline",
            points: [
              [0.0, 0.19],
              [0.28, 0.19],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "primary",
          },
        ],
      },
      server_rack: {
        grip_mode: "upright",
        grip_offset_deg: 0.0,
        primitives: [
          {
            kind: "polyline",
            points: [
              [0.02, 0.14],
              [0.16, 0.14],
              [0.16, -0.14],
              [0.02, -0.14],
            ],
            closed: true,
            fill_role: "surface",
            stroke_role: "ink",
            color_role: "ink",
            stroke_tier: "frame",
          },
          {
            kind: "polyline",
            points: [
              [0.036, 0.07],
              [0.144, 0.07],
            ],
            closed: false,
            color_role: "guide",
            stroke_tier: "guide",
          },
          {
            kind: "polyline",
            points: [
              [0.036, 0.0],
              [0.144, 0.0],
            ],
            closed: false,
            color_role: "guide",
            stroke_tier: "guide",
          },
          {
            kind: "circle",
            cx: 0.052,
            cy: 0.104,
            r: 0.01,
            fill_role: "accent_green",
            stroke_role: "ink",
            color_role: "ink",
            stroke_tier: "leader",
          },
        ],
      },
      coffee_mug: {
        grip_mode: "upright",
        grip_offset_deg: 0.0,
        primitives: [
          {
            kind: "polyline",
            points: [
              [-0.032, 0.036],
              [0.032, 0.036],
              [0.032, -0.044],
              [-0.032, -0.044],
            ],
            closed: true,
            fill_role: "surface",
            stroke_role: "ink",
            color_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "arc",
            cx: 0.032,
            cy: -0.004,
            rx: 0.02,
            ry: 0.024,
            theta1: -90,
            theta2: 90,
            color_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "polyline",
            points: [
              [-0.01, 0.052],
              [0.0, 0.074],
              [-0.008, 0.094],
            ],
            closed: false,
            color_role: "guide",
            stroke_tier: "guide",
          },
        ],
      },
      chalk: {
        grip_mode: "forearm",
        grip_offset_deg: 26.0,
        primitives: [
          {
            kind: "polyline",
            points: [
              [-0.008, -0.007],
              [0.062, -0.007],
              [0.062, 0.007],
              [-0.008, 0.007],
            ],
            closed: true,
            fill_role: "bg",
            stroke_role: "ink",
            color_role: "ink",
            stroke_tier: "overlay",
          },
        ],
      },
      magnifying_glass: {
        grip_mode: "forearm",
        grip_offset_deg: 28.0,
        primitives: [
          {
            kind: "polyline",
            points: [
              [0.0, 0.0],
              [0.068, 0.0],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "primary",
          },
          {
            kind: "circle",
            cx: 0.114,
            cy: 0.0,
            r: 0.046,
            fill_role: "surface",
            alpha: 0.45,
            stroke_role: "ink",
            color_role: "ink",
            stroke_tier: "overlay",
          },
        ],
      },
    },
    icons: {
      flask: {
        primitives: [
          {
            kind: "polyline",
            points: [
              [-0.34, -0.1],
              [-0.43, -0.44],
              [0.43, -0.44],
              [0.34, -0.1],
            ],
            closed: true,
            fill_role: "accent",
            stroke_role: "none",
            alpha: 0.72,
            stroke_tier: "overlay",
          },
          {
            kind: "polyline",
            points: [
              [-0.22, 0.5],
              [-0.22, 0.22],
              [-0.43, -0.44],
              [0.43, -0.44],
              [0.22, 0.22],
              [0.22, 0.5],
            ],
            closed: true,
            fill_role: "none",
            stroke_role: "ink",
            stroke_tier: "primary",
          },
          {
            kind: "polyline",
            points: [
              [-0.275, 0.5],
              [0.275, 0.5],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "frame",
          },
          {
            kind: "circle",
            cx: -0.08,
            cy: -0.24,
            r: 0.055,
            fill_role: "surface",
            stroke_role: "ink",
            stroke_tier: "overlay",
          },
        ],
      },
      beaker: {
        primitives: [
          {
            kind: "polyline",
            points: [
              [-0.34, -0.04],
              [-0.34, -0.42],
              [0.34, -0.42],
              [0.34, -0.04],
            ],
            closed: true,
            fill_role: "accent",
            stroke_role: "none",
            alpha: 0.72,
            stroke_tier: "overlay",
          },
          {
            kind: "polyline",
            points: [
              [-0.4, 0.44],
              [-0.35, 0.36],
              [-0.35, -0.44],
              [0.35, -0.44],
              [0.35, 0.44],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "primary",
          },
        ],
      },
      atom: {
        primitives: [
          {
            kind: "ellipse",
            cx: 0.0,
            cy: 0.0,
            rx: 0.46,
            ry: 0.18,
            angle_deg: 0,
            fill_role: "none",
            stroke_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "ellipse",
            cx: 0.0,
            cy: 0.0,
            rx: 0.46,
            ry: 0.18,
            angle_deg: 60,
            fill_role: "none",
            stroke_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "ellipse",
            cx: 0.0,
            cy: 0.0,
            rx: 0.46,
            ry: 0.18,
            angle_deg: -60,
            fill_role: "none",
            stroke_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "circle",
            cx: 0.0,
            cy: 0.0,
            r: 0.1,
            fill_role: "accent",
            stroke_role: "ink",
            stroke_tier: "primary",
          },
        ],
      },
      molecule: {
        primitives: [
          {
            kind: "polyline",
            points: [
              [-0.32, -0.22],
              [0.0, 0.16],
              [0.32, -0.22],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "primary",
          },
          {
            kind: "circle",
            cx: 0.0,
            cy: 0.16,
            r: 0.16,
            fill_role: "accent",
            stroke_role: "ink",
            stroke_tier: "primary",
          },
          {
            kind: "circle",
            cx: -0.32,
            cy: -0.22,
            r: 0.11,
            fill_role: "surface",
            stroke_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "circle",
            cx: 0.32,
            cy: -0.22,
            r: 0.11,
            fill_role: "surface",
            stroke_role: "ink",
            stroke_tier: "overlay",
          },
        ],
      },
      benzene: {
        primitives: [
          {
            kind: "polyline",
            points: [
              [0.0, 0.44],
              [0.38, 0.22],
              [0.38, -0.22],
              [0.0, -0.44],
              [-0.38, -0.22],
              [-0.38, 0.22],
            ],
            closed: true,
            fill_role: "surface",
            stroke_role: "ink",
            stroke_tier: "primary",
          },
          {
            kind: "circle",
            cx: 0.0,
            cy: 0.0,
            r: 0.22,
            fill_role: "none",
            stroke_role: "accent",
            stroke_tier: "overlay",
          },
        ],
      },
      crystal: {
        primitives: [
          {
            kind: "polyline",
            points: [
              [0.0, 0.46],
              [0.36, 0.06],
              [0.0, -0.44],
              [-0.36, 0.06],
            ],
            closed: true,
            fill_role: "accent",
            alpha: 0.78,
            stroke_role: "ink",
            stroke_tier: "primary",
          },
          {
            kind: "polyline",
            points: [
              [0.0, 0.46],
              [0.0, -0.44],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "polyline",
            points: [
              [-0.36, 0.06],
              [0.36, 0.06],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "guide",
          },
        ],
      },
      graphene: {
        primitives: [
          {
            kind: "polyline",
            points: [
              [-0.18, 0.32],
              [0.0, 0.42],
              [0.18, 0.32],
              [0.18, 0.1],
              [0.0, 0.0],
              [-0.18, 0.1],
            ],
            closed: true,
            fill_role: "none",
            stroke_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "polyline",
            points: [
              [-0.36, 0.0],
              [-0.18, 0.1],
              [0.0, 0.0],
              [0.0, -0.22],
              [-0.18, -0.32],
              [-0.36, -0.22],
            ],
            closed: true,
            fill_role: "none",
            stroke_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "polyline",
            points: [
              [0.0, 0.0],
              [0.18, 0.1],
              [0.36, 0.0],
              [0.36, -0.22],
              [0.18, -0.32],
              [0.0, -0.22],
            ],
            closed: true,
            fill_role: "none",
            stroke_role: "ink",
            stroke_tier: "overlay",
          },
        ],
      },
      battery: {
        primitives: [
          {
            kind: "polyline",
            points: [
              [-0.26, 0.34],
              [0.26, 0.34],
              [0.26, -0.42],
              [-0.26, -0.42],
            ],
            closed: true,
            fill_role: "surface",
            stroke_role: "ink",
            stroke_tier: "primary",
          },
          {
            kind: "polyline",
            points: [
              [-0.12, 0.44],
              [0.12, 0.44],
              [0.12, 0.34],
              [-0.12, 0.34],
            ],
            closed: true,
            fill_role: "ink",
            stroke_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "polyline",
            points: [
              [-0.2, -0.02],
              [0.2, -0.02],
              [0.2, -0.36],
              [-0.2, -0.36],
            ],
            closed: true,
            fill_role: "accent_green",
            stroke_role: "none",
            stroke_tier: "overlay",
          },
        ],
      },
      catalyst: {
        primitives: [
          {
            kind: "polyline",
            points: [
              [-0.42, -0.28],
              [0.42, -0.28],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "primary",
          },
          {
            kind: "arc",
            cx: 0.0,
            cy: -0.28,
            rx: 0.24,
            ry: 0.24,
            theta1: 0,
            theta2: 180,
            fill_role: "accent",
            stroke_role: "ink",
            stroke_tier: "primary",
          },
          {
            kind: "circle",
            cx: 0.0,
            cy: 0.14,
            r: 0.09,
            fill_role: "surface",
            stroke_role: "ink",
            stroke_tier: "overlay",
          },
        ],
      },
      magnet: {
        primitives: [
          {
            kind: "arc",
            cx: 0.0,
            cy: -0.08,
            rx: 0.3,
            ry: 0.3,
            theta1: 180,
            theta2: 360,
            color_role: "ink",
            stroke_tier: "frame",
          },
          {
            kind: "polyline",
            points: [
              [-0.3, -0.08],
              [-0.3, 0.34],
            ],
            closed: false,
            color_role: "accent_secondary",
            stroke_tier: "frame",
          },
          {
            kind: "polyline",
            points: [
              [0.3, -0.08],
              [0.3, 0.34],
            ],
            closed: false,
            color_role: "accent",
            stroke_tier: "frame",
          },
        ],
      },
      photon: {
        primitives: [
          {
            kind: "polyline",
            points: [
              [-0.44, 0.0],
              [-0.28, 0.16],
              [-0.12, -0.16],
              [0.04, 0.16],
              [0.2, -0.16],
              [0.38, 0.0],
            ],
            closed: false,
            color_role: "accent",
            stroke_tier: "primary",
          },
          {
            kind: "text",
            x: 0.0,
            y: 0.32,
            text: "hv",
            size_scale: 0.24,
            color_role: "ink",
          },
        ],
      },
      xrd: {
        primitives: [
          {
            kind: "polyline",
            points: [
              [-0.44, -0.34],
              [0.44, -0.34],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "primary",
          },
          {
            kind: "polyline",
            points: [
              [-0.4, -0.32],
              [-0.24, -0.32],
              [-0.18, 0.38],
              [-0.12, -0.32],
              [0.06, -0.32],
              [0.12, 0.18],
              [0.18, -0.32],
              [0.38, -0.32],
            ],
            closed: false,
            color_role: "accent",
            stroke_tier: "overlay",
          },
        ],
      },
      thermometer: {
        primitives: [
          {
            kind: "polyline",
            points: [
              [-0.08, 0.42],
              [0.08, 0.42],
              [0.08, -0.18],
              [-0.08, -0.18],
            ],
            closed: true,
            fill_role: "surface",
            stroke_role: "ink",
            stroke_tier: "primary",
          },
          {
            kind: "circle",
            cx: 0.0,
            cy: -0.28,
            r: 0.16,
            fill_role: "accent_secondary",
            stroke_role: "ink",
            stroke_tier: "primary",
          },
        ],
      },
      flame: {
        primitives: [
          {
            kind: "polyline",
            points: [
              [0.0, 0.46],
              [0.24, 0.12],
              [0.3, -0.18],
              [0.16, -0.42],
              [-0.16, -0.42],
              [-0.3, -0.16],
              [-0.2, 0.16],
            ],
            closed: true,
            fill_role: "accent_warm",
            stroke_role: "ink",
            stroke_tier: "primary",
          },
          {
            kind: "polyline",
            points: [
              [0.0, 0.14],
              [0.12, -0.14],
              [0.0, -0.36],
              [-0.12, -0.14],
            ],
            closed: true,
            fill_role: "accent_secondary",
            stroke_role: "none",
            stroke_tier: "overlay",
          },
        ],
      },
      dft: {
        primitives: [
          {
            kind: "polyline",
            points: [
              [-0.42, 0.34],
              [0.42, 0.34],
              [0.42, -0.34],
              [-0.42, -0.34],
            ],
            closed: true,
            fill_role: "surface",
            stroke_role: "ink",
            stroke_tier: "primary",
          },
          {
            kind: "text",
            x: 0.0,
            y: 0.0,
            text: "DFT",
            size_scale: 0.28,
            color_role: "ink",
          },
        ],
      },
      neural_net: {
        primitives: [
          {
            kind: "polyline",
            points: [
              [-0.32, 0.24],
              [0.0, 0.0],
              [-0.32, -0.24],
            ],
            closed: false,
            color_role: "guide",
            stroke_tier: "guide",
          },
          {
            kind: "polyline",
            points: [
              [0.0, 0.0],
              [0.32, 0.18],
            ],
            closed: false,
            color_role: "guide",
            stroke_tier: "guide",
          },
          {
            kind: "polyline",
            points: [
              [0.0, 0.0],
              [0.32, -0.18],
            ],
            closed: false,
            color_role: "guide",
            stroke_tier: "guide",
          },
          {
            kind: "circle",
            cx: -0.32,
            cy: 0.24,
            r: 0.09,
            fill_role: "surface",
            stroke_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "circle",
            cx: -0.32,
            cy: -0.24,
            r: 0.09,
            fill_role: "surface",
            stroke_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "circle",
            cx: 0.0,
            cy: 0.0,
            r: 0.11,
            fill_role: "accent",
            stroke_role: "ink",
            stroke_tier: "primary",
          },
          {
            kind: "circle",
            cx: 0.32,
            cy: 0.18,
            r: 0.09,
            fill_role: "surface",
            stroke_role: "ink",
            stroke_tier: "overlay",
          },
          {
            kind: "circle",
            cx: 0.32,
            cy: -0.18,
            r: 0.09,
            fill_role: "surface",
            stroke_role: "ink",
            stroke_tier: "overlay",
          },
        ],
      },
      pipette: {
        primitives: [
          {
            kind: "polyline",
            points: [
              [-0.1, 0.38],
              [0.1, 0.38],
              [0.08, -0.06],
              [0.02, -0.44],
              [-0.02, -0.44],
              [-0.08, -0.06],
            ],
            closed: true,
            fill_role: "surface",
            stroke_role: "ink",
            stroke_tier: "primary",
          },
          {
            kind: "polyline",
            points: [
              [-0.14, 0.44],
              [0.14, 0.44],
            ],
            closed: false,
            color_role: "accent",
            stroke_tier: "frame",
          },
        ],
      },
      microscope: {
        primitives: [
          {
            kind: "polyline",
            points: [
              [-0.36, -0.42],
              [0.36, -0.42],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "frame",
          },
          {
            kind: "arc",
            cx: -0.06,
            cy: -0.06,
            rx: 0.26,
            ry: 0.32,
            theta1: 75,
            theta2: 270,
            color_role: "ink",
            stroke_tier: "primary",
          },
          {
            kind: "polyline",
            points: [
              [-0.04, 0.24],
              [0.18, 0.44],
            ],
            closed: false,
            color_role: "ink",
            stroke_tier: "primary",
          },
          {
            kind: "polyline",
            points: [
              [-0.16, -0.16],
              [0.24, -0.16],
            ],
            closed: false,
            color_role: "accent",
            stroke_tier: "overlay",
          },
        ],
      },
    },
  } /* @xm-standalone-end */;

  let _cachedNodeCatalog = null;
  function _loadNodeSingleSourceCatalog() {
    /* @xm-standalone-start:return null; */
    if (_cachedNodeCatalog) return _cachedNodeCatalog;
    if (typeof require === "function" && typeof __dirname === "string") {
      try {
        const fs = require("fs");
        const path = require("path");
        const p = path.join(__dirname, "..", "storytelling_catalog.json");
        if (fs.existsSync(p)) {
          _cachedNodeCatalog = JSON.parse(fs.readFileSync(p, "utf8"));
          return _cachedNodeCatalog;
        }
      } catch (_err) {
        return null;
      }
    }
    return null;
    /* @xm-standalone-end */
  }

  function getCatalogJS(explicitCatalog) {
    if (
      explicitCatalog &&
      typeof explicitCatalog === "object" &&
      explicitCatalog.characters &&
      explicitCatalog.poses
    ) {
      return explicitCatalog;
    }
    if (
      root &&
      root.XM_STORYTELLING_CATALOG &&
      typeof root.XM_STORYTELLING_CATALOG === "object"
    ) {
      return root.XM_STORYTELLING_CATALOG;
    }
    if (
      typeof window !== "undefined" &&
      window.XM_STORYTELLING_CATALOG &&
      typeof window.XM_STORYTELLING_CATALOG === "object"
    ) {
      return window.XM_STORYTELLING_CATALOG;
    }
    if (
      root &&
      root.XM_PAYLOAD &&
      root.XM_PAYLOAD.storytelling_catalog &&
      typeof root.XM_PAYLOAD.storytelling_catalog === "object"
    ) {
      return root.XM_PAYLOAD.storytelling_catalog;
    }
    if (
      typeof window !== "undefined" &&
      window.XM_PAYLOAD &&
      window.XM_PAYLOAD.storytelling_catalog &&
      typeof window.XM_PAYLOAD.storytelling_catalog === "object"
    ) {
      return window.XM_PAYLOAD.storytelling_catalog;
    }
    const nodeCat = _loadNodeSingleSourceCatalog();
    if (nodeCat) return nodeCat;
    return BOOTSTRAP_STORYTELLING_CATALOG;
  }

  // ---------------------------------------------------------------------------
  // 3. 7-Joint 2D Forward-Kinematics Engine (solveCharacterKinematicsJS)
  // ---------------------------------------------------------------------------

  function lookupWithAliases(table, aliasMap, key, fallbackKey) {
    if (!table) return { id: fallbackKey, entry: null };
    const clean = String(key == null ? fallbackKey : key)
      .trim()
      .toLowerCase();
    let resolved = clean;
    if (aliasMap && Object.prototype.hasOwnProperty.call(aliasMap, resolved)) {
      resolved = String(aliasMap[resolved]).toLowerCase();
    }
    if (Object.prototype.hasOwnProperty.call(table, resolved)) {
      const entry = table[resolved];
      if (
        entry &&
        entry.alias_of &&
        Object.prototype.hasOwnProperty.call(table, entry.alias_of)
      ) {
        return { id: entry.alias_of, entry: table[entry.alias_of] };
      }
      return { id: resolved, entry };
    }
    for (const [candId, candEntry] of Object.entries(table)) {
      if (
        candEntry &&
        Array.isArray(candEntry.aliases) &&
        candEntry.aliases.map((a) => String(a).toLowerCase()).includes(resolved)
      ) {
        return { id: candId, entry: candEntry };
      }
    }
    return null;
  }

  function resolveAngleConvention(catalog) {
    const raw = catalog.angle_convention;
    const rawStr =
      typeof raw === "string"
        ? raw.toLowerCase()
        : JSON.stringify(raw || {}).toLowerCase();
    let limbZero = "downward";
    if (
      (typeof raw === "object" &&
        raw &&
        (raw.limb_zero === "east" ||
          raw.limb_zero === "+x" ||
          raw.zero_axis === "+x" ||
          raw.zero_direction === "east")) ||
      (rawStr.includes("standard_2d") && !rawStr.includes("downward")) ||
      rawStr.includes("+x = 0") ||
      rawStr.includes("0_deg_east")
    ) {
      limbZero = "east";
    } else if (catalog.poses && catalog.poses.stand) {
      const standLeg = catalog.poses.stand.left_leg;
      if (Array.isArray(standLeg) && Math.abs(Number(standLeg[0])) > 55) {
        limbZero = "east";
      }
    }

    let distalRelative = true;
    if (typeof raw === "object" && raw) {
      if (
        raw.distal_mode === "absolute" ||
        raw.distal_mode === "world" ||
        raw.elbow_mode === "absolute" ||
        raw.relative === false
      ) {
        distalRelative = false;
      }
    } else if (
      rawStr.includes("absolute") &&
      !rawStr.includes("relative")
    ) {
      distalRelative = false;
    } else if (
      limbZero === "east" &&
      catalog.poses &&
      catalog.poses.stand &&
      Array.isArray(catalog.poses.stand.left_leg) &&
      Math.abs(Number(catalog.poses.stand.left_leg[1])) > 55
    ) {
      distalRelative = false;
    }

    const torsoCoupledLimbs = Boolean(
      typeof raw === "object" && raw && raw.torso_coupled_limbs === true
    );
    return { limbZero, distalRelative, torsoCoupledLimbs };
  }

  function limbDirVector(angleDeg, limbZero) {
    const rad = Number(angleDeg) * DEG2RAD;
    if (limbZero === "east") {
      return [Math.cos(rad), Math.sin(rad)];
    }
    return [Math.sin(rad), -Math.cos(rad)];
  }

  function rotatePoint2D(pt, angleDeg) {
    const rad = Number(angleDeg) * DEG2RAD;
    const c = Math.cos(rad);
    const s = Math.sin(rad);
    return [pt[0] * c - pt[1] * s, pt[0] * s + pt[1] * c];
  }

  function transformPrimitive2D(prim, opts) {
    const origin = opts.origin || [0, 0];
    const target = opts.target || [0, 0];
    const rotDeg = Number(opts.rotDeg || 0);
    const scale = Number(opts.scale == null ? 1.0 : opts.scale);
    const facingSign = opts.facingSign === -1 ? -1 : 1;
    const layer = opts.layer || "detail";

    const gcx =
      prim.glyph_cx != null && facingSign === -1 ? Number(prim.glyph_cx) : null;
    const mapPt = (pt) => {
      const px = gcx !== null ? 2.0 * gcx - Number(pt[0]) : Number(pt[0]);
      const lx = (px - origin[0]) * scale;
      const ly = (Number(pt[1]) - origin[1]) * scale;
      const r = rotDeg !== 0 ? rotatePoint2D([lx, ly], rotDeg) : [lx, ly];
      const tx = target[0] + r[0];
      const ty = target[1] + r[1];
      return [facingSign * tx, ty];
    };

    const out = Object.assign({}, prim, { layer });
    const kind = String(prim.kind || "polyline").toLowerCase();
    out.kind = kind;

    if (kind === "circle") {
      const c = mapPt([
        prim.cx != null ? prim.cx : (prim.center || [0, 0])[0],
        prim.cy != null ? prim.cy : (prim.center || [0, 0])[1],
      ]);
      out.cx = c[0];
      out.cy = c[1];
      out.r = Math.abs(
        Number(prim.r != null ? prim.r : prim.radius || 0.02) * scale
      );
    } else if (kind === "ellipse") {
      const c = mapPt([
        prim.cx != null ? prim.cx : (prim.center || [0, 0])[0],
        prim.cy != null ? prim.cy : (prim.center || [0, 0])[1],
      ]);
      out.cx = c[0];
      out.cy = c[1];
      out.rx = Math.abs(
        Number(
          prim.rx != null ? prim.rx : (prim.width || 0.04) * 0.5
        ) * scale
      );
      out.ry = Math.abs(
        Number(
          prim.ry != null ? prim.ry : (prim.height || 0.04) * 0.5
        ) * scale
      );
      const rawAng = Number(prim.angle_deg || prim.angle || 0) + rotDeg;
      out.angle_deg = facingSign === -1 ? -rawAng : rawAng;
    } else if (kind === "arc") {
      const c = mapPt([
        prim.cx != null ? prim.cx : (prim.center || [0, 0])[0],
        prim.cy != null ? prim.cy : (prim.center || [0, 0])[1],
      ]);
      out.cx = c[0];
      out.cy = c[1];
      const baseRx =
        prim.rx != null ? prim.rx : prim.r != null ? prim.r : 0.04;
      const baseRy =
        prim.ry != null ? prim.ry : prim.r != null ? prim.r : baseRx;
      out.rx = Math.abs(Number(baseRx) * scale);
      out.ry = Math.abs(Number(baseRy) * scale);
      const t1 = Number(
        prim.theta1 != null ? prim.theta1 : prim.start_deg || 0
      );
      const t2 = Number(
        prim.theta2 != null ? prim.theta2 : prim.end_deg || 180
      );
      if (facingSign === -1) {
        out.theta1 = 180 - (t2 + rotDeg);
        out.theta2 = 180 - (t1 + rotDeg);
        out.angle_deg = -Number(prim.angle_deg || 0);
      } else {
        out.theta1 = t1 + rotDeg;
        out.theta2 = t2 + rotDeg;
        out.angle_deg = Number(prim.angle_deg || 0);
      }
    } else if (kind === "polyline") {
      const pts = Array.isArray(prim.points) ? prim.points : [];
      out.points = pts.map(mapPt);
      out.closed = Boolean(prim.closed);
    } else if (kind === "text") {
      const p = mapPt([
        prim.x != null ? prim.x : prim.cx || 0,
        prim.y != null ? prim.y : prim.cy || 0,
      ]);
      out.x = p[0];
      out.y = p[1];
      out.text = String(prim.text || "");
      out.size_scale = Number(
        prim.size_scale || prim.fontsize_scale || 0.11
      ) * scale;
    }
    return out;
  }

  function detectPrimitivesCoordMode(entry, restHeadCenter, headRadius) {
    if (!entry) return { origin: [0, 0], scale: 1.0 };
    if (entry.units === "head_radius") {
      return { origin: [0, 0], scale: headRadius };
    }
    const space = String(entry.coord_space || "").toLowerCase();
    if (space === "head_local" || space === "socket_local") {
      return { origin: [0, 0], scale: 1.0 };
    }
    if (space === "figure" || space === "head_figure") {
      return { origin: restHeadCenter, scale: 1.0 };
    }
    const prims = Array.isArray(entry.primitives)
      ? entry.primitives
      : Array.isArray(entry)
      ? entry
      : [];
    if (!prims.length) return { origin: [0, 0], scale: 1.0 };
    const ys = [];
    let maxAbs = 0;
    for (const p of prims) {
      if (p.cy != null) {
        ys.push(Number(p.cy));
        maxAbs = Math.max(maxAbs, Math.abs(Number(p.cx || 0)), Math.abs(Number(p.cy)));
      } else if (p.y != null) {
        ys.push(Number(p.y));
        maxAbs = Math.max(maxAbs, Math.abs(Number(p.x || 0)), Math.abs(Number(p.y)));
      } else if (Array.isArray(p.points)) {
        for (const pt of p.points) {
          ys.push(Number(pt[1]));
          maxAbs = Math.max(maxAbs, Math.abs(Number(pt[0])), Math.abs(Number(pt[1])));
        }
      }
    }
    const meanY = ys.reduce((a, b) => a + b, 0) / Math.max(1, ys.length);
    if (meanY > 0.58 && meanY < 1.25) {
      return { origin: restHeadCenter, scale: 1.0 };
    }
    if (maxAbs > 0.52) {
      return { origin: [0, 0], scale: headRadius };
    }
    return { origin: [0, 0], scale: 1.0 };
  }

  function samplePrimitivePoints(prim) {
    const pts = [];
    const kind = prim.kind;
    if (kind === "circle") {
      for (let i = 0; i < 16; i += 1) {
        const th = (2 * Math.PI * i) / 16;
        pts.push([
          prim.cx + prim.r * Math.cos(th),
          prim.cy + prim.r * Math.sin(th),
        ]);
      }
    } else if (kind === "ellipse") {
      const rot = Number(prim.angle_deg || 0) * DEG2RAD;
      const cr = Math.cos(rot);
      const sr = Math.sin(rot);
      for (let i = 0; i < 16; i += 1) {
        const th = (2 * Math.PI * i) / 16;
        const ex = prim.rx * Math.cos(th);
        const ey = prim.ry * Math.sin(th);
        pts.push([
          prim.cx + ex * cr - ey * sr,
          prim.cy + ex * sr + ey * cr,
        ]);
      }
    } else if (kind === "arc") {
      const rot = Number(prim.angle_deg || 0) * DEG2RAD;
      const cr = Math.cos(rot);
      const sr = Math.sin(rot);
      const steps = 12;
      for (let i = 0; i <= steps; i += 1) {
        const deg =
          prim.theta1 + ((prim.theta2 - prim.theta1) * i) / steps;
        const th = deg * DEG2RAD;
        const ex = prim.rx * Math.cos(th);
        const ey = prim.ry * Math.sin(th);
        pts.push([
          prim.cx + ex * cr - ey * sr,
          prim.cy + ex * sr + ey * cr,
        ]);
      }
    } else if (kind === "polyline" && Array.isArray(prim.points)) {
      for (let i = 0; i < prim.points.length; i += 1) {
        const a = prim.points[i];
        pts.push([a[0], a[1]]);
        const nextIdx =
          i + 1 < prim.points.length
            ? i + 1
            : prim.closed && prim.points.length > 1
            ? 0
            : -1;
        if (nextIdx >= 0) {
          const b = prim.points[nextIdx];
          const dist = Math.hypot(b[0] - a[0], b[1] - a[1]);
          const sub = Math.max(1, Math.ceil(dist / 0.04));
          for (let s = 1; s < sub; s += 1) {
            const t = s / sub;
            pts.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
          }
        }
      }
    } else if (kind === "text") {
      const h = Math.max(0.05, Number(prim.size_scale || 0.11));
      const w = Math.max(h * 0.65, String(prim.text || "").length * h * 0.55);
      pts.push(
        [prim.x - w * 0.5, prim.y - h * 0.5],
        [prim.x + w * 0.5, prim.y - h * 0.5],
        [prim.x + w * 0.5, prim.y + h * 0.5],
        [prim.x - w * 0.5, prim.y + h * 0.5]
      );
    }
    return pts;
  }

  function extractPrimitiveList(entry) {
    if (!entry) return [];
    if (Array.isArray(entry)) return entry;
    if (Array.isArray(entry.primitives)) return entry.primitives;
    return [];
  }

  function solveCharacterKinematicsJS(specInput, explicitCatalog) {
    const catalog = getCatalogJS(explicitCatalog);
    const spec = Object.assign(
      {
        character: "cueball",
        pose: "stand",
        expression: "neutral",
        facing: "right",
        flip: false,
        prop: null,
        left_prop: null,
        right_prop: null,
        hair: null,
        accessory: null,
        clothing: null,
        joints: null,
      },
      specInput || {}
    );

    const als = catalog.aliases || {};
    const charMatch = lookupWithAliases(
      catalog.characters,
      als.characters ||
        catalog.character_aliases || {
          theorist: "computationalist",
          experimentalist: "spectroscopist",
        },
      spec.character || "cueball",
      "cueball"
    );
    if (!charMatch || !charMatch.entry) {
      throw new Error(`Unknown character "${spec.character}".`);
    }

    const poseMatch = lookupWithAliases(
      catalog.poses,
      als.poses || catalog.pose_aliases || { celebrate: "cheer" },
      spec.pose || "stand",
      "stand"
    );
    if (!poseMatch || !poseMatch.entry) {
      throw new Error(`Unknown pose "${spec.pose}".`);
    }

    const exprKey =
      spec.emote != null &&
      (!spec.expression || String(spec.expression).trim().toLowerCase() === "neutral")
        ? spec.emote
        : spec.expression || "neutral";
    const exprMatch = lookupWithAliases(
      catalog.expressions,
      als.expressions ||
        catalog.expression_aliases || {
          "?": "curious",
          "??": "confused",
          "!": "surprised",
          sparkles: "excited",
          "...": "skeptical",
          sweat: "worried",
          zzz: "exhausted",
          anger: "frustrated",
          idea: "eureka",
        },
      exprKey,
      "neutral"
    );
    if (!exprMatch || !exprMatch.entry) {
      throw new Error(`Unknown expression/emote "${exprKey}".`);
    }

    const charDef = charMatch.entry;
    const poseDef = poseMatch.entry;
    const exprDef = exprMatch.entry;

    const propScale = Object.assign(
      {},
      charDef.proportions || {},
      spec.proportions || {}
    );
    const tScale = Number(
      propScale.torso_scale == null ? 1.0 : propScale.torso_scale
    );
    const lScale = Number(
      propScale.limb_scale == null ? 1.0 : propScale.limb_scale
    );
    const hScale = Number(
      propScale.head_scale == null ? 1.0 : propScale.head_scale
    );

    const skel = Object.assign(
      {
        hip: [0.0, 0.38],
        neck: [0.0, 0.76],
        head_center: [0.0, 0.88],
        head_radius: 0.12,
        upper_arm: 0.17,
        lower_arm: 0.16,
        upper_leg: 0.2,
        lower_leg: 0.19,
      },
      catalog.skeleton || {}
    );

    const restHip = [Number(skel.hip[0]), Number(skel.hip[1])];
    const restNeck = [Number(skel.neck[0]), Number(skel.neck[1])];
    const restHead = [
      Number(skel.head_center[0]),
      Number(skel.head_center[1]),
    ];
    const headRadius = Number(skel.head_radius) * hScale;
    const baseTorsoLen =
      skel.torso_length != null
        ? Number(skel.torso_length)
        : Math.hypot(restNeck[0] - restHip[0], restNeck[1] - restHip[1]);
    const torsoLen = baseTorsoLen * tScale;
    const shoulderTorsoRatio =
      skel.shoulder_torso_ratio != null
        ? Number(skel.shoulder_torso_ratio)
        : 1.0;
    const neckToHeadLen =
      skel.torso_length != null
        ? headRadius
        : Math.hypot(restHead[0] - restNeck[0], restHead[1] - restNeck[1]) *
          hScale;
    const upperArmLen = Number(skel.upper_arm) * lScale;
    const lowerArmLen = Number(skel.lower_arm) * lScale;
    const upperLegLen = Number(skel.upper_leg) * lScale;
    const lowerLegLen = Number(skel.lower_leg) * lScale;

    const conv = resolveAngleConvention(catalog);
    const jointOverrides = spec.joints || {};

    const facingStr = String(spec.facing || "right")
      .trim()
      .toLowerCase();
    if (facingStr !== "right" && facingStr !== "left") {
      throw new Error(`Invalid facing "${spec.facing}". Expected "left" or "right".`);
    }
    const facingSign =
      (facingStr === "left" ? -1 : 1) * (spec.flip ? -1 : 1);

    const baseTorsoDeg =
      Number(poseDef.torso_lean_deg || 0) +
      Number(exprDef.torso_lean_delta_deg || exprDef.torso_lean_delta || 0);
    const torsoLeanDeg =
      jointOverrides.torso_lean_deg != null
        ? Number(jointOverrides.torso_lean_deg)
        : jointOverrides.torso_lean != null
        ? Number(jointOverrides.torso_lean)
        : baseTorsoDeg;

    const baseHeadDeg =
      Number(poseDef.head_tilt_deg || 0) +
      Number(exprDef.head_tilt_delta_deg || exprDef.head_tilt_delta || 0);
    const headTiltDeg =
      jointOverrides.head_tilt_deg != null
        ? Number(jointOverrides.head_tilt_deg)
        : jointOverrides.head_tilt != null
        ? Number(jointOverrides.head_tilt)
        : baseHeadDeg;

    const _pair = (baseArr, tupOverride, sKey, eKey) => {
      const src = tupOverride || baseArr;
      const a0 =
        jointOverrides[sKey] != null
          ? Number(jointOverrides[sKey])
          : Number(src[0]);
      const a1 =
        jointOverrides[eKey] != null
          ? Number(jointOverrides[eKey])
          : Number(src[1]);
      return [a0, a1];
    };
    const leftArmAngles = _pair(
      poseDef.left_arm || [-16, 8],
      jointOverrides.left_arm || jointOverrides.leftArm,
      "left_shoulder_deg",
      "left_elbow_deg"
    );
    const rightArmAngles = _pair(
      poseDef.right_arm || [16, 8],
      jointOverrides.right_arm || jointOverrides.rightArm,
      "right_shoulder_deg",
      "right_elbow_deg"
    );
    const leftLegAngles = _pair(
      poseDef.left_leg || [-13, 0],
      jointOverrides.left_leg || jointOverrides.leftLeg,
      "left_hip_deg",
      "left_knee_deg"
    );
    const rightLegAngles = _pair(
      poseDef.right_leg || [13, 0],
      jointOverrides.right_leg || jointOverrides.rightLeg,
      "right_hip_deg",
      "right_knee_deg"
    );

    const hipOffset = poseDef.hip_offset || [0, 0];
    const unmirroredHip = [
      restHip[0] + Number(hipOffset[0] || 0),
      poseDef.hip_y != null
        ? Number(poseDef.hip_y)
        : restHip[1] + Number(hipOffset[1] || 0),
    ];

    const torsoRad = torsoLeanDeg * DEG2RAD;
    const utX = Math.sin(torsoRad);
    const utY = Math.cos(torsoRad);
    const unmirroredNeck = [
      unmirroredHip[0] + torsoLen * utX,
      unmirroredHip[1] + torsoLen * utY,
    ];
    const unmirroredShoulder = [
      unmirroredHip[0] + torsoLen * shoulderTorsoRatio * utX,
      unmirroredHip[1] + torsoLen * shoulderTorsoRatio * utY,
    ];

    const headWorldAngleDeg = torsoLeanDeg + headTiltDeg;
    const headRad = headWorldAngleDeg * DEG2RAD;
    const unmirroredHead = [
      unmirroredNeck[0] + neckToHeadLen * Math.sin(headRad),
      unmirroredNeck[1] + neckToHeadLen * Math.cos(headRad),
    ];

    const solveLimb = (rootPt, angles, len1, len2) => {
      const a1 =
        Number(angles[0]) + (conv.torsoCoupledLimbs ? -torsoLeanDeg : 0);
      const a2 = conv.distalRelative
        ? a1 + Number(angles[1])
        : Number(angles[1]);
      const d1 = limbDirVector(a1, conv.limbZero);
      const mid = [rootPt[0] + len1 * d1[0], rootPt[1] + len1 * d1[1]];
      const d2 = limbDirVector(a2, conv.limbZero);
      const end = [mid[0] + len2 * d2[0], mid[1] + len2 * d2[1]];
      return { mid, end, upperDeg: a1, lowerDeg: a2, lowerDir: d2 };
    };

    const lArm = solveLimb(
      unmirroredShoulder,
      leftArmAngles,
      upperArmLen,
      lowerArmLen
    );
    const rArm = solveLimb(
      unmirroredShoulder,
      rightArmAngles,
      upperArmLen,
      lowerArmLen
    );
    const lLeg = solveLimb(
      unmirroredHip,
      leftLegAngles,
      upperLegLen,
      lowerLegLen
    );
    const rLeg = solveLimb(
      unmirroredHip,
      rightLegAngles,
      upperLegLen,
      lowerLegLen
    );

    const norm0 = (v) => (v === 0 ? 0 : v);
    const mir = (pt) => [norm0(facingSign * pt[0]), norm0(pt[1])];
    const hip = mir(unmirroredHip);
    const shoulder = mir(unmirroredShoulder);
    const neck = mir(unmirroredNeck);
    const headCenter = mir(unmirroredHead);
    const leftElbow = mir(lArm.mid);
    const leftHand = mir(lArm.end);
    const rightElbow = mir(rArm.mid);
    const rightHand = mir(rArm.end);
    const leftKnee = mir(lLeg.mid);
    const leftFoot = mir(lLeg.end);
    const rightKnee = mir(rLeg.mid);
    const rightFoot = mir(rLeg.end);

    const primitives = [];

    // Torso & legs behind clothing; both arms & head on top of torso clothing
    primitives.push(
      {
        kind: "polyline",
        points: [hip, neck],
        closed: false,
        color_role: "ink",
        stroke_tier: "primary",
        layer: "skeleton_torso",
      },
      {
        kind: "polyline",
        points: [hip, leftKnee, leftFoot],
        closed: false,
        color_role: "ink",
        stroke_tier: "primary",
        layer: "skeleton_back",
      },
      {
        kind: "polyline",
        points: [hip, rightKnee, rightFoot],
        closed: false,
        color_role: "ink",
        stroke_tier: "primary",
        layer: "skeleton_front",
      }
    );

    // Clothing layer
    const clothingKey =
      spec.clothing != null ? spec.clothing : charDef.clothing || "none";
    const clothingMatch = lookupWithAliases(
      catalog.clothing,
      als.clothing || { apron: "lab_apron", coat: "lab_coat", badge: "id_badge" },
      clothingKey,
      "none"
    );
    if (clothingMatch && clothingMatch.entry) {
      const cEntry = clothingMatch.entry;
      const cPrims = extractPrimitiveList(cEntry);
      const cAttach = String(cEntry.attach || "").toLowerCase();
      const cSpace = String(cEntry.coord_space || "").toLowerCase();
      if (cAttach === "hands") {
        for (const armS of [lArm, rArm]) {
          const fcDeg =
            Math.atan2(
              armS.end[1] - armS.mid[1],
              armS.end[0] - armS.mid[0]
            ) / DEG2RAD;
          for (const gp of cPrims) {
            primitives.push(
              transformPrimitive2D(gp, {
                origin: [0, 0],
                target: armS.end,
                rotDeg: fcDeg,
                scale: lScale,
                facingSign,
                layer: "clothing",
              })
            );
          }
        }
      } else if (cAttach === "torso") {
        for (const cp of cPrims) {
          primitives.push(
            transformPrimitive2D(cp, {
              origin: [0, 0],
              target: unmirroredHip,
              rotDeg: -torsoLeanDeg,
              scale: tScale,
              facingSign,
              layer: "clothing",
            })
          );
        }
      } else {
        for (const cp of cPrims) {
          if (cSpace === "hands" || cp.socket) {
            const handTarget =
              cp.socket === "left_hand" ? lArm.end : rArm.end;
            primitives.push(
              transformPrimitive2D(cp, {
                origin: [0, 0],
                target: handTarget,
                rotDeg: 0,
                facingSign,
                layer: "clothing",
              })
            );
          } else {
            const origin = cSpace === "torso_local" ? [0, 0] : restNeck;
            primitives.push(
              transformPrimitive2D(cp, {
                origin,
                target: unmirroredNeck,
                rotDeg: -torsoLeanDeg,
                facingSign,
                layer: "clothing",
              })
            );
          }
        }
      }
    }

    // Back left arm & front right arm rendered on top of torso clothing
    primitives.push(
      {
        kind: "polyline",
        points: [shoulder, leftElbow, leftHand],
        closed: false,
        color_role: "ink",
        stroke_tier: "primary",
        layer: "skeleton_back",
      },
      {
        kind: "polyline",
        points: [shoulder, rightElbow, rightHand],
        closed: false,
        color_role: "ink",
        stroke_tier: "primary",
        layer: "skeleton_front",
      }
    );

    // Circular blank head (Pillar 6)
    const headPrim = {
      kind: "circle",
      cx: headCenter[0],
      cy: headCenter[1],
      r: headRadius,
      fill_role: "bg",
      stroke_role: "ink",
      color_role: "ink",
      stroke_tier: "primary",
      layer: "head",
    };
    primitives.push(headPrim);

    // Hair layer
    const hairKey = spec.hair != null ? spec.hair : charDef.hair || "none";
    const hairMatch = lookupWithAliases(
      catalog.hairstyles,
      als.hairstyles ||
        catalog.hairstyle_aliases || {
          megan: "short_bob",
          bob: "short_bob",
          bun: "top_bun",
        },
      hairKey,
      "none"
    );
    const headwearPrimitives = [];
    if (hairMatch && hairMatch.entry) {
      const hMode = detectPrimitivesCoordMode(
        hairMatch.entry,
        restHead,
        headRadius
      );
      for (const hp of extractPrimitiveList(hairMatch.entry)) {
        const tp = transformPrimitive2D(hp, {
          origin: hMode.origin,
          target: unmirroredHead,
          rotDeg: -headWorldAngleDeg,
          scale: hMode.scale * hScale,
          facingSign,
          layer: "hair",
        });
        primitives.push(tp);
        headwearPrimitives.push(tp);
      }
    }

    // Accessory / Headwear / PPE layer
    const accKey =
      spec.accessory != null ? spec.accessory : charDef.accessory || "none";
    const accMatch = lookupWithAliases(
      catalog.accessories,
      als.accessories ||
        catalog.accessory_aliases || {
          goggles: "safety_goggles",
          glasses: "round_glasses",
        },
      accKey,
      "none"
    );
    if (accMatch && accMatch.entry) {
      const aMode = detectPrimitivesCoordMode(
        accMatch.entry,
        restHead,
        headRadius
      );
      for (const ap of extractPrimitiveList(accMatch.entry)) {
        const tp = transformPrimitive2D(ap, {
          origin: aMode.origin,
          target: unmirroredHead,
          rotDeg: -headWorldAngleDeg,
          scale: aMode.scale * hScale,
          facingSign,
          layer: "accessory",
        });
        primitives.push(tp);
        headwearPrimitives.push(tp);
      }
    }

    // Expression & exterior comic emote layer
    const emotePrimitives = [];
    {
      const eMode = detectPrimitivesCoordMode(exprDef, restHead, headRadius);
      for (const ep of extractPrimitiveList(exprDef)) {
        const tp = transformPrimitive2D(ep, {
          origin: eMode.origin,
          target: unmirroredHead,
          rotDeg: -headWorldAngleDeg,
          scale: eMode.scale * hScale,
          facingSign,
          layer: "expression",
        });
        primitives.push(tp);
        emotePrimitives.push(tp);
      }
    }

    // Props attachment (left_prop & right_prop / prop) with +28 deg grip offset
    const propPrimitives = [];
    const propAttachments = {};
    const rightPropName =
      spec.right_prop != null ? spec.right_prop : spec.prop;
    const leftPropName = spec.left_prop;

    const attachHandProp = (propKey, handName, armSolved) => {
      if (!propKey || String(propKey).toLowerCase() === "none") return;
      const pMatch = lookupWithAliases(
        catalog.props,
        als.props ||
          catalog.prop_aliases || {
            coffee: "coffee_mug",
            crystal_model: "crystal_sample",
          },
        propKey,
        null
      );
      if (!pMatch || !pMatch.entry) {
        throw new Error(`Unknown prop "${propKey}".`);
      }
      const pDef = pMatch.entry;
      const gripOffsetDeg = Number(
        pDef.grip_offset_deg != null ? pDef.grip_offset_deg : 0.0
      );
      const forearmRad = Math.atan2(
        armSolved.end[1] - armSolved.mid[1],
        armSolved.end[0] - armSolved.mid[0]
      );
      const forearmDeg = forearmRad / DEG2RAD;
      let targetPt = armSolved.end;
      let gripOrigin = [0, 0];
      let rotDeg = 0.0;
      let layerTag = `prop_${handName}`;

      if (pDef.anchor === "stage") {
        const so = pDef.stage_origin || [0.46, 0.5];
        targetPt = [Number(so[0]), Number(so[1])];
        rotDeg = 0.0;
        layerTag = "stage";
      } else {
        const alignMode = String(
          pDef.align || pDef.grip_mode || pDef.orientation || ""
        ).toLowerCase();
        const isUpright =
          alignMode === "upright" ||
          alignMode === "world" ||
          pDef.upright === true ||
          pDef.world_aligned === true;
        if (isUpright) {
          rotDeg = handName === "left" ? -gripOffsetDeg : gripOffsetDeg;
        } else if (pDef.align === "forearm") {
          const lOut =
            handName === "left" && armSolved.end[0] < armSolved.mid[0];
          rotDeg = lOut
            ? forearmDeg - gripOffsetDeg
            : forearmDeg + gripOffsetDeg;
        } else {
          rotDeg =
            forearmDeg +
            (armSolved.lowerDir[0] < -1e-6 ? -gripOffsetDeg : gripOffsetDeg);
        }
        if (Array.isArray(pDef.grip_point)) {
          gripOrigin = [Number(pDef.grip_point[0]), Number(pDef.grip_point[1])];
        } else if (Array.isArray(pDef.anchor)) {
          gripOrigin = [Number(pDef.anchor[0]), Number(pDef.anchor[1])];
        }
      }

      const handPrims = [];
      for (const pp of extractPrimitiveList(pDef)) {
        const tp = transformPrimitive2D(pp, {
          origin: gripOrigin,
          target: targetPt,
          rotDeg,
          scale: Number(pDef.scale || 1.0) * lScale,
          facingSign,
          layer: layerTag,
        });
        primitives.push(tp);
        propPrimitives.push(tp);
        handPrims.push(tp);
      }
      propAttachments[handName] = {
        id: pMatch.id,
        gripOffsetDeg,
        forearmAngleDeg: facingSign === -1 ? 180 - forearmDeg : forearmDeg,
        worldAngleDeg: facingSign === -1 ? 180 - rotDeg : rotDeg,
        socket: handName === "left" ? leftHand : rightHand,
        primitives: handPrims,
      };
    };

    attachHandProp(leftPropName, "left", lArm);
    attachHandProp(rightPropName, "right", rArm);

    // Compute tight boundingPoints & boundingBox across all primitives
    const boundingPoints = [];
    const upperContourPoints = [];
    for (const prim of primitives) {
      const sampled = samplePrimitivePoints(prim);
      for (const pt of sampled) {
        boundingPoints.push(pt);
      }
    }
    for (const prim of [
      headPrim,
      ...headwearPrimitives,
      ...emotePrimitives,
      ...propPrimitives,
    ]) {
      for (const pt of samplePrimitivePoints(prim)) {
        upperContourPoints.push(pt);
      }
    }

    let minX = Infinity;
    let minY = Infinity;
    let maxX = -Infinity;
    let maxY = -Infinity;
    for (const pt of boundingPoints) {
      if (pt[0] < minX) minX = pt[0];
      if (pt[1] < minY) minY = pt[1];
      if (pt[0] > maxX) maxX = pt[0];
      if (pt[1] > maxY) maxY = pt[1];
    }

    const joints = {
      hip,
      shoulder,
      neck,
      headCenter,
      leftElbow,
      leftHand,
      rightElbow,
      rightHand,
      leftKnee,
      leftFoot,
      rightKnee,
      rightFoot,
      head_center: headCenter,
      left_elbow: leftElbow,
      left_hand: leftHand,
      right_elbow: rightElbow,
      right_hand: rightHand,
      left_knee: leftKnee,
      left_foot: leftFoot,
      right_knee: rightKnee,
      right_foot: rightFoot,
    };

    const rightPropEntry =
      propAttachments.right &&
      catalog.props &&
      catalog.props[propAttachments.right.id]
        ? catalog.props[propAttachments.right.id]
        : null;
    const defaultAccent = String(
      spec.accent_color ||
        spec.accentColor ||
        (rightPropEntry && rightPropEntry.default_accent) ||
        charDef.default_accent ||
        "#0072B2"
    );

    return {
      characterId: charMatch.id,
      poseId: poseMatch.id,
      expressionId: exprMatch.id,
      hairId: hairMatch ? hairMatch.id : "none",
      accessoryId: accMatch ? accMatch.id : "none",
      clothingId: clothingMatch ? clothingMatch.id : "none",
      defaultAccent,
      facing: facingSign === -1 ? "left" : "right",
      facingSign,
      headRadius,
      torsoLeanDeg,
      headTiltDeg,
      hip,
      shoulder,
      neck,
      headCenter,
      leftElbow,
      leftHand,
      rightElbow,
      rightHand,
      leftKnee,
      leftFoot,
      rightKnee,
      rightFoot,
      joints,
      props: propAttachments,
      primitives,
      headwearPrimitives,
      emotePrimitives,
      propPrimitives,
      upperContourPoints,
      boundingPoints,
      boundingBox: {
        minX,
        minY,
        maxX,
        maxY,
        width: maxX - minX,
        height: maxY - minY,
        centerX: 0.5 * (minX + maxX),
        centerY: 0.5 * (minY + maxY),
      },
    };
  }

  // ---------------------------------------------------------------------------
  // 4. Pillar 6 Contour-Aware Speech Router (routeSpeechCalloutJS)
  // ---------------------------------------------------------------------------

  function wrapSpeechLines(text, maxChars) {
    const rawLines = String(text == null ? "" : text).split(/\r?\n/);
    const limit = Math.max(10, Number(maxChars || 26));
    const lines = [];
    for (const raw of rawLines) {
      const trimmed = raw.trim();
      if (!trimmed) {
        if (rawLines.length > 1) lines.push("");
        continue;
      }
      const words = trimmed.split(/\s+/);
      let current = words[0];
      for (let i = 1; i < words.length; i += 1) {
        if ((current + " " + words[i]).length <= limit) {
          current += " " + words[i];
        } else {
          lines.push(current);
          current = words[i];
        }
      }
      lines.push(current);
    }
    return lines.length ? lines : [""];
  }

  function segmentsIntersect2D(a, b, c, d) {
    const orient = (p, q, r) =>
      (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
    const o1 = orient(a, b, c);
    const o2 = orient(a, b, d);
    const o3 = orient(c, d, a);
    const o4 = orient(c, d, b);
    return o1 * o2 < -1e-9 && o3 * o4 < -1e-9;
  }

  function pointToSegmentDist2D(p, a, b) {
    const dx = b[0] - a[0];
    const dy = b[1] - a[1];
    const len2 = dx * dx + dy * dy;
    if (len2 <= 1e-12) return Math.hypot(p[0] - a[0], p[1] - a[1]);
    const t = Math.max(
      0,
      Math.min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2)
    );
    return Math.hypot(p[0] - (a[0] + t * dx), p[1] - (a[1] + t * dy));
  }

  function collectObstacleSegments(rig) {
    const segs = [];
    const groups = [
      rig.primitives || [],
    ];
    for (const grp of groups) {
      for (const prim of grp) {
        if (prim.kind === "polyline" && Array.isArray(prim.points)) {
          for (let i = 0; i + 1 < prim.points.length; i += 1) {
            segs.push([prim.points[i], prim.points[i + 1]]);
          }
          if (prim.closed && prim.points.length > 2) {
            segs.push([
              prim.points[prim.points.length - 1],
              prim.points[0],
            ]);
          }
        } else {
          const pts = samplePrimitivePoints(prim);
          for (let i = 0; i + 1 < pts.length; i += 1) {
            segs.push([pts[i], pts[i + 1]]);
          }
        }
      }
    }
    return segs;
  }

  function nearestPointOnRect(box, pt) {
    const cx = Math.max(box.minX, Math.min(box.maxX, pt[0]));
    const cy = Math.max(box.minY, Math.min(box.maxY, pt[1]));
    return [cx, cy];
  }

  function routeSpeechCalloutJS(rig, speechOpts) {
    const opts =
      typeof speechOpts === "string"
        ? { text: speechOpts }
        : Object.assign({}, speechOpts || {});
    const text = String(opts.text == null ? "" : opts.text);
    const kind = String(opts.kind || opts.bubbleKind || "line")
      .trim()
      .toLowerCase();
    if (!["line", "speech", "thought", "narration"].includes(kind)) {
      throw new Error(
        `Unsupported speech callout kind "${kind}". Expected "line", "speech", "thought", or "narration".`
      );
    }

    const lines = wrapSpeechLines(text, opts.maxChars || 26);
    const fontScale = Number(opts.fontSizeScale || 0.105);
    const lineHeight = fontScale * 1.26;
    const padX = kind === "line" ? 0.042 : 0.064;
    const padY = kind === "line" ? 0.032 : 0.048;
    const maxLineChars = Math.max(...lines.map((l) => l.length), 1);
    const boxW = Math.max(0.22, maxLineChars * fontScale * 0.54 + 2 * padX);
    const boxH = Math.max(0.12, lines.length * lineHeight + 2 * padY);

    const hc = rig.headCenter;
    const hr = rig.headRadius || 0.12;

    if (kind === "narration") {
      const cx =
        opts.offset && Array.isArray(opts.offset)
          ? hc[0] + Number(opts.offset[0])
          : rig.boundingBox.centerX;
      const cy =
        opts.offset && Array.isArray(opts.offset)
          ? hc[1] + Number(opts.offset[1])
          : rig.boundingBox.maxY + 0.12 + 0.5 * boxH;
      return {
        kind,
        text,
        lines,
        fontScale,
        lineHeight,
        box: {
          cx,
          cy,
          width: boxW,
          height: boxH,
          minX: cx - 0.5 * boxW,
          minY: cy - 0.5 * boxH,
          maxX: cx + 0.5 * boxW,
          maxY: cy + 0.5 * boxH,
          padX,
          padY,
        },
        leader: null,
        thoughtBubbles: [],
        unsketchedFrame: true,
      };
    }

    const contourPts = rig.boundingPoints;
    const obstacleSegs = collectObstacleSegments(rig);
    const clearance = Number(opts.clearance != null ? opts.clearance : 0.036);
    const minTick = 0.18;
    const maxTick = 0.4;
    const desiredTick = Math.max(
      minTick,
      Math.min(maxTick, Number(opts.leaderLength || 0.24))
    );

    const rayExitDistance = (ux, uy) => {
      let rExit = hr + clearance;
      for (const p of contourPts) {
        const dx = p[0] - hc[0];
        const dy = p[1] - hc[1];
        const along = dx * ux + dy * uy;
        const perp = Math.abs(-dx * uy + dy * ux);
        if (along > -0.02 && perp < 0.085) {
          rExit = Math.max(rExit, along + clearance);
        }
      }
      return rExit;
    };

    const scoreCandidateRay = (deg) => {
      const rad = deg * DEG2RAD;
      const ux = Math.cos(rad);
      const uy = Math.sin(rad);
      const rExit = rayExitDistance(ux, uy);
      const endPt = [hc[0] + rExit * ux, hc[1] + rExit * uy];
      const startPt = [
        endPt[0] + desiredTick * ux,
        endPt[1] + desiredTick * uy,
      ];

      // Position box so startPt sits cleanly on box boundary outward along (ux, uy)
      const tx = Math.abs(ux) > 1e-4 ? (0.5 * boxW) / Math.abs(ux) : 1e6;
      const ty = Math.abs(uy) > 1e-4 ? (0.5 * boxH) / Math.abs(uy) : 1e6;
      const boxCenterDist = Math.min(tx, ty);
      const cx = startPt[0] + ux * boxCenterDist;
      const cy = startPt[1] + uy * boxCenterDist;
      const box = {
        cx,
        cy,
        width: boxW,
        height: boxH,
        minX: cx - 0.5 * boxW,
        minY: cy - 0.5 * boxH,
        maxX: cx + 0.5 * boxW,
        maxY: cy + 0.5 * boxH,
        padX,
        padY,
      };
      const snappedStart = nearestPointOnRect(box, endPt);
      const segLen = Math.hypot(
        snappedStart[0] - endPt[0],
        snappedStart[1] - endPt[1]
      );

      let penalty = 0;
      for (const seg of obstacleSegs) {
        if (segmentsIntersect2D(snappedStart, endPt, seg[0], seg[1])) {
          penalty += 500;
        }
        const dEnd = pointToSegmentDist2D(endPt, seg[0], seg[1]);
        if (dEnd < 0.024) penalty += (0.024 - dEnd) * 400;
      }
      const headDist = pointToSegmentDist2D(hc, snappedStart, endPt);
      if (headDist < hr + 0.015) {
        penalty += 500;
      }
      for (const p of rig.boundingPoints) {
        if (
          p[0] > box.minX - 0.015 &&
          p[0] < box.maxX + 0.015 &&
          p[1] > box.minY - 0.015 &&
          p[1] < box.maxY + 0.015
        ) {
          penalty += 80;
        }
      }
      // Prefer forward-upper direction unless blocked by raised prop/beret/emote
      const prefDeg = rig.facingSign === -1 ? 124 : 56;
      const angDiff = Math.abs(deg - prefDeg);
      penalty += angDiff * 0.08 + rExit * 1.4;
      return {
        deg,
        penalty,
        box,
        start: snappedStart,
        end: endPt,
        length: segLen,
      };
    };

    let chosen = null;
    if (opts.offset && Array.isArray(opts.offset)) {
      const ox = Number(opts.offset[0]);
      const oy = Number(opts.offset[1]);
      const reqDeg =
        Math.abs(ox) < 1e-6 && Math.abs(oy) < 1e-6
          ? rig.facingSign === -1
            ? 124
            : 56
          : Math.atan2(oy, ox) / DEG2RAD;
      const direct = scoreCandidateRay(reqDeg);
      if (direct.penalty < 250) {
        chosen = direct;
      }
    }

    if (!chosen) {
      const candidateAngles =
        rig.facingSign === -1
          ? [124, 108, 140, 90, 72, 56, 152, 42]
          : [56, 72, 40, 90, 108, 124, 28, 138];
      for (const ang of candidateAngles) {
        const cand = scoreCandidateRay(ang);
        if (!chosen || cand.penalty < chosen.penalty) {
          chosen = cand;
        }
      }
    }

    // Clamp final leader length strictly inside [minTick, maxTick]
    const dx = chosen.start[0] - chosen.end[0];
    const dy = chosen.start[1] - chosen.end[1];
    const curLen = Math.hypot(dx, dy) || 1e-6;
    if (curLen < minTick || curLen > maxTick) {
      const targetLen = Math.max(minTick, Math.min(maxTick, curLen));
      const shiftX = (dx / curLen) * (targetLen - curLen);
      const shiftY = (dy / curLen) * (targetLen - curLen);
      chosen.start = [chosen.start[0] + shiftX, chosen.start[1] + shiftY];
      chosen.box.cx += shiftX;
      chosen.box.cy += shiftY;
      chosen.box.minX += shiftX;
      chosen.box.maxX += shiftX;
      chosen.box.minY += shiftY;
      chosen.box.maxY += shiftY;
      chosen.length = targetLen;
    }

    const thoughtBubbles = [];
    if (kind === "thought") {
      for (const [frac, rad] of [
        [0.25, 0.016],
        [0.58, 0.025],
      ]) {
        thoughtBubbles.push({
          cx: chosen.end[0] + frac * (chosen.start[0] - chosen.end[0]),
          cy: chosen.end[1] + frac * (chosen.start[1] - chosen.end[1]),
          r: rad,
        });
      }
    }

    return {
      kind,
      text,
      lines,
      fontScale,
      lineHeight,
      box: chosen.box,
      leader: {
        start: chosen.start,
        end: chosen.end,
        length: round2(
          Math.hypot(
            chosen.start[0] - chosen.end[0],
            chosen.start[1] - chosen.end[1]
          )
        ),
        strokeTier: "leader",
        colorRole: "ink",
      },
      thoughtBubbles,
      unsketchedFrame: true,
    };
  }

  // ---------------------------------------------------------------------------
  // 5. Long-Wavelength Hand-Drift Sketch Helpers (~100 px, Zero Crinkles)
  // ---------------------------------------------------------------------------

  function sketchSegmentPx(p0, p1, wiggleAmp, wavelengthPx, seed) {
    if (wiggleAmp <= 0.01) return [p0, p1];
    const dx = p1[0] - p0[0];
    const dy = p1[1] - p0[1];
    const len = Math.hypot(dx, dy);
    if (len < 3.0) return [p0, p1];
    const waveLen = Math.max(60.0, Number(wavelengthPx || 100.0));
    const steps = Math.max(6, Math.min(16, Math.round(len / 14)));
    const cycles = Math.max(0.55, Math.min(len / waveLen, 2.2));
    const effAmp = wiggleAmp * 0.65 * Math.min(1.0, len / 38.0);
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

  function sketchPolylinePx(pts, closed, wiggleAmp, wavelengthPx, seedBase) {
    if (!pts || pts.length < 2 || wiggleAmp <= 0.01) {
      return pts ? pts.slice() : [];
    }
    const out = [];
    const count = closed ? pts.length : pts.length - 1;
    for (let i = 0; i < count; i += 1) {
      const a = pts[i];
      const b = pts[(i + 1) % pts.length];
      const seg = sketchSegmentPx(
        a,
        b,
        wiggleAmp,
        wavelengthPx,
        seedBase + i * 1.9
      );
      for (let k = i === 0 ? 0 : 1; k < seg.length; k += 1) {
        out.push(seg[k]);
      }
    }
    return out;
  }

  function buildPlacementMapper(placement) {
    const p = Object.assign(
      { x: 120, y: 200, heightPx: 140, rotationDeg: 0 },
      placement || {}
    );
    const S = Number(
      p.heightPx != null
        ? p.heightPx
        : p.sizePx != null
        ? p.sizePx
        : p.scale || 140
    );
    const rotRad = Number(p.rotationDeg || 0) * DEG2RAD;
    const cr = Math.cos(rotRad);
    const sr = Math.sin(rotRad);
    return {
      anchorX: Number(p.x),
      anchorY: Number(p.y),
      scalePx: S,
      rotationDeg: Number(p.rotationDeg || 0),
      toPx(localPt) {
        const sx = Number(localPt[0]) * S;
        const sy = Number(localPt[1]) * S;
        const rx = sx * cr - sy * sr;
        const ry = sx * sr + sy * cr;
        return [p.x + rx, p.y - ry];
      },
    };
  }

  function resolvePrimitiveStyle(prim, themeCtx) {
    const rawFillRole =
      prim.fill_role != null
        ? prim.fill_role
        : prim.facecolor_role != null
        ? prim.facecolor_role
        : prim.fill === true
        ? prim.color_role || "surface"
        : typeof prim.fill === "string"
        ? prim.fill
        : "none";
    const fill = resolveColorRoleJS(rawFillRole, themeCtx, null);
    const rawStrokeRole =
      prim.stroke_role != null
        ? prim.stroke_role
        : prim.edgecolor_role != null
        ? prim.edgecolor_role
        : prim.stroke === false
        ? "none"
        : prim.color_role || "ink";
    const stroke = resolveColorRoleJS(rawStrokeRole, themeCtx, fill);
    const lw =
      stroke === "none"
        ? 0
        : resolveStrokeWidthJS(prim.stroke_tier || "primary", themeCtx, 1.0);
    const alpha =
      prim.alpha != null
        ? Number(prim.alpha)
        : prim.fill_alpha != null
        ? Number(prim.fill_alpha)
        : 1.0;
    const dashed = Boolean(prim.dashed || prim.linestyle === "--");
    return { fill, stroke, lw, alpha, dashed };
  }

  // ---------------------------------------------------------------------------
  // 6. Dual-Backend Isotropic Vector Rendering (Canvas 2D & Standalone SVG)
  // ---------------------------------------------------------------------------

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

  function renderPrimitiveListCanvas(ctx, primitives, mapper, themeCtx) {
    const S = mapper.scalePx;
    const fontChain = `'${themeCtx.fontFamily}', 'Comic Neue', sans-serif`;

    for (let idx = 0; idx < primitives.length; idx += 1) {
      const prim = primitives[idx];
      const st = resolvePrimitiveStyle(prim, themeCtx);
      ctx.save();
      if (st.alpha < 1.0) ctx.globalAlpha = st.alpha;
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      if (st.dashed && typeof ctx.setLineDash === "function") {
        ctx.setLineDash([4.5, 3.5]);
      } else if (typeof ctx.setLineDash === "function") {
        ctx.setLineDash([]);
      }

      if (prim.kind === "circle") {
        const c = mapper.toPx([prim.cx, prim.cy]);
        const r = prim.r * S;
        ctx.beginPath();
        if (themeCtx.wiggle <= 0.01 || r < 3.0) {
          ctx.arc(c[0], c[1], r, 0, Math.PI * 2);
        } else {
          const steps = 28;
          for (let k = 0; k <= steps; k += 1) {
            const th = (Math.PI * 2 * k) / steps;
            const wr =
              r +
              themeCtx.wiggle *
                0.38 *
                Math.sin(2.0 * th + idx * 1.73) *
                Math.min(1.0, r / 18.0);
            const px = c[0] + wr * Math.cos(th);
            const py = c[1] + wr * Math.sin(th);
            if (k === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          }
          ctx.closePath();
        }
        if (st.fill !== "none") {
          ctx.fillStyle = st.fill;
          ctx.fill();
        }
        if (st.stroke !== "none" && st.lw > 0) {
          ctx.strokeStyle = st.stroke;
          ctx.lineWidth = st.lw;
          ctx.stroke();
        }
      } else if (prim.kind === "ellipse") {
        const c = mapper.toPx([prim.cx, prim.cy]);
        const rx = prim.rx * S;
        const ry = prim.ry * S;
        const rot = -(Number(prim.angle_deg || 0) + mapper.rotationDeg) * DEG2RAD;
        ctx.beginPath();
        if (typeof ctx.ellipse === "function" && themeCtx.wiggle <= 0.01) {
          ctx.ellipse(c[0], c[1], rx, ry, rot, 0, Math.PI * 2);
        } else {
          const cr = Math.cos(rot);
          const sr = Math.sin(rot);
          const steps = 28;
          for (let k = 0; k <= steps; k += 1) {
            const th = (Math.PI * 2 * k) / steps;
            const drift =
              themeCtx.wiggle > 0.01
                ? themeCtx.wiggle * 0.32 * Math.sin(2.0 * th + idx * 2.1)
                : 0;
            const ex = (rx + drift) * Math.cos(th);
            const ey = (ry + drift) * Math.sin(th);
            const px = c[0] + ex * cr - ey * sr;
            const py = c[1] + ex * sr + ey * cr;
            if (k === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          }
          ctx.closePath();
        }
        if (st.fill !== "none") {
          ctx.fillStyle = st.fill;
          ctx.fill();
        }
        if (st.stroke !== "none" && st.lw > 0) {
          ctx.strokeStyle = st.stroke;
          ctx.lineWidth = st.lw;
          ctx.stroke();
        }
      } else if (prim.kind === "arc") {
        const c = mapper.toPx([prim.cx, prim.cy]);
        const rx = prim.rx * S;
        const ry = prim.ry * S;
        const rot = -(Number(prim.angle_deg || 0) + mapper.rotationDeg) * DEG2RAD;
        const cr = Math.cos(rot);
        const sr = Math.sin(rot);
        const steps = 22;
        ctx.beginPath();
        for (let k = 0; k <= steps; k += 1) {
          const deg =
            prim.theta1 + ((prim.theta2 - prim.theta1) * k) / steps;
          const th = deg * DEG2RAD;
          const ex = rx * Math.cos(th);
          const ey = -ry * Math.sin(th);
          const px = c[0] + ex * cr - ey * sr;
          const py = c[1] + ex * sr + ey * cr;
          if (k === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        if (st.fill !== "none") {
          ctx.closePath();
          ctx.fillStyle = st.fill;
          ctx.fill();
        }
        if (st.stroke !== "none" && st.lw > 0) {
          ctx.strokeStyle = st.stroke;
          ctx.lineWidth = st.lw;
          ctx.stroke();
        }
      } else if (prim.kind === "polyline" && Array.isArray(prim.points)) {
        const rawPx = prim.points.map((pt) => mapper.toPx(pt));
        const pts = sketchPolylinePx(
          rawPx,
          prim.closed,
          themeCtx.wiggle,
          themeCtx.sketchLength,
          idx + 1
        );
        if (pts.length >= 2) {
          ctx.beginPath();
          ctx.moveTo(pts[0][0], pts[0][1]);
          for (let k = 1; k < pts.length; k += 1) {
            ctx.lineTo(pts[k][0], pts[k][1]);
          }
          if (prim.closed) ctx.closePath();
          if (st.fill !== "none") {
            ctx.fillStyle = st.fill;
            ctx.fill();
          }
          if (st.stroke !== "none" && st.lw > 0) {
            ctx.strokeStyle = st.stroke;
            ctx.lineWidth = st.lw;
            ctx.stroke();
          }
        }
      } else if (prim.kind === "text") {
        const p = mapper.toPx([prim.x, prim.y]);
        const fontPx = Math.max(
          8.0,
          Number(prim.size_scale || 0.11) * S
        );
        const col = resolveColorRoleJS(
          prim.color_role || "ink",
          themeCtx,
          prim.bg_ref || null
        );
        ctx.font = `${fontPx.toFixed(1)}px ${fontChain}`;
        ctx.fillStyle = col;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(String(prim.text || ""), p[0], p[1]);
      }
      ctx.restore();
    }
  }

  function renderSpeechCalloutCanvas(ctx, callout, mapper, themeCtx) {
    if (!callout || !callout.text) return;
    const S = mapper.scalePx;
    const fontChain = `'${themeCtx.fontFamily}', 'Comic Neue', sans-serif`;
    const tl = mapper.toPx([callout.box.minX, callout.box.maxY]);
    const w = callout.box.width * S;
    const h = callout.box.height * S;
    const r = callout.kind === "thought" ? 12 : callout.kind === "speech" ? 9 : 6;

    ctx.save();
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    if (callout.leader && callout.kind !== "thought") {
      const a = mapper.toPx(callout.leader.start);
      const b = mapper.toPx(callout.leader.end);
      ctx.beginPath();
      ctx.moveTo(a[0], a[1]);
      ctx.lineTo(b[0], b[1]);
      ctx.strokeStyle = themeCtx.ink;
      ctx.lineWidth = themeCtx.sw.leader;
      ctx.stroke();
    } else if (callout.kind === "thought") {
      for (const bub of callout.thoughtBubbles) {
        const bc = mapper.toPx([bub.cx, bub.cy]);
        ctx.beginPath();
        ctx.arc(bc[0], bc[1], bub.r * S, 0, Math.PI * 2);
        ctx.fillStyle = themeCtx.bg;
        ctx.fill();
        ctx.strokeStyle = themeCtx.ink;
        ctx.lineWidth = themeCtx.sw.leader;
        ctx.stroke();
      }
    }

    // Un-sketched paper halo / bubble frame (Pillars 3 & 4)
    if (callout.kind !== "line") {
      drawRoundedRectCanvas(ctx, tl[0], tl[1], w, h, r);
      ctx.globalAlpha = 0.96;
      ctx.fillStyle = themeCtx.bg;
      ctx.fill();
      ctx.globalAlpha = 1.0;
      if (callout.kind === "thought" && typeof ctx.setLineDash === "function") {
        ctx.setLineDash([4.5, 3.5]);
      }
      ctx.strokeStyle = themeCtx.ink;
      ctx.lineWidth = themeCtx.sw.overlay;
      ctx.stroke();
      if (typeof ctx.setLineDash === "function") ctx.setLineDash([]);
    }

    const fontPx = Math.max(9.0, callout.fontScale * S);
    const lineStep = callout.lineHeight * S;
    const center = mapper.toPx([callout.box.cx, callout.box.cy]);
    const startY =
      center[1] - 0.5 * (callout.lines.length - 1) * lineStep;
    ctx.font = `${fontPx.toFixed(1)}px ${fontChain}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    if (callout.kind === "line" && typeof ctx.strokeText === "function") {
      ctx.save();
      ctx.strokeStyle = themeCtx.bg;
      ctx.lineWidth = 3.8;
      ctx.lineJoin = "round";
      ctx.globalAlpha = 0.92;
      for (let i = 0; i < callout.lines.length; i += 1) {
        ctx.strokeText(callout.lines[i], center[0], startY + i * lineStep);
      }
      ctx.restore();
    }
    ctx.fillStyle = themeCtx.ink;
    for (let i = 0; i < callout.lines.length; i += 1) {
      ctx.fillText(callout.lines[i], center[0], startY + i * lineStep);
    }
    ctx.restore();
  }

  function renderCharacterCanvasJS(ctx, rig, placement, themeOpts) {
    if (!ctx || !rig) {
      throw new Error("renderCharacterCanvasJS requires ctx and solved rig.");
    }
    const themeCtx = resolveThemeContextJS(
      Object.assign({ accent: rig.defaultAccent }, themeOpts || {})
    );
    const mapper = buildPlacementMapper(placement);
    renderPrimitiveListCanvas(ctx, rig.primitives, mapper, themeCtx);
    const speechArg =
      (placement && placement.speech) || (themeOpts && themeOpts.speech);
    if (speechArg) {
      const callout =
        speechArg.box && speechArg.lines
          ? speechArg
          : routeSpeechCalloutJS(rig, speechArg);
      renderSpeechCalloutCanvas(ctx, callout, mapper, themeCtx);
    }
    return { theme: themeCtx, scalePx: mapper.scalePx };
  }

  function renderIconCanvasJS(ctx, iconName, placement, themeOpts) {
    if (!ctx) throw new Error("renderIconCanvasJS requires a 2D canvas ctx.");
    const catalog = getCatalogJS(themeOpts && themeOpts.catalog);
    const key = String(iconName || "")
      .trim()
      .toLowerCase();
    if (
      !catalog.icons ||
      !Object.prototype.hasOwnProperty.call(catalog.icons, key)
    ) {
      throw new Error(`Unknown icon "${iconName}".`);
    }
    const themeCtx = resolveThemeContextJS(themeOpts);
    const p = Object.assign({ x: 64, y: 64, sizePx: 64 }, placement || {});
    const mapper = buildPlacementMapper({
      x: p.x,
      y: p.y,
      heightPx: p.sizePx != null ? p.sizePx : p.heightPx || 64,
      rotationDeg: p.rotationDeg || 0,
    });
    const prims = extractPrimitiveList(catalog.icons[key]);
    renderPrimitiveListCanvas(ctx, prims, mapper, themeCtx);
    return { iconId: key, theme: themeCtx, sizePx: mapper.scalePx };
  }

  function escapeXml(val) {
    return String(val)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&apos;");
  }

  function fmtSvgNum(val) {
    return Number(val).toFixed(2);
  }

  function pointsToSvgPath(pts, closed) {
    if (!pts.length) return "";
    const parts = [`M ${fmtSvgNum(pts[0][0])} ${fmtSvgNum(pts[0][1])}`];
    for (let i = 1; i < pts.length; i += 1) {
      parts.push(`L ${fmtSvgNum(pts[i][0])} ${fmtSvgNum(pts[i][1])}`);
    }
    if (closed) parts.push("Z");
    return parts.join(" ");
  }

  function renderPrimitiveListSVG(primitives, mapper, themeCtx) {
    const S = mapper.scalePx;
    const fontAttr = escapeXml(
      `'${themeCtx.fontFamily}', 'Comic Neue', sans-serif`
    );
    const els = [];

    for (let idx = 0; idx < primitives.length; idx += 1) {
      const prim = primitives[idx];
      const st = resolvePrimitiveStyle(prim, themeCtx);
      const fillAttr = `fill="${escapeXml(st.fill)}"`;
      const strokeAttr =
        st.stroke !== "none" && st.lw > 0
          ? `stroke="${escapeXml(st.stroke)}" stroke-width="${fmtSvgNum(
              st.lw
            )}" stroke-linecap="round" stroke-linejoin="round"`
          : `stroke="none"`;
      const alphaAttr =
        st.alpha < 1.0 ? ` opacity="${fmtSvgNum(st.alpha)}"` : "";
      const dashAttr = st.dashed ? ` stroke-dasharray="4.5 3.5"` : "";

      if (prim.kind === "circle") {
        const c = mapper.toPx([prim.cx, prim.cy]);
        const r = prim.r * S;
        if (themeCtx.wiggle <= 0.01 || r < 3.0) {
          els.push(
            `<circle cx="${fmtSvgNum(c[0])}" cy="${fmtSvgNum(
              c[1]
            )}" r="${fmtSvgNum(r)}" ${fillAttr} ${strokeAttr}${dashAttr}${alphaAttr}/>`
          );
        } else {
          const pts = [];
          const steps = 28;
          for (let k = 0; k < steps; k += 1) {
            const th = (Math.PI * 2 * k) / steps;
            const wr =
              r +
              themeCtx.wiggle *
                0.38 *
                Math.sin(2.0 * th + idx * 1.73) *
                Math.min(1.0, r / 18.0);
            pts.push([c[0] + wr * Math.cos(th), c[1] + wr * Math.sin(th)]);
          }
          els.push(
            `<path d="${pointsToSvgPath(
              pts,
              true
            )}" ${fillAttr} ${strokeAttr}${dashAttr}${alphaAttr}/>`
          );
        }
      } else if (prim.kind === "ellipse") {
        const c = mapper.toPx([prim.cx, prim.cy]);
        const rx = prim.rx * S;
        const ry = prim.ry * S;
        const rotDeg = -(Number(prim.angle_deg || 0) + mapper.rotationDeg);
        if (themeCtx.wiggle <= 0.01) {
          const tf =
            Math.abs(rotDeg) > 1e-3
              ? ` transform="rotate(${fmtSvgNum(rotDeg)} ${fmtSvgNum(
                  c[0]
                )} ${fmtSvgNum(c[1])})"`
              : "";
          els.push(
            `<ellipse cx="${fmtSvgNum(c[0])}" cy="${fmtSvgNum(
              c[1]
            )}" rx="${fmtSvgNum(rx)}" ry="${fmtSvgNum(
              ry
            )}"${tf} ${fillAttr} ${strokeAttr}${dashAttr}${alphaAttr}/>`
          );
        } else {
          const rot = rotDeg * DEG2RAD;
          const cr = Math.cos(rot);
          const sr = Math.sin(rot);
          const pts = [];
          const steps = 28;
          for (let k = 0; k < steps; k += 1) {
            const th = (Math.PI * 2 * k) / steps;
            const drift =
              themeCtx.wiggle * 0.32 * Math.sin(2.0 * th + idx * 2.1);
            const ex = (rx + drift) * Math.cos(th);
            const ey = (ry + drift) * Math.sin(th);
            pts.push([
              c[0] + ex * cr - ey * sr,
              c[1] + ex * sr + ey * cr,
            ]);
          }
          els.push(
            `<path d="${pointsToSvgPath(
              pts,
              true
            )}" ${fillAttr} ${strokeAttr}${dashAttr}${alphaAttr}/>`
          );
        }
      } else if (prim.kind === "arc") {
        const c = mapper.toPx([prim.cx, prim.cy]);
        const rx = prim.rx * S;
        const ry = prim.ry * S;
        const rot =
          -(Number(prim.angle_deg || 0) + mapper.rotationDeg) * DEG2RAD;
        const cr = Math.cos(rot);
        const sr = Math.sin(rot);
        const pts = [];
        const steps = 22;
        for (let k = 0; k <= steps; k += 1) {
          const deg =
            prim.theta1 + ((prim.theta2 - prim.theta1) * k) / steps;
          const th = deg * DEG2RAD;
          const ex = rx * Math.cos(th);
          const ey = -ry * Math.sin(th);
          pts.push([c[0] + ex * cr - ey * sr, c[1] + ex * sr + ey * cr]);
        }
        els.push(
          `<path d="${pointsToSvgPath(
            pts,
            st.fill !== "none"
          )}" ${fillAttr} ${strokeAttr}${dashAttr}${alphaAttr}/>`
        );
      } else if (prim.kind === "polyline" && Array.isArray(prim.points)) {
        const rawPx = prim.points.map((pt) => mapper.toPx(pt));
        const pts = sketchPolylinePx(
          rawPx,
          prim.closed,
          themeCtx.wiggle,
          themeCtx.sketchLength,
          idx + 1
        );
        if (pts.length >= 2) {
          els.push(
            `<path d="${pointsToSvgPath(
              pts,
              prim.closed
            )}" ${fillAttr} ${strokeAttr}${dashAttr}${alphaAttr}/>`
          );
        }
      } else if (prim.kind === "text") {
        const p = mapper.toPx([prim.x, prim.y]);
        const fontPx = Math.max(8.0, Number(prim.size_scale || 0.11) * S);
        const col = resolveColorRoleJS(
          prim.color_role || "ink",
          themeCtx,
          prim.bg_ref || null
        );
        els.push(
          `<text x="${fmtSvgNum(p[0])}" y="${fmtSvgNum(
            p[1]
          )}" fill="${escapeXml(
            col
          )}" font-family="${fontAttr}" font-size="${fmtSvgNum(
            fontPx
          )}" text-anchor="middle" dominant-baseline="central">${escapeXml(
            prim.text
          )}</text>`
        );
      }
    }
    return els.join("\n");
  }

  function renderSpeechCalloutSVG(callout, mapper, themeCtx) {
    if (!callout || !callout.text) return "";
    const S = mapper.scalePx;
    const fontAttr = escapeXml(
      `'${themeCtx.fontFamily}', 'Comic Neue', sans-serif`
    );
    const tl = mapper.toPx([callout.box.minX, callout.box.maxY]);
    const w = callout.box.width * S;
    const h = callout.box.height * S;
    const r =
      callout.kind === "thought" ? 12 : callout.kind === "speech" ? 9 : 6;
    const els = [
      `<g class="xm-speech-callout" data-kind="${escapeXml(
        callout.kind
      )}" data-bbox="${fmtSvgNum(tl[0])},${fmtSvgNum(tl[1])},${fmtSvgNum(
        w
      )},${fmtSvgNum(h)}">`,
    ];

    if (callout.leader && callout.kind !== "thought") {
      const a = mapper.toPx(callout.leader.start);
      const b = mapper.toPx(callout.leader.end);
      els.push(
        `<line x1="${fmtSvgNum(a[0])}" y1="${fmtSvgNum(
          a[1]
        )}" x2="${fmtSvgNum(b[0])}" y2="${fmtSvgNum(
          b[1]
        )}" stroke="${escapeXml(themeCtx.ink)}" stroke-width="${fmtSvgNum(
          themeCtx.sw.leader
        )}" stroke-linecap="round"/>`
      );
    } else if (callout.kind === "thought") {
      for (const bub of callout.thoughtBubbles) {
        const bc = mapper.toPx([bub.cx, bub.cy]);
        els.push(
          `<circle cx="${fmtSvgNum(bc[0])}" cy="${fmtSvgNum(
            bc[1]
          )}" r="${fmtSvgNum(bub.r * S)}" fill="${escapeXml(
            themeCtx.bg
          )}" stroke="${escapeXml(themeCtx.ink)}" stroke-width="${fmtSvgNum(
            themeCtx.sw.leader
          )}"/>`
        );
      }
    }

    if (callout.kind !== "line") {
      const frameStroke = `stroke="${escapeXml(themeCtx.ink)}" stroke-width="${fmtSvgNum(
        themeCtx.sw.overlay
      )}"${
        callout.kind === "thought" ? ' stroke-dasharray="4.5 3.5"' : ""
      }`;
      els.push(
        `<rect x="${fmtSvgNum(tl[0])}" y="${fmtSvgNum(
          tl[1]
        )}" width="${fmtSvgNum(w)}" height="${fmtSvgNum(
          h
        )}" rx="${r}" ry="${r}" fill="${escapeXml(
          themeCtx.bg
        )}" fill-opacity="0.96" ${frameStroke}/>`
      );
    }

    const fontPx = Math.max(9.0, callout.fontScale * S);
    const lineStep = callout.lineHeight * S;
    const center = mapper.toPx([callout.box.cx, callout.box.cy]);
    const startY = center[1] - 0.5 * (callout.lines.length - 1) * lineStep;
    const haloAttr =
      callout.kind === "line"
        ? ` stroke="${escapeXml(
            themeCtx.bg
          )}" stroke-width="3.8" stroke-linejoin="round" stroke-opacity="0.92" paint-order="stroke"`
        : "";
    for (let i = 0; i < callout.lines.length; i += 1) {
      els.push(
        `<text x="${fmtSvgNum(center[0])}" y="${fmtSvgNum(
          startY + i * lineStep
        )}" fill="${escapeXml(
          themeCtx.ink
        )}" font-family="${fontAttr}" font-size="${fmtSvgNum(
          fontPx
        )}" text-anchor="middle" dominant-baseline="central"${haloAttr}>${escapeXml(
          callout.lines[i]
        )}</text>`
      );
    }
    els.push("</g>");
    return els.join("\n");
  }

  function renderCharacterSVGJS(rig, placement, themeOpts) {
    if (!rig) throw new Error("renderCharacterSVGJS requires a solved rig.");
    const themeCtx = resolveThemeContextJS(
      Object.assign({ accent: rig.defaultAccent }, themeOpts || {})
    );
    const mapper = buildPlacementMapper(placement);
    const bodySvg = renderPrimitiveListSVG(rig.primitives, mapper, themeCtx);
    const speechArg =
      (placement && placement.speech) || (themeOpts && themeOpts.speech);
    let speechSvg = "";
    if (speechArg) {
      const callout =
        speechArg.box && speechArg.lines
          ? speechArg
          : routeSpeechCalloutJS(rig, speechArg);
      speechSvg = renderSpeechCalloutSVG(callout, mapper, themeCtx);
    }
    return [
      `<g class="xm-character" data-character="${escapeXml(
        rig.characterId
      )}" data-pose="${escapeXml(rig.poseId)}" data-preset="${escapeXml(
        themeCtx.presetName
      )}">`,
      bodySvg,
      speechSvg,
      "</g>",
    ]
      .filter(Boolean)
      .join("\n");
  }

  function renderIconSVGJS(iconName, placement, themeOpts) {
    const catalog = getCatalogJS(themeOpts && themeOpts.catalog);
    const key = String(iconName || "")
      .trim()
      .toLowerCase();
    if (
      !catalog.icons ||
      !Object.prototype.hasOwnProperty.call(catalog.icons, key)
    ) {
      throw new Error(`Unknown icon "${iconName}".`);
    }
    const themeCtx = resolveThemeContextJS(themeOpts);
    const p = Object.assign({ x: 64, y: 64, sizePx: 64 }, placement || {});
    const mapper = buildPlacementMapper({
      x: p.x,
      y: p.y,
      heightPx: p.sizePx != null ? p.sizePx : p.heightPx || 64,
      rotationDeg: p.rotationDeg || 0,
    });
    const prims = extractPrimitiveList(catalog.icons[key]);
    return `<g class="xm-icon" data-icon="${escapeXml(key)}">\n${renderPrimitiveListSVG(
      prims,
      mapper,
      themeCtx
    )}\n</g>`;
  }

  let _cachedNodePatrickFontCss = null;
  function _loadNodePatrickHandFontCss() {
    /* @xm-standalone-start:return ""; */
    if (_cachedNodePatrickFontCss !== null) return _cachedNodePatrickFontCss;
    if (typeof require === "function" && typeof __dirname === "string") {
      try {
        const fs = require("fs");
        const path = require("path");
        const fp = path.join(
          __dirname,
          "..",
          "fonts",
          "PatrickHand-Regular.ttf"
        );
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

  function exportStandaloneCharacterSVGJS(specInput, explicitCatalog, optsInput) {
    const opts = Object.assign({ heightPx: 220, padPx: 22 }, optsInput || {});
    const catalog = getCatalogJS(explicitCatalog);
    const rig =
      specInput && specInput.primitives && specInput.boundingBox
        ? specInput
        : solveCharacterKinematicsJS(specInput, catalog);
    const mergedThemeOpts = Object.assign(
      { accent: rig.defaultAccent },
      opts
    );
    const themeCtx = resolveThemeContextJS(mergedThemeOpts);

    let minX = rig.boundingBox.minX;
    let minY = rig.boundingBox.minY;
    let maxX = rig.boundingBox.maxX;
    let maxY = rig.boundingBox.maxY;

    let callout = null;
    const rawSpeech =
      opts.speech != null
        ? opts.speech
        : specInput && specInput.speech != null
        ? {
            text: specInput.speech,
            kind: specInput.bubble_kind || specInput.bubbleKind || "line",
            offset: specInput.speech_offset || specInput.speechOffset,
          }
        : null;
    if (rawSpeech) {
      callout = routeSpeechCalloutJS(rig, rawSpeech);
      minX = Math.min(minX, callout.box.minX);
      minY = Math.min(minY, callout.box.minY);
      maxX = Math.max(maxX, callout.box.maxX);
      maxY = Math.max(maxY, callout.box.maxY);
    }

    const S = Number(opts.heightPx || 220);
    const pad = Number(opts.padPx || 22);
    const svgW = Math.max(64, Math.ceil((maxX - minX) * S + 2 * pad));
    const svgH = Math.max(64, Math.ceil((maxY - minY) * S + 2 * pad));
    const anchorX = pad - minX * S;
    const anchorY = pad + maxY * S;

    const groupSvg = renderCharacterSVGJS(
      rig,
      {
        x: anchorX,
        y: anchorY,
        heightPx: S,
        rotationDeg: Number(
          (specInput && (specInput.rotation_deg || specInput.rotationDeg)) || 0
        ),
        speech: callout,
      },
      mergedThemeOpts
    );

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
    if (!fontCssBlocks.length) {
      const nodeFont = _loadNodePatrickHandFontCss();
      if (nodeFont) fontCssBlocks.push(nodeFont);
    }
    const styleCss = [
      ...fontCssBlocks,
      `svg { font-family: '${themeCtx.fontFamily}', 'Comic Neue', sans-serif; }`,
    ].join("\n");

    const bgRect = opts.transparent
      ? ""
      : `  <rect width="${svgW}" height="${svgH}" fill="${escapeXml(
          themeCtx.figBg
        )}"/>`;

    return [
      `<svg xmlns="http://www.w3.org/2000/svg" width="${svgW}" height="${svgH}" viewBox="0 0 ${svgW} ${svgH}" role="img" aria-label="${escapeXml(
        `${rig.characterId} (${rig.poseId})`
      )}">`,
      `  <defs><style type="text/css"><![CDATA[\n${styleCss}\n  ]]></style></defs>`,
      bgRect,
      groupSvg,
      "</svg>",
    ]
      .filter(Boolean)
      .join("\n");
  }

  // ---------------------------------------------------------------------------
  // 7. PEP-8 (<= 80 Col) Python Code Generator (characterToPythonSnippetJS)
  // ---------------------------------------------------------------------------

  function pyQuote(str) {
    return (
      '"' +
      String(str)
        .replace(/\\/g, "\\\\")
        .replace(/"/g, '\\"')
        .replace(/\r/g, "")
        .replace(/\n/g, "\\n") +
      '"'
    );
  }

  function formatPyStringArg(indent, kwName, rawValue, trailingComma) {
    const suffix = trailingComma ? "," : "";
    const single = `${indent}${kwName}=${pyQuote(rawValue)}${suffix}`;
    if (single.length <= MAX_PY_COL) {
      return [single];
    }
    const str = String(rawValue).replace(/\r/g, "");
    const innerIndent = indent + "    ";
    const chunkMax = Math.max(18, MAX_PY_COL - innerIndent.length - 4);
    const chunks = [];
    let rest = str;
    while (rest.length > 0) {
      if (rest.length <= chunkMax) {
        chunks.push(rest);
        break;
      }
      let cut = rest.lastIndexOf(" ", chunkMax);
      if (cut < Math.floor(chunkMax * 0.4)) cut = chunkMax;
      else cut += 1;
      chunks.push(rest.slice(0, cut));
      rest = rest.slice(cut);
    }
    const out = [`${indent}${kwName}=(`];
    for (const ch of chunks) {
      out.push(`${innerIndent}${pyQuote(ch)}`);
    }
    out.push(`${indent})${suffix}`);
    return out;
  }

  function formatPyJointsArg(indent, jointsObj) {
    const inner = indent + "    ";
    const lines = [`${indent}joints={`];
    for (const [k, v] of Object.entries(jointsObj)) {
      if (v == null) continue;
      if (Array.isArray(v)) {
        lines.push(
          `${inner}${pyQuote(k)}: (${Number(v[0])}, ${Number(v[1])}),`
        );
      } else {
        lines.push(`${inner}${pyQuote(k)}: ${Number(v)},`);
      }
    }
    lines.push(`${indent}},`);
    return lines;
  }

  function characterToPythonSnippetJS(specInput, optsInput) {
    const spec = Object.assign(
      {
        character: "cueball",
        xy: [0.5, 0.14],
        scale: null,
        size: null,
        pose: "stand",
        facing: "right",
        flip: false,
      },
      specInput || {}
    );
    const opts = Object.assign(
      {
        includeImports: true,
        preset: spec.preset || "classic",
        precise: Boolean(spec.precise),
        axVar: "ax",
        callOnly: false,
      },
      optsInput || {}
    );

    const xy = Array.isArray(spec.xy) ? spec.xy : [0.5, 0.14];
    const axVar = String(opts.axVar || "ax");
    const useContext = !opts.callOnly && Boolean(opts.includeImports);
    const baseIndent = useContext ? "    " : "";
    const argIndent = baseIndent + "    ";

    const argBlocks = [
      [`${argIndent}${axVar},`],
      [
        `${argIndent}(${Number(xy[0]).toFixed(2)}, ${Number(xy[1]).toFixed(
          2
        )}),`,
      ],
      [`${argIndent}character=${pyQuote(spec.character || "cueball")},`],
    ];

    const scaleVal = spec.scale != null ? spec.scale : spec.size;
    if (scaleVal != null && Math.abs(Number(scaleVal) - 0.26) > 1e-6) {
      argBlocks.push([`${argIndent}scale=${Number(scaleVal).toFixed(2)},`]);
    }
    if (spec.pose && spec.pose !== "stand") {
      argBlocks.push([`${argIndent}pose=${pyQuote(spec.pose)},`]);
    }
    if (spec.expression && spec.expression !== "neutral") {
      argBlocks.push([
        `${argIndent}expression=${pyQuote(spec.expression)},`,
      ]);
    }
    if (spec.facing && spec.facing !== "right") {
      argBlocks.push([`${argIndent}facing=${pyQuote(spec.facing)},`]);
    }
    if (spec.flip) {
      argBlocks.push([`${argIndent}flip=True,`]);
    }
    if (spec.hair) {
      argBlocks.push([`${argIndent}hair=${pyQuote(spec.hair)},`]);
    }
    if (spec.accessory) {
      argBlocks.push([`${argIndent}accessory=${pyQuote(spec.accessory)},`]);
    }
    if (spec.clothing) {
      argBlocks.push([`${argIndent}clothing=${pyQuote(spec.clothing)},`]);
    }
    if (spec.prop && !spec.right_prop) {
      argBlocks.push([`${argIndent}prop=${pyQuote(spec.prop)},`]);
    }
    if (spec.left_prop) {
      argBlocks.push([`${argIndent}left_prop=${pyQuote(spec.left_prop)},`]);
    }
    if (spec.right_prop) {
      argBlocks.push([`${argIndent}right_prop=${pyQuote(spec.right_prop)},`]);
    }
    if (spec.joints && typeof spec.joints === "object") {
      argBlocks.push(formatPyJointsArg(argIndent, spec.joints));
    }
    if (spec.speech != null && String(spec.speech).length > 0) {
      argBlocks.push(
        formatPyStringArg(argIndent, "speech", String(spec.speech), true)
      );
      const bKind = spec.bubble_kind || spec.bubbleKind;
      if (bKind && bKind !== "line") {
        argBlocks.push([`${argIndent}bubble_kind=${pyQuote(bKind)},`]);
      }
    }
    if (
      spec.rotation_deg != null &&
      Math.abs(Number(spec.rotation_deg)) > 1e-6
    ) {
      argBlocks.push([
        `${argIndent}rotation_deg=${Number(spec.rotation_deg).toFixed(1)},`,
      ]);
    }
    if (spec.coords && spec.coords !== "axes") {
      argBlocks.push([`${argIndent}coords=${pyQuote(spec.coords)},`]);
    }

    const callLines = [`${baseIndent}xm.draw_stick_scientist(`];
    for (const blk of argBlocks) {
      for (const ln of blk) callLines.push(ln);
    }
    callLines.push(`${baseIndent})`);

    if (!useContext) {
      return callLines.join("\n");
    }

    const presetStr = String(opts.preset || "classic");
    const styleArgs = [`preset=${pyQuote(presetStr)}`];
    if (opts.precise) styleArgs.push("precise=True");

    const lines = [
      "import matplotlib.pyplot as plt",
      "import xkcd_matchem as xm",
      "",
      `with xm.xkcd_style(${styleArgs.join(", ")}):`,
      `    fig, ${axVar} = plt.subplots(figsize=(5.5, 4.5))`,
      `    ${axVar}.set_axis_off()`,
      ...callLines,
    ];
    return lines.join("\n");
  }

  // ---------------------------------------------------------------------------
  // 8. Public Export Surface (globalThis / window / CommonJS)
  // ---------------------------------------------------------------------------

  const XMCharacterRig = {
    THEME_PRESETS,
    BOOTSTRAP_STORYTELLING_CATALOG,
    getCatalogJS,
    getThemePresetJS,
    strokeWeightsJS,
    relativeLuminanceJS,
    wcagContrastRatioJS,
    isDarkBackgroundJS,
    bestContrastTextJS,
    ensureWcagColorJS,
    resolveThemeContextJS,
    resolveColorRoleJS,
    resolveStrokeWidthJS,
    solveCharacterKinematicsJS,
    routeSpeechCalloutJS,
    renderCharacterCanvasJS,
    renderIconCanvasJS,
    renderCharacterSVGJS,
    renderIconSVGJS,
    exportStandaloneCharacterSVGJS,
    characterToPythonSnippetJS,
  };

  root.XMCharacterRig = XMCharacterRig;
  if (typeof window !== "undefined") {
    window.XMCharacterRig = XMCharacterRig;
  }
  if (typeof module !== "undefined" && module.exports) {
    module.exports = XMCharacterRig;
  }
})(typeof globalThis !== "undefined" ? globalThis : this);

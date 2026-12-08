/* Copyright 2026 xkcd-matchem contributors
 * Licensed under the Apache License, Version 2.0.
 * Milestone 6 Wave-1 UI Orchestrator:
 * - Workspace 5: Character & Scientific Props Studio (17 roles, 29 FK poses,
 *   7-joint FK sliders, 10 expressions, 21 props, 18 vector icons, presets).
 * - Workspace 6: WYSIWYG Millimeter Figure, Poster, Comic & Explainer Composer
 *   (7 templates, 9 insert tools, pointer drag/8-handle resize/snap/marquee,
 *   keyboard shortcuts, Align/Distribute/Layers, Mobile Stack Editor, SVG/PNG/
 *   <=80-col Python export, and .xkcdmc.json v1.0 round-trip sync).
 * - Integrated Offline Help, Scientific Conventions & Keyboard Shortcut Modal.
 */
(() => {
  "use strict";

  const rootGlobal = typeof globalThis !== "undefined" ? globalThis : window;
  const winObj = typeof window !== "undefined" ? window : rootGlobal;
  const bridge = winObj.XMStudioBridge || rootGlobal.XMStudioBridge;
  const wsUI = winObj.XMStudioWorkspacesUI || rootGlobal.XMStudioWorkspacesUI;
  if (!bridge || !wsUI || typeof document === "undefined") return;

  const MAX_CANVAS_BACKING_PX = 4096;
  const MM_TO_PX_SVG = 3.7795275591;

  // -------------------------------------------------------------------------
  // 1. Safe DOM, Accessibility, Theme & DPR-Cap Utilities
  // -------------------------------------------------------------------------
  function dom(tag, attrs, children) {
    const el = document.createElement(tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v === null || v === undefined) continue;
        if (k === "className") el.className = String(v);
        else if (k === "textContent") el.textContent = String(v);
        else if (k === "value") el.value = String(v);
        else if (k === "checked") el.checked = Boolean(v);
        else if (k === "disabled") el.disabled = Boolean(v);
        else if (k === "open") {
          if (v) el.setAttribute("open", "");
        } else if (k === "style" && typeof v === "object") {
          Object.assign(el.style, v);
        } else if (k.startsWith("on") && typeof v === "function") {
          el.addEventListener(k.slice(2).toLowerCase(), v);
        } else {
          el.setAttribute(k, String(v));
        }
      }
    }
    if (Array.isArray(children)) {
      for (const ch of children) {
        if (ch === null || ch === undefined) continue;
        if (typeof ch === "string") {
          const sp = document.createElement("span");
          sp.textContent = ch;
          el.appendChild(sp);
        } else {
          el.appendChild(ch);
        }
      }
    }
    return el;
  }

  function labeledField(id, labelText, controlEl) {
    if (controlEl) {
      controlEl.setAttribute("id", id);
      if (!controlEl.getAttribute("aria-label")) {
        controlEl.setAttribute("aria-label", labelText);
      }
    }
    return dom("div", { className: "xm-ed-field" }, [
      dom("label", { for: id, className: "xm-ed-label", textContent: labelText }),
      controlEl,
    ]);
  }

  function announce(msg) {
    const el = document.getElementById("xm-status");
    if (el) el.textContent = String(msg || "");
  }

  function escXml(val) {
    return String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function pyStr(val) {
    return (
      '"' +
      String(val ?? "")
        .replace(/\\/g, "\\\\")
        .replace(/"/g, '\\"')
        .replace(/\r/g, "")
        .replace(/\n/g, "\\n") +
      '"'
    );
  }

  function wrapPyCall(prefix, callee, args, indent = "") {
    const single = `${indent}${prefix}${callee}(${args.join(", ")})`;
    if (single.length <= 78 && args.every((a) => !a.includes("\n"))) return single;
    const inner = `${indent}    `;
    return `${indent}${prefix}${callee}(\n${args.map((a) => `${inner}${a}`).join(",\n")},\n${indent})`;
  }

  function downloadText(filename, content, mime = "image/svg+xml;charset=utf-8") {
    const blob = new Blob([content], { type: mime });
    const link = document.createElement("a");
    link.download = filename;
    link.href = URL.createObjectURL(blob);
    link.click();
  }

  function getCharRig() {
    return winObj.XMCharacterRig || rootGlobal.XMCharacterRig || null;
  }

  function getPlots2D() {
    return winObj.XMPlots2D || rootGlobal.XMPlots2D || null;
  }

  function getExternalComposerEngine() {
    return winObj.XMComposerEngine || rootGlobal.XMComposerEngine || null;
  }

  function getEmbeddedFontCss() {
    if (winObj.XM_FONT_CSS) return String(winObj.XM_FONT_CSS);
    if (rootGlobal.XM_FONT_CSS) return String(rootGlobal.XM_FONT_CSS);
    const blocks = [];
    for (const st of Array.from(document.querySelectorAll("style"))) {
      const m = String(st.textContent || "").match(/@font-face\s*\{[^}]*\}/g);
      if (m) blocks.push(...m);
    }
    return blocks.join("\n");
  }

  function getThemeInfo() {
    const st = bridge.getState() || {};
    const pName = st.preset || "classic";
    const rigMod = getCharRig();
    const pObj = rigMod && typeof rigMod.getThemePresetJS === "function"
      ? rigMod.getThemePresetJS(pName)
      : { figure_facecolor: "#FFFFFF", axes_facecolor: "#FFFFFF", ink_color: "#111111", linewidth: 1.8 };
    const pTable = (typeof bridge.getPresetsTable === "function" && bridge.getPresetsTable()) || {};
    const cfg = pTable[pName] || { bg: "#FFFFFF" };
    const rawBg = String(st.background || cfg.bg || "#FFFFFF").toUpperCase();
    const isDefaultBg = rawBg === String(cfg.bg || "#FFFFFF").toUpperCase();
    const bg = (isDefaultBg ? String(pObj.figure_facecolor || rawBg) : rawBg).toUpperCase();
    const dark = bridge.isDarkBg(bg);
    const ink = pObj.ink_color || (dark ? "#F2EFE9" : "#111111");
    const baseLw = Number(pObj.linewidth || 1.8);
    return {
      preset: pName,
      bg,
      dark,
      ink,
      surface: dark ? "#242B38" : "#F8FAFC",
      parchment: pName === "blueprint" ? "#1E4976" : (dark ? "#252A34" : "#FDF8EC"),
      guide: dark ? "rgba(226,232,240,0.36)" : "rgba(71,85,105,0.38)",
      precise: Boolean(st.precise),
      wiggle: st.precise ? 0 : Number(st.wiggle ?? 1.0),
      sw: {
        frame: baseLw * 1.06,
        primary: baseLw * 1.0,
        overlay: baseLw * 0.70,
        leader: baseLw * 0.60,
        guide: baseLw * 0.52,
      },
    };
  }

  function sizeCanvasDprCapped(canvasEl, fallbackW = 720, fallbackH = 460) {
    const wrap = canvasEl.parentNode;
    const rect = (wrap && typeof wrap.getBoundingClientRect === "function")
      ? wrap.getBoundingClientRect()
      : canvasEl.getBoundingClientRect();
    const cssW = Math.max(120, Math.round(rect.width || fallbackW));
    const cssH = Math.max(120, Math.round(rect.height || fallbackH));
    const rawDpr = Math.max(1, Math.min(Number(winObj.devicePixelRatio || 1), 2.5));
    const capDpr = Math.min(
      rawDpr,
      MAX_CANVAS_BACKING_PX / cssW,
      MAX_CANVAS_BACKING_PX / cssH
    );
    const dpr = Math.max(0.25, capDpr);
    const backW = Math.min(MAX_CANVAS_BACKING_PX, Math.max(1, Math.round(cssW * dpr)));
    const backH = Math.min(MAX_CANVAS_BACKING_PX, Math.max(1, Math.round(cssH * dpr)));
    if (canvasEl.width !== backW || canvasEl.height !== backH) {
      canvasEl.width = backW;
      canvasEl.height = backH;
    }
    const ctx = canvasEl.getContext("2d");
    if (ctx && typeof ctx.setTransform === "function") {
      ctx.setTransform(backW / cssW, 0, 0, backH / cssH, 0, 0);
    }
    return { ctx, cssW, cssH, dpr: backW / cssW, backW, backH };
  }

  // -------------------------------------------------------------------------
  // 2. Workspace 5: Character & Scientific Props Studio
  // -------------------------------------------------------------------------
  const DEFAULT_CHAR_PRESETS = [
    {
      id: "preset_pi_presenter",
      name: "PI Presenter",
      spec: {
        character: "ponytail",
        pose: "present",
        expression: "excited",
        facing: "right",
        scale: 0.30,
        rotation_deg: 0,
        hair: "",
        accessory: "",
        clothing: "lab_coat",
        left_prop: "",
        right_prop: "pointer",
        bubble_kind: "line",
        speech: "Notice the 1.12 eV indirect gap!",
        speech_offset: [0.34, 0.20],
        joints: null,
      },
    },
    {
      id: "preset_bench_spec",
      name: "Bench Spectroscopist",
      spec: {
        character: "spectroscopist",
        pose: "operate_lab",
        expression: "curious",
        facing: "right",
        scale: 0.30,
        rotation_deg: 0,
        hair: "",
        accessory: "safety_goggles",
        clothing: "lab_coat",
        left_prop: "flask",
        right_prop: "pipette",
        bubble_kind: "line",
        speech: "Cu Ka (200) reflection confirmed.",
        speech_offset: [0.34, 0.22],
        joints: null,
      },
    },
    {
      id: "preset_hpc_theorist",
      name: "HPC Theorist",
      spec: {
        character: "computationalist",
        pose: "eureka",
        expression: "eureka",
        facing: "left",
        scale: 0.30,
        rotation_deg: 0,
        hair: "",
        accessory: "",
        clothing: "",
        left_prop: "laptop",
        right_prop: "coffee_mug",
        bubble_kind: "thought",
        speech: "Zero imaginary phonon modes!",
        speech_offset: [-0.34, 0.22],
        joints: null,
      },
    },
  ];

  const charState = {
    previewMode: "character", // "character" | "icons"
    selectedIcon: "flask",
    activePresetId: "preset_pi_presenter",
    presetDraftName: "Custom Scientist",
    presets: JSON.parse(JSON.stringify(DEFAULT_CHAR_PRESETS)),
    jointsCustom: false,
    jointValues: {
      torso_lean_deg: 0,
      head_tilt_deg: 0,
      left_shoulder: -16,
      left_elbow: 8,
      right_shoulder: 16,
      right_elbow: 8,
      left_hip: -13,
      left_knee: 0,
      right_hip: 13,
      right_knee: 0,
    },
    spec: JSON.parse(JSON.stringify(DEFAULT_CHAR_PRESETS[0].spec)),
    lastPlacement: null,
    iconTileBoxes: [],
  };

  function getCatalogLists() {
    const rig = getCharRig();
    const cat = (rig && typeof rig.getCatalogJS === "function" && rig.getCatalogJS()) || {};
    return {
      catalog: cat,
      characters: Object.keys(cat.characters || { cueball: 1 }),
      poses: Object.keys(cat.poses || { stand: 1 }),
      expressions: Object.keys(cat.expressions || { neutral: 1 }),
      hairstyles: Object.keys(cat.hairstyles || { none: 1 }),
      accessories: Object.keys(cat.accessories || { none: 1 }),
      clothing: Object.keys(cat.clothing || { none: 1 }),
      props: Object.keys(cat.props || { pointer: 1 }),
      icons: Object.keys(cat.icons || { flask: 1 }),
    };
  }

  function syncJointSlidersFromPose() {
    const { catalog } = getCatalogLists();
    const poseDef = (catalog.poses && catalog.poses[charState.spec.pose]) || {};
    const exprDef = (catalog.expressions && catalog.expressions[charState.spec.expression]) || {};
    const la = poseDef.left_arm || [-16, 8];
    const ra = poseDef.right_arm || [16, 8];
    const ll = poseDef.left_leg || [-13, 0];
    const rl = poseDef.right_leg || [13, 0];
    charState.jointValues = {
      torso_lean_deg: Math.round(Number(poseDef.torso_lean_deg || 0) + Number(exprDef.torso_lean_delta_deg || 0)),
      head_tilt_deg: Math.round(Number(poseDef.head_tilt_deg || 0) + Number(exprDef.head_tilt_delta_deg || 0)),
      left_shoulder: Math.round(Number(la[0])),
      left_elbow: Math.round(Number(la[1])),
      right_shoulder: Math.round(Number(ra[0])),
      right_elbow: Math.round(Number(ra[1])),
      left_hip: Math.round(Number(ll[0])),
      left_knee: Math.round(Number(ll[1])),
      right_hip: Math.round(Number(rl[0])),
      right_knee: Math.round(Number(rl[1])),
    };
  }
  syncJointSlidersFromPose();

  function buildActiveCharacterSpec() {
    const s = charState.spec;
    const out = {
      character: s.character || "cueball",
      pose: s.pose || "stand",
      expression: s.expression || "neutral",
      facing: s.facing || "right",
      scale: Number(s.scale || 0.30),
      rotation_deg: Number(s.rotation_deg || 0),
      bubble_kind: s.bubble_kind || "line",
      speech: String(s.speech || ""),
      speech_offset: Array.isArray(s.speech_offset) ? s.speech_offset.slice() : [0.34, 0.20],
    };
    if (s.hair) out.hair = s.hair;
    if (s.accessory) out.accessory = s.accessory;
    if (s.clothing) out.clothing = s.clothing;
    if (s.left_prop) out.left_prop = s.left_prop;
    if (s.right_prop) out.right_prop = s.right_prop;
    if (charState.jointsCustom) {
      const j = charState.jointValues;
      out.joints = {
        torso_lean_deg: Number(j.torso_lean_deg),
        head_tilt_deg: Number(j.head_tilt_deg),
        left_arm: [Number(j.left_shoulder), Number(j.left_elbow)],
        right_arm: [Number(j.right_shoulder), Number(j.right_elbow)],
        left_leg: [Number(j.left_hip), Number(j.left_knee)],
        right_leg: [Number(j.right_hip), Number(j.right_knee)],
      };
    }
    return out;
  }

  function buildCharacterPythonSnippet() {
    const t = getThemeInfo();
    const rigMod = getCharRig();
    if (charState.previewMode === "icons") {
      const styleArgs = [`preset=${pyStr(t.preset)}`];
      if (t.precise) styleArgs.push("precise=True");
      return [
        "import matplotlib.pyplot as plt",
        "import xkcd_matchem as xm",
        "",
        `with xm.xkcd_style(${styleArgs.join(", ")}):`,
        "    fig, ax = plt.subplots(figsize=(4.5, 4.5))",
        "    ax.set_axis_off()",
        `    xm.draw_icon(ax, ${pyStr(charState.selectedIcon)}, xy=(0.5, 0.5), size=0.65)`,
        "",
      ].join("\n");
    }
    const spec = buildActiveCharacterSpec();
    if (rigMod && typeof rigMod.characterToPythonSnippetJS === "function") {
      return rigMod.characterToPythonSnippetJS(spec, {
        includeImports: true,
        preset: t.preset,
        precise: t.precise,
      }).trimEnd() + "\n";
    }
    return `import xkcd_matchem as xm\n`;
  }

  function exportActiveCharacterSVG() {
    const t = getThemeInfo();
    const rigMod = getCharRig();
    const fontCss = getEmbeddedFontCss();
    if (!rigMod) return "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"240\" height=\"240\"></svg>";
    if (charState.previewMode === "icons") {
      const iconSvg = rigMod.renderIconSVGJS(
        charState.selectedIcon,
        { x: 120, y: 125, sizePx: 140 },
        { preset: t.preset, precise: t.precise, background: t.bg }
      );
      return [
        `<svg xmlns="http://www.w3.org/2000/svg" width="240" height="240" viewBox="0 0 240 240" role="img" aria-label="${escXml(charState.selectedIcon)}">`,
        fontCss ? `  <defs><style type="text/css"><![CDATA[\n${fontCss}\n  ]]></style></defs>` : "",
        `  <rect width="240" height="240" fill="${escXml(t.bg)}"/>`,
        iconSvg,
        "</svg>",
      ].filter(Boolean).join("\n");
    }
    const spec = buildActiveCharacterSpec();
    return rigMod.exportStandaloneCharacterSVGJS(spec, null, {
      preset: t.preset,
      precise: t.precise,
      background: t.bg,
      heightPx: 240,
      padPx: 26,
      fontCss,
    });
  }

  function paintCharacterSceneToCtx(ctx, cssW, cssH, includeGuides) {
    const t = getThemeInfo();
    const rigMod = getCharRig();
    ctx.save();
    ctx.fillStyle = t.bg;
    ctx.fillRect(0, 0, cssW, cssH);
    if (!rigMod) {
      ctx.restore();
      return;
    }

    if (charState.previewMode === "icons") {
      const { icons } = getCatalogLists();
      const heroSize = Math.max(64, Math.min(cssW * 0.26, cssH * 0.42, 148));
      const heroX = cssW >= 540 ? cssW * 0.22 : cssW * 0.5;
      const heroY = cssW >= 540 ? cssH * 0.48 : cssH * 0.25;
      rigMod.renderIconCanvasJS(
        ctx,
        charState.selectedIcon,
        { x: heroX, y: heroY, sizePx: heroSize },
        { preset: t.preset, precise: t.precise, background: t.bg }
      );
      ctx.font = "bold 15px 'Patrick Hand', sans-serif";
      ctx.fillStyle = t.ink;
      ctx.textAlign = "center";
      ctx.fillText(`xm.draw_icon("${charState.selectedIcon}")`, heroX, heroY + heroSize * 0.62);

      const gridLeft = cssW >= 540 ? cssW * 0.42 : 12;
      const gridTop = cssW >= 540 ? 18 : cssH * 0.44;
      const gridW = Math.max(120, cssW - gridLeft - 12);
      const gridH = Math.max(90, cssH - gridTop - 12);
      const cols = cssW >= 460 ? 6 : 3;
      const rows = Math.ceil(icons.length / cols);
      const cellW = gridW / cols;
      const cellH = gridH / rows;
      const boxes = [];
      icons.forEach((ic, idx) => {
        const c = idx % cols;
        const r = Math.floor(idx / cols);
        const bx = gridLeft + c * cellW;
        const by = gridTop + r * cellH;
        const isSel = ic === charState.selectedIcon;
        if (includeGuides) {
          ctx.save();
          ctx.strokeStyle = isSel ? "#2563EB" : t.guide;
          ctx.lineWidth = isSel ? 2.0 : 1.0;
          ctx.strokeRect(bx + 2, by + 2, cellW - 4, cellH - 4);
          ctx.restore();
        }
        const sz = Math.max(18, Math.min(cellW * 0.54, cellH * 0.54, 44));
        rigMod.renderIconCanvasJS(
          ctx,
          ic,
          { x: bx + cellW * 0.5, y: by + cellH * 0.42, sizePx: sz },
          { preset: t.preset, precise: t.precise, background: t.bg }
        );
        ctx.font = "11px 'Patrick Hand', sans-serif";
        ctx.fillStyle = t.ink;
        ctx.textAlign = "center";
        ctx.fillText(ic, bx + cellW * 0.5, by + cellH - 6);
        boxes.push({ icon: ic, x: bx, y: by, w: cellW, h: cellH });
      });
      charState.iconTileBoxes = boxes;
      ctx.restore();
      return;
    }

    // Subtle ground baseline guide
    const spec = buildActiveCharacterSpec();
    const rig = rigMod.solveCharacterKinematicsJS(spec);
    const charH = Math.max(90, Math.min(cssH * 0.56, cssW * 0.46, 260)) * (Number(spec.scale || 0.30) / 0.30);
    const groundY = Math.min(cssH - 28, cssH * 0.80);
    const anchorX = cssW * 0.46;

    if (includeGuides) {
      ctx.save();
      ctx.strokeStyle = t.guide;
      ctx.lineWidth = t.sw.guide;
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      ctx.moveTo(cssW * 0.14, groundY);
      ctx.lineTo(cssW * 0.86, groundY);
      ctx.stroke();
      ctx.restore();
    }

    const speechArg = spec.speech
      ? {
          text: spec.speech,
          kind: spec.bubble_kind || "line",
          offset: spec.speech_offset,
        }
      : null;
    rigMod.renderCharacterCanvasJS(
      ctx,
      rig,
      {
        x: anchorX,
        y: groundY,
        heightPx: charH,
        rotationDeg: spec.rotation_deg || 0,
        speech: speechArg,
      },
      { preset: t.preset, precise: t.precise, background: t.bg }
    );
    charState.lastPlacement = { anchorX, groundY, charH };
    ctx.restore();
  }

  function renderCharacterCanvas() {
    const canvasEl = document.getElementById("xm-char-canvas");
    if (!canvasEl) return;
    const { ctx, cssW, cssH } = sizeCanvasDprCapped(canvasEl, 680, 440);
    if (!ctx) return;
    paintCharacterSceneToCtx(ctx, cssW, cssH, true);

    const readout = document.getElementById("xm-char-readout");
    if (readout) {
      if (charState.previewMode === "icons") {
        readout.textContent = `Icon Preview: ${charState.selectedIcon} (18 vector scientific icons) — Click any tile or Insert into Composer`;
      } else {
        const s = charState.spec;
        const fkTag = charState.jointsCustom ? "custom 7-joint FK" : `pose="${s.pose}"`;
        const propsTag = [s.left_prop && `L:${s.left_prop}`, s.right_prop && `R:${s.right_prop}`].filter(Boolean).join(", ") || "no props";
        readout.textContent = `Character: ${s.character} | ${fkTag} | expr="${s.expression}" | ${propsTag} | leader="${s.bubble_kind}"`;
      }
    }
    canvasEl.setAttribute(
      "aria-label",
      charState.previewMode === "icons"
        ? `Scientific vector icon preview showing ${charState.selectedIcon} and all 18 icons.`
        : `Stick scientist ${charState.spec.character} in ${charState.spec.pose} pose with ${charState.spec.bubble_kind} callout.`
    );
  }

  function renderCharacterPresetsBar() {
    const bar = document.getElementById("xm-char-presets-bar");
    if (!bar) return;
    bar.innerHTML = "";
    bar.appendChild(dom("span", {
      className: "xm-ed-label",
      style: { marginRight: "4px", fontWeight: "700" },
      textContent: "Presets:",
    }));
    for (const pr of charState.presets) {
      const btn = dom("button", {
        type: "button",
        id: `xm-char-preset-chip-${pr.id}`,
        className: `xm-char-preset-chip${charState.activePresetId === pr.id ? " active" : ""}`,
        textContent: pr.name,
        "aria-pressed": charState.activePresetId === pr.id ? "true" : "false",
        onclick: () => applyCharacterPreset(pr.id),
      });
      bar.appendChild(btn);
    }
  }

  function applyCharacterPreset(presetId) {
    const found = charState.presets.find((p) => p.id === presetId);
    if (!found) return;
    charState.previewMode = "character";
    charState.activePresetId = found.id;
    charState.spec = JSON.parse(JSON.stringify(found.spec));
    if (found.spec.joints) {
      charState.jointsCustom = true;
      const j = found.spec.joints;
      charState.jointValues = {
        torso_lean_deg: Number(j.torso_lean_deg || 0),
        head_tilt_deg: Number(j.head_tilt_deg || 0),
        left_shoulder: Number((j.left_arm && j.left_arm[0]) ?? -16),
        left_elbow: Number((j.left_arm && j.left_arm[1]) ?? 8),
        right_shoulder: Number((j.right_arm && j.right_arm[0]) ?? 16),
        right_elbow: Number((j.right_arm && j.right_arm[1]) ?? 8),
        left_hip: Number((j.left_leg && j.left_leg[0]) ?? -13),
        left_knee: Number((j.left_leg && j.left_leg[1]) ?? 0),
        right_hip: Number((j.right_leg && j.right_leg[0]) ?? 13),
        right_knee: Number((j.right_leg && j.right_knee) ?? (j.right_leg && j.right_leg[1]) ?? 0),
      };
    } else {
      charState.jointsCustom = false;
      syncJointSlidersFromPose();
    }
    refreshWorkspace5();
    announce(`Loaded character preset "${found.name}"`);
  }

  function saveCurrentCharacterPreset() {
    const name = String(charState.presetDraftName || "").trim() || `Scientist ${charState.presets.length + 1}`;
    const id = "preset_custom_" + name.toLowerCase().replace(/[^a-z0-9]+/g, "_") + "_" + (charState.presets.length + 1);
    const snap = buildActiveCharacterSpec();
    charState.presets.push({
      id,
      name,
      spec: Object.assign({}, charState.spec, { joints: snap.joints || null }),
    });
    charState.activePresetId = id;
    const extEng = getExternalComposerEngine();
    if (composerSession && typeof composerSession.saveComponentPreset === "function") {
      composerSession.saveComponentPreset(name, Object.assign({ kind: "character" }, snap));
    } else if (extEng && composerSession && typeof composerSession.savePreset === "function") {
      composerSession.savePreset(name, Object.assign({ kind: "character" }, snap));
    }
    renderCharacterPresetsBar();
    announce(`Saved character preset "${name}"`);
    return id;
  }

  function buildSelectOptions(items, currentVal, emptyLabel) {
    const opts = [];
    if (emptyLabel !== null && emptyLabel !== undefined) {
      opts.push(dom("option", { value: "", textContent: emptyLabel }));
    }
    for (const item of items) {
      const opt = dom("option", { value: item, textContent: item });
      if (item === currentVal) opt.selected = true;
      opts.push(opt);
    }
    return opts;
  }

  function renderWorkspace5Inspector() {
    const pane = document.getElementById("xm-ws-inspector-character");
    if (!pane) return;
    pane.innerHTML = "";
    const lists = getCatalogLists();
    const s = charState.spec;

    // 1. Mode Switcher (Character Rig vs 18 Vector Scientific Icons)
    const modeCard = dom("div", { className: "xm-ed-card" }, [
      dom("div", { className: "xm-ed-card-title", textContent: "Character & Scientific Asset Studio" }),
      dom("div", { className: "xm-ed-btn-row" }, [
        dom("button", {
          type: "button",
          id: "xm-char-mode-rig",
          className: `xm-btn${charState.previewMode === "character" ? " xm-btn-primary" : ""}`,
          "aria-pressed": charState.previewMode === "character" ? "true" : "false",
          textContent: "Character Rig (17)",
          onclick: () => {
            charState.previewMode = "character";
            refreshWorkspace5();
          },
        }),
        dom("button", {
          type: "button",
          id: "xm-char-mode-icons",
          className: `xm-btn${charState.previewMode === "icons" ? " xm-btn-primary" : ""}`,
          "aria-pressed": charState.previewMode === "icons" ? "true" : "false",
          textContent: "Icon Preview (18)",
          onclick: () => {
            charState.previewMode = "icons";
            refreshWorkspace5();
          },
        }),
      ]),
    ]);
    pane.appendChild(modeCard);

    if (charState.previewMode === "icons") {
      const iconSel = dom("select", {
        id: "xm-char-icon-select",
        className: "xm-ed-select",
        value: charState.selectedIcon,
        onchange: (e) => {
          charState.selectedIcon = e.target.value;
          refreshWorkspace5();
        },
      }, buildSelectOptions(lists.icons, charState.selectedIcon, null));
      iconSel.value = charState.selectedIcon;

      const chipGrid = dom("div", { className: "xm-icon-grid" }, lists.icons.map((ic) => dom("button", {
        type: "button",
        id: `xm-char-icon-chip-${ic}`,
        className: `xm-icon-chip${charState.selectedIcon === ic ? " active" : ""}`,
        textContent: ic,
        "aria-pressed": charState.selectedIcon === ic ? "true" : "false",
        onclick: () => {
          charState.selectedIcon = ic;
          refreshWorkspace5();
        },
      })));

      pane.appendChild(dom("div", { className: "xm-ed-card" }, [
        dom("div", { className: "xm-ed-card-title", textContent: "18 Theme-Adaptive Scientific Icons" }),
        labeledField("xm-char-icon-select", "Active Scientific Icon", iconSel),
        chipGrid,
        dom("div", { className: "xm-ed-btn-row" }, [
          dom("button", {
            type: "button",
            id: "xm-char-insert-btn",
            className: "xm-btn xm-btn-primary",
            textContent: "Insert Icon into Composer ->",
            onclick: insertFromWorkspace5IntoComposer,
          }),
        ]),
      ]));
      return;
    }

    // 2. Character Role, Pose, Expression, Facing, Scale & Rotation
    const charSel = dom("select", {
      id: "xm-char-select",
      className: "xm-ed-select",
      onchange: (e) => {
        s.character = e.target.value;
        charState.activePresetId = "";
        renderCharacterCanvas();
        bridge.refreshPythonSnippet();
      },
    }, buildSelectOptions(lists.characters, s.character, null));
    charSel.value = s.character;

    const poseSel = dom("select", {
      id: "xm-char-pose",
      className: "xm-ed-select",
      onchange: (e) => {
        s.pose = e.target.value;
        charState.jointsCustom = false;
        charState.activePresetId = "";
        syncJointSlidersFromPose();
        refreshWorkspace5();
      },
    }, buildSelectOptions(lists.poses, s.pose, null));
    poseSel.value = s.pose;

    const exprSel = dom("select", {
      id: "xm-char-expression",
      className: "xm-ed-select",
      onchange: (e) => {
        s.expression = e.target.value;
        if (!charState.jointsCustom) syncJointSlidersFromPose();
        refreshWorkspace5();
      },
    }, buildSelectOptions(lists.expressions, s.expression, null));
    exprSel.value = s.expression;

    const facingSel = dom("select", {
      id: "xm-char-facing",
      className: "xm-ed-select",
      onchange: (e) => {
        s.facing = e.target.value;
        renderCharacterCanvas();
        bridge.refreshPythonSnippet();
      },
    }, [
      dom("option", { value: "right", textContent: "Right (->)" }),
      dom("option", { value: "left", textContent: "Left (<-)" }),
    ]);
    facingSel.value = s.facing || "right";

    const scaleInp = dom("input", {
      id: "xm-char-scale",
      type: "range",
      min: "0.16",
      max: "0.56",
      step: "0.02",
      value: String(s.scale || 0.30),
      oninput: (e) => {
        s.scale = Number(e.target.value);
        const sp = document.getElementById("xm-char-scale-val");
        if (sp) sp.textContent = s.scale.toFixed(2);
        renderCharacterCanvas();
        bridge.refreshPythonSnippet();
      },
    });

    const rotInp = dom("input", {
      id: "xm-char-rotation",
      type: "range",
      min: "-90",
      max: "90",
      step: "1",
      value: String(s.rotation_deg || 0),
      oninput: (e) => {
        s.rotation_deg = Number(e.target.value);
        const sp = document.getElementById("xm-char-rot-val");
        if (sp) sp.textContent = `${s.rotation_deg}°`;
        renderCharacterCanvas();
        bridge.refreshPythonSnippet();
      },
    });

    pane.appendChild(dom("div", { className: "xm-ed-card" }, [
      dom("div", { className: "xm-ed-card-title", textContent: "Archetype, Pose & Expression" }),
      dom("div", { className: "xm-proj-grid" }, [
        labeledField("xm-char-select", "Character / Role (17)", charSel),
        labeledField("xm-char-pose", "FK Pose (29)", poseSel),
        labeledField("xm-char-expression", "Expression / Emote (10)", exprSel),
        labeledField("xm-char-facing", "Facing Direction", facingSel),
      ]),
      dom("div", { className: "xm-fk-grid" }, [
        dom("div", { className: "xm-fk-row" }, [
          dom("label", { for: "xm-char-scale", textContent: "Scale" }),
          scaleInp,
          dom("span", { id: "xm-char-scale-val", className: "xm-fk-val", textContent: Number(s.scale || 0.30).toFixed(2) }),
        ]),
        dom("div", { className: "xm-fk-row" }, [
          dom("label", { for: "xm-char-rotation", textContent: "Rotation" }),
          rotInp,
          dom("span", { id: "xm-char-rot-val", className: "xm-fk-val", textContent: `${s.rotation_deg || 0}°` }),
        ]),
      ]),
    ]));

    // 3. 7-Joint Forward-Kinematics Sliders + Reset Pose
    const fkSpecs = [
      ["xm-fk-torso-lean", "Torso Lean", "torso_lean_deg", -45, 45],
      ["xm-fk-head-tilt", "Head Tilt", "head_tilt_deg", -45, 45],
      ["xm-fk-l-shoulder", "L Shoulder", "left_shoulder", -180, 180],
      ["xm-fk-l-elbow", "L Elbow", "left_elbow", -160, 160],
      ["xm-fk-r-shoulder", "R Shoulder", "right_shoulder", -180, 180],
      ["xm-fk-r-elbow", "R Elbow", "right_elbow", -160, 160],
      ["xm-fk-l-hip", "L Hip", "left_hip", -120, 120],
      ["xm-fk-l-knee", "L Knee", "left_knee", -150, 150],
      ["xm-fk-r-hip", "R Hip", "right_hip", -120, 120],
      ["xm-fk-r-knee", "R Knee", "right_knee", -150, 150],
    ];
    const fkRows = fkSpecs.map(([id, label, key, minV, maxV]) => {
      const valSpan = dom("span", {
        id: `${id}-val`,
        className: "xm-fk-val",
        textContent: `${charState.jointValues[key]}°`,
      });
      const inp = dom("input", {
        id,
        type: "range",
        min: String(minV),
        max: String(maxV),
        step: "1",
        value: String(charState.jointValues[key]),
        "aria-label": `${label} angle in degrees`,
        oninput: (e) => {
          charState.jointsCustom = true;
          charState.activePresetId = "";
          charState.jointValues[key] = Number(e.target.value);
          valSpan.textContent = `${charState.jointValues[key]}°`;
          renderCharacterCanvas();
          bridge.refreshPythonSnippet();
        },
      });
      return dom("div", { className: "xm-fk-row" }, [
        dom("label", { for: id, textContent: label }),
        inp,
        valSpan,
      ]);
    });

    pane.appendChild(dom("div", { className: "xm-ed-card" }, [
      dom("div", { className: "xm-ed-card-title" }, [
        dom("span", { textContent: "7-Joint Forward-Kinematics Sliders" }),
        dom("button", {
          type: "button",
          id: "xm-char-reset-pose",
          className: "xm-btn",
          textContent: "Reset Pose",
          onclick: () => {
            charState.jointsCustom = false;
            syncJointSlidersFromPose();
            refreshWorkspace5();
            announce(`Reset 7-joint FK sliders to "${s.pose}" pose`);
          },
        }),
      ]),
      dom("div", { className: "xm-fk-grid" }, fkRows),
    ]));

    // 4. Wardrobe, PPE & Handheld Lab Props (21 props)
    const hairSel = dom("select", {
      id: "xm-char-hair",
      className: "xm-ed-select",
      onchange: (e) => { s.hair = e.target.value; renderCharacterCanvas(); bridge.refreshPythonSnippet(); },
    }, buildSelectOptions(lists.hairstyles, s.hair, "(Role Default)"));
    hairSel.value = s.hair || "";

    const accSel = dom("select", {
      id: "xm-char-accessory",
      className: "xm-ed-select",
      onchange: (e) => { s.accessory = e.target.value; renderCharacterCanvas(); bridge.refreshPythonSnippet(); },
    }, buildSelectOptions(lists.accessories, s.accessory, "(Role Default)"));
    accSel.value = s.accessory || "";

    const clothSel = dom("select", {
      id: "xm-char-clothing",
      className: "xm-ed-select",
      onchange: (e) => { s.clothing = e.target.value; renderCharacterCanvas(); bridge.refreshPythonSnippet(); },
    }, buildSelectOptions(lists.clothing, s.clothing, "(Role Default)"));
    clothSel.value = s.clothing || "";

    const lPropSel = dom("select", {
      id: "xm-char-left-prop",
      className: "xm-ed-select",
      onchange: (e) => { s.left_prop = e.target.value; renderCharacterCanvas(); bridge.refreshPythonSnippet(); },
    }, buildSelectOptions(lists.props, s.left_prop, "none"));
    lPropSel.value = s.left_prop || "";

    const rPropSel = dom("select", {
      id: "xm-char-right-prop",
      className: "xm-ed-select",
      onchange: (e) => { s.right_prop = e.target.value; renderCharacterCanvas(); bridge.refreshPythonSnippet(); },
    }, buildSelectOptions(lists.props, s.right_prop, "none"));
    rPropSel.value = s.right_prop || "";

    pane.appendChild(dom("div", { className: "xm-ed-card" }, [
      dom("div", { className: "xm-ed-card-title", textContent: "Hairstyle, PPE & 21 Scientific Props" }),
      dom("div", { className: "xm-proj-grid" }, [
        labeledField("xm-char-hair", "Hairstyle (8)", hairSel),
        labeledField("xm-char-accessory", "Headwear / Eyewear (8)", accSel),
        labeledField("xm-char-clothing", "Clothing / PPE (6)", clothSel),
        labeledField("xm-char-left-prop", "Left Hand Prop (21)", lPropSel),
        labeledField("xm-char-right-prop", "Right Hand Prop (21)", rPropSel),
      ]),
    ]));

    // 5. Speech & Thought Annotation + Reusable Presets + Export Actions
    const bubSel = dom("select", {
      id: "xm-char-bubble-kind",
      className: "xm-ed-select",
      onchange: (e) => { s.bubble_kind = e.target.value; renderCharacterCanvas(); bridge.refreshPythonSnippet(); },
    }, [
      dom("option", { value: "line", textContent: "Open Line Leader (Pillar 6 Default)" }),
      dom("option", { value: "speech", textContent: "Speech Bubble" }),
      dom("option", { value: "thought", textContent: "Thought Bubble" }),
      dom("option", { value: "narration", textContent: "Narration Box" }),
    ]);
    bubSel.value = s.bubble_kind || "line";

    const speechBox = dom("textarea", {
      id: "xm-char-speech",
      className: "xm-proj-textarea",
      value: s.speech || "",
      oninput: (e) => { s.speech = e.target.value; renderCharacterCanvas(); bridge.refreshPythonSnippet(); },
    });

    const presetNameInp = dom("input", {
      id: "xm-char-preset-name",
      type: "text",
      className: "xm-ed-input",
      value: charState.presetDraftName,
      oninput: (e) => { charState.presetDraftName = e.target.value; },
    });

    pane.appendChild(dom("div", { className: "xm-ed-card" }, [
      dom("div", { className: "xm-ed-card-title", textContent: "Speech Annotation & Reusable Presets" }),
      labeledField("xm-char-bubble-kind", "Annotation / Callout Style", bubSel),
      labeledField("xm-char-speech", "Dialogue / Caption Text", speechBox),
      labeledField("xm-char-preset-name", "Preset Name", presetNameInp),
      dom("div", { className: "xm-ed-btn-row" }, [
        dom("button", {
          type: "button",
          id: "xm-char-save-preset",
          className: "xm-btn",
          textContent: "Save Character Preset",
          onclick: saveCurrentCharacterPreset,
        }),
        dom("button", {
          type: "button",
          id: "xm-char-insert-btn",
          className: "xm-btn xm-btn-primary",
          textContent: "Insert into Composer ->",
          onclick: insertFromWorkspace5IntoComposer,
        }),
      ]),
      dom("div", { className: "xm-ed-btn-row" }, [
        dom("button", {
          type: "button",
          id: "xm-char-copy-py-btn",
          className: "xm-btn",
          textContent: "Copy Character Python",
          onclick: copyCharacterPythonAction,
        }),
        dom("button", {
          type: "button",
          id: "xm-char-dl-png-btn",
          className: "xm-btn",
          textContent: "Download Character PNG",
          onclick: downloadCharacterPNGAction,
        }),
        dom("button", {
          type: "button",
          id: "xm-char-dl-svg-btn",
          className: "xm-btn",
          textContent: "Download Character SVG",
          onclick: downloadCharacterSVGAction,
        }),
      ]),
    ]));
  }

  function refreshWorkspace5() {
    renderCharacterPresetsBar();
    renderWorkspace5Inspector();
    renderCharacterCanvas();
    bridge.refreshPythonSnippet();
  }

  async function copyCharacterPythonAction() {
    const code = buildCharacterPythonSnippet();
    if (navigator.clipboard) await navigator.clipboard.writeText(code);
    announce("Copied character Python snippet!");
  }

  function downloadCharacterPNGAction() {
    const off = document.createElement("canvas");
    off.width = 960;
    off.height = 680;
    const octx = off.getContext("2d");
    if (octx) paintCharacterSceneToCtx(octx, 960, 680, false);
    const link = document.createElement("a");
    link.download = charState.previewMode === "icons"
      ? `icon_${charState.selectedIcon}.png`
      : `scientist_${charState.spec.character}_${charState.spec.pose}.png`;
    link.href = off.toDataURL("image/png");
    link.click();
    announce(`Downloaded ${link.download}`);
  }

  function downloadCharacterSVGAction() {
    const svg = exportActiveCharacterSVG();
    const fname = charState.previewMode === "icons"
      ? `icon_${charState.selectedIcon}.svg`
      : `scientist_${charState.spec.character}_${charState.spec.pose}.svg`;
    downloadText(fname, svg);
    announce(`Downloaded ${fname}`);
  }

  // Interactive pointer speech dragging & icon tile selection on #xm-char-canvas
  (() => {
    const c = document.getElementById("xm-char-canvas");
    if (!c) return;
    let draggingSpeech = false;
    let startPt = null;
    let startOff = null;

    c.addEventListener("pointerdown", (e) => {
      const rect = c.getBoundingClientRect();
      const lx = e.clientX - rect.left;
      const ly = e.clientY - rect.top;
      if (charState.previewMode === "icons") {
        for (const box of charState.iconTileBoxes) {
          if (lx >= box.x && lx <= box.x + box.w && ly >= box.y && ly <= box.y + box.h) {
            charState.selectedIcon = box.icon;
            refreshWorkspace5();
            return;
          }
        }
        return;
      }
      draggingSpeech = true;
      startPt = [lx, ly];
      startOff = (charState.spec.speech_offset || [0.34, 0.20]).slice();
      if (typeof c.setPointerCapture === "function" && e.pointerId !== undefined) {
        c.setPointerCapture(e.pointerId);
      }
    });
    c.addEventListener("pointermove", (e) => {
      if (!draggingSpeech || !startPt || !charState.lastPlacement) return;
      const rect = c.getBoundingClientRect();
      const dxPx = (e.clientX - rect.left) - startPt[0];
      const dyPx = (e.clientY - rect.top) - startPt[1];
      const S = Math.max(60, charState.lastPlacement.charH);
      charState.spec.speech_offset = [
        Math.round((startOff[0] + dxPx / S) * 100) / 100,
        Math.round((startOff[1] - dyPx / S) * 100) / 100,
      ];
      renderCharacterCanvas();
    });
    c.addEventListener("pointerup", () => { draggingSpeech = false; });
    c.addEventListener("keydown", (e) => {
      const { poses } = getCatalogLists();
      if (e.key === "f" || e.key === "F") {
        e.preventDefault();
        charState.spec.facing = charState.spec.facing === "left" ? "right" : "left";
        refreshWorkspace5();
      } else if (e.key === "r" || e.key === "R") {
        e.preventDefault();
        charState.jointsCustom = false;
        syncJointSlidersFromPose();
        refreshWorkspace5();
      } else if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        e.preventDefault();
        const cur = Math.max(0, poses.indexOf(charState.spec.pose));
        const next = (cur + (e.key === "ArrowRight" ? 1 : poses.length - 1)) % poses.length;
        charState.spec.pose = poses[next];
        charState.jointsCustom = false;
        syncJointSlidersFromPose();
        refreshWorkspace5();
      }
    });
  })();

  // -------------------------------------------------------------------------
  // 3. Built-In Fallback Millimeter Composer Engine (1:1 with XMComposerEngine)
  // -------------------------------------------------------------------------
  const COMPOSER_TEMPLATES = [
    { id: "graphical_abstract", label: "Graphical Abstract (160×90 mm)", w: 160, h: 90 },
    { id: "talk_slide_16x9", label: "16:9 Talk Slide (254×143 mm)", w: 254, h: 143 },
    { id: "conference_poster", label: "Conference Poster (297×210 mm)", w: 297, h: 210 },
    { id: "comic_strip_3p", label: "3-Panel Comic Strip (240×88 mm)", w: 240, h: 88 },
    { id: "vertical_explainer", label: "Vertical Scientific Explainer (170×260 mm)", w: 170, h: 260 },
    { id: "mechanism_storyboard", label: "Unified-Å Mechanism Storyboard (220×150 mm)", w: 220, h: 150 },
    { id: "lab_workflow", label: "Lab / Computational Workflow (240×135 mm)", w: 240, h: 135 },
  ];

  const SCENE_BACKDROPS = ["clean", "lab_bench", "whiteboard_room", "hpc_cluster", "lecture_hall"];

  function getEightHandlesMM(n) {
    const x0 = n.x_mm;
    const xm = n.x_mm + n.w_mm * 0.5;
    const x1 = n.x_mm + n.w_mm;
    const y0 = n.y_mm;
    const ym = n.y_mm + n.h_mm * 0.5;
    const y1 = n.y_mm + n.h_mm;
    return [
      { key: "nw", x: x0, y: y0 },
      { key: "n", x: xm, y: y0 },
      { key: "ne", x: x1, y: y0 },
      { key: "e", x: x1, y: ym },
      { key: "se", x: x1, y: y1 },
      { key: "s", x: xm, y: y1 },
      { key: "sw", x: x0, y: y1 },
      { key: "w", x: x0, y: ym },
    ];
  }

  /* @xm-wave1-fallback-start */
  const GREEK_LATEX_MAP = {
    "\\alpha": "α", "\\beta": "β", "\\gamma": "γ", "\\delta": "δ", "\\epsilon": "ε",
    "\\theta": "θ", "\\lambda": "λ", "\\mu": "μ", "\\nu": "ν", "\\pi": "π",
    "\\rho": "ρ", "\\sigma": "σ", "\\tau": "τ", "\\phi": "φ", "\\chi": "χ",
    "\\psi": "ψ", "\\omega": "ω", "\\Gamma": "Γ", "\\Delta": "Δ", "\\Theta": "Θ",
    "\\Lambda": "Λ", "\\Sigma": "Σ", "\\Phi": "Φ", "\\Psi": "Ψ", "\\Omega": "Ω",
    "\\nabla": "∇", "\\hbar": "ℏ", "\\to": "→", "\\rightarrow": "→",
    "\\rightleftharpoons": "⇌", "\\pm": "±", "\\approx": "≈", "\\le": "≤",
    "\\ge": "≥", "\\neq": "≠", "\\times": "×", "\\cdot": "·", "\\AA": "Å",
  };

  function formatMathDisplay(rawExpr) {
    let txt = String(rawExpr || "").replace(/^\$+|\$+$/g, "").trim();
    txt = txt.replace(/\\frac\{([^{}]+)\}\{([^{}]+)\}/g, "($1)/($2)");
    txt = txt.replace(/\\mathrm\{([^{}]+)\}/g, "$1");
    for (const [k, v] of Object.entries(GREEK_LATEX_MAP)) {
      txt = txt.split(k).join(v);
    }
    txt = txt.replace(/\{([^{}]*)\}/g, "$1");
    return txt;
  }

  class FallbackComposerSession {
    constructor(initOpts) {
      const o = initOpts || {};
      this.template = o.template || "graphical_abstract";
      this.width_mm = Number(o.width_mm || 160);
      this.height_mm = Number(o.height_mm || 90);
      this.grid_mm = Number(o.grid_mm || 5);
      this.snap_enabled = o.snap_enabled !== undefined ? Boolean(o.snap_enabled) : true;
      this.title = o.title || "Scientific Composition";
      this.comicConfig = {
        rows: 1,
        cols: 3,
        col_ratios: [1.0, 1.15, 1.0],
        frameless_punchline: true,
      };
      this.nodes = [];
      this.selectedIds = [];
      this.gui_only_transforms = [];
      this.raster_imports = [];
      this.componentPresets = [];
      this._undoStack = [];
      this._redoStack = [];
      this._seq = 1;
      this.loadTemplate(this.template, { recordUndo: false });
    }

    _snapshot() {
      return JSON.stringify({
        template: this.template,
        width_mm: this.width_mm,
        height_mm: this.height_mm,
        grid_mm: this.grid_mm,
        snap_enabled: this.snap_enabled,
        title: this.title,
        comicConfig: this.comicConfig,
        nodes: this.nodes,
        selectedIds: this.selectedIds,
        gui_only_transforms: this.gui_only_transforms,
        raster_imports: this.raster_imports,
        seq: this._seq,
      });
    }

    _pushUndo() {
      this._undoStack.push(this._snapshot());
      if (this._undoStack.length > 60) this._undoStack.shift();
      this._redoStack = [];
    }

    _restoreSnap(snapStr) {
      const d = JSON.parse(snapStr);
      this.template = d.template;
      this.width_mm = d.width_mm;
      this.height_mm = d.height_mm;
      this.grid_mm = d.grid_mm;
      this.snap_enabled = d.snap_enabled;
      this.title = d.title;
      this.comicConfig = d.comicConfig || this.comicConfig;
      this.nodes = d.nodes || [];
      this.selectedIds = d.selectedIds || [];
      this.gui_only_transforms = d.gui_only_transforms || [];
      this.raster_imports = d.raster_imports || [];
      this._seq = d.seq || (this.nodes.length + 1);
    }

    get canUndo() { return this._undoStack.length > 0; }
    get canRedo() { return this._redoStack.length > 0; }

    undo() {
      if (!this._undoStack.length) return false;
      this._redoStack.push(this._snapshot());
      this._restoreSnap(this._undoStack.pop());
      return true;
    }

    redo() {
      if (!this._redoStack.length) return false;
      this._undoStack.push(this._snapshot());
      this._restoreSnap(this._redoStack.pop());
      return true;
    }

    _nextId(prefix) {
      return `${prefix}_${this._seq++}`;
    }

    getNodes() {
      return this.nodes.slice().sort((a, b) => (a.z_index || 0) - (b.z_index || 0));
    }

    getNode(nodeId) {
      return this.nodes.find((n) => n.node_id === nodeId) || null;
    }

    getSelectedIds() {
      return this.selectedIds.slice();
    }

    snapToGrid(val) {
      if (!this.snap_enabled || this.grid_mm <= 0) return Math.round(val * 100) / 100;
      return Math.round(val / this.grid_mm) * this.grid_mm;
    }

    loadTemplate(tplId, opts = {}) {
      if (opts.recordUndo !== false) this._pushUndo();
      const spec = COMPOSER_TEMPLATES.find((t) => t.id === tplId) || COMPOSER_TEMPLATES[0];
      this.template = spec.id;
      this.width_mm = spec.w;
      this.height_mm = spec.h;
      this.nodes = [];
      this.selectedIds = [];
      this.gui_only_transforms = [];
      this._seq = 1;

      const add = (n) => {
        const node = Object.assign({
          node_id: this._nextId(n.kind || "node"),
          rotation_deg: 0,
          z_index: this.nodes.length + 1,
          visible: true,
          locked: false,
          group_id: null,
        }, n);
        this.nodes.push(node);
        return node;
      };

      if (spec.id === "graphical_abstract") {
        this.title = "Graphical Abstract";
        add({ kind: "scientific_panel", name: "3D Structure (a)", scene_kind: "structure_3d", x_mm: 6, y_mm: 12, w_mm: 52, h_mm: 70, framed: true, panel_label: "(a)", title: "3D Active Site", backdrop: "clean", preserve_physical_scale: true });
        add({ kind: "scientific_panel", name: "2D Spectrum / XRD (b)", scene_kind: "plot_2d", plot_family: "xrd", x_mm: 62, y_mm: 12, w_mm: 54, h_mm: 70, framed: true, panel_label: "(b)", title: "Diffraction & Gap", backdrop: "clean", preserve_physical_scale: true });
        add({ kind: "annotation", subkind: "scroll_card", name: "Key Highlights", title: "Takeaways", text: "1. Lattice strain shifts Bragg peak\n2. Barrier drops by 0.25 eV", x_mm: 120, y_mm: 12, w_mm: 35, h_mm: 38 });
        add({ kind: "character", name: "Presenter", character: "ponytail", pose: "present", expression: "excited", facing: "left", right_prop: "pointer", speech: "1:1 physical parity!", bubble_kind: "line", x_mm: 124, y_mm: 52, w_mm: 28, h_mm: 32 });
      } else if (spec.id === "talk_slide_16x9") {
        this.title = "16:9 Seminar Talk Slide";
        add({ kind: "annotation", subkind: "equation", name: "Slide Equation", text: "$E_a = E_{\\mathrm{TS}} - E_{\\mathrm{R}} \\approx 0.42\\ \\mathrm{eV}$", x_mm: 10, y_mm: 8, w_mm: 120, h_mm: 14 });
        add({ kind: "scientific_panel", name: "3D Structure View", scene_kind: "structure_3d", x_mm: 10, y_mm: 26, w_mm: 102, h_mm: 106, framed: true, panel_label: "(a)", title: "Atomistic Model", backdrop: "clean", preserve_physical_scale: true });
        add({ kind: "scientific_panel", name: "2D Electronic / XRD Plot", scene_kind: "plot_2d", plot_family: "bands_dos", x_mm: 118, y_mm: 26, w_mm: 96, h_mm: 106, framed: true, panel_label: "(b)", title: "Dispersion & DOS", backdrop: "clean", preserve_physical_scale: true });
        add({ kind: "character", name: "Speaker", character: "presenter", pose: "point", expression: "neutral", facing: "left", right_prop: "laser_pointer", speech: "Direct gap at Gamma!", bubble_kind: "line", x_mm: 218, y_mm: 56, w_mm: 30, h_mm: 74 });
      } else if (spec.id === "conference_poster") {
        this.title = "Conference Poster Board";
        add({ kind: "scientific_panel", name: "Crystal Architecture (a)", scene_kind: "structure_3d", x_mm: 8, y_mm: 18, w_mm: 88, h_mm: 88, framed: true, panel_label: "(a)", title: "Crystal Structure", backdrop: "clean", preserve_physical_scale: true });
        add({ kind: "scientific_panel", name: "Powder XRD (b)", scene_kind: "plot_2d", plot_family: "xrd", x_mm: 102, y_mm: 18, w_mm: 92, h_mm: 88, framed: true, panel_label: "(b)", title: "Powder XRD", backdrop: "clean", preserve_physical_scale: true });
        add({ kind: "scientific_panel", name: "Thermodynamics (c)", scene_kind: "plot_2d", plot_family: "thermo", x_mm: 200, y_mm: 18, w_mm: 89, h_mm: 88, framed: true, panel_label: "(c)", title: "Birch-Murnaghan EOS", backdrop: "clean", preserve_physical_scale: true });
        add({ kind: "annotation", subkind: "scroll_card", name: "Conclusions Scroll", title: "Conclusions", text: "• 230 ITA space groups validated\n• Commercial-safe SIL OFL font\n• Reproducible .xkcdmc.json", x_mm: 8, y_mm: 114, w_mm: 132, h_mm: 84 });
        add({ kind: "annotation", subkind: "colorbar", name: "Charge Scale", text: "Δq (e)", vmin: -0.5, vmax: 0.5, cmap: "coolwarm", x_mm: 148, y_mm: 120, w_mm: 78, h_mm: 22 });
        add({ kind: "character", name: "Poster Author", character: "researcher", pose: "explain", expression: "curious", facing: "left", right_prop: "clipboard", speech: "Scan or run project_to_python()!", bubble_kind: "line", x_mm: 236, y_mm: 118, w_mm: 50, h_mm: 80 });
      } else if (spec.id === "comic_strip_3p") {
        this.title = "3-Panel Research Comic Strip";
        this._rebuildComicPanels(opts.comicConfig || this.comicConfig, false);
      } else if (spec.id === "vertical_explainer") {
        this.title = "Vertical Scientific Explainer";
        add({ kind: "annotation", subkind: "scroll_card", name: "Step 1 Concept", title: "1. Physical Hypothesis", text: "Periodic boundary ghosts never alter unit-cell stoichiometry.", x_mm: 10, y_mm: 14, w_mm: 150, h_mm: 48 });
        add({ kind: "scientific_panel", name: "Step 2 Atomistic View", scene_kind: "structure_3d", x_mm: 10, y_mm: 70, w_mm: 72, h_mm: 86, framed: true, panel_label: "2a.", title: "Unit Cell", backdrop: "whiteboard_room", preserve_physical_scale: true });
        add({ kind: "scientific_panel", name: "Step 2 Spectral Proof", scene_kind: "plot_2d", plot_family: "reaction", x_mm: 88, y_mm: 70, w_mm: 72, h_mm: 86, framed: true, panel_label: "2b.", title: "NEB Barrier", backdrop: "clean", preserve_physical_scale: true });
        add({ kind: "annotation", subkind: "equation", name: "Step 3 Law", text: "$2d_{hkl}\\sin\\theta = n\\lambda$", x_mm: 14, y_mm: 164, w_mm: 92, h_mm: 24 });
        add({ kind: "character", name: "Explainer Guide", character: "professor", pose: "teach", expression: "eureka", facing: "left", right_prop: "chalk", speech: "Geometric check != DFT relaxation!", bubble_kind: "line", x_mm: 112, y_mm: 164, w_mm: 46, h_mm: 84 });
      } else if (spec.id === "mechanism_storyboard") {
        this.title = "Unified-Å Mechanism Storyboard";
        ["(a) Reactant", "(b) Transition State", "(c) Product"].forEach((lbl, idx) => {
          add({
            kind: "scientific_panel",
            name: lbl,
            scene_kind: "structure_3d",
            x_mm: 8 + idx * 70,
            y_mm: 16,
            w_mm: 64,
            h_mm: 84,
            framed: true,
            panel_label: lbl.split(" ")[0],
            title: lbl.slice(4),
            backdrop: "clean",
            preserve_physical_scale: true,
            unified_scale_group: "mechanism_A",
            camera: { azimuth: -118 + idx * 14, elevation: 24, zoom: 1.0 },
          });
        });
        add({ kind: "annotation", subkind: "equation", name: "Reaction Equation", text: "$\\mathrm{Cl}^- + \\mathrm{CH_3Cl} \\to [\\mathrm{Cl\\cdots CH_3\\cdots Cl}]^\\ddagger \\to \\mathrm{ClCH_3} + \\mathrm{Cl}^-$", x_mm: 10, y_mm: 108, w_mm: 148, h_mm: 24 });
        add({ kind: "character", name: "Mechanism Narrator", character: "megan", pose: "point_up", expression: "excited", facing: "left", speech: "Identical px/Å across all 3 stages!", bubble_kind: "line", x_mm: 166, y_mm: 104, w_mm: 44, h_mm: 42 });
      } else if (spec.id === "lab_workflow") {
        this.title = "Lab-to-HPC Workflow";
        add({ kind: "scientific_panel", name: "1. Synthesis & Cell", scene_kind: "structure_3d", x_mm: 8, y_mm: 18, w_mm: 68, h_mm: 82, framed: true, panel_label: "1.", title: "Synthesis", backdrop: "lab_bench", preserve_physical_scale: true });
        add({ kind: "annotation", subkind: "arrow", name: "Flow Arrow 1", text: "XRD", x_mm: 77, y_mm: 54, w_mm: 14, h_mm: 12 });
        add({ kind: "scientific_panel", name: "2. Characterization", scene_kind: "plot_2d", plot_family: "spectrum", x_mm: 92, y_mm: 18, w_mm: 68, h_mm: 82, framed: true, panel_label: "2.", title: "IR / XRD", backdrop: "clean", preserve_physical_scale: true });
        add({ kind: "annotation", subkind: "arrow", name: "Flow Arrow 2", text: "DFT", x_mm: 161, y_mm: 54, w_mm: 14, h_mm: 12 });
        add({ kind: "scientific_panel", name: "3. MLIP Parity", scene_kind: "plot_2d", plot_family: "parity", x_mm: 176, y_mm: 18, w_mm: 56, h_mm: 82, framed: true, panel_label: "3.", title: "HPC & MLIP", backdrop: "hpc_cluster", preserve_physical_scale: true });
        add({ kind: "character", name: "Lab Lead", character: "lab_scientist", pose: "hold_one", expression: "neutral", right_prop: "flask", speech: "Sample ready!", bubble_kind: "line", x_mm: 18, y_mm: 102, w_mm: 42, h_mm: 30 });
        add({ kind: "character", name: "Cluster Lead", character: "computationalist", pose: "cheer", expression: "eureka", facing: "left", left_prop: "laptop", speech: "MAE < 4 meV/atom!", bubble_kind: "line", x_mm: 182, y_mm: 102, w_mm: 46, h_mm: 30 });
      }
      if (this.nodes.length) this.selectedIds = [this.nodes[0].node_id];
      return this;
    }

    _rebuildComicPanels(cfgInput, recordUndo = true) {
      if (recordUndo) this._pushUndo();
      const rows = Math.max(1, Math.min(4, Number(cfgInput.rows || 1)));
      const cols = Math.max(1, Math.min(5, Number(cfgInput.cols || 3)));
      let ratios = Array.isArray(cfgInput.col_ratios) ? cfgInput.col_ratios.map(Number).filter((v) => v > 0) : [];
      while (ratios.length < cols) ratios.push(1.0);
      if (ratios.length > cols) ratios = ratios.slice(0, cols);
      const frameless = Boolean(cfgInput.frameless_punchline);
      this.comicConfig = { rows, cols, col_ratios: ratios, frameless_punchline: frameless };
      this.nodes = [];
      this._seq = 1;

      const padX = 6;
      const padY = 10;
      const gapX = 5;
      const gapY = 6;
      const usableW = this.width_mm - 2 * padX - (cols - 1) * gapX;
      const usableH = this.height_mm - padY - 6 - (rows - 1) * gapY;
      const rSum = ratios.reduce((a, b) => a + b, 0) || cols;
      const panelH = Math.round((usableH / rows) * 10) / 10;
      const tot = rows * cols;
      const archetypes = [
        ["ponytail", "explain", "lab_bench", "We doped 25% K into rocksalt NaCl..."],
        ["cueball", "inspect", "whiteboard_room", "Vegard expansion shifted (200) to lower 2θ!"],
        ["beret", "eureka", "clean", "Wait—can we dope it with tiny croissants?"],
        ["goggles", "shrug", "hpc_cluster", "Only if their Wyckoff multiplicity converges."],
      ];

      let idx = 0;
      for (let r = 0; r < rows; r++) {
        let curX = padX;
        for (let c = 0; c < cols; c++) {
          const pw = Math.round(((usableW * ratios[c]) / rSum) * 10) / 10;
          const py = Math.round((padY + r * (panelH + gapY)) * 10) / 10;
          const isLast = idx === tot - 1;
          const [ch, pose, bdrop, line] = archetypes[idx % archetypes.length];
          this.nodes.push({
            node_id: this._nextId("panel"),
            kind: "scientific_panel",
            name: `Comic Beat ${idx + 1}`,
            scene_kind: idx === 1 ? "plot_2d" : "structure_3d",
            plot_family: "xrd",
            x_mm: curX,
            y_mm: py,
            w_mm: pw,
            h_mm: panelH,
            rotation_deg: 0,
            z_index: this.nodes.length + 1,
            visible: true,
            locked: false,
            group_id: null,
            framed: !(frameless && isLast),
            panel_label: `${idx + 1}.`,
            title: isLast && frameless ? "" : `Beat ${idx + 1}`,
            backdrop: bdrop,
            preserve_physical_scale: true,
          });
          this.nodes.push({
            node_id: this._nextId("character"),
            kind: "character",
            name: `${ch} (${idx + 1})`,
            character: ch,
            pose,
            expression: isLast ? "eureka" : "neutral",
            facing: idx % 2 === 0 ? "right" : "left",
            speech: line,
            bubble_kind: "line",
            x_mm: Math.round((curX + pw * 0.14) * 10) / 10,
            y_mm: Math.round((py + panelH * 0.42) * 10) / 10,
            w_mm: Math.round(Math.min(34, pw * 0.56) * 10) / 10,
            h_mm: Math.round((panelH * 0.54) * 10) / 10,
            rotation_deg: 0,
            z_index: this.nodes.length + 1,
            visible: true,
            locked: false,
            group_id: null,
          });
          curX = Math.round((curX + pw + gapX) * 10) / 10;
          idx++;
        }
      }
      if (this.nodes.length) this.selectedIds = [this.nodes[0].node_id];
    }

    addNode(spec) {
      this._pushUndo();
      const maxZ = this.nodes.reduce((m, n) => Math.max(m, n.z_index || 0), 0);
      const node = Object.assign({
        node_id: spec.node_id || this._nextId(spec.kind || "node"),
        kind: "annotation",
        name: "Layer",
        x_mm: 18,
        y_mm: 18,
        w_mm: 56,
        h_mm: 42,
        rotation_deg: 0,
        z_index: maxZ + 1,
        visible: true,
        locked: false,
        group_id: null,
      }, JSON.parse(JSON.stringify(spec)));
      if (node.kind === "raster_import") {
        node.locked_aspect = true;
        const assetId = node.asset_id || node.node_id;
        node.asset_id = assetId;
        if (!this.raster_imports.some((r) => r.asset_id === assetId)) {
          this.raster_imports.push({
            asset_id: assetId,
            name: node.name || "imported.png",
            mime_type: String(node.data_uri || "").includes("svg") ? "image/svg+xml" : "image/png",
            width_px: Number(node.natural_w || 320),
            height_px: Number(node.natural_h || 240),
            locked_aspect: true,
            data_uri_or_path: node.data_uri || node.name || "imported.png",
          });
        }
        this._recordGuiTransform(node.node_id, "raster_import_overlay", "Static external bitmap is not an editable physical scene.");
      }
      this.nodes.push(node);
      this.selectedIds = [node.node_id];
      return node;
    }

    _recordGuiTransform(targetId, op, reason) {
      const exists = this.gui_only_transforms.some(
        (g) => g.target_id === targetId && g.operation === op
      );
      if (!exists) {
        this.gui_only_transforms.push({
          target_id: targetId,
          operation: op,
          reason,
          params: {},
        });
      }
    }

    updateNode(nodeId, patch, opts = {}) {
      const n = this.getNode(nodeId);
      if (!n) return null;
      if (opts.recordUndo !== false) this._pushUndo();
      Object.assign(n, patch);
      if (n.kind === "scientific_panel" && patch.preserve_physical_scale === false) {
        n.visual_stretch = true;
        this._recordGuiTransform(
          n.node_id,
          "unlock_physical_scale",
          "Freehand aspect stretch disables physical coordinate aspect parity."
        );
      } else if (n.kind === "scientific_panel" && patch.preserve_physical_scale === true) {
        n.visual_stretch = false;
        this.gui_only_transforms = this.gui_only_transforms.filter(
          (g) => !(g.target_id === n.node_id && g.operation === "unlock_physical_scale")
        );
      }
      return n;
    }

    selectNodes(ids, opts = {}) {
      const list = Array.isArray(ids) ? ids : [ids];
      const expanded = new Set(opts.append ? this.selectedIds : []);
      for (const id of list) {
        const n = this.getNode(id);
        if (!n) continue;
        if (opts.toggle && expanded.has(id)) {
          expanded.delete(id);
        } else {
          expanded.add(id);
          if (n.group_id) {
            for (const peer of this.nodes) {
              if (peer.group_id === n.group_id) expanded.add(peer.node_id);
            }
          }
        }
      }
      this.selectedIds = [...expanded];
      return this.selectedIds;
    }

    hitTestNodeMM(xMm, yMm) {
      const ordered = this.getNodes().reverse();
      for (const n of ordered) {
        if (!n.visible) continue;
        if (xMm >= n.x_mm && xMm <= n.x_mm + n.w_mm && yMm >= n.y_mm && yMm <= n.y_mm + n.h_mm) {
          return n;
        }
      }
      return null;
    }

    hitTestResizeHandleMM(xMm, yMm, tolMm = 3.2) {
      if (this.selectedIds.length !== 1) return null;
      const n = this.getNode(this.selectedIds[0]);
      if (!n || n.locked || !n.visible) return null;
      const handles = getEightHandlesMM(n);
      for (const h of handles) {
        if (Math.hypot(xMm - h.x, yMm - h.y) <= tolMm) {
          return { node_id: n.node_id, handle: h.key };
        }
      }
      return null;
    }

    marqueeSelectMM(x0, y0, x1, y1, opts = {}) {
      const left = Math.min(x0, x1);
      const right = Math.max(x0, x1);
      const top = Math.min(y0, y1);
      const bot = Math.max(y0, y1);
      const hits = this.nodes
        .filter((n) => n.visible && !n.locked && n.x_mm + n.w_mm >= left && n.x_mm <= right && n.y_mm + n.h_mm >= top && n.y_mm <= bot)
        .map((n) => n.node_id);
      return this.selectNodes(hits, opts);
    }

    computeSmartGuides(movingIds, candRect) {
      const mSet = new Set(movingIds);
      const guides = [];
      let snapDx = 0;
      let snapDy = 0;
      const tol = 1.6;
      const xTargets = [{ val: this.width_mm * 0.5, kind: "board-center-x" }];
      const yTargets = [{ val: this.height_mm * 0.5, kind: "board-center-y" }];
      for (const n of this.nodes) {
        if (!n.visible || mSet.has(n.node_id)) continue;
        xTargets.push({ val: n.x_mm }, { val: n.x_mm + n.w_mm * 0.5 }, { val: n.x_mm + n.w_mm });
        yTargets.push({ val: n.y_mm }, { val: n.y_mm + n.h_mm * 0.5 }, { val: n.y_mm + n.h_mm });
      }
      const candXs = [candRect.x_mm, candRect.x_mm + candRect.w_mm * 0.5, candRect.x_mm + candRect.w_mm];
      const candYs = [candRect.y_mm, candRect.y_mm + candRect.h_mm * 0.5, candRect.y_mm + candRect.h_mm];
      for (const cx of candXs) {
        for (const t of xTargets) {
          if (Math.abs(t.val - cx) <= tol) {
            snapDx = t.val - cx;
            guides.push({ axis: "x", pos_mm: t.val });
            break;
          }
        }
        if (guides.some((g) => g.axis === "x")) break;
      }
      for (const cy of candYs) {
        for (const t of yTargets) {
          if (Math.abs(t.val - cy) <= tol) {
            snapDy = t.val - cy;
            guides.push({ axis: "y", pos_mm: t.val });
            break;
          }
        }
        if (guides.some((g) => g.axis === "y")) break;
      }
      return { guides, snapDx, snapDy };
    }

    moveNodes(ids, dxMm, dyMm, opts = {}) {
      const targets = (ids || this.selectedIds)
        .map((id) => this.getNode(id))
        .filter((n) => n && !n.locked);
      if (!targets.length) return [];
      if (opts.recordUndo !== false) this._pushUndo();
      for (const n of targets) {
        const nx = opts.snap ? this.snapToGrid(n.x_mm + dxMm) : (n.x_mm + dxMm);
        const ny = opts.snap ? this.snapToGrid(n.y_mm + dyMm) : (n.y_mm + dyMm);
        n.x_mm = Math.round(nx * 100) / 100;
        n.y_mm = Math.round(ny * 100) / 100;
      }
      return targets;
    }

    resizeNode(nodeId, handle, nextRect, opts = {}) {
      const n = this.getNode(nodeId);
      if (!n || n.locked) return null;
      if (opts.recordUndo !== false) this._pushUndo();
      const minSz = 10;
      let { x_mm, y_mm, w_mm, h_mm } = nextRect;
      w_mm = Math.max(minSz, w_mm);
      h_mm = Math.max(minSz, h_mm);
      const lockAspect = Boolean(
        n.kind === "raster_import" ||
        n.locked_aspect ||
        (n.kind === "scientific_panel" && n.preserve_physical_scale !== false && opts.preserveAspect)
      );
      if (lockAspect && n.w_mm > 0 && n.h_mm > 0) {
        const aspect = n.w_mm / n.h_mm;
        if (handle === "n" || handle === "s") w_mm = h_mm * aspect;
        else h_mm = w_mm / aspect;
      }
      n.x_mm = Math.round(x_mm * 100) / 100;
      n.y_mm = Math.round(y_mm * 100) / 100;
      n.w_mm = Math.round(w_mm * 100) / 100;
      n.h_mm = Math.round(h_mm * 100) / 100;
      return n;
    }

    duplicateNodes(ids) {
      const src = (ids || this.selectedIds).map((id) => this.getNode(id)).filter(Boolean);
      if (!src.length) return [];
      this._pushUndo();
      const maxZ = this.nodes.reduce((m, n) => Math.max(m, n.z_index || 0), 0);
      const created = [];
      src.forEach((n, idx) => {
        const copy = JSON.parse(JSON.stringify(n));
        copy.node_id = this._nextId(n.kind || "node");
        copy.name = `${n.name} (copy)`;
        copy.x_mm = Math.min(this.width_mm - 12, Math.round((n.x_mm + 6) * 100) / 100);
        copy.y_mm = Math.min(this.height_mm - 12, Math.round((n.y_mm + 6) * 100) / 100);
        copy.z_index = maxZ + idx + 1;
        copy.locked = false;
        this.nodes.push(copy);
        created.push(copy.node_id);
      });
      this.selectedIds = created;
      return created;
    }

    deleteNodes(ids) {
      const delSet = new Set(ids || this.selectedIds);
      const removable = this.nodes.filter((n) => delSet.has(n.node_id) && !n.locked);
      if (!removable.length) return 0;
      this._pushUndo();
      const remIds = new Set(removable.map((n) => n.node_id));
      this.nodes = this.nodes.filter((n) => !remIds.has(n.node_id));
      this.selectedIds = this.selectedIds.filter((id) => !remIds.has(id));
      return removable.length;
    }

    groupNodes(ids) {
      const list = (ids || this.selectedIds).map((id) => this.getNode(id)).filter(Boolean);
      if (list.length < 2) return null;
      this._pushUndo();
      const gid = this._nextId("group");
      for (const n of list) n.group_id = gid;
      return gid;
    }

    ungroupNodes(ids) {
      const list = (ids || this.selectedIds).map((id) => this.getNode(id)).filter(Boolean);
      if (!list.length) return;
      this._pushUndo();
      const gids = new Set(list.map((n) => n.group_id).filter(Boolean));
      for (const n of this.nodes) {
        if (gids.has(n.group_id) || list.includes(n)) n.group_id = null;
      }
    }

    setLocked(nodeId, locked) {
      return this.updateNode(nodeId, { locked: Boolean(locked) });
    }

    setVisible(nodeId, visible) {
      return this.updateNode(nodeId, { visible: Boolean(visible) });
    }

    reorderLayer(nodeId, dir) {
      const ordered = this.getNodes();
      const idx = ordered.findIndex((n) => n.node_id === nodeId);
      if (idx < 0) return;
      this._pushUndo();
      const [item] = ordered.splice(idx, 1);
      if (dir === "front") ordered.push(item);
      else if (dir === "back") ordered.unshift(item);
      else if (dir === "forward") ordered.splice(Math.min(ordered.length, idx + 1), 0, item);
      else if (dir === "backward") ordered.splice(Math.max(0, idx - 1), 0, item);
      ordered.forEach((n, i) => { n.z_index = i + 1; });
    }

    alignNodes(ids, mode) {
      const list = (ids || this.selectedIds).map((id) => this.getNode(id)).filter((n) => n && !n.locked);
      if (list.length < 2) return;
      this._pushUndo();
      const minX = Math.min(...list.map((n) => n.x_mm));
      const maxR = Math.max(...list.map((n) => n.x_mm + n.w_mm));
      const minY = Math.min(...list.map((n) => n.y_mm));
      const maxB = Math.max(...list.map((n) => n.y_mm + n.h_mm));
      for (const n of list) {
        if (mode === "left") n.x_mm = minX;
        else if (mode === "center") n.x_mm = Math.round(((minX + maxR) * 0.5 - n.w_mm * 0.5) * 100) / 100;
        else if (mode === "right") n.x_mm = Math.round((maxR - n.w_mm) * 100) / 100;
        else if (mode === "top") n.y_mm = minY;
        else if (mode === "middle") n.y_mm = Math.round(((minY + maxB) * 0.5 - n.h_mm * 0.5) * 100) / 100;
        else if (mode === "bottom") n.y_mm = Math.round((maxB - n.h_mm) * 100) / 100;
      }
    }

    distributeNodes(ids, axis) {
      const list = (ids || this.selectedIds).map((id) => this.getNode(id)).filter((n) => n && !n.locked);
      if (list.length < 3) return;
      this._pushUndo();
      if (axis === "horizontal") {
        list.sort((a, b) => a.x_mm - b.x_mm);
        const start = list[0].x_mm;
        const end = list[list.length - 1].x_mm;
        const step = (end - start) / (list.length - 1);
        list.forEach((n, i) => { n.x_mm = Math.round((start + i * step) * 100) / 100; });
      } else {
        list.sort((a, b) => a.y_mm - b.y_mm);
        const start = list[0].y_mm;
        const end = list[list.length - 1].y_mm;
        const step = (end - start) / (list.length - 1);
        list.forEach((n, i) => { n.y_mm = Math.round((start + i * step) * 100) / 100; });
      }
    }

    saveComponentPreset(name, spec) {
      const id = this._nextId("comp_preset");
      this.componentPresets.push({ id, name, spec: JSON.parse(JSON.stringify(spec)) });
      return id;
    }

    insertComponentPreset(idOrName, pos) {
      const found = this.componentPresets.find((p) => p.id === idOrName || p.name === idOrName);
      if (!found) return null;
      return this.addNode(Object.assign({}, found.spec, pos || {}));
    }
  }

  // -------------------------------------------------------------------------
  // 4. Unified Renderer & Codegen Adapter (XMComposerEngine or Built-In)
  // -------------------------------------------------------------------------
  const rasterImageCache = new Map();

  let isPaintingComposer = false;

  function getCachedRasterImage(dataUri) {
    if (!dataUri || typeof Image === "undefined") return null;
    if (rasterImageCache.has(dataUri)) return rasterImageCache.get(dataUri);
    const img = new Image();
    rasterImageCache.set(dataUri, img);
    img.onload = () => {
      if (!isPaintingComposer && wsUI.getActiveWorkspace() === "composer") {
        renderComposerCanvas();
      }
    };
    img.src = dataUri;
    return img;
  }

  function build2DPlotSpecForFamily(familyId) {
    const st = wsUI.getState();
    const prevFam = st.plot2d.family;
    try {
      if (familyId) st.plot2d.family = familyId;
      return wsUI.buildActivePlot2DSpec();
    } finally {
      st.plot2d.family = prevFam;
    }
  }

  function drawPlotSpecMiniCanvas(ctx, rx, ry, rw, rh, spec, t) {
    const mod = getPlots2D();
    if (mod && typeof mod.renderPlot2DCanvasJS === "function" && spec && spec.rawDataset) {
      try {
        ctx.save();
        ctx.beginPath();
        ctx.rect(rx, ry, rw, rh);
        ctx.clip();
        ctx.translate(rx, ry);
        mod.renderPlot2DCanvasJS(ctx, spec.rawDataset, {
          widthPx: rw,
          heightPx: rh,
          preset: t.preset,
          precise: t.precise,
          background: t.bg,
          title: "",
        });
        ctx.restore();
        return;
      } catch (_) {
        ctx.restore();
      }
    }
    // Lightweight fallback 2D axes curve + sticks
    ctx.save();
    const padL = Math.min(32, rw * 0.18);
    const padR = 8;
    const padT = 8;
    const padB = Math.min(24, rh * 0.20);
    const pw = Math.max(16, rw - padL - padR);
    const ph = Math.max(16, rh - padT - padB);
    const ox = rx + padL;
    const oy = ry + padT;
    ctx.strokeStyle = t.ink;
    ctx.lineWidth = t.sw.primary;
    ctx.beginPath();
    ctx.moveTo(ox, oy);
    ctx.lineTo(ox, oy + ph);
    ctx.lineTo(ox + pw, oy + ph);
    ctx.stroke();

    const series = (spec && spec.series && spec.series[0]) || null;
    if (series && Array.isArray(series.x) && series.x.length > 1) {
      const xs = series.x;
      const ys = series.y;
      const xMin = Math.min(...xs);
      const xMax = Math.max(...xs);
      const yMin = Math.min(...ys);
      const yMax = Math.max(...ys);
      const mapX = (v) => ox + ((v - xMin) / Math.max(1e-9, xMax - xMin)) * pw;
      const mapY = (v) => oy + ph - ((v - yMin) / Math.max(1e-9, yMax - yMin)) * ph;
      if (Array.isArray(spec.sticks)) {
        ctx.strokeStyle = t.guide;
        ctx.lineWidth = t.sw.overlay;
        for (const stPt of spec.sticks.slice(0, 24)) {
          const sx = mapX(stPt.x);
          ctx.beginPath();
          ctx.moveTo(sx, oy + ph);
          ctx.lineTo(sx, mapY(stPt.y));
          ctx.stroke();
        }
      }
      ctx.strokeStyle = series.color || (t.dark ? "#56B4E9" : "#0072B2");
      ctx.lineWidth = t.sw.primary;
      ctx.beginPath();
      xs.forEach((xv, idx) => {
        const px = mapX(xv);
        const py = mapY(ys[idx]);
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
    }
    ctx.restore();
  }

  function drawPlotSpecMiniSVG(rx, ry, rw, rh, spec, t) {
    const mod = getPlots2D();
    if (mod && typeof mod.exportPlot2DSVGJS === "function" && spec && spec.rawDataset) {
      try {
        const rawSvg = mod.exportPlot2DSVGJS(spec.rawDataset, {
          widthPx: Math.round(rw),
          heightPx: Math.round(rh),
          preset: t.preset,
          precise: t.precise,
          background: t.bg,
          title: "",
          includeFontFace: false,
        });
        const inner = rawSvg
          .replace(/^[\s\S]*?<svg[^>]*>/i, "")
          .replace(/<\/svg>\s*$/i, "")
          .replace(/<defs>[\s\S]*?<\/defs>/gi, "");
        return `<g transform="translate(${rx.toFixed(1)} ${ry.toFixed(1)})">${inner}</g>`;
      } catch (_) {
        // Fall through to clean vector fallback
      }
    }
    const ox = rx + Math.min(28, rw * 0.18);
    const oy = ry + 8;
    const pw = Math.max(16, rw - (ox - rx) - 8);
    const ph = Math.max(16, rh - 28);
    const col = t.dark ? "#56B4E9" : "#0072B2";
    const els = [
      `<polyline fill="none" stroke="${escXml(t.ink)}" stroke-width="${t.sw.primary.toFixed(2)}" points="${ox.toFixed(1)},${oy.toFixed(1)} ${ox.toFixed(1)},${(oy + ph).toFixed(1)} ${(ox + pw).toFixed(1)},${(oy + ph).toFixed(1)}"/>`,
    ];
    const series = (spec && spec.series && spec.series[0]) || null;
    if (series && Array.isArray(series.x) && series.x.length > 1) {
      const xs = series.x;
      const ys = series.y;
      const xMin = Math.min(...xs);
      const xMax = Math.max(...xs);
      const yMin = Math.min(...ys);
      const yMax = Math.max(...ys);
      const step = Math.max(1, Math.floor(xs.length / 80));
      const pts = [];
      for (let i = 0; i < xs.length; i += step) {
        const px = ox + ((xs[i] - xMin) / Math.max(1e-9, xMax - xMin)) * pw;
        const py = oy + ph - ((ys[i] - yMin) / Math.max(1e-9, yMax - yMin)) * ph;
        pts.push(`${px.toFixed(1)},${py.toFixed(1)}`);
      }
      els.push(`<polyline fill="none" stroke="${col}" stroke-width="${t.sw.primary.toFixed(2)}" points="${pts.join(" ")}"/>`);
    }
    return `<g class="xm-sub-plot2d">${els.join("")}</g>`;
  }

  function drawSceneBackdropCanvas(ctx, kind, rx, ry, rw, rh, t) {
    if (!kind || kind === "clean") return;
    ctx.save();
    ctx.strokeStyle = t.guide;
    ctx.lineWidth = t.sw.guide;
    if (kind === "lab_bench") {
      const benchY = ry + rh * 0.78;
      ctx.beginPath();
      ctx.moveTo(rx + 4, benchY);
      ctx.lineTo(rx + rw - 4, benchY);
      ctx.moveTo(rx + rw * 0.62, ry + rh * 0.26);
      ctx.lineTo(rx + rw * 0.92, ry + rh * 0.26);
      ctx.stroke();
    } else if (kind === "whiteboard_room") {
      ctx.strokeRect(rx + rw * 0.14, ry + rh * 0.14, rw * 0.72, rh * 0.44);
    } else if (kind === "hpc_cluster") {
      for (let k = 0; k < 2; k++) {
        const sx = rx + rw * (0.64 + k * 0.16);
        ctx.strokeRect(sx, ry + rh * 0.18, rw * 0.13, rh * 0.62);
      }
    } else if (kind === "lecture_hall") {
      ctx.strokeRect(rx + rw * 0.10, ry + rh * 0.12, rw * 0.80, rh * 0.48);
    }
    ctx.restore();
  }

  function drawSceneBackdropSVG(kind, rx, ry, rw, rh, t) {
    if (!kind || kind === "clean") return "";
    const g = escXml(t.guide);
    const lw = t.sw.guide.toFixed(2);
    if (kind === "lab_bench") {
      const by = (ry + rh * 0.78).toFixed(1);
      const sy = (ry + rh * 0.26).toFixed(1);
      return `<g stroke="${g}" stroke-width="${lw}" fill="none"><line x1="${(rx + 4).toFixed(1)}" y1="${by}" x2="${(rx + rw - 4).toFixed(1)}" y2="${by}"/><line x1="${(rx + rw * 0.62).toFixed(1)}" y1="${sy}" x2="${(rx + rw * 0.92).toFixed(1)}" y2="${sy}"/></g>`;
    }
    if (kind === "whiteboard_room" || kind === "lecture_hall") {
      return `<rect x="${(rx + rw * 0.12).toFixed(1)}" y="${(ry + rh * 0.13).toFixed(1)}" width="${(rw * 0.76).toFixed(1)}" height="${(rh * 0.46).toFixed(1)}" fill="none" stroke="${g}" stroke-width="${lw}"/>`;
    }
    if (kind === "hpc_cluster") {
      return `<g stroke="${g}" stroke-width="${lw}" fill="none"><rect x="${(rx + rw * 0.64).toFixed(1)}" y="${(ry + rh * 0.18).toFixed(1)}" width="${(rw * 0.13).toFixed(1)}" height="${(rh * 0.62).toFixed(1)}"/><rect x="${(rx + rw * 0.80).toFixed(1)}" y="${(ry + rh * 0.18).toFixed(1)}" width="${(rw * 0.13).toFixed(1)}" height="${(rh * 0.62).toFixed(1)}"/></g>`;
    }
    return "";
  }

  function computeUnifiedScaleMap(nodes, mmToPxScale) {
    const groups = new Map();
    for (const n of nodes) {
      if (!n.visible || n.kind !== "scientific_panel" || n.scene_kind === "plot_2d" || !n.unified_scale_group) continue;
      if (!groups.has(n.unified_scale_group)) groups.set(n.unified_scale_group, []);
      groups.get(n.unified_scale_group).push(n);
    }
    const out = new Map();
    if (typeof bridge.computeStructureSubScale !== "function") return out;
    for (const [gid, list] of groups.entries()) {
      let shared = Infinity;
      for (const n of list) {
        const topPad = n.title ? 20 : 8;
        const res = bridge.computeStructureSubScale(
          { width: Math.max(28, n.w_mm * mmToPxScale - 8), height: Math.max(28, n.h_mm * mmToPxScale - topPad - 6) },
          { camera: n.camera, style: n.style, showLegend: Boolean(n.show_legend) }
        );
        if (res && Number.isFinite(res.autoPxPerA) && res.autoPxPerA > 0) {
          shared = Math.min(shared, res.autoPxPerA);
        }
      }
      if (Number.isFinite(shared) && shared < Infinity) out.set(gid, shared);
    }
    return out;
  }

  function renderFallbackBoardCanvas(ctx, sess, tf, opts = {}) {
    const t = getThemeInfo();
    const rigMod = getCharRig();
    const nodes = getSessionNodes(sess);
    const s = tf.scale;
    const bx = tf.offsetX;
    const by = tf.offsetY;
    const bw = sess.width_mm * s;
    const bh = sess.height_mm * s;

    ctx.save();
    ctx.fillStyle = t.dark ? "#0F131A" : "#E2E8F0";
    ctx.fillRect(0, 0, tf.cssW, tf.cssH);

    // Board paper sheet
    ctx.fillStyle = t.bg;
    ctx.fillRect(bx, by, bw, bh);
    ctx.strokeStyle = t.ink;
    ctx.lineWidth = t.sw.frame;
    ctx.strokeRect(bx, by, bw, bh);

    // Subtle snap grid dots on interactive preview only
    if (opts.showHandles && sess.snap_enabled && sess.grid_mm >= 2) {
      const stepPx = sess.grid_mm * s;
      if (stepPx >= 10) {
        ctx.fillStyle = t.guide;
        for (let gx = bx + stepPx; gx < bx + bw - 2; gx += stepPx) {
          for (let gy = by + stepPx; gy < by + bh - 2; gy += stepPx) {
            ctx.fillRect(gx - 0.6, gy - 0.6, 1.2, 1.2);
          }
        }
      }
    }

    const unifiedScales = computeUnifiedScaleMap(nodes, s);

    for (const n of nodes) {
      if (!n.visible) continue;
      const rx = bx + n.x_mm * s;
      const ry = by + n.y_mm * s;
      const rw = Math.max(8, n.w_mm * s);
      const rh = Math.max(8, n.h_mm * s);

      if (n.kind === "scientific_panel") {
        ctx.save();
        if (n.framed !== false) {
          ctx.fillStyle = t.bg;
          ctx.fillRect(rx, ry, rw, rh);
          ctx.strokeStyle = t.ink;
          ctx.lineWidth = t.sw.frame;
          ctx.strokeRect(rx, ry, rw, rh);
        }
        drawSceneBackdropCanvas(ctx, n.backdrop, rx, ry, rw, rh, t);
        const topPad = (n.title || n.panel_label) ? 20 : 6;
        const innerRect = { x: rx + 4, y: ry + topPad, width: Math.max(24, rw - 8), height: Math.max(24, rh - topPad - 4) };
        if (n.scene_kind === "plot_2d") {
          const pSpec = build2DPlotSpecForFamily(n.plot_family || (n.plot_params && n.plot_params.family));
          drawPlotSpecMiniCanvas(ctx, innerRect.x, innerRect.y, innerRect.width, innerRect.height, pSpec, t);
        } else if (typeof bridge.renderStructureToSubCanvas === "function") {
          const sharedScale = n.unified_scale_group ? unifiedScales.get(n.unified_scale_group) : undefined;
          bridge.renderStructureToSubCanvas(ctx, innerRect, {
            camera: n.camera,
            style: n.style,
            background: t.bg,
            precise: t.precise,
            showLegend: Boolean(n.show_legend),
            pxPerAngstrom: sharedScale,
          });
        }
        if (n.panel_label) {
          ctx.font = "bold 13px 'Patrick Hand', sans-serif";
          ctx.fillStyle = t.ink;
          ctx.textAlign = "left";
          ctx.textBaseline = "top";
          ctx.fillText(String(n.panel_label), rx + 5, ry + 3);
        }
        if (n.title) {
          ctx.font = "bold 13px 'Patrick Hand', sans-serif";
          ctx.fillStyle = t.ink;
          ctx.textAlign = "center";
          ctx.textBaseline = "top";
          ctx.fillText(String(n.title), rx + rw * 0.5, ry + 3);
        }
        ctx.restore();
      } else if (n.kind === "character" && rigMod) {
        const rig = rigMod.solveCharacterKinematicsJS(n);
        const speechArg = n.speech
          ? { text: n.speech, kind: n.bubble_kind || "line", offset: n.speech_offset || [0.30, 0.18] }
          : null;
        rigMod.renderCharacterCanvasJS(
          ctx,
          rig,
          { x: rx + rw * 0.5, y: ry + rh * 0.94, heightPx: Math.max(28, rh * 0.84), rotationDeg: n.rotation_deg || 0, speech: speechArg },
          { preset: t.preset, precise: t.precise, background: t.bg }
        );
      } else if (n.kind === "annotation") {
        ctx.save();
        const sub = n.subkind || "text";
        if (sub === "scroll_card") {
          ctx.fillStyle = t.parchment;
          ctx.fillRect(rx, ry, rw, rh);
          ctx.strokeStyle = t.ink;
          ctx.lineWidth = t.sw.overlay;
          ctx.strokeRect(rx, ry, rw, rh);
          ctx.font = "bold 13px 'Patrick Hand', sans-serif";
          ctx.fillStyle = t.ink;
          ctx.textAlign = "left";
          ctx.textBaseline = "top";
          if (n.title) ctx.fillText(String(n.title), rx + 7, ry + 5);
          ctx.font = "12px 'Patrick Hand', sans-serif";
          const rawLines = String(n.text || "").split(/\n/);
          const maxChars = Math.max(12, Math.floor((rw - 14) / 6.2));
          let yCur = ry + (n.title ? 22 : 8);
          for (const rl of rawLines) {
            const words = rl.split(/\s+/);
            let cur = "";
            for (const w of words) {
              if ((cur + " " + w).trim().length <= maxChars) cur = (cur + " " + w).trim();
              else {
                if (yCur < ry + rh - 10) {
                  ctx.strokeStyle = t.guide;
                  ctx.lineWidth = t.sw.guide;
                  ctx.beginPath(); ctx.moveTo(rx + 6, yCur + 13); ctx.lineTo(rx + rw - 6, yCur + 13); ctx.stroke();
                  ctx.fillText(cur, rx + 7, yCur);
                }
                yCur += 15;
                cur = w;
              }
            }
            if (cur && yCur < ry + rh - 10) {
              ctx.strokeStyle = t.guide;
              ctx.lineWidth = t.sw.guide;
              ctx.beginPath(); ctx.moveTo(rx + 6, yCur + 13); ctx.lineTo(rx + rw - 6, yCur + 13); ctx.stroke();
              ctx.fillText(cur, rx + 7, yCur);
              yCur += 15;
            }
          }
        } else if (sub === "icon_prop" && rigMod) {
          drawSceneBackdropCanvas(ctx, n.backdrop, rx, ry, rw, rh, t);
          rigMod.renderIconCanvasJS(
            ctx,
            n.icon_name || "flask",
            { x: rx + rw * 0.5, y: ry + rh * 0.48, sizePx: Math.max(20, Math.min(rw, rh) * 0.72) },
            { preset: t.preset, precise: t.precise, background: t.bg }
          );
          if (n.text) {
            ctx.font = "12px 'Patrick Hand', sans-serif";
            ctx.fillStyle = t.ink;
            ctx.textAlign = "center";
            ctx.fillText(String(n.text), rx + rw * 0.5, ry + rh - 4);
          }
        } else if (sub === "arrow" || sub === "callout") {
          const yMid = ry + rh * 0.55;
          const x0 = rx + 4;
          const x1 = rx + rw - 6;
          ctx.strokeStyle = t.ink;
          ctx.lineWidth = t.sw.leader;
          ctx.beginPath();
          ctx.moveTo(x0, yMid);
          ctx.lineTo(x1, yMid);
          ctx.lineTo(x1 - 7, yMid - 4);
          ctx.moveTo(x1, yMid);
          ctx.lineTo(x1 - 7, yMid + 4);
          ctx.stroke();
          if (n.text) {
            ctx.font = "bold 12px 'Patrick Hand', sans-serif";
            ctx.fillStyle = t.ink;
            ctx.textAlign = "center";
            ctx.fillText(String(n.text), rx + rw * 0.5, yMid - 8);
          }
        } else if (sub === "colorbar" || sub === "legend") {
          const barH = Math.min(14, rh * 0.38);
          const grad = typeof ctx.createLinearGradient === "function"
            ? ctx.createLinearGradient(rx + 8, 0, rx + rw - 8, 0)
            : null;
          if (grad && typeof grad.addColorStop === "function") {
            grad.addColorStop(0, "#0072B2");
            grad.addColorStop(0.5, "#F8FAFC");
            grad.addColorStop(1, "#D55E00");
            ctx.fillStyle = grad;
          } else {
            ctx.fillStyle = "#0072B2";
          }
          ctx.fillRect(rx + 8, ry + 6, Math.max(12, rw - 16), barH);
          ctx.strokeStyle = t.ink;
          ctx.lineWidth = t.sw.guide;
          ctx.strokeRect(rx + 8, ry + 6, Math.max(12, rw - 16), barH);
          ctx.font = "11px 'Patrick Hand', sans-serif";
          ctx.fillStyle = t.ink;
          ctx.textAlign = "left";
          ctx.fillText(String(n.vmin ?? 0), rx + 8, ry + barH + 17);
          ctx.textAlign = "center";
          ctx.fillText(String(n.text || "Intensity (a.u.)"), rx + rw * 0.5, ry + barH + 17);
          ctx.textAlign = "right";
          ctx.fillText(String(n.vmax ?? 1), rx + rw - 8, ry + barH + 17);
        } else {
          // text or equation
          const disp = sub === "equation" ? formatMathDisplay(n.text || "$E = h\\nu$") : String(n.text || n.name || "");
          ctx.fillStyle = t.bg;
          ctx.globalAlpha = 0.90;
          ctx.fillRect(rx, ry, rw, rh);
          ctx.globalAlpha = 1.0;
          ctx.font = `${sub === "equation" ? "bold 14px" : "13px"} 'Patrick Hand', sans-serif`;
          ctx.fillStyle = t.ink;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(disp, rx + rw * 0.5, ry + rh * 0.5);
        }
        ctx.restore();
      } else if (n.kind === "raster_import") {
        ctx.save();
        ctx.fillStyle = t.surface;
        ctx.fillRect(rx, ry, rw, rh);
        const img = getCachedRasterImage(n.data_uri);
        if (img && img.complete && img.naturalWidth > 0 && typeof ctx.drawImage === "function") {
          ctx.drawImage(img, rx + 2, ry + 2, Math.max(4, rw - 4), Math.max(4, rh - 4));
        }
        ctx.strokeStyle = "#D97706";
        ctx.lineWidth = 1.6;
        ctx.setLineDash([5, 3]);
        ctx.strokeRect(rx, ry, rw, rh);
        ctx.setLineDash([]);
        ctx.fillStyle = "#FEF3C7";
        ctx.fillRect(rx + 3, ry + 3, Math.min(rw - 6, 178), 16);
        ctx.font = "bold 10px sans-serif";
        ctx.fillStyle = "#92400E";
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText("[Imported Raster — Locked Aspect]", rx + 6, ry + 11);
        ctx.restore();
      }
    }

    // Selection handles, smart alignment snap lines, and marquee (Canvas UI only!)
    if (opts.showHandles) {
      drawComposerInteractiveOverlays(ctx, sess, tf);
    }
    ctx.restore();
  }

  function drawComposerInteractiveOverlays(ctx, sess, tf) {
    const s = tf.scale;
    const bx = tf.offsetX;
    const by = tf.offsetY;
    const selIds = getSessionSelectedIds(sess);

    ctx.save();
    for (const id of selIds) {
      const n = getSessionNode(sess, id);
      if (!n || !n.visible) continue;
      const rx = bx + n.x_mm * s;
      const ry = by + n.y_mm * s;
      const rw = n.w_mm * s;
      const rh = n.h_mm * s;
      ctx.strokeStyle = n.locked ? "#D97706" : "#2563EB";
      ctx.lineWidth = 1.8;
      ctx.setLineDash([4, 3]);
      ctx.strokeRect(rx, ry, rw, rh);
      ctx.setLineDash([]);
      if (selIds.length === 1 && !n.locked) {
        for (const h of getEightHandlesMM(n)) {
          const hx = bx + h.x * s;
          const hy = by + h.y * s;
          ctx.fillStyle = "#FFFFFF";
          ctx.strokeStyle = "#2563EB";
          ctx.lineWidth = 1.8;
          ctx.fillRect(hx - 4.5, hy - 4.5, 9, 9);
          ctx.strokeRect(hx - 4.5, hy - 4.5, 9, 9);
        }
      }
    }

    if (Array.isArray(compUIState.activeGuides)) {
      ctx.strokeStyle = "#DB2777";
      ctx.lineWidth = 1.3;
      ctx.setLineDash([4, 3]);
      for (const g of compUIState.activeGuides) {
        const axis = g.axis || (g.x_mm !== undefined ? "x" : "y");
        const val = Number(g.pos_mm ?? g.x_mm ?? g.y_mm ?? 0);
        ctx.beginPath();
        if (axis === "x") {
          ctx.moveTo(bx + val * s, by);
          ctx.lineTo(bx + val * s, by + sess.height_mm * s);
        } else {
          ctx.moveTo(bx, by + val * s);
          ctx.lineTo(bx + sess.width_mm * s, by + val * s);
        }
        ctx.stroke();
      }
      ctx.setLineDash([]);
    }

    if (compUIState.marqueeMM) {
      const m = compUIState.marqueeMM;
      const mx = bx + Math.min(m.x0, m.x1) * s;
      const my = by + Math.min(m.y0, m.y1) * s;
      const mw = Math.abs(m.x1 - m.x0) * s;
      const mh = Math.abs(m.y1 - m.y0) * s;
      ctx.fillStyle = "rgba(37, 99, 235, 0.12)";
      ctx.fillRect(mx, my, mw, mh);
      ctx.strokeStyle = "#2563EB";
      ctx.lineWidth = 1.5;
      ctx.setLineDash([5, 3]);
      ctx.strokeRect(mx, my, mw, mh);
      ctx.setLineDash([]);
    }
    ctx.restore();
  }

  function exportFallbackBoardSVG(sess) {
    const t = getThemeInfo();
    const rigMod = getCharRig();
    const nodes = getSessionNodes(sess);
    const s = MM_TO_PX_SVG;
    const svgW = Math.max(120, Math.round(sess.width_mm * s));
    const svgH = Math.max(90, Math.round(sess.height_mm * s));
    const fontCss = getEmbeddedFontCss();
    const unifiedScales = computeUnifiedScaleMap(nodes, s);

    const els = [
      `<svg xmlns="http://www.w3.org/2000/svg" width="${svgW}" height="${svgH}" viewBox="0 0 ${svgW} ${svgH}" data-template="${escXml(sess.template)}" data-preset="${escXml(t.preset)}" role="img" aria-label="${escXml(sess.title || "Scientific Board")}">`,
      `<defs><style type="text/css"><![CDATA[\n${fontCss}\nsvg { font-family: 'Patrick Hand', 'Comic Neue', sans-serif; }\n]]></style></defs>`,
      `<rect width="${svgW}" height="${svgH}" fill="${escXml(t.bg)}"/>`,
    ];

    nodes.forEach((n, idx) => {
      if (!n.visible) return;
      const rx = n.x_mm * s;
      const ry = n.y_mm * s;
      const rw = Math.max(8, n.w_mm * s);
      const rh = Math.max(8, n.h_mm * s);

      if (n.kind === "scientific_panel") {
        els.push(`<g class="xm-board-panel" data-node-id="${escXml(n.node_id)}">`);
        if (n.framed !== false) {
          els.push(`<rect x="${rx.toFixed(1)}" y="${ry.toFixed(1)}" width="${rw.toFixed(1)}" height="${rh.toFixed(1)}" rx="4" ry="4" fill="${escXml(t.bg)}" stroke="${escXml(t.ink)}" stroke-width="${t.sw.frame.toFixed(2)}"/>`);
        }
        const bd = drawSceneBackdropSVG(n.backdrop, rx, ry, rw, rh, t);
        if (bd) els.push(bd);
        const topPad = (n.title || n.panel_label) ? 20 : 6;
        const ir = { x: rx + 4, y: ry + topPad, width: Math.max(24, rw - 8), height: Math.max(24, rh - topPad - 4) };
        if (n.scene_kind === "plot_2d") {
          const pSpec = build2DPlotSpecForFamily(n.plot_family || (n.plot_params && n.plot_params.family));
          els.push(drawPlotSpecMiniSVG(ir.x, ir.y, ir.width, ir.height, pSpec, t));
        } else if (typeof bridge.renderStructureToSubSVG === "function") {
          const sharedScale = n.unified_scale_group ? unifiedScales.get(n.unified_scale_group) : undefined;
          els.push(bridge.renderStructureToSubSVG(ir, {
            camera: n.camera,
            style: n.style,
            background: t.bg,
            precise: t.precise,
            showLegend: Boolean(n.show_legend),
            pxPerAngstrom: sharedScale,
            idPrefix: `xm-board-s3d-${idx + 1}`,
          }));
        }
        if (n.panel_label) {
          els.push(`<text x="${(rx + 6).toFixed(1)}" y="${(ry + 14).toFixed(1)}" fill="${escXml(t.ink)}" font-size="13" font-weight="bold">${escXml(n.panel_label)}</text>`);
        }
        if (n.title) {
          els.push(`<text x="${(rx + rw * 0.5).toFixed(1)}" y="${(ry + 14).toFixed(1)}" fill="${escXml(t.ink)}" font-size="13" font-weight="bold" text-anchor="middle">${escXml(n.title)}</text>`);
        }
        els.push("</g>");
      } else if (n.kind === "character" && rigMod) {
        const rig = rigMod.solveCharacterKinematicsJS(n);
        const speechArg = n.speech
          ? { text: n.speech, kind: n.bubble_kind || "line", offset: n.speech_offset || [0.30, 0.18] }
          : null;
        els.push(rigMod.renderCharacterSVGJS(
          rig,
          { x: rx + rw * 0.5, y: ry + rh * 0.94, heightPx: Math.max(28, rh * 0.84), rotationDeg: n.rotation_deg || 0, speech: speechArg },
          { preset: t.preset, precise: t.precise, background: t.bg }
        ));
      } else if (n.kind === "annotation") {
        const sub = n.subkind || "text";
        if (sub === "scroll_card") {
          els.push(`<g class="xm-scroll-card">`);
          els.push(`<rect x="${rx.toFixed(1)}" y="${ry.toFixed(1)}" width="${rw.toFixed(1)}" height="${rh.toFixed(1)}" rx="5" ry="5" fill="${escXml(t.parchment)}" stroke="${escXml(t.ink)}" stroke-width="${t.sw.overlay.toFixed(2)}"/>`);
          if (n.title) {
            els.push(`<text x="${(rx + 8).toFixed(1)}" y="${(ry + 16).toFixed(1)}" fill="${escXml(t.ink)}" font-size="13" font-weight="bold">${escXml(n.title)}</text>`);
          }
          const lines = String(n.text || "").split(/\n/).slice(0, 6);
          lines.forEach((ln, li) => {
            const ly = ry + (n.title ? 32 : 18) + li * 15;
            if (ly < ry + rh - 4) {
              els.push(`<text x="${(rx + 8).toFixed(1)}" y="${ly.toFixed(1)}" fill="${escXml(t.ink)}" font-size="12">${escXml(ln)}</text>`);
            }
          });
          els.push("</g>");
        } else if (sub === "icon_prop" && rigMod) {
          els.push(rigMod.renderIconSVGJS(
            n.icon_name || "flask",
            { x: rx + rw * 0.5, y: ry + rh * 0.48, sizePx: Math.max(20, Math.min(rw, rh) * 0.72) },
            { preset: t.preset, precise: t.precise, background: t.bg }
          ));
        } else if (sub === "arrow" || sub === "callout") {
          const ym = (ry + rh * 0.55).toFixed(1);
          const x0 = (rx + 4).toFixed(1);
          const x1 = (rx + rw - 6).toFixed(1);
          els.push(`<g stroke="${escXml(t.ink)}" stroke-width="${t.sw.leader.toFixed(2)}" fill="none"><line x1="${x0}" y1="${ym}" x2="${x1}" y2="${ym}"/><polyline points="${(rx + rw - 13).toFixed(1)},${(ry + rh * 0.55 - 4).toFixed(1)} ${x1},${ym} ${(rx + rw - 13).toFixed(1)},${(ry + rh * 0.55 + 4).toFixed(1)}"/></g>`);
          if (n.text) {
            els.push(`<text x="${(rx + rw * 0.5).toFixed(1)}" y="${(ry + rh * 0.55 - 7).toFixed(1)}" fill="${escXml(t.ink)}" font-size="12" text-anchor="middle">${escXml(n.text)}</text>`);
          }
        } else if (sub === "colorbar" || sub === "legend") {
          const gid = `xm-cb-grad-${idx + 1}`;
          const bh2 = Math.min(14, rh * 0.38);
          els.push(`<defs><linearGradient id="${gid}" x1="0%" y1="0%" x2="100%" y2="0%"><stop offset="0%" stop-color="#0072B2"/><stop offset="50%" stop-color="#F8FAFC"/><stop offset="100%" stop-color="#D55E00"/></linearGradient></defs>`);
          els.push(`<rect x="${(rx + 8).toFixed(1)}" y="${(ry + 6).toFixed(1)}" width="${Math.max(12, rw - 16).toFixed(1)}" height="${bh2.toFixed(1)}" fill="url(#${gid})" stroke="${escXml(t.ink)}" stroke-width="${t.sw.guide.toFixed(2)}"/>`);
          els.push(`<text x="${(rx + rw * 0.5).toFixed(1)}" y="${(ry + bh2 + 20).toFixed(1)}" fill="${escXml(t.ink)}" font-size="11" text-anchor="middle">${escXml(n.text || "Scale")}</text>`);
        } else {
          const disp = sub === "equation" ? formatMathDisplay(n.text || "$E = h\\nu$") : String(n.text || n.name || "");
          els.push(`<text x="${(rx + rw * 0.5).toFixed(1)}" y="${(ry + rh * 0.55).toFixed(1)}" fill="${escXml(t.ink)}" font-size="14" font-weight="${sub === "equation" ? "bold" : "normal"}" text-anchor="middle">${escXml(disp)}</text>`);
        }
      } else if (n.kind === "raster_import" && n.data_uri) {
        els.push(`<image href="${escXml(n.data_uri)}" x="${rx.toFixed(1)}" y="${ry.toFixed(1)}" width="${rw.toFixed(1)}" height="${rh.toFixed(1)}" preserveAspectRatio="xMidYMid meet"/>`);
      }
    });

    els.push("</svg>");
    return els.join("\n");
  }

  function buildFallbackComposerPython(sess) {
    const t = getThemeInfo();
    const nodes = getSessionNodes(sess);
    const guiOps = sess.gui_only_transforms || [];
    const rasters = sess.raster_imports || [];
    const lines = ['"""Reproducible xkcd-matchem multi-panel figure composition."""', ""];

    for (const g of guiOps) {
      lines.push(`# NOTE [GUI-ONLY OPERATION]: ${String(g.target_id || "panel").slice(0, 22)} -> ${String(g.operation || "override").slice(0, 22)}`);
      if (g.reason) lines.push(`#   Reason: ${String(g.reason).slice(0, 62)}`);
    }
    for (const r of rasters) {
      lines.push(`# NOTE [GUI-ONLY OPERATION]: Raster '${String(r.name || r.asset_id).slice(0, 28)}' (locked_aspect)`);
    }
    if (guiOps.length || rasters.length) lines.push("");

    lines.push("import xkcd_matchem as xm", "");

    const smp = bridge.getCurrentSample() || {};
    const sampleName = (!smp.is_uploaded && smp.source_sample && !/\.cube$/i.test(smp.source_sample))
      ? smp.source_sample
      : "si_diamond.cif";
    const edUI = winObj.XMStudioEditorUI || rootGlobal.XMStudioEditorUI;
    const edSess = edUI && typeof edUI.getSession === "function" ? edUI.getSession() : null;
    if (edSess && typeof edSess.toPythonCode === "function" && Array.isArray(edSess.operations || edSess.history) && (edSess.operations || edSess.history).length > 0) {
      const srcExpr = Array.isArray(smp.frames) && smp.frames.length > 1
        ? `xm.load_trajectory(${pyStr(sampleName)})[0]`
        : `xm.load(${pyStr(sampleName)})`;
      for (const ln of edSess.toPythonCode({ source_expr: srcExpr, sourceExpr: srcExpr }).split("\n")) {
        if (ln.startsWith("import xkcd_matchem")) continue;
        if (ln.trim() || lines[lines.length - 1] !== "") lines.push(ln);
      }
    } else if (Array.isArray(smp.frames) && smp.frames.length > 1) {
      lines.push(`atoms = xm.load_trajectory(${pyStr(sampleName)})[0]`);
    } else {
      lines.push(`atoms = xm.load(${pyStr(sampleName)})`);
    }
    if (lines[lines.length - 1] !== "") lines.push("");

    const styleArgs = [`preset=${pyStr(t.preset)}`];
    if (t.precise) styleArgs.push("precise=True");
    lines.push(`${wrapPyCall("with ", "xm.xkcd_style", styleArgs)}:`);

    if (sess.template === "comic_strip_3p") {
      const cfg = sess.comicConfig || { cols: 3, col_ratios: [1, 1, 1], frameless_punchline: true };
      const panels = nodes.filter((n) => n.kind === "scientific_panel");
      const nPan = Math.max(1, panels.length || (cfg.rows || 1) * (cfg.cols || 3));
      const cArgs = [
        String(nPan),
        `ncols=${cfg.cols || 3}`,
        `col_ratios=(${(cfg.col_ratios || [1, 1, 1]).map((v) => Number(v).toFixed(2)).join(", ")},)`,
        `preset=${pyStr(t.preset)}`,
      ];
      if (cfg.frameless_punchline) cArgs.push(`frameless_panels=(${nPan - 1},)`);
      lines.push(wrapPyCall("strip = ", "xm.plot_comic_strip", cArgs, "    "));
      const chars = nodes.filter((n) => n.kind === "character");
      chars.slice(0, nPan).forEach((ch, idx) => {
        const sArgs = [
          String(idx),
          "xy=(0.24, 0.12)",
          `character=${pyStr(ch.character || "cueball")}`,
          `pose=${pyStr(ch.pose || "point")}`,
        ];
        if (ch.speech) {
          const cleanSp = String(ch.speech).replace(/\s+/g, " ").slice(0, 42);
          sArgs.push(`speech=${pyStr(cleanSp)}`);
        }
        lines.push(wrapPyCall("", "strip.add_stick_scientist", sArgs, "    "));
      });
      return lines.join("\n").trimEnd() + "\n";
    }

    lines.push(wrapPyCall("board = ", "xm.Board", [
      `width_mm=${Number(sess.width_mm).toFixed(1)}`,
      `height_mm=${Number(sess.height_mm).toFixed(1)}`,
      `preset=${pyStr(t.preset)}`,
    ], "    "));

    const isPeriodic = Boolean(bridge.getBaseData() && bridge.getBaseData().cell);
    let pIdx = 0;
    for (const n of nodes) {
      if (!n.visible) continue;
      if (n.kind === "scientific_panel") {
        pIdx++;
        const cVar = `card_${pIdx}`;
        const titleStr = [n.panel_label, n.title].filter(Boolean).join(" ").trim().slice(0, 36);
        const cardArgs = [
          `x_mm=${Number(n.x_mm).toFixed(1)}`,
          `y_mm=${Number(n.y_mm).toFixed(1)}`,
          `w_mm=${Number(n.w_mm).toFixed(1)}`,
          `h_mm=${Number(n.h_mm).toFixed(1)}`,
        ];
        if (titleStr) cardArgs.push(`title=${pyStr(titleStr)}`);
        lines.push(wrapPyCall(`${cVar} = `, "board.add_card", cardArgs, "    "));
        if (n.scene_kind === "plot_2d" && isPeriodic) {
          lines.push(`    xm.plot_xrd(atoms, ax=${cVar}.axes)`);
        } else if (isPeriodic) {
          lines.push(`    xm.plot_crystal(atoms, ax=${cVar}.axes)`);
        } else {
          lines.push(`    xm.plot_molecule(atoms, ax=${cVar}.axes)`);
        }
      } else if (n.kind === "annotation" && n.subkind === "scroll_card") {
        pIdx++;
        const scVar = `scroll_${pIdx}`;
        lines.push(wrapPyCall(`${scVar} = `, "board.add_scroll_card", [
          `x_mm=${Number(n.x_mm).toFixed(1)}`,
          `y_mm=${Number(n.y_mm).toFixed(1)}`,
          `w_mm=${Number(n.w_mm).toFixed(1)}`,
          `h_mm=${Number(n.h_mm).toFixed(1)}`,
          `title=${pyStr(String(n.title || "Notes").slice(0, 28))}`,
        ], "    "));
        const firstLine = String(n.text || "Key scientific note.").split(/\n/)[0].slice(0, 44);
        lines.push(`    ${scVar}.write_line(0, ${pyStr(firstLine)})`);
      } else if (n.kind === "character") {
        const cx = Math.max(0.08, Math.min(0.92, (n.x_mm + n.w_mm * 0.5) / Math.max(1, sess.width_mm)));
        const cy = Math.max(0.08, Math.min(0.92, 1.0 - (n.y_mm + n.h_mm * 0.9) / Math.max(1, sess.height_mm)));
        const chArgs = [
          "board.overlay",
          `(${cx.toFixed(2)}, ${cy.toFixed(2)})`,
          `character=${pyStr(n.character || "cueball")}`,
          `pose=${pyStr(n.pose || "stand")}`,
        ];
        if (n.right_prop) chArgs.push(`right_prop=${pyStr(n.right_prop)}`);
        if (n.speech) chArgs.push(`speech=${pyStr(String(n.speech).replace(/\s+/g, " ").slice(0, 38))}`);
        if (n.bubble_kind && n.bubble_kind !== "line") chArgs.push(`bubble_kind=${pyStr(n.bubble_kind)}`);
        lines.push(wrapPyCall("", "xm.draw_stick_scientist", chArgs, "    "));
      }
    }
    return lines.join("\n").trimEnd() + "\n";
  }

  function serializeFallbackComposition(sess) {
    const nodes = getSessionNodes(sess);
    const panels = [];
    const characters = [];
    const annotations = [];
    for (const n of nodes) {
      if (n.kind === "scientific_panel") {
        panels.push(Object.assign({}, n, {
          label: n.panel_label || "",
          scene_id: n.scene_id || (n.scene_kind === "plot_2d" ? "scene_plot_2d_active" : "scene_structure_3d"),
        }));
      } else if (n.kind === "character") {
        characters.push(Object.assign({}, n));
      } else if (n.kind === "annotation") {
        annotations.push(Object.assign({}, n, {
          node_kind: "annotation",
          kind: n.subkind === "scroll_card" ? "narration" : (n.bubble_kind || "line"),
        }));
      }
    }
    return {
      template: sess.template || "graphical_abstract",
      title: sess.title || "Scientific Composition",
      width_mm: Number(sess.width_mm || 160),
      height_mm: Number(sess.height_mm || 90),
      grid_mm: Number(sess.grid_mm || 5),
      snap_enabled: Boolean(sess.snap_enabled),
      comic_config: sess.comicConfig ? JSON.parse(JSON.stringify(sess.comicConfig)) : undefined,
      panels,
      characters,
      annotations,
      nodes: JSON.parse(JSON.stringify(nodes)),
    };
  }

  function restoreFallbackComposition(sess, comp) {
    if (!comp || typeof comp !== "object") return;
    if (comp.template) sess.template = String(comp.template);
    if (Number.isFinite(Number(comp.width_mm))) sess.width_mm = Number(comp.width_mm);
    if (Number.isFinite(Number(comp.height_mm))) sess.height_mm = Number(comp.height_mm);
    if (Number.isFinite(Number(comp.grid_mm))) sess.grid_mm = Number(comp.grid_mm);
    if (comp.snap_enabled !== undefined) sess.snap_enabled = Boolean(comp.snap_enabled);
    if (comp.title) sess.title = String(comp.title);
    if (comp.comic_config) sess.comicConfig = JSON.parse(JSON.stringify(comp.comic_config));

    if (Array.isArray(comp.nodes) && comp.nodes.length > 0) {
      sess.nodes = JSON.parse(JSON.stringify(comp.nodes));
    } else {
      const rebuilt = [];
      for (const p of (comp.panels || [])) {
        rebuilt.push(Object.assign({
          node_id: p.node_id || sess._nextId("panel"),
          kind: "scientific_panel",
          name: p.name || p.title || "Panel",
          scene_kind: p.scene_kind || (String(p.scene_id || "").includes("plot") ? "plot_2d" : "structure_3d"),
          x_mm: Number(p.x_mm ?? 10),
          y_mm: Number(p.y_mm ?? 12),
          w_mm: Number(p.w_mm ?? 70),
          h_mm: Number(p.h_mm ?? 70),
          panel_label: p.panel_label ?? p.label ?? "",
          framed: p.framed !== false,
          visible: p.visible !== false,
          locked: Boolean(p.locked),
          z_index: rebuilt.length + 1,
        }, p));
      }
      for (const c of (comp.characters || [])) {
        rebuilt.push(Object.assign({
          node_id: c.node_id || sess._nextId("character"),
          kind: "character",
          name: c.name || c.character || "Scientist",
          x_mm: Number(c.x_mm ?? 120),
          y_mm: Number(c.y_mm ?? 45),
          w_mm: Number(c.w_mm ?? 32),
          h_mm: Number(c.h_mm ?? 38),
          visible: c.visible !== false,
          locked: Boolean(c.locked),
          z_index: rebuilt.length + 1,
        }, c));
      }
      for (const a of (comp.annotations || [])) {
        rebuilt.push(Object.assign({
          node_id: a.node_id || sess._nextId("annotation"),
          num_placeholder: 0,
        }, a, {
          kind: a.node_kind || (a.asset_id ? "raster_import" : "annotation"),
          subkind: a.subkind || "text",
          name: a.name || a.subkind || "Annotation",
          x_mm: Number(a.x_mm ?? 20),
          y_mm: Number(a.y_mm ?? 20),
          w_mm: Number(a.w_mm ?? 60),
          h_mm: Number(a.h_mm ?? 24),
          visible: a.visible !== false,
          locked: Boolean(a.locked),
          z_index: rebuilt.length + 1,
        }));
      }
      if (rebuilt.length > 0) sess.nodes = rebuilt;
    }
    sess.selectedIds = sess.nodes.length ? [sess.nodes[0].node_id] : [];
  }
  /* @xm-wave1-fallback-end */

  // Session wrapper helpers delegating seamlessly to window.XMComposerEngine
  function createActiveComposerSession() {
    const ext = getExternalComposerEngine();
    if (ext && typeof ext.ComposerSessionJS === "function") {
      try {
        return new ext.ComposerSessionJS({ template: "graphical_abstract" });
      } catch (_) {
        // Fallback if constructor signature differs
      }
    }
    return new FallbackComposerSession({ template: "graphical_abstract" });
  }

  let composerSession = createActiveComposerSession();

  function getSessionNodes(sess = composerSession) {
    if (typeof sess.getNodes === "function") return sess.getNodes();
    if (Array.isArray(sess.nodes)) {
      return sess.nodes.slice().sort((a, b) => (a.z_index || 0) - (b.z_index || 0));
    }
    return [];
  }

  function getSessionNode(sess, nodeId) {
    if (typeof sess.getNode === "function") return sess.getNode(nodeId);
    if (typeof sess.getNodeById === "function") return sess.getNodeById(nodeId);
    return getSessionNodes(sess).find((n) => n.node_id === nodeId) || null;
  }

  function getSessionSelectedIds(sess = composerSession) {
    if (typeof sess.getSelectedIds === "function") return sess.getSelectedIds();
    if (Array.isArray(sess.selectedIds)) return sess.selectedIds.slice();
    if (sess.selectedIds instanceof Set) return [...sess.selectedIds];
    return [];
  }

  function applySessionTemplate(tplId, extraOpts = {}) {
    if (typeof composerSession.loadTemplate === "function") {
      composerSession.loadTemplate(tplId, extraOpts);
    } else if (typeof composerSession.applyTemplate === "function") {
      composerSession.applyTemplate(tplId, extraOpts);
    } else if (typeof composerSession.setTemplate === "function") {
      composerSession.setTemplate(tplId, extraOpts);
    }
  }

  function bridgeStructureCanvasCallback(...args) {
    if (typeof bridge.renderStructureToSubCanvas !== "function") return null;
    let targetCtx = null;
    let rectObj = null;
    let nodeOrOpts = {};
    for (const a of args) {
      if (!a || typeof a !== "object") continue;
      if (!targetCtx && (typeof a.save === "function" || typeof a.fillRect === "function")) {
        targetCtx = a;
      } else if (!rectObj && (a.width !== undefined || a.w !== undefined) && a.x_mm === undefined) {
        rectObj = { x: Number(a.x || 0), y: Number(a.y || 0), width: Number(a.width ?? a.w ?? 180), height: Number(a.height ?? a.h ?? 140) };
        Object.assign(nodeOrOpts, a);
      } else if (a.ctx && !targetCtx) {
        targetCtx = a.ctx;
        if (a.rect) rectObj = a.rect;
        Object.assign(nodeOrOpts, a.node || {}, a);
      } else {
        Object.assign(nodeOrOpts, a);
      }
    }
    if (!targetCtx) return null;
    return bridge.renderStructureToSubCanvas(targetCtx, rectObj || nodeOrOpts, nodeOrOpts);
  }

  function bridgeStructureSVGCallback(...args) {
    if (typeof bridge.renderStructureToSubSVG !== "function") return "";
    let rectObj = null;
    const nodeOrOpts = {};
    for (const a of args) {
      if (!a || typeof a !== "object") continue;
      if (!rectObj && (a.width !== undefined || a.w !== undefined) && a.x_mm === undefined) {
        rectObj = { x: Number(a.x || 0), y: Number(a.y || 0), width: Number(a.width ?? a.w ?? 180), height: Number(a.height ?? a.h ?? 140) };
      }
      if (a.rect && !rectObj) rectObj = a.rect;
      Object.assign(nodeOrOpts, a.node || {}, a);
    }
    return bridge.renderStructureToSubSVG(rectObj || nodeOrOpts, nodeOrOpts);
  }

  // -------------------------------------------------------------------------
  // 5. Workspace 6: WYSIWYG Composer Stage, Toolbar, Layers & Stack Editor
  // -------------------------------------------------------------------------
  const compUIState = {
    viewMode: "canvas", // "canvas" | "stack"
    active: false,
    zoom: 1.0,
    panX: 0,
    panY: 0,
    layersOpen: true,
    activeGuides: [],
    marqueeMM: null,
    lastBoardTransform: null,
  };

  function computeBoardTransform(cssW, cssH, sess = composerSession) {
    const pad = 18;
    const wMm = Math.max(20, Number(sess.width_mm || 160));
    const hMm = Math.max(20, Number(sess.height_mm || 90));
    const baseScale = Math.min(
      Math.max(40, cssW - 2 * pad) / wMm,
      Math.max(40, cssH - 2 * pad) / hMm
    );
    const scale = baseScale * Math.max(0.4, Math.min(3.0, compUIState.zoom));
    const offsetX = (cssW - wMm * scale) * 0.5 + compUIState.panX;
    const offsetY = (cssH - hMm * scale) * 0.5 + compUIState.panY;
    return {
      cssW,
      cssH,
      scale,
      offsetX,
      offsetY,
      pxToMm(px, py) {
        return [(px - offsetX) / scale, (py - offsetY) / scale];
      },
      mmToPx(mx, my) {
        return [offsetX + mx * scale, offsetY + my * scale];
      },
    };
  }

  function buildComposerEngineOpts(extra = {}) {
    const t = getThemeInfo();
    const proj = wsUI.getState().project;
    const activePlot = wsUI.buildActivePlot2DSpec();
    const datasets = Object.assign(
      { [activePlot.rawDataset.name || "dataset_2d_active"]: activePlot.rawDataset },
      ...proj.savedPlots.map((p) => ({ [p.datasetId]: p.dataset }))
    );
    return Object.assign({
      preset: t.preset,
      precise: t.precise,
      background: t.bg,
      fontCss: getEmbeddedFontCss(),
      datasets,
      renderStructurePanelCanvas: bridgeStructureCanvasCallback,
      renderStructurePanelSVG: bridgeStructureSVGCallback,
    }, extra);
  }

  function paintComposerBoard(ctx, cssW, cssH, showHandles) {
    isPaintingComposer = true;
    try {
      const ext = getExternalComposerEngine();
      const tf = computeBoardTransform(cssW, cssH, composerSession);
      compUIState.lastBoardTransform = tf;
      if (ext && typeof ext.renderCompositionCanvasJS === "function") {
        const res = ext.renderCompositionCanvasJS(
          ctx,
          composerSession,
          buildComposerEngineOpts({
            widthPx: cssW,
            heightPx: cssH,
            showHandles: Boolean(showHandles),
            smartGuides: compUIState.activeGuides,
            marqueeRect: compUIState.marqueeMM,
            zoom: compUIState.zoom,
            panX: compUIState.panX,
            panY: compUIState.panY,
          })
        );
        if (res && Number.isFinite(res.scale) && Number.isFinite(res.offsetX)) {
          compUIState.lastBoardTransform = {
            cssW,
            cssH,
            scale: res.scale,
            offsetX: res.offsetX,
            offsetY: res.offsetY,
            pxToMm: (px, py) => [(px - res.offsetX) / res.scale, (py - res.offsetY) / res.scale],
            mmToPx: (mx, my) => [res.offsetX + mx * res.scale, res.offsetY + my * res.scale],
          };
        }
        return;
      }
      renderFallbackBoardCanvas(ctx, composerSession, tf, { showHandles: Boolean(showHandles) });
    } finally {
      isPaintingComposer = false;
    }
  }

  function renderComposerCanvas() {
    const stageEl = document.getElementById("xm-ws-stage-composer");
    if (stageEl) stageEl.dataset.compView = compUIState.viewMode;
    const canvasEl = document.getElementById("xm-composer-canvas");
    if (!canvasEl) return;
    if (compUIState.viewMode === "canvas") {
      const { ctx, cssW, cssH, backW, backH } = sizeCanvasDprCapped(canvasEl, 860, 520);
      if (ctx) paintComposerBoard(ctx, cssW, cssH, true);
      canvasEl.dataset.backingSize = `${backW}x${backH}`;
    }
    const readout = document.getElementById("xm-composer-readout");
    if (readout) {
      const nodes = getSessionNodes();
      const sel = getSessionSelectedIds();
      const guiN = (composerSession.gui_only_transforms || []).length;
      readout.textContent =
        `Board: ${composerSession.width_mm}×${composerSession.height_mm} mm (${composerSession.template}) | ` +
        `${nodes.length} objects (${sel.length} selected) | Snap: ${composerSession.snap_enabled ? `${composerSession.grid_mm} mm` : "OFF"}` +
        (guiN > 0 ? ` | ${guiN} GUI-only warning(s)` : "");
    }
  }

  function exportActiveBoardSVG() {
    const ext = getExternalComposerEngine();
    if (ext && typeof ext.exportCompositionSVGJS === "function") {
      return ext.exportCompositionSVGJS(composerSession, buildComposerEngineOpts());
    }
    return exportFallbackBoardSVG(composerSession);
  }

  function buildActiveComposerPython() {
    const ext = getExternalComposerEngine();
    if (ext && typeof ext.compositionToPythonJS === "function") {
      const smp = bridge.getCurrentSample() || {};
      return ext.compositionToPythonJS(
        composerSession,
        buildComposerEngineOpts({
          sourceSample: smp.source_sample || "si_diamond.cif",
          isPeriodic: Boolean(bridge.getBaseData() && bridge.getBaseData().cell),
        })
      );
    }
    return buildFallbackComposerPython(composerSession);
  }

  function syncComposerToWorkspaceState(markActive = true) {
    if (markActive) compUIState.active = true;
    if (!compUIState.active) return;
    const wsSt = wsUI.getState();
    const ext = getExternalComposerEngine();
    if (ext && typeof ext.toProjectCompositionJS === "function") {
      const res = ext.toProjectCompositionJS(composerSession);
      if (res && res.composition) {
        wsSt.project.composition = res.composition;
        if (Array.isArray(res.raster_imports)) wsSt.project.rasterImports = res.raster_imports;
        if (Array.isArray(res.gui_only_transforms)) wsSt.project.guiOnlyTransforms = res.gui_only_transforms;
      } else if (res && typeof res === "object") {
        wsSt.project.composition = res;
      }
    } else {
      wsSt.project.composition = serializeFallbackComposition(composerSession);
    }
    if (Array.isArray(composerSession.raster_imports)) {
      for (const r of composerSession.raster_imports) {
        if (!wsSt.project.rasterImports.some((x) => x.asset_id === r.asset_id)) {
          wsSt.project.rasterImports.push(JSON.parse(JSON.stringify(r)));
        }
      }
    }
    if (Array.isArray(composerSession.gui_only_transforms)) {
      for (const g of composerSession.gui_only_transforms) {
        if (!wsSt.project.guiOnlyTransforms.some((x) => x.target_id === g.target_id && x.operation === g.operation)) {
          wsSt.project.guiOnlyTransforms.push(JSON.parse(JSON.stringify(g)));
        }
      }
    }
  }

  function restoreComposerFromProject(proj) {
    if (!proj || !proj.composition) return;
    const comp = proj.composition;
    const hasBoardContent = Boolean(
      (comp.template && comp.template !== "single_panel") ||
      (Array.isArray(comp.nodes) && comp.nodes.length > 0) ||
      (Array.isArray(comp.panels) && comp.panels.length > 0) ||
      (Array.isArray(comp.characters) && comp.characters.length > 0) ||
      (Array.isArray(comp.annotations) && comp.annotations.length > 0)
    );
    if (!hasBoardContent) return;
    compUIState.active = true;
    const ext = getExternalComposerEngine();
    if (ext && typeof ext.fromProjectCompositionJS === "function") {
      const nextSess = ext.fromProjectCompositionJS(proj.composition, {
        raster_imports: proj.raster_imports || [],
        gui_only_transforms: proj.gui_only_transforms || [],
      });
      if (nextSess && typeof nextSess === "object") composerSession = nextSess;
    } else if (typeof composerSession.fromProjectComposition === "function") {
      composerSession.fromProjectComposition(proj.composition, proj);
    } else {
      restoreFallbackComposition(composerSession, proj.composition);
      composerSession.raster_imports = Array.isArray(proj.raster_imports) ? JSON.parse(JSON.stringify(proj.raster_imports)) : [];
      composerSession.gui_only_transforms = Array.isArray(proj.gui_only_transforms) ? JSON.parse(JSON.stringify(proj.gui_only_transforms)) : [];
    }
  }

  // Insert Actions (9 Toolbar Tools + Workspace 5 Bridge)
  function insertNodeAndRefresh(nodeSpec, msg) {
    const fn = composerSession.addNode || composerSession.insertNode;
    const created = fn.call(composerSession, nodeSpec);
    syncComposerToWorkspaceState();
    refreshWorkspace6();
    if (msg) announce(msg);
    return created;
  }

  function insert3DStructurePanel() {
    const st = bridge.getState() || {};
    const smp = bridge.getCurrentSample() || {};
    const nPanels = getSessionNodes().filter((n) => n.kind === "scientific_panel").length;
    const lbl = `(${String.fromCharCode(97 + (nPanels % 26))})`;
    return insertNodeAndRefresh({
      kind: "scientific_panel",
      name: `3D: ${smp.name || "Active Structure"}`,
      scene_kind: "structure_3d",
      structure_id: "active_structure",
      style: st.style || "ball_and_stick",
      camera: { azimuth: st.azimuth, elevation: st.elevation, roll: st.roll, perspective: st.perspective, zoom: st.zoom },
      x_mm: 12 + (nPanels * 8) % 60,
      y_mm: 14 + (nPanels * 6) % 40,
      w_mm: 64,
      h_mm: 62,
      framed: true,
      panel_label: lbl,
      title: String(smp.name || "3D Structure").split(" (")[0].slice(0, 24),
      backdrop: "clean",
      preserve_physical_scale: true,
    }, "Inserted live 3D structure panel");
  }

  function insert2DPlotPanel() {
    const fam = wsUI.getState().plot2d.family || "xrd";
    const pSpec = build2DPlotSpecForFamily(fam);
    const nPanels = getSessionNodes().filter((n) => n.kind === "scientific_panel").length;
    const lbl = `(${String.fromCharCode(97 + (nPanels % 26))})`;
    return insertNodeAndRefresh({
      kind: "scientific_panel",
      name: `2D: ${pSpec.title || fam}`,
      scene_kind: "plot_2d",
      plot_family: fam,
      dataset_id: (pSpec.rawDataset && pSpec.rawDataset.name) || `dataset_${fam}`,
      plot_params: { family: fam },
      x_mm: 18 + (nPanels * 8) % 60,
      y_mm: 16 + (nPanels * 6) % 40,
      w_mm: 68,
      h_mm: 62,
      framed: true,
      panel_label: lbl,
      title: String(pSpec.title || "2D Scientific Plot").slice(0, 24),
      backdrop: "clean",
      preserve_physical_scale: true,
    }, `Inserted live 2D ${fam} plot panel`);
  }

  function insertCharacterDialogueNode(customSpec) {
    const base = customSpec || buildActiveCharacterSpec();
    return insertNodeAndRefresh(Object.assign({
      kind: "character",
      name: `Scientist (${base.character || "cueball"})`,
      x_mm: Math.round(composerSession.width_mm * 0.58),
      y_mm: Math.round(composerSession.height_mm * 0.38),
      w_mm: 36,
      h_mm: 44,
    }, base), `Inserted ${base.character || "scientist"} character`);
  }

  function insertFromWorkspace5IntoComposer() {
    if (charState.previewMode === "icons") {
      insertNodeAndRefresh({
        kind: "annotation",
        subkind: "icon_prop",
        name: `Icon: ${charState.selectedIcon}`,
        icon_name: charState.selectedIcon,
        text: charState.selectedIcon,
        x_mm: 24,
        y_mm: 24,
        w_mm: 28,
        h_mm: 28,
      });
      wsUI.setActiveWorkspace("composer");
      announce(`Inserted "${charState.selectedIcon}" icon into Composer`);
      return;
    }
    insertCharacterDialogueNode(buildActiveCharacterSpec());
    wsUI.setActiveWorkspace("composer");
    announce(`Inserted "${charState.spec.character}" into Composer`);
  }

  function importRasterDataUri(filename, dataUri, naturalW = 320, naturalH = 240) {
    const aspect = naturalW > 0 && naturalH > 0 ? naturalW / naturalH : (4 / 3);
    const wMm = 48;
    const hMm = Math.max(16, Math.round((wMm / aspect) * 10) / 10);
    return insertNodeAndRefresh({
      kind: "raster_import",
      name: filename || "external_figure.png",
      data_uri: dataUri,
      natural_w: naturalW,
      natural_h: naturalH,
      locked_aspect: true,
      x_mm: 22,
      y_mm: 22,
      w_mm: wMm,
      h_mm: hMm,
    }, `Imported locked-aspect raster "${filename}"`);
  }

  function renderComposerToolbar() {
    const bar = document.getElementById("xm-comp-toolbar");
    if (!bar) return;
    bar.innerHTML = "";
    const tools = [
      ["xm-comp-add-3d", "+ 3D Structure Panel", insert3DStructurePanel],
      ["xm-comp-add-2d", "+ 2D Plot Panel", insert2DPlotPanel],
      ["xm-comp-add-char", "+ Character / Dialogue", () => insertCharacterDialogueNode()],
      ["xm-comp-add-eq", "+ Text / Math Equation", () => insertNodeAndRefresh({
        kind: "annotation", subkind: "equation", name: "Math Equation",
        text: "$\\Delta G^\\ddagger = \\Delta H^\\ddagger - T\\Delta S^\\ddagger$",
        x_mm: 20, y_mm: 14, w_mm: 76, h_mm: 18,
      }, "Inserted math equation ($...$)")],
      ["xm-comp-add-arrow", "+ Arrow / Callout", () => insertNodeAndRefresh({
        kind: "annotation", subkind: "callout", name: "Callout Arrow",
        text: "Rate-limiting step", x_mm: 30, y_mm: 36, w_mm: 44, h_mm: 16,
      }, "Inserted sw.leader callout arrow")],
      ["xm-comp-add-scroll", "+ ScrollCard Note", () => insertNodeAndRefresh({
        kind: "annotation", subkind: "scroll_card", name: "ScrollCard Explainer",
        title: "Key Insight", text: "Auto-wrapped ruled note adapting to light & dark presets.",
        x_mm: 18, y_mm: 26, w_mm: 58, h_mm: 42,
      }, "Inserted ScrollCard note")],
      ["xm-comp-add-icon", "+ Lab Backdrop / Icon", () => insertNodeAndRefresh({
        kind: "annotation", subkind: "icon_prop", name: "Scientific Icon",
        icon_name: "catalyst", backdrop: "lab_bench", text: "Catalyst",
        x_mm: 28, y_mm: 28, w_mm: 32, h_mm: 32,
      }, "Inserted lab backdrop & vector icon")],
      ["xm-comp-add-colorbar", "+ Colorbar / Legend", () => insertNodeAndRefresh({
        kind: "annotation", subkind: "colorbar", name: "Colorbar Scale",
        text: "Potential (eV)", vmin: -1.0, vmax: 1.0, cmap: "coolwarm",
        x_mm: 24, y_mm: 62, w_mm: 64, h_mm: 20,
      }, "Inserted scientific colorbar")],
      ["xm-comp-add-raster", "+ Import PNG/SVG Image", () => document.getElementById("xm-comp-raster-input")?.click()],
      ["xm-comp-undo", "Undo", () => { if (composerSession.undo()) refreshWorkspace6(); }],
      ["xm-comp-redo", "Redo", () => { if (composerSession.redo()) refreshWorkspace6(); }],
    ];
    for (const [id, label, handler] of tools) {
      bar.appendChild(dom("button", {
        type: "button",
        id,
        className: "xm-btn xm-comp-tool-btn",
        textContent: label,
        onclick: handler,
      }));
    }
  }

  function setComposerViewMode(mode) {
    compUIState.viewMode = mode === "stack" ? "stack" : "canvas";
    const isStack = compUIState.viewMode === "stack";
    const cBtn = document.getElementById("xm-comp-mode-canvas");
    const sBtn = document.getElementById("xm-comp-mode-stack");
    const cWrap = document.getElementById("xm-composer-wrap");
    const sWrap = document.getElementById("xm-comp-stack-editor");
    if (cBtn) {
      cBtn.classList.toggle("active", !isStack);
      cBtn.setAttribute("aria-selected", !isStack ? "true" : "false");
    }
    if (sBtn) {
      sBtn.classList.toggle("active", isStack);
      sBtn.setAttribute("aria-selected", isStack ? "true" : "false");
    }
    if (cWrap) cWrap.style.display = isStack ? "none" : "flex";
    if (sWrap) sWrap.style.display = isStack ? "flex" : "none";
    refreshWorkspace6();
  }

  function renderMobileStackEditor() {
    const box = document.getElementById("xm-comp-stack-editor");
    if (!box || compUIState.viewMode !== "stack") return;
    box.innerHTML = "";
    const nodes = getSessionNodes();
    const selIds = new Set(getSessionSelectedIds());
    const lists = getCatalogLists();
    const plotFams = wsUI.getPlotFamilies();

    box.appendChild(dom("div", { className: "xm-ws-sci-note" }, [
      dom("strong", { textContent: "Touch Panel & Card Stack Editor: " }),
      "Edit panel titles, swap live 3D structures & 2D plots, update character dialogue, and reorder cards cleanly on narrow screens, then tap Canvas Preview.",
    ]));

    nodes.forEach((n, idx) => {
      const cardId = `xm-stack-item-${idx}`;
      const hdr = dom("div", { className: "xm-stack-card-hdr" }, [
        dom("strong", { textContent: `${idx + 1}. ${n.name || n.kind}` }),
        ...(n.kind === "raster_import" ? [dom("span", { className: "xm-raster-badge", textContent: "[Imported Raster — Locked Aspect]" })] : []),
        dom("div", { className: "xm-ed-btn-row" }, [
          dom("button", {
            type: "button",
            id: `${cardId}-up`,
            className: "xm-btn",
            textContent: "Move Up",
            "aria-label": `Move ${n.name} up`,
            onclick: () => { composerSession.reorderLayer(n.node_id, "backward"); refreshWorkspace6(); },
          }),
          dom("button", {
            type: "button",
            id: `${cardId}-down`,
            className: "xm-btn",
            textContent: "Move Down",
            "aria-label": `Move ${n.name} down`,
            onclick: () => { composerSession.reorderLayer(n.node_id, "forward"); refreshWorkspace6(); },
          }),
          dom("button", {
            type: "button",
            id: `${cardId}-del`,
            className: "xm-btn",
            textContent: "Delete",
            "aria-label": `Delete ${n.name}`,
            onclick: () => { composerSession.deleteNodes([n.node_id]); refreshWorkspace6(); },
          }),
        ]),
      ]);

      const fields = [];
      if (n.kind === "scientific_panel") {
        fields.push(
          labeledField(`${cardId}-lbl`, "Panel Label", dom("input", {
            id: `${cardId}-lbl`, type: "text", className: "xm-ed-input", value: n.panel_label || "",
            onchange: (e) => { composerSession.updateNode(n.node_id, { panel_label: e.target.value }); renderComposerCanvas(); },
          })),
          labeledField(`${cardId}-title`, "Panel Title", dom("input", {
            id: `${cardId}-title`, type: "text", className: "xm-ed-input", value: n.title || "",
            onchange: (e) => { composerSession.updateNode(n.node_id, { title: e.target.value, name: e.target.value || n.name }); renderComposerCanvas(); },
          }))
        );
        const srcSel = dom("select", {
          id: `${cardId}-src`,
          className: "xm-ed-select",
          onchange: (e) => {
            const val = e.target.value;
            if (val === "structure_3d") {
              composerSession.updateNode(n.node_id, { scene_kind: "structure_3d" });
            } else {
              composerSession.updateNode(n.node_id, { scene_kind: "plot_2d", plot_family: val, plot_params: { family: val } });
            }
            refreshWorkspace6();
          },
        }, [
          dom("option", { value: "structure_3d", textContent: "Live 3D Structure (WS1)" }),
          ...plotFams.map((f) => dom("option", { value: f.id, textContent: `2D: ${f.label}` })),
        ]);
        srcSel.value = n.scene_kind === "plot_2d" ? (n.plot_family || "xrd") : "structure_3d";
        fields.push(labeledField(`${cardId}-src`, "Embedded Scene Source", srcSel));
      } else if (n.kind === "character") {
        const cSel = dom("select", {
          id: `${cardId}-char`, className: "xm-ed-select",
          onchange: (e) => { composerSession.updateNode(n.node_id, { character: e.target.value }); renderComposerCanvas(); },
        }, buildSelectOptions(lists.characters, n.character, null));
        cSel.value = n.character || "cueball";
        const pSel = dom("select", {
          id: `${cardId}-pose`, className: "xm-ed-select",
          onchange: (e) => { composerSession.updateNode(n.node_id, { pose: e.target.value }); renderComposerCanvas(); },
        }, buildSelectOptions(lists.poses, n.pose, null));
        pSel.value = n.pose || "stand";
        fields.push(
          labeledField(`${cardId}-char`, "Character", cSel),
          labeledField(`${cardId}-pose`, "Pose", pSel),
          labeledField(`${cardId}-speech`, "Dialogue Text", dom("input", {
            id: `${cardId}-speech`, type: "text", className: "xm-ed-input", value: n.speech || "",
            onchange: (e) => { composerSession.updateNode(n.node_id, { speech: e.target.value }); renderComposerCanvas(); },
          }))
        );
      } else if (n.kind === "annotation") {
        fields.push(
          labeledField(`${cardId}-txt`, "Text / $Equation$", dom("input", {
            id: `${cardId}-txt`, type: "text", className: "xm-ed-input", value: n.text || "",
            onchange: (e) => { composerSession.updateNode(n.node_id, { text: e.target.value }); renderComposerCanvas(); },
          }))
        );
      }

      box.appendChild(dom("div", {
        className: `xm-stack-card${selIds.has(n.node_id) ? " selected" : ""}`,
        id: cardId,
      }, [
        hdr,
        fields.length ? dom("div", { className: "xm-stack-grid" }, fields) : null,
      ]));
    });
  }

  function renderWorkspace6Inspector() {
    const pane = document.getElementById("xm-ws-inspector-composer");
    if (!pane) return;
    pane.innerHTML = "";
    const nodes = getSessionNodes();
    const selIds = getSessionSelectedIds();
    const selNode = selIds.length ? getSessionNode(composerSession, selIds[0]) : null;
    const lists = getCatalogLists();
    const plotFams = wsUI.getPlotFamilies();

    // 1. Template Selector & Board Millimeter Dimensions + Comic Strip Controls
    const tplSel = dom("select", {
      id: "xm-comp-template",
      className: "xm-ed-select",
      onchange: (e) => {
        applySessionTemplate(e.target.value);
        compUIState.zoom = 1.0;
        compUIState.panX = 0;
        compUIState.panY = 0;
        syncComposerToWorkspaceState();
        refreshWorkspace6();
        announce(`Loaded "${e.target.value}" template`);
      },
    }, COMPOSER_TEMPLATES.map((t) => dom("option", { value: t.id, textContent: t.label })));
    tplSel.value = composerSession.template || "graphical_abstract";

    const wInp = dom("input", {
      id: "xm-comp-width-mm", type: "number", min: "60", max: "1200", step: "5",
      className: "xm-ed-input", value: String(composerSession.width_mm || 160),
      onchange: (e) => { composerSession.width_mm = Math.max(60, Number(e.target.value)); refreshWorkspace6(); },
    });
    const hInp = dom("input", {
      id: "xm-comp-height-mm", type: "number", min: "50", max: "1200", step: "5",
      className: "xm-ed-input", value: String(composerSession.height_mm || 90),
      onchange: (e) => { composerSession.height_mm = Math.max(50, Number(e.target.value)); refreshWorkspace6(); },
    });
    const snapChk = dom("input", {
      id: "xm-comp-snap-grid", type: "checkbox", checked: Boolean(composerSession.snap_enabled),
      "aria-label": "Snap objects to millimeter grid",
      onchange: (e) => { composerSession.snap_enabled = Boolean(e.target.checked); renderComposerCanvas(); },
    });
    const gridInp = dom("input", {
      id: "xm-comp-grid-mm", type: "number", min: "1", max: "25", step: "1",
      className: "xm-ed-input", value: String(composerSession.grid_mm || 5),
      onchange: (e) => { composerSession.grid_mm = Math.max(1, Number(e.target.value)); renderComposerCanvas(); },
    });

    const boardChildren = [
      dom("div", { className: "xm-ed-card-title", textContent: "Template & Millimeter Board" }),
      labeledField("xm-comp-template", "Starter Template (7)", tplSel),
      dom("div", { className: "xm-proj-grid" }, [
        labeledField("xm-comp-width-mm", "Width (mm)", wInp),
        labeledField("xm-comp-height-mm", "Height (mm)", hInp),
        labeledField("xm-comp-grid-mm", "Grid Step (mm)", gridInp),
        dom("div", { className: "xm-ed-field" }, [
          dom("label", { for: "xm-comp-snap-grid", className: "xm-ed-label", textContent: "Snap Grid" }, [snapChk]),
        ]),
      ]),
    ];

    // Dedicated Comic Strip Controls (Rows/Cols, Col Width Ratios, Frameless Punchline)
    if (composerSession.template === "comic_strip_3p") {
      const cc = composerSession.comicConfig || { rows: 1, cols: 3, col_ratios: [1, 1.15, 1], frameless_punchline: true };
      const rebuildComic = (patch) => {
        const nextCfg = Object.assign({}, cc, patch);
        if (typeof composerSession._rebuildComicPanels === "function") {
          composerSession._rebuildComicPanels(nextCfg, true);
        } else {
          applySessionTemplate("comic_strip_3p", nextCfg);
        }
        syncComposerToWorkspaceState();
        refreshWorkspace6();
      };
      const rowsInp = dom("input", {
        id: "xm-comp-comic-rows", type: "number", min: "1", max: "4", className: "xm-ed-input", value: String(cc.rows || 1),
        onchange: (e) => rebuildComic({ rows: Math.max(1, Number(e.target.value)) }),
      });
      const colsInp = dom("input", {
        id: "xm-comp-comic-cols", type: "number", min: "1", max: "5", className: "xm-ed-input", value: String(cc.cols || 3),
        onchange: (e) => rebuildComic({ cols: Math.max(1, Number(e.target.value)) }),
      });
      const ratiosInp = dom("input", {
        id: "xm-comp-comic-ratios", type: "text", className: "xm-ed-input",
        value: (cc.col_ratios || [1, 1, 1]).join(", "),
        onchange: (e) => {
          const parsed = e.target.value.split(/[\s,]+/).map(Number).filter((v) => Number.isFinite(v) && v > 0);
          if (parsed.length) rebuildComic({ col_ratios: parsed });
        },
      });
      const flChk = dom("input", {
        id: "xm-comp-comic-frameless", type: "checkbox", checked: Boolean(cc.frameless_punchline),
        "aria-label": "Frameless final punchline panel",
        onchange: (e) => rebuildComic({ frameless_punchline: Boolean(e.target.checked) }),
      });
      boardChildren.push(
        dom("div", { className: "xm-proj-grid" }, [
          labeledField("xm-comp-comic-rows", "Comic Rows", rowsInp),
          labeledField("xm-comp-comic-cols", "Comic Cols", colsInp),
        ]),
        labeledField("xm-comp-comic-ratios", "Col Width Ratios", ratiosInp),
        dom("label", { for: "xm-comp-comic-frameless", className: "xm-ed-label" }, [
          flChk, " Frameless Punchline Panel",
        ])
      );
    }
    pane.appendChild(dom("div", { className: "xm-ed-card" }, boardChildren));

    // 2. Align, Distribute & Grouping Card
    const alignSpecs = [
      ["xm-align-left", "Align Left", () => composerSession.alignNodes(selIds, "left")],
      ["xm-align-center", "Center", () => composerSession.alignNodes(selIds, "center")],
      ["xm-align-right", "Align Right", () => composerSession.alignNodes(selIds, "right")],
      ["xm-align-top", "Align Top", () => composerSession.alignNodes(selIds, "top")],
      ["xm-align-middle", "Middle", () => composerSession.alignNodes(selIds, "middle")],
      ["xm-align-bottom", "Align Bottom", () => composerSession.alignNodes(selIds, "bottom")],
      ["xm-dist-h", "Distribute H", () => composerSession.distributeNodes(selIds, "horizontal")],
      ["xm-dist-v", "Distribute V", () => composerSession.distributeNodes(selIds, "vertical")],
      ["xm-group-btn", "Group", () => composerSession.groupNodes(selIds)],
      ["xm-ungroup-btn", "Ungroup", () => composerSession.ungroupNodes(selIds)],
      ["xm-dup-btn", "Duplicate", () => composerSession.duplicateNodes(selIds)],
      ["xm-del-btn", "Delete", () => composerSession.deleteNodes(selIds)],
    ];
    pane.appendChild(dom("div", { className: "xm-ed-card" }, [
      dom("div", { className: "xm-ed-card-title", textContent: "Align, Distribute & Group" }),
      dom("div", { className: "xm-align-grid" }, alignSpecs.map(([id, lbl, fn]) => dom("button", {
        type: "button",
        id,
        className: "xm-btn",
        textContent: lbl,
        onclick: () => { fn(); syncComposerToWorkspaceState(); refreshWorkspace6(); },
      }))),
    ]));

    // 3. Collapsible Layers & Objects Panel
    const orderedTopDown = nodes.slice().reverse();
    const layerRows = orderedTopDown.map((n, idx) => {
      const isSel = selIds.includes(n.node_id);
      return dom("div", { className: `xm-layer-row${isSel ? " selected" : ""}` }, [
        dom("button", {
          type: "button",
          id: `xm-layer-sel-${idx}`,
          className: "xm-layer-select-btn",
          textContent: `${n.name || n.kind}${n.group_id ? " [G]" : ""}`,
          onclick: (e) => {
            composerSession.selectNodes([n.node_id], { append: e.shiftKey, toggle: e.shiftKey });
            refreshWorkspace6();
          },
        }),
        ...(n.kind === "raster_import" ? [dom("span", { className: "xm-raster-badge", textContent: "[Imported Raster — Locked Aspect]" })] : []),
        dom("div", { className: "xm-layer-actions" }, [
          dom("button", {
            type: "button",
            id: `xm-layer-vis-${idx}`,
            className: "xm-btn xm-layer-icon-btn",
            textContent: n.visible === false ? "Show" : "Hide",
            "aria-label": `${n.visible === false ? "Show" : "Hide"} ${n.name}`,
            onclick: () => { composerSession.setVisible(n.node_id, n.visible === false); refreshWorkspace6(); },
          }),
          dom("button", {
            type: "button",
            id: `xm-layer-lock-${idx}`,
            className: "xm-btn xm-layer-icon-btn",
            textContent: n.locked ? "Unlock" : "Lock",
            "aria-label": `${n.locked ? "Unlock" : "Lock"} ${n.name}`,
            onclick: () => { composerSession.setLocked(n.node_id, !n.locked); refreshWorkspace6(); },
          }),
          dom("button", {
            type: "button",
            id: `xm-layer-up-${idx}`,
            className: "xm-btn xm-layer-icon-btn",
            textContent: "Up",
            "aria-label": `Bring ${n.name} forward`,
            onclick: () => { composerSession.reorderLayer(n.node_id, "forward"); refreshWorkspace6(); },
          }),
          dom("button", {
            type: "button",
            id: `xm-layer-down-${idx}`,
            className: "xm-btn xm-layer-icon-btn",
            textContent: "Dn",
            "aria-label": `Send ${n.name} backward`,
            onclick: () => { composerSession.reorderLayer(n.node_id, "backward"); refreshWorkspace6(); },
          }),
        ]),
      ]);
    });

    const detailsEl = dom("details", {
      id: "xm-comp-layers-details",
      className: "xm-comp-details",
      open: compUIState.layersOpen,
      ontoggle: (e) => { compUIState.layersOpen = Boolean(e.target.open); },
    }, [
      dom("summary", { textContent: `Layers & Objects (${nodes.length})` }),
      dom("div", { className: "xm-layers-list" }, layerRows),
    ]);
    pane.appendChild(detailsEl);

    // 4. Contextual Selected-Node Inspector
    if (!selNode) return;
    const patchSel = (patch, fullRefresh = false) => {
      composerSession.updateNode(selNode.node_id, patch);
      syncComposerToWorkspaceState();
      if (fullRefresh) refreshWorkspace6();
      else {
        renderComposerCanvas();
        bridge.refreshPythonSnippet();
      }
    };

    const inspFields = [
      dom("div", { className: "xm-ed-card-title", textContent: `Selected: ${selNode.name || selNode.kind}` }),
      labeledField("xm-insp-name", "Layer Name", dom("input", {
        id: "xm-insp-name", type: "text", className: "xm-ed-input", value: selNode.name || "",
        onchange: (e) => patchSel({ name: e.target.value }, true),
      })),
      dom("div", { className: "xm-proj-grid" }, [
        labeledField("xm-insp-x", "X (mm)", dom("input", {
          id: "xm-insp-x", type: "number", step: "1", className: "xm-ed-input", value: String(selNode.x_mm),
          onchange: (e) => patchSel({ x_mm: Number(e.target.value) }),
        })),
        labeledField("xm-insp-y", "Y (mm)", dom("input", {
          id: "xm-insp-y", type: "number", step: "1", className: "xm-ed-input", value: String(selNode.y_mm),
          onchange: (e) => patchSel({ y_mm: Number(e.target.value) }),
        })),
        labeledField("xm-insp-w", "W (mm)", dom("input", {
          id: "xm-insp-w", type: "number", min: "8", step: "1", className: "xm-ed-input", value: String(selNode.w_mm),
          onchange: (e) => patchSel({ w_mm: Math.max(8, Number(e.target.value)) }),
        })),
        labeledField("xm-insp-h", "H (mm)", dom("input", {
          id: "xm-insp-h", type: "number", min: "8", step: "1", className: "xm-ed-input", value: String(selNode.h_mm),
          onchange: (e) => patchSel({ h_mm: Math.max(8, Number(e.target.value)) }),
        })),
      ]),
    ];

    if (selNode.kind === "scientific_panel") {
      const bdropSel = dom("select", {
        id: "xm-insp-backdrop", className: "xm-ed-select",
        onchange: (e) => patchSel({ backdrop: e.target.value }),
      }, buildSelectOptions(SCENE_BACKDROPS, selNode.backdrop || "clean", null));
      bdropSel.value = selNode.backdrop || "clean";

      const srcSel = dom("select", {
        id: "xm-insp-scene-src", className: "xm-ed-select",
        onchange: (e) => {
          const val = e.target.value;
          if (val === "structure_3d") patchSel({ scene_kind: "structure_3d" }, true);
          else patchSel({ scene_kind: "plot_2d", plot_family: val, plot_params: { family: val } }, true);
        },
      }, [
        dom("option", { value: "structure_3d", textContent: "Live 3D Structure (WS1)" }),
        ...plotFams.map((f) => dom("option", { value: f.id, textContent: `2D: ${f.label}` })),
      ]);
      srcSel.value = selNode.scene_kind === "plot_2d" ? (selNode.plot_family || "xrd") : "structure_3d";

      const framedChk = dom("input", {
        id: "xm-insp-framed", type: "checkbox", checked: selNode.framed !== false,
        "aria-label": "Draw framed panel border",
        onchange: (e) => patchSel({ framed: Boolean(e.target.checked) }),
      });
      const physLockChk = dom("input", {
        id: "xm-insp-phys-scale", type: "checkbox", checked: selNode.preserve_physical_scale !== false,
        "aria-label": "Preserve physical coordinate scale",
        onchange: (e) => patchSel({ preserve_physical_scale: Boolean(e.target.checked) }, true),
      });

      inspFields.push(
        dom("div", { className: "xm-proj-grid" }, [
          labeledField("xm-insp-panel-label", "Panel Label (a)/(b)", dom("input", {
            id: "xm-insp-panel-label", type: "text", className: "xm-ed-input", value: selNode.panel_label || "",
            onchange: (e) => patchSel({ panel_label: e.target.value }),
          })),
          labeledField("xm-insp-panel-title", "Panel Title", dom("input", {
            id: "xm-insp-panel-title", type: "text", className: "xm-ed-input", value: selNode.title || "",
            onchange: (e) => patchSel({ title: e.target.value }),
          })),
        ]),
        labeledField("xm-insp-scene-src", "Embedded Live Scene", srcSel),
        labeledField("xm-insp-backdrop", "Lab / Scene Backdrop", bdropSel),
        dom("label", { for: "xm-insp-framed", className: "xm-ed-label" }, [framedChk, " Framed Panel Border"]),
        dom("label", { for: "xm-insp-phys-scale", className: "xm-ed-label" }, [physLockChk, " Preserve Physical Coordinate Scale"]),
      );
      if (selNode.preserve_physical_scale === false) {
        inspFields.push(dom("div", {
          id: "xm-insp-gui-scale-warn",
          className: "xm-ed-banner warn",
          textContent: "Warning: Physical-scale lock disabled — recorded in gui_only_transforms (# NOTE [GUI-ONLY OPERATION] in Python codegen).",
        }));
      }
    } else if (selNode.kind === "character") {
      const cSel = dom("select", {
        id: "xm-insp-char", className: "xm-ed-select",
        onchange: (e) => patchSel({ character: e.target.value }),
      }, buildSelectOptions(lists.characters, selNode.character, null));
      cSel.value = selNode.character || "cueball";
      const pSel = dom("select", {
        id: "xm-insp-pose", className: "xm-ed-select",
        onchange: (e) => patchSel({ pose: e.target.value }),
      }, buildSelectOptions(lists.poses, selNode.pose, null));
      pSel.value = selNode.pose || "stand";
      const bSel = dom("select", {
        id: "xm-insp-bubble", className: "xm-ed-select",
        onchange: (e) => patchSel({ bubble_kind: e.target.value }),
      }, [
        dom("option", { value: "line", textContent: "Open Line Leader" }),
        dom("option", { value: "speech", textContent: "Speech Bubble" }),
        dom("option", { value: "thought", textContent: "Thought Bubble" }),
        dom("option", { value: "narration", textContent: "Narration Box" }),
      ]);
      bSel.value = selNode.bubble_kind || "line";
      inspFields.push(
        dom("div", { className: "xm-proj-grid" }, [
          labeledField("xm-insp-char", "Character", cSel),
          labeledField("xm-insp-pose", "Pose", pSel),
        ]),
        labeledField("xm-insp-bubble", "Callout Kind", bSel),
        labeledField("xm-insp-speech", "Dialogue Text", dom("textarea", {
          id: "xm-insp-speech", className: "xm-proj-textarea", value: selNode.speech || "",
          oninput: (e) => patchSel({ speech: e.target.value }),
        }))
      );
    } else if (selNode.kind === "annotation") {
      if (selNode.subkind === "scroll_card") {
        inspFields.push(labeledField("xm-insp-sc-title", "ScrollCard Header", dom("input", {
          id: "xm-insp-sc-title", type: "text", className: "xm-ed-input", value: selNode.title || "",
          oninput: (e) => patchSel({ title: e.target.value }),
        })));
      }
      if (selNode.subkind === "icon_prop") {
        const icSel = dom("select", {
          id: "xm-insp-icon", className: "xm-ed-select",
          onchange: (e) => patchSel({ icon_name: e.target.value }),
        }, buildSelectOptions(lists.icons, selNode.icon_name, null));
        icSel.value = selNode.icon_name || "flask";
        inspFields.push(labeledField("xm-insp-icon", "Vector Icon (18)", icSel));
      }
      inspFields.push(labeledField("xm-insp-text", "Text / $Equation$ Content", dom("textarea", {
        id: "xm-insp-text", className: "xm-proj-textarea", value: selNode.text || "",
        oninput: (e) => patchSel({ text: e.target.value }),
      })));
    } else if (selNode.kind === "raster_import") {
      inspFields.push(
        dom("div", { className: "xm-raster-badge", textContent: "[Imported Raster — Locked Aspect]" }),
        dom("div", {
          className: "xm-ed-banner warn",
          textContent: "External PNG/SVG graphic preserves natural aspect ratio and is recorded in project.raster_imports + gui_only_transforms.",
        })
      );
    }

    pane.appendChild(dom("div", { className: "xm-ed-card" }, inspFields));
  }

  function refreshWorkspace6() {
    renderComposerToolbar();
    renderWorkspace6Inspector();
    renderMobileStackEditor();
    renderComposerCanvas();
    bridge.refreshPythonSnippet();
  }

  // Direct Pointer Drag, 8-Handle Resize, Smart Snap, Marquee, Pinch & Keyboard
  (() => {
    const c = document.getElementById("xm-composer-canvas");
    if (!c) return;
    let dragMode = null; // "move" | "resize" | "marquee" | "pinch"
    let startMm = [0, 0];
    let lastMm = [0, 0];
    let resizeTarget = null;
    let origRect = null;
    let undoRecorded = false;
    const activePointers = new Map();
    let pinchStartDist = 0;
    let pinchStartZoom = 1.0;

    function clientToMm(clientX, clientY) {
      const rect = c.getBoundingClientRect();
      const tf = compUIState.lastBoardTransform || computeBoardTransform(rect.width || 800, rect.height || 500, composerSession);
      return tf.pxToMm(clientX - rect.left, clientY - rect.top);
    }

    c.addEventListener("pointerdown", (e) => {
      c.focus();
      activePointers.set(e.pointerId || 1, [e.clientX, e.clientY]);
      if (activePointers.size === 2) {
        const pts = [...activePointers.values()];
        pinchStartDist = Math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]) || 1;
        pinchStartZoom = compUIState.zoom;
        dragMode = "pinch";
        return;
      }

      const [mx, my] = clientToMm(e.clientX, e.clientY);
      startMm = [mx, my];
      lastMm = [mx, my];
      undoRecorded = false;
      compUIState.activeGuides = [];

      const hHit = typeof composerSession.hitTestResizeHandleMM === "function"
        ? composerSession.hitTestResizeHandleMM(mx, my, 3.5)
        : null;
      if (hHit) {
        const nodeId = hHit.node_id || hHit.nodeId;
        const n = getSessionNode(composerSession, nodeId);
        if (n && !n.locked) {
          dragMode = "resize";
          resizeTarget = { nodeId, handle: hHit.handle };
          origRect = { x_mm: n.x_mm, y_mm: n.y_mm, w_mm: n.w_mm, h_mm: n.h_mm };
          if (typeof c.setPointerCapture === "function" && e.pointerId !== undefined) c.setPointerCapture(e.pointerId);
          return;
        }
      }

      const hit = typeof composerSession.hitTestNodeMM === "function"
        ? composerSession.hitTestNodeMM(mx, my)
        : null;
      const hitId = hit ? (hit.node_id || hit) : null;
      if (hitId) {
        const curSel = getSessionSelectedIds();
        if (e.shiftKey) {
          composerSession.selectNodes([hitId], { append: true, toggle: true });
        } else if (!curSel.includes(hitId)) {
          composerSession.selectNodes([hitId]);
        }
        const hitNode = getSessionNode(composerSession, hitId);
        dragMode = (hitNode && !hitNode.locked) ? "move" : null;
        origRect = hitNode ? { x_mm: hitNode.x_mm, y_mm: hitNode.y_mm, w_mm: hitNode.w_mm, h_mm: hitNode.h_mm } : null;
        renderWorkspace6Inspector();
        renderComposerCanvas();
      } else {
        if (!e.shiftKey) composerSession.selectNodes([]);
        dragMode = "marquee";
        compUIState.marqueeMM = { x0: mx, y0: my, x1: mx, y1: my };
        renderWorkspace6Inspector();
        renderComposerCanvas();
      }
      if (typeof c.setPointerCapture === "function" && e.pointerId !== undefined) c.setPointerCapture(e.pointerId);
    });

    c.addEventListener("pointermove", (e) => {
      if (activePointers.has(e.pointerId || 1)) {
        activePointers.set(e.pointerId || 1, [e.clientX, e.clientY]);
      }
      if (dragMode === "pinch" && activePointers.size === 2) {
        const pts = [...activePointers.values()];
        const dist = Math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]) || 1;
        compUIState.zoom = Math.max(0.5, Math.min(2.5, pinchStartZoom * (dist / pinchStartDist)));
        renderComposerCanvas();
        return;
      }
      if (!dragMode) return;
      const [mx, my] = clientToMm(e.clientX, e.clientY);

      if (dragMode === "move") {
        let dx = mx - lastMm[0];
        let dy = my - lastMm[1];
        if (Math.abs(dx) < 0.05 && Math.abs(dy) < 0.05) return;
        const sel = getSessionSelectedIds();
        const lead = sel.length ? getSessionNode(composerSession, sel[0]) : null;
        if (lead && typeof composerSession.computeSmartGuides === "function") {
          const sg = composerSession.computeSmartGuides(sel, {
            x_mm: lead.x_mm + dx, y_mm: lead.y_mm + dy, w_mm: lead.w_mm, h_mm: lead.h_mm,
          });
          if (sg) {
            compUIState.activeGuides = sg.guides || sg.lines || [];
            if (Number.isFinite(sg.snapDx)) dx += sg.snapDx;
            if (Number.isFinite(sg.snapDy)) dy += sg.snapDy;
          }
        }
        composerSession.moveNodes(sel, dx, dy, { recordUndo: !undoRecorded, snap: false });
        undoRecorded = true;
        lastMm = [mx, my];
        renderComposerCanvas();
      } else if (dragMode === "resize" && resizeTarget && origRect) {
        const totDx = mx - startMm[0];
        const totDy = my - startMm[1];
        const h = resizeTarget.handle;
        let { x_mm, y_mm, w_mm, h_mm } = origRect;
        if (h.includes("e")) w_mm += totDx;
        if (h.includes("s")) h_mm += totDy;
        if (h.includes("w")) { x_mm += totDx; w_mm -= totDx; }
        if (h.includes("n")) { y_mm += totDy; h_mm -= totDy; }
        composerSession.resizeNode(
          resizeTarget.nodeId,
          h,
          { x_mm, y_mm, w_mm: Math.max(10, w_mm), h_mm: Math.max(10, h_mm) },
          { recordUndo: !undoRecorded }
        );
        undoRecorded = true;
        renderComposerCanvas();
      } else if (dragMode === "marquee" && compUIState.marqueeMM) {
        compUIState.marqueeMM.x1 = mx;
        compUIState.marqueeMM.y1 = my;
        renderComposerCanvas();
      }
    });

    c.addEventListener("pointerup", (e) => {
      activePointers.delete(e.pointerId || 1);
      if (dragMode === "move" && composerSession.snap_enabled) {
        for (const id of getSessionSelectedIds()) {
          const n = getSessionNode(composerSession, id);
          if (n && !n.locked && typeof composerSession.snapToGrid === "function" && !compUIState.activeGuides.length) {
            n.x_mm = composerSession.snapToGrid(n.x_mm);
            n.y_mm = composerSession.snapToGrid(n.y_mm);
          }
        }
      } else if (dragMode === "marquee" && compUIState.marqueeMM) {
        const m = compUIState.marqueeMM;
        if (Math.hypot(m.x1 - m.x0, m.y1 - m.y0) > 1.5 && typeof composerSession.marqueeSelectMM === "function") {
          composerSession.marqueeSelectMM(m.x0, m.y0, m.x1, m.y1, { append: e.shiftKey });
        }
      }
      const hadDrag = Boolean(dragMode);
      dragMode = null;
      resizeTarget = null;
      compUIState.marqueeMM = null;
      compUIState.activeGuides = [];
      if (hadDrag) {
        syncComposerToWorkspaceState();
        refreshWorkspace6();
      }
    });

    c.addEventListener("keydown", (e) => {
      const mod = Boolean(e.ctrlKey || e.metaKey);
      const step = e.shiftKey ? 5 : 1;
      const sel = getSessionSelectedIds();
      if (e.key === "ArrowLeft") {
        e.preventDefault(); composerSession.moveNodes(sel, -step, 0); syncComposerToWorkspaceState(); refreshWorkspace6();
      } else if (e.key === "ArrowRight") {
        e.preventDefault(); composerSession.moveNodes(sel, step, 0); syncComposerToWorkspaceState(); refreshWorkspace6();
      } else if (e.key === "ArrowUp") {
        e.preventDefault(); composerSession.moveNodes(sel, 0, -step); syncComposerToWorkspaceState(); refreshWorkspace6();
      } else if (e.key === "ArrowDown") {
        e.preventDefault(); composerSession.moveNodes(sel, 0, step); syncComposerToWorkspaceState(); refreshWorkspace6();
      } else if (e.key === "Delete" || e.key === "Backspace") {
        e.preventDefault(); composerSession.deleteNodes(sel); syncComposerToWorkspaceState(); refreshWorkspace6();
      } else if (mod && (e.key === "d" || e.key === "D")) {
        e.preventDefault(); composerSession.duplicateNodes(sel); syncComposerToWorkspaceState(); refreshWorkspace6();
      } else if (mod && (e.key === "g" || e.key === "G")) {
        e.preventDefault();
        if (e.shiftKey) composerSession.ungroupNodes(sel);
        else composerSession.groupNodes(sel);
        syncComposerToWorkspaceState();
        refreshWorkspace6();
      } else if (mod && (e.key === "z" || e.key === "Z")) {
        e.preventDefault();
        if (e.shiftKey) composerSession.redo();
        else composerSession.undo();
        syncComposerToWorkspaceState();
        refreshWorkspace6();
      } else if (mod && (e.key === "y" || e.key === "Y")) {
        e.preventDefault();
        composerSession.redo();
        syncComposerToWorkspaceState();
        refreshWorkspace6();
      } else if (e.key === "[" || e.key === "]") {
        e.preventDefault();
        const visible = getSessionNodes().filter((n) => n.visible !== false);
        if (!visible.length) return;
        const curIdx = sel.length ? visible.findIndex((n) => n.node_id === sel[0]) : -1;
        const delta = e.key === "]" ? 1 : visible.length - 1;
        const nextIdx = (Math.max(0, curIdx) + delta) % visible.length;
        composerSession.selectNodes([visible[nextIdx].node_id]);
        refreshWorkspace6();
      }
    });
  })();

  // Clean Board Exports (PNG without selection handles!, SVG, <=80-col Python)
  async function copyComposerPythonAction() {
    const py = buildActiveComposerPython();
    if (navigator.clipboard) await navigator.clipboard.writeText(py);
    announce("Copied Composer Python script!");
  }

  function downloadBoardPNGAction() {
    const scalePx = 4.2;
    const off = document.createElement("canvas");
    const rawW = Math.round(composerSession.width_mm * scalePx) + 36;
    const rawH = Math.round(composerSession.height_mm * scalePx) + 36;
    off.width = Math.min(MAX_CANVAS_BACKING_PX, Math.max(320, rawW));
    off.height = Math.min(MAX_CANVAS_BACKING_PX, Math.max(240, rawH));
    const octx = off.getContext("2d");
    if (octx) paintComposerBoard(octx, off.width, off.height, false);
    const link = document.createElement("a");
    link.download = `board_${composerSession.template || "composition"}.png`;
    link.href = off.toDataURL("image/png");
    link.click();
    announce(`Downloaded clean ${link.download}`);
  }

  function downloadBoardSVGAction() {
    const svg = exportActiveBoardSVG();
    const fname = `board_${composerSession.template || "composition"}.svg`;
    downloadText(fname, svg);
    announce(`Downloaded vector ${fname}`);
  }

  // -------------------------------------------------------------------------
  // 6. Integrated Offline Help, Conventions & Keyboard Shortcut Modal
  // -------------------------------------------------------------------------
  const helpState = {
    open: false,
    tab: "workspaces",
    returnFocusEl: null,
  };

  function renderHelpModal() {
    const modal = document.getElementById("xm-help-modal");
    if (!modal) return;
    modal.innerHTML = "";
    if (!helpState.open) {
      modal.style.display = "none";
      modal.setAttribute("aria-hidden", "true");
      return;
    }
    modal.style.display = "flex";
    modal.setAttribute("aria-hidden", "false");

    const tabDefs = [
      ["workspaces", "1. Six Workspaces Guide"],
      ["science", "2. Scientific Conventions & Fonts"],
      ["shortcuts", "3. Keyboard Shortcuts"],
    ];

    const body = dom("div", { className: "xm-help-body", id: "xm-help-body" });
    if (helpState.tab === "workspaces") {
      const wsGuides = [
        ["1. 3D Structure & Defects", "Interactive 3D orbital, crystal & molecule viewport with 230 ITA space groups, 118-element Periodic Table doping, (hkl) slabs, point/planar defects, LLL MIC validation, Split Diff, and 1-click Live Powder XRD."],
        ["2. 2D Plots & Spectra", "Six-Pillar 2D Canvas & standalone SVG plotter across 10 domain families (Powder XRD, IR/Raman/UV-Vis, 1H NMR, Shirley XPS, Bands/DOS, COHP/Phonons, CV/Tafel/dQ/dV, Hull/EOS/Volcano/Defects, NEB, MLIP Parity)."],
        ["3. Trajectories & Animations", "Synchronized 2D ΔE(t) / RMSD(t) / d(t) sparkline scrubber driving live 3D frame seeking, Ping-Pong bounce, and 360° turntable orbit keyframing."],
        ["4. Project (.xkcdmc.json)", "Self-contained v1.0 project archive preserving M3 edit history, pinned 2D datasets, multi-panel compositions, reproducibility audit warnings, and < 1e-12 Å Python codegen."],
        ["5. Character & Props", "17 scientific character roles, 29 poses, 7-joint FK sliders, 10 exterior emotes, 21 grip-angled props, 18 vector scientific icons, reusable presets, and 1-click Insert into Composer."],
        ["6. Figure & Comic Composer", "Millimeter WYSIWYG figure, 16:9 slide, conference poster, variable-ratio/frameless comic strip, and unified-Å mechanism storyboard editor with mobile Panel & Card Stack Editor."],
      ];
      for (const [title, desc] of wsGuides) {
        body.appendChild(dom("div", { className: "xm-ws-sci-note" }, [
          dom("strong", { textContent: `${title}: ` }),
          desc,
        ]));
      }
    } else if (helpState.tab === "science") {
      const notes = [
        ["Sketch vs. Precise Mode", "Toggle 'Precise' in Appearance to disable hand-drawn sketch wiggle (sketch=(0, 0, 0)) for exact quantitative peak, band-edge, and phase-boundary inspection while retaining 4-tier StrokeHierarchy and colorblind-safe Okabe-Ito palettes."],
        ["Geometric Validation != DFT Thermodynamic Stability", "Live LLL minimum-image validateStructureJS checks covalent interatomic clashes, < 8.0 Å periodic defect self-image separation, and partial occupancies only. It never implies electronic convergence, phonon dynamical stability (ω² > 0), or convex-hull thermodynamic stability (E_hull = 0). Structural relaxation is never run implicitly; use opt-in xm.relax_structure(atoms, calculator=...) in Python."],
        ["Physical Coordinate Integrity & GUI-Only Warnings", "Multi-panel mechanism storyboards unify px/Å across Reactant, TS, and Product panels. Unlocking physical scale or importing external flattened PNG/SVG rasters explicitly records gui_only_transforms / raster_imports and emits # NOTE [GUI-ONLY OPERATION] provenance comments in Python scripts."],
        ["Commercial-Safe Font Licensing (Patrick Hand)", "All Studio defaults, presets, and standalone SVG embeds ship with Patrick Hand (SIL Open Font License 1.1) and Comic Neue (SIL OFL 1.1) — 100% commercial-safe. Non-commercial CC BY-NC 3.0 fonts are strictly opt-in in Python and hard-blocked when XM_COMMERCIAL_SAFE=1."],
      ];
      for (const [title, desc] of notes) {
        body.appendChild(dom("div", { className: "xm-ed-card" }, [
          dom("div", { className: "xm-ed-card-title", textContent: title }),
          dom("div", { textContent: desc }),
        ]));
      }
    } else {
      const rows = [
        ["?", "Open / close Studio Help & Shortcuts dialog"],
        ["Escape", "Close open modal, mobile bottom sheet, or popover & restore focus"],
        ["ArrowLeft / ArrowRight (Workspace Tabs)", "Roving keyboard switch across Workspaces 1–6"],
        ["Arrows / +/- / R (3D Canvas)", "Orbit 3D camera, zoom in/out, reset camera viewpoint"],
        ["[ / ] (3D Edit or Composer)", "Cycle canonical atom sites (WS1) or composition objects (WS6)"],
        ["F / R (Character Canvas)", "Flip character facing (Left/Right) / Reset 7-joint FK pose"],
        ["Arrow / Shift+Arrow (Composer)", "Nudge selected object(s) by 1 mm / 5 mm"],
        ["Delete / Backspace (Composer)", "Delete selected unlocked object(s)"],
        ["Ctrl/Cmd + D (Composer)", "Duplicate selected object(s)"],
        ["Ctrl/Cmd + G / Shift+G (Composer)", "Group / Ungroup selected objects"],
        ["Ctrl/Cmd + Z / Shift+Z (Composer)", "Undo / Redo composition command"],
      ];
      const tbody = dom("tbody", null, rows.map(([k, d]) => dom("tr", null, [
        dom("td", null, [dom("span", { className: "xm-help-kbd", textContent: k })]),
        dom("td", { textContent: d }),
      ])));
      body.appendChild(dom("div", { className: "xm-proj-table-wrap" }, [
        dom("table", { className: "xm-proj-table", id: "xm-help-shortcuts-table" }, [
          dom("thead", null, [dom("tr", null, [
            dom("th", { scope: "col", textContent: "Shortcut" }),
            dom("th", { scope: "col", textContent: "Action" }),
          ])]),
          tbody,
        ]),
      ]));
    }

    const closeBtn = dom("button", {
      type: "button",
      id: "xm-help-close",
      className: "xm-btn",
      "aria-label": "Close Studio help dialog",
      textContent: "Close (Esc)",
      onclick: () => setHelpOpen(false),
    });

    const dialog = dom("div", {
      className: "xm-help-dialog",
      id: "xm-help-dialog",
      onclick: (e) => e.stopPropagation(),
    }, [
      dom("div", { className: "xm-help-hdr" }, [
        dom("h2", { className: "xm-help-title", id: "xm-help-title", textContent: "xkcd-matchem Offline Studio Guide & Shortcuts" }),
        closeBtn,
      ]),
      dom("div", { className: "xm-help-tabs", role: "tablist", "aria-label": "Help Sections" }, tabDefs.map(([tid, lbl]) => dom("button", {
        type: "button",
        id: `xm-help-tab-${tid}`,
        role: "tab",
        "aria-selected": helpState.tab === tid ? "true" : "false",
        className: `xm-btn xm-help-tab${helpState.tab === tid ? " active" : ""}`,
        textContent: lbl,
        onclick: () => {
          helpState.tab = tid;
          renderHelpModal();
          document.getElementById(`xm-help-tab-${tid}`)?.focus();
        },
      }))),
      body,
    ]);

    modal.onclick = () => setHelpOpen(false);
    modal.appendChild(dialog);
  }

  function setHelpOpen(nextOpen) {
    const toggleBtn = document.getElementById("xm-help-toggle");
    const wasOpen = helpState.open;
    helpState.open = Boolean(nextOpen);
    if (toggleBtn) toggleBtn.setAttribute("aria-expanded", helpState.open ? "true" : "false");
    if (helpState.open && !wasOpen) {
      helpState.returnFocusEl = document.activeElement || toggleBtn;
    }
    renderHelpModal();
    if (helpState.open) {
      document.getElementById("xm-help-close")?.focus();
    } else if (wasOpen) {
      const target = helpState.returnFocusEl || toggleBtn;
      if (target && typeof target.focus === "function") target.focus();
    }
  }

  // -------------------------------------------------------------------------
  // 7. Wiring: Workspace Hooks, Snippet Provider, Action Buttons & Modals
  // -------------------------------------------------------------------------
  const prevSnippetProvider = typeof bridge.getPythonSnippetProvider === "function"
    ? bridge.getPythonSnippetProvider()
    : null;
  bridge.setPythonSnippetProvider((ctxObj) => {
    const activeWs = wsUI.getActiveWorkspace();
    if (activeWs === "character") return buildCharacterPythonSnippet();
    if (activeWs === "composer") return buildActiveComposerPython();
    return typeof prevSnippetProvider === "function" ? prevSnippetProvider(ctxObj) : null;
  });

  if (typeof wsUI.registerWorkspaceHooks === "function") {
    wsUI.registerWorkspaceHooks({
      onActivate(wsId) {
        if (wsId === "character") refreshWorkspace5();
        else if (wsId === "composer") {
          compUIState.active = true;
          syncComposerToWorkspaceState(true);
          refreshWorkspace6();
        }
      },
      onBeforeBuildProject() {
        syncComposerToWorkspaceState(false);
      },
      onProjectOpened(proj) {
        restoreComposerFromProject(proj);
      },
      onContextUpdate() {
        const cur = wsUI.getActiveWorkspace();
        if (cur === "character") renderCharacterCanvas();
        else if (cur === "composer") renderComposerCanvas();
      },
    });
  }

  // Wire Mobile Composer View Mode tabs
  document.getElementById("xm-comp-mode-canvas")?.addEventListener("click", () => setComposerViewMode("canvas"));
  document.getElementById("xm-comp-mode-stack")?.addEventListener("click", () => setComposerViewMode("stack"));

  // Wire Workspace 5 & 6 bottom action bar buttons
  document.getElementById("xm-char-act-insert")?.addEventListener("click", insertFromWorkspace5IntoComposer);
  document.getElementById("xm-char-act-copy-py")?.addEventListener("click", copyCharacterPythonAction);
  document.getElementById("xm-char-act-dl-png")?.addEventListener("click", downloadCharacterPNGAction);
  document.getElementById("xm-char-act-dl-svg")?.addEventListener("click", downloadCharacterSVGAction);

  document.getElementById("xm-comp-act-copy-py")?.addEventListener("click", copyComposerPythonAction);
  document.getElementById("xm-comp-act-dl-png")?.addEventListener("click", downloadBoardPNGAction);
  document.getElementById("xm-comp-act-dl-svg")?.addEventListener("click", downloadBoardSVGAction);
  document.getElementById("xm-comp-act-save-proj")?.addEventListener("click", () => {
    syncComposerToWorkspaceState();
    if (typeof wsUI.saveProjectDownload === "function") wsUI.saveProjectDownload();
  });

  // Wire PNG/SVG Raster Import file picker
  document.getElementById("xm-comp-raster-input")?.addEventListener("change", (e) => {
    const file = e.target.files && e.target.files[0];
    if (!file || typeof FileReader === "undefined") return;
    const reader = new FileReader();
    reader.onload = () => {
      const dataUri = String(reader.result || "");
      if (typeof Image !== "undefined") {
        const probe = new Image();
        probe.onload = () => importRasterDataUri(file.name, dataUri, probe.naturalWidth || 320, probe.naturalHeight || 240);
        probe.onerror = () => importRasterDataUri(file.name, dataUri, 320, 240);
        probe.src = dataUri;
      } else {
        importRasterDataUri(file.name, dataUri, 320, 240);
      }
    };
    reader.readAsDataURL(file);
  });

  // Wire Help Toggle button & Escape / '?' keyboard handling
  document.getElementById("xm-help-toggle")?.addEventListener("click", () => {
    setHelpOpen(!helpState.open);
  });

  winObj.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && helpState.open) {
      e.preventDefault();
      e.stopImmediatePropagation();
      setHelpOpen(false);
      return;
    }
    const tag = (e.target && e.target.tagName) ? e.target.tagName.toLowerCase() : "";
    if (tag === "input" || tag === "select" || tag === "textarea") return;
    if (e.key === "?" && !e.ctrlKey && !e.metaKey) {
      e.preventDefault();
      setHelpOpen(!helpState.open);
    }
  }, true);

  // Keep default single_panel project composition clean until Workspace 6 is used
  syncComposerToWorkspaceState(false);

  const characterUIAPI = {
    getState: () => charState,
    getCatalogLists,
    buildActiveCharacterSpec,
    buildCharacterPythonSnippet,
    exportActiveCharacterSVG,
    applyCharacterPreset,
    saveCurrentCharacterPreset,
    insertIntoComposer: insertFromWorkspace5IntoComposer,
    refreshWorkspace5,
  };

  const composerUIAPI = {
    getState: () => compUIState,
    getSession: () => composerSession,
    setSession: (s) => { composerSession = s; refreshWorkspace6(); },
    getTemplates: () => COMPOSER_TEMPLATES.slice(),
    applyTemplate: (tplId, opts) => { applySessionTemplate(tplId, opts); syncComposerToWorkspaceState(); refreshWorkspace6(); },
    setViewMode: setComposerViewMode,
    insert3DStructurePanel,
    insert2DPlotPanel,
    insertCharacterDialogueNode,
    importRasterDataUri,
    exportActiveBoardSVG,
    buildActiveComposerPython,
    syncComposerToWorkspaceState,
    restoreComposerFromProject,
    refreshWorkspace6,
    setHelpOpen,
    isHelpOpen: () => helpState.open,
  };

  winObj.XMStudioCharacterUI = characterUIAPI;
  rootGlobal.XMStudioCharacterUI = characterUIAPI;
  winObj.XMStudioComposerUI = composerUIAPI;
  rootGlobal.XMStudioComposerUI = composerUIAPI;
})();

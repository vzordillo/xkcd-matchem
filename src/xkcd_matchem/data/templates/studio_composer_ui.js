/* Copyright 2026 xkcd-matchem contributors
 * Licensed under the Apache License, Version 2.0.
 * Milestone 6 UI Orchestrator: Workspaces 5 & 6, Mobile Stack Editor & Help.
 */
(() => {
  "use strict";

  const G = typeof globalThis !== "undefined" ? globalThis : window;
  const W = typeof window !== "undefined" ? window : G;
  const bridge = W.XMStudioBridge || G.XMStudioBridge;
  const wsUI = W.XMStudioWorkspacesUI || G.XMStudioWorkspacesUI;
  if (!bridge || !wsUI || typeof document === "undefined") return;

  const MAX_PX = 4096;
  const MM_PX = 3.7795275591;
  const byId = (id) => document.getElementById(id);

  function dom(tag, attrs, kids) {
    const el = document.createElement(tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v == null) continue;
        if (k === "className" || k === "cls") el.className = String(v);
        else if (k === "textContent" || k === "txt") el.textContent = String(v);
        else if (k === "value") el.value = String(v);
        else if (k === "checked") el.checked = Boolean(v);
        else if (k === "disabled") el.disabled = Boolean(v);
        else if (k === "open") { if (v) el.setAttribute("open", ""); }
        else if (k === "style" && typeof v === "object") Object.assign(el.style, v);
        else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2).toLowerCase(), v);
        else el.setAttribute(k, String(v));
      }
    }
    if (Array.isArray(kids)) {
      for (const c of kids) {
        if (c == null) continue;
        if (typeof c === "string") {
          const s = document.createElement("span");
          s.textContent = c;
          el.appendChild(s);
        } else el.appendChild(c);
      }
    }
    return el;
  }

  function btn(id, txt, onclick, cls = "xm-btn", extra = null) {
    return dom("button", Object.assign({ type: "button", id, className: cls, txt: txt, onclick }, extra));
  }

  function fld(id, lbl, ctrl) {
    if (ctrl) {
      ctrl.setAttribute("id", id);
      if (!ctrl.getAttribute("aria-label")) ctrl.setAttribute("aria-label", lbl);
    }
    return dom("div", { cls: "xm-ed-field" }, [
      dom("label", { for: id, className: "xm-ed-label", txt: lbl }),
      ctrl,
    ]);
  }

  function mkOpts(items, cur, emptyLbl) {
    const out = emptyLbl != null ? [dom("option", { value: "", txt: emptyLbl })] : [];
    for (const it of items) {
      const val = typeof it === "object" ? it.v : it;
      const txt = typeof it === "object" ? it.t : it;
      const o = dom("option", { value: val, txt: txt });
      if (val === cur) o.selected = true;
      out.push(o);
    }
    return out;
  }

  function selFld(id, lbl, items, cur, onchange, emptyLbl = null) {
    const s = dom("select", { id, className: "xm-ed-select", onchange }, mkOpts(items, cur, emptyLbl));
    s.value = cur ?? "";
    return fld(id, lbl, s);
  }

  function inpFld(id, lbl, type, val, evt, fn, extra = null) {
    return fld(id, lbl, dom("input", Object.assign({
      id, type, className: "xm-ed-input", value: String(val ?? ""), [evt]: fn,
    }, extra)));
  }

  const announce = (m) => { const el = byId("xm-status"); if (el) el.textContent = String(m || ""); };
  const escXml = (v) => String(v ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  const pyStr = (v) => '"' + String(v ?? "").replace(/\\/g, "\\\\").replace(/"/g, '\\"').replace(/\r/g, "").replace(/\n/g, "\\n") + '"';

  function wrapPy(pre, fn, args, ind = "") {
    const one = `${ind}${pre}${fn}(${args.join(", ")})`;
    if (one.length <= 78 && args.every((a) => !a.includes("\n"))) return one;
    return `${ind}${pre}${fn}(\n${args.map((a) => `${ind}    ${a}`).join(",\n")},\n${ind})`;
  }

  function dlText(fname, txt, mime = "image/svg+xml;charset=utf-8") {
    const a = document.createElement("a");
    a.download = fname;
    a.href = URL.createObjectURL(new Blob([txt], { type: mime }));
    a.click();
  }

  const getRig = () => W.XMCharacterRig || G.XMCharacterRig || null;
  const getPlots = () => W.XMPlots2D || G.XMPlots2D || null;
  const getEng = () => W.XMComposerEngine || G.XMComposerEngine || null;

  function getFontCss() {
    if (W.XM_FONT_CSS || G.XM_FONT_CSS) return String(W.XM_FONT_CSS || G.XM_FONT_CSS);
    const out = [];
    for (const st of Array.from(document.querySelectorAll("style"))) {
      const m = String(st.textContent || "").match(/@font-face\s*\{[^}]*\}/g);
      if (m) out.push(...m);
    }
    return out.join("\n");
  }

  function getTheme() {
    const st = bridge.getState() || {};
    const pName = st.preset || "classic";
    const rm = getRig();
    const pObj = rm && typeof rm.getThemePresetJS === "function"
      ? rm.getThemePresetJS(pName)
      : { figure_facecolor: "#FFFFFF", ink_color: "#111111", linewidth: 1.8 };
    const pTbl = (typeof bridge.getPresetsTable === "function" && bridge.getPresetsTable()) || {};
    const cfg = pTbl[pName] || { bg: "#FFFFFF" };
    const rawBg = String(st.background || cfg.bg || "#FFFFFF").toUpperCase();
    const bg = (rawBg === String(cfg.bg || "#FFFFFF").toUpperCase() ? String(pObj.figure_facecolor || rawBg) : rawBg).toUpperCase();
    const dark = bridge.isDarkBg(bg);
    const lw = Number(pObj.linewidth || 1.8);
    return {
      preset: pName,
      bg,
      dark,
      ink: pObj.ink_color || (dark ? "#F2EFE9" : "#111111"),
      surface: dark ? "#242B38" : "#F8FAFC",
      parchment: pName === "blueprint" ? "#1E4976" : (dark ? "#252A34" : "#FDF8EC"),
      guide: dark ? "rgba(226,232,240,0.36)" : "rgba(71,85,105,0.38)",
      precise: Boolean(st.precise),
      sw: { frame: lw * 1.06, primary: lw, overlay: lw * 0.70, leader: lw * 0.60, guide: lw * 0.52 },
    };
  }

  function sizeCanvas(cv, fbW = 720, fbH = 460) {
    const box = (cv.parentNode && typeof cv.parentNode.getBoundingClientRect === "function")
      ? cv.parentNode.getBoundingClientRect()
      : cv.getBoundingClientRect();
    const cssW = Math.max(120, Math.round(box.width || fbW));
    const cssH = Math.max(120, Math.round(box.height || fbH));
    const raw = Math.max(1, Math.min(Number(W.devicePixelRatio || 1), 2.5));
    const dpr = Math.max(0.25, Math.min(raw, MAX_PX / cssW, MAX_PX / cssH));
    const backW = Math.min(MAX_PX, Math.max(1, Math.round(cssW * dpr)));
    const backH = Math.min(MAX_PX, Math.max(1, Math.round(cssH * dpr)));
    if (cv.width !== backW || cv.height !== backH) { cv.width = backW; cv.height = backH; }
    const ctx = cv.getContext("2d");
    if (ctx && typeof ctx.setTransform === "function") ctx.setTransform(backW / cssW, 0, 0, backH / cssH, 0, 0);
    return { ctx, cssW, cssH, backW, backH };
  }

  // -------------------------------------------------------------------------
  // Workspace 5: Character & Scientific Props Studio
  // -------------------------------------------------------------------------
  const DEF_PRESETS = [
    {
      id: "preset_pi_presenter", name: "PI Presenter",
      spec: { character: "ponytail", pose: "present", expression: "excited", facing: "right", scale: 0.30, rotation_deg: 0, hair: "", accessory: "", clothing: "lab_coat", left_prop: "", right_prop: "pointer", bubble_kind: "line", speech: "Notice the 1.12 eV indirect gap!", speech_offset: [0.34, 0.20], joints: null },
    },
    {
      id: "preset_bench_spec", name: "Bench Spectroscopist",
      spec: { character: "spectroscopist", pose: "operate_lab", expression: "curious", facing: "right", scale: 0.30, rotation_deg: 0, hair: "", accessory: "safety_goggles", clothing: "lab_coat", left_prop: "flask", right_prop: "pipette", bubble_kind: "line", speech: "Cu Ka (200) reflection confirmed.", speech_offset: [0.34, 0.22], joints: null },
    },
    {
      id: "preset_hpc_theorist", name: "HPC Theorist",
      spec: { character: "computationalist", pose: "eureka", expression: "eureka", facing: "left", scale: 0.30, rotation_deg: 0, hair: "", accessory: "", clothing: "", left_prop: "laptop", right_prop: "coffee_mug", bubble_kind: "thought", speech: "Zero imaginary phonon modes!", speech_offset: [-0.34, 0.22], joints: null },
    },
  ];

  const charState = {
    previewMode: "character",
    selectedIcon: "flask",
    activePresetId: "preset_pi_presenter",
    presetDraftName: "Custom Scientist",
    presets: JSON.parse(JSON.stringify(DEF_PRESETS)),
    jointsCustom: false,
    jointValues: { torso_lean_deg: 0, head_tilt_deg: 0, left_shoulder: -16, left_elbow: 8, right_shoulder: 16, right_elbow: 8, left_hip: -13, left_knee: 0, right_hip: 13, right_knee: 0 },
    spec: JSON.parse(JSON.stringify(DEF_PRESETS[0].spec)),
    lastPlacement: null,
    iconTileBoxes: [],
  };

  function getCatalogLists() {
    const rm = getRig();
    const cat = (rm && typeof rm.getCatalogJS === "function" && rm.getCatalogJS()) || {};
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

  function syncFkFromPose() {
    const { catalog } = getCatalogLists();
    const pd = (catalog.poses && catalog.poses[charState.spec.pose]) || {};
    const ed = (catalog.expressions && catalog.expressions[charState.spec.expression]) || {};
    const [la, ra, ll, rl] = [pd.left_arm || [-16, 8], pd.right_arm || [16, 8], pd.left_leg || [-13, 0], pd.right_leg || [13, 0]];
    charState.jointValues = {
      torso_lean_deg: Math.round(Number(pd.torso_lean_deg || 0) + Number(ed.torso_lean_delta_deg || 0)),
      head_tilt_deg: Math.round(Number(pd.head_tilt_deg || 0) + Number(ed.head_tilt_delta_deg || 0)),
      left_shoulder: Math.round(Number(la[0])), left_elbow: Math.round(Number(la[1])),
      right_shoulder: Math.round(Number(ra[0])), right_elbow: Math.round(Number(ra[1])),
      left_hip: Math.round(Number(ll[0])), left_knee: Math.round(Number(ll[1])),
      right_hip: Math.round(Number(rl[0])), right_knee: Math.round(Number(rl[1])),
    };
  }
  syncFkFromPose();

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
    for (const k of ["hair", "accessory", "clothing", "left_prop", "right_prop"]) {
      if (s[k]) out[k] = s[k];
    }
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
    const t = getTheme();
    const rm = getRig();
    if (charState.previewMode === "icons") {
      const sa = [`preset=${pyStr(t.preset)}`];
      if (t.precise) sa.push("precise=True");
      return [
        "import matplotlib.pyplot as plt",
        "import xkcd_matchem as xm",
        "",
        `with xm.xkcd_style(${sa.join(", ")}):`,
        "    fig, ax = plt.subplots(figsize=(4.5, 4.5))",
        "    ax.set_axis_off()",
        `    xm.draw_icon(ax, ${pyStr(charState.selectedIcon)}, xy=(0.5, 0.5), size=0.65)`,
        "",
      ].join("\n");
    }
    if (rm && typeof rm.characterToPythonSnippetJS === "function") {
      return rm.characterToPythonSnippetJS(buildActiveCharacterSpec(), {
        includeImports: true, preset: t.preset, precise: t.precise,
      }).trimEnd() + "\n";
    }
    return "import xkcd_matchem as xm\n";
  }

  function exportActiveCharacterSVG() {
    const t = getTheme();
    const rm = getRig();
    const fontCss = getFontCss();
    if (!rm) return '<svg xmlns="http://www.w3.org/2000/svg" width="240" height="240"></svg>';
    if (charState.previewMode === "icons") {
      const body = rm.renderIconSVGJS(charState.selectedIcon, { x: 120, y: 125, sizePx: 140 }, { preset: t.preset, precise: t.precise, background: t.bg });
      return [
        `<svg xmlns="http://www.w3.org/2000/svg" width="240" height="240" viewBox="0 0 240 240" role="img" aria-label="${escXml(charState.selectedIcon)}">`,
        fontCss ? `<defs><style type="text/css"><![CDATA[\n${fontCss}\n]]></style></defs>` : "",
        `<rect width="240" height="240" fill="${escXml(t.bg)}"/>`,
        body,
        "</svg>",
      ].filter(Boolean).join("\n");
    }
    return rm.exportStandaloneCharacterSVGJS(buildActiveCharacterSpec(), null, {
      preset: t.preset, precise: t.precise, background: t.bg, heightPx: 240, padPx: 26, fontCss,
    });
  }

  function paintCharScene(ctx, cssW, cssH, guides) {
    const t = getTheme();
    const rm = getRig();
    ctx.save();
    ctx.fillStyle = t.bg;
    ctx.fillRect(0, 0, cssW, cssH);
    if (!rm) { ctx.restore(); return; }
    const o = { preset: t.preset, precise: t.precise, background: t.bg };

    if (charState.previewMode === "icons") {
      const { icons } = getCatalogLists();
      const hs = Math.max(64, Math.min(cssW * 0.26, cssH * 0.42, 148));
      const hx = cssW >= 540 ? cssW * 0.22 : cssW * 0.5;
      const hy = cssW >= 540 ? cssH * 0.48 : cssH * 0.25;
      rm.renderIconCanvasJS(ctx, charState.selectedIcon, { x: hx, y: hy, sizePx: hs }, o);
      ctx.font = "bold 15px 'Patrick Hand', sans-serif";
      ctx.fillStyle = t.ink;
      ctx.textAlign = "center";
      ctx.fillText(`xm.draw_icon("${charState.selectedIcon}")`, hx, hy + hs * 0.62);

      const gL = cssW >= 540 ? cssW * 0.42 : 12;
      const gT = cssW >= 540 ? 18 : cssH * 0.44;
      const cols = cssW >= 460 ? 6 : 3;
      const rows = Math.ceil(icons.length / cols);
      const cW = Math.max(120, cssW - gL - 12) / cols;
      const cH = Math.max(90, cssH - gT - 12) / rows;
      const boxes = [];
      icons.forEach((ic, idx) => {
        const bx = gL + (idx % cols) * cW;
        const by = gT + Math.floor(idx / cols) * cH;
        if (guides) {
          ctx.strokeStyle = ic === charState.selectedIcon ? "#2563EB" : t.guide;
          ctx.lineWidth = ic === charState.selectedIcon ? 2 : 1;
          ctx.strokeRect(bx + 2, by + 2, cW - 4, cH - 4);
        }
        rm.renderIconCanvasJS(ctx, ic, { x: bx + cW * 0.5, y: by + cH * 0.42, sizePx: Math.max(18, Math.min(cW * 0.54, cH * 0.54, 44)) }, o);
        ctx.font = "11px 'Patrick Hand', sans-serif";
        ctx.fillStyle = t.ink;
        ctx.textAlign = "center";
        ctx.fillText(ic, bx + cW * 0.5, by + cH - 6);
        boxes.push({ icon: ic, x: bx, y: by, w: cW, h: cH });
      });
      charState.iconTileBoxes = boxes;
      ctx.restore();
      return;
    }

    const spec = buildActiveCharacterSpec();
    const rig = rm.solveCharacterKinematicsJS(spec);
    const charH = Math.max(90, Math.min(cssH * 0.56, cssW * 0.46, 260)) * (Number(spec.scale || 0.30) / 0.30);
    const groundY = Math.min(cssH - 28, cssH * 0.80);
    const anchorX = cssW * 0.46;
    if (guides) {
      ctx.save();
      ctx.strokeStyle = t.guide;
      ctx.lineWidth = t.sw.guide;
      ctx.setLineDash([6, 4]);
      ctx.beginPath(); ctx.moveTo(cssW * 0.14, groundY); ctx.lineTo(cssW * 0.86, groundY); ctx.stroke();
      ctx.restore();
    }
    const sp = spec.speech ? { text: spec.speech, kind: spec.bubble_kind || "line", offset: spec.speech_offset } : null;
    rm.renderCharacterCanvasJS(ctx, rig, { x: anchorX, y: groundY, heightPx: charH, rotationDeg: spec.rotation_deg || 0, speech: sp }, o);
    charState.lastPlacement = { anchorX, groundY, charH };
    ctx.restore();
  }

  function renderCharCanvas() {
    const cv = byId("xm-char-canvas");
    if (!cv) return;
    const { ctx, cssW, cssH } = sizeCanvas(cv, 680, 440);
    if (!ctx) return;
    paintCharScene(ctx, cssW, cssH, true);
    const ro = byId("xm-char-readout");
    const s = charState.spec;
    if (ro) {
      ro.textContent = charState.previewMode === "icons"
        ? `Icon Preview: ${charState.selectedIcon} (18 vector scientific icons) — Click any tile or Insert into Composer`
        : `Character: ${s.character} | ${charState.jointsCustom ? "custom 7-joint FK" : `pose="${s.pose}"`} | expr="${s.expression}" | leader="${s.bubble_kind}"`;
    }
    cv.setAttribute("aria-label", charState.previewMode === "icons"
      ? `Scientific vector icon preview showing ${charState.selectedIcon} and all 18 icons.`
      : `Stick scientist ${s.character} in ${s.pose} pose with ${s.bubble_kind} callout.`);
  }

  function renderPresetsBar() {
    const bar = byId("xm-char-presets-bar");
    if (!bar) return;
    bar.innerHTML = "";
    bar.appendChild(dom("span", { cls: "xm-ed-label", style: { marginRight: "4px", fontWeight: "700" }, txt: "Presets:" }));
    for (const pr of charState.presets) {
      const on = charState.activePresetId === pr.id;
      bar.appendChild(btn(`xm-char-preset-chip-${pr.id}`, pr.name, () => applyCharacterPreset(pr.id), `xm-char-preset-chip${on ? " active" : ""}`, { "aria-pressed": on ? "true" : "false" }));
    }
  }

  function applyCharacterPreset(pid) {
    const found = charState.presets.find((p) => p.id === pid);
    if (!found) return;
    charState.previewMode = "character";
    charState.activePresetId = found.id;
    charState.spec = JSON.parse(JSON.stringify(found.spec));
    const j = found.spec.joints;
    if (j) {
      charState.jointsCustom = true;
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
        right_knee: Number((j.right_leg && j.right_leg[1]) ?? 0),
      };
    } else {
      charState.jointsCustom = false;
      syncFkFromPose();
    }
    rf5();
    announce(`Loaded character preset "${found.name}"`);
  }

  function saveCurrentCharacterPreset() {
    const name = String(charState.presetDraftName || "").trim() || `Scientist ${charState.presets.length + 1}`;
    const id = `preset_custom_${name.toLowerCase().replace(/[^a-z0-9]+/g, "_")}_${charState.presets.length + 1}`;
    const snap = buildActiveCharacterSpec();
    charState.presets.push({ id, name, spec: Object.assign({}, charState.spec, { joints: snap.joints || null }) });
    charState.activePresetId = id;
    if (cs && typeof cs.saveComponentPreset === "function") {
      cs.saveComponentPreset(name, Object.assign({ kind: "character" }, snap), { preset_id: id });
    }
    syncWs(false);
    renderPresetsBar();
    announce(`Saved character preset "${name}"`);
    return id;
  }

  const BUBBLE_OPTS = [
    { v: "line", t: "Open Line Leader (Pillar 6 Default)" },
    { v: "speech", t: "Speech Bubble" },
    { v: "thought", t: "Thought Bubble" },
    { v: "narration", t: "Narration Box" },
  ];

  function renderWs5Inspector() {
    const pane = byId("xm-ws-inspector-character");
    if (!pane) return;
    pane.innerHTML = "";
    const L = getCatalogLists();
    const s = charState.spec;
    const isRig = charState.previewMode === "character";

    pane.appendChild(dom("div", { cls: "xm-ed-card" }, [
      dom("div", { cls: "xm-ed-card-title", txt: "Character & Scientific Asset Studio" }),
      dom("div", { cls: "xm-ed-btn-row" }, [
        btn("xm-char-mode-rig", "Character Rig (17)", () => { charState.previewMode = "character"; rf5(); }, `xm-btn${isRig ? " xm-btn-primary" : ""}`, { "aria-pressed": isRig ? "true" : "false" }),
        btn("xm-char-mode-icons", "Icon Preview (18)", () => { charState.previewMode = "icons"; rf5(); }, `xm-btn${!isRig ? " xm-btn-primary" : ""}`, { "aria-pressed": !isRig ? "true" : "false" }),
      ]),
    ]));

    if (!isRig) {
      pane.appendChild(dom("div", { cls: "xm-ed-card" }, [
        dom("div", { cls: "xm-ed-card-title", txt: "18 Theme-Adaptive Scientific Icons" }),
        selFld("xm-char-icon-select", "Active Scientific Icon", L.icons, charState.selectedIcon, (e) => { charState.selectedIcon = e.target.value; rf5(); }),
        dom("div", { cls: "xm-icon-grid" }, L.icons.map((ic) => btn(
          `xm-char-icon-chip-${ic}`, ic, () => { charState.selectedIcon = ic; rf5(); },
          `xm-icon-chip${charState.selectedIcon === ic ? " active" : ""}`,
          { "aria-pressed": charState.selectedIcon === ic ? "true" : "false" }
        ))),
        dom("div", { cls: "xm-ed-btn-row" }, [
          btn("xm-char-insert-btn", "Insert Icon into Composer ->", insertFromWs5, "xm-btn xm-btn-primary"),
        ]),
      ]));
      return;
    }

    const upd = () => { renderCharCanvas(); bridge.refreshPythonSnippet(); };
    const mkRange = (id, lbl, min, max, step, val, fmt, onIn) => {
      const sp = dom("span", { id: `${id}-val`, className: "xm-fk-val", txt: fmt(val) });
      const inp = dom("input", { id, type: "range", min: String(min), max: String(max), step: String(step), value: String(val), "aria-label": lbl, oninput: (e) => { onIn(Number(e.target.value), sp); } });
      return dom("div", { cls: "xm-fk-row" }, [dom("label", { for: id, txt: lbl }), inp, sp]);
    };

    pane.appendChild(dom("div", { cls: "xm-ed-card" }, [
      dom("div", { cls: "xm-ed-card-title", txt: "Archetype, Pose & Expression" }),
      dom("div", { cls: "xm-proj-grid" }, [
        selFld("xm-char-select", "Character / Role (17)", L.characters, s.character, (e) => { s.character = e.target.value; charState.activePresetId = ""; upd(); }),
        selFld("xm-char-pose", "FK Pose (29)", L.poses, s.pose, (e) => { s.pose = e.target.value; charState.jointsCustom = false; charState.activePresetId = ""; syncFkFromPose(); rf5(); }),
        selFld("xm-char-expression", "Expression / Emote (10)", L.expressions, s.expression, (e) => { s.expression = e.target.value; if (!charState.jointsCustom) syncFkFromPose(); rf5(); }),
        selFld("xm-char-facing", "Facing Direction", [{ v: "right", t: "Right (->)" }, { v: "left", t: "Left (<-)" }], s.facing || "right", (e) => { s.facing = e.target.value; upd(); }),
      ]),
      dom("div", { cls: "xm-fk-grid" }, [
        mkRange("xm-char-scale", "Scale", 0.16, 0.56, 0.02, s.scale || 0.30, (v) => Number(v).toFixed(2), (v, sp) => { s.scale = v; sp.textContent = v.toFixed(2); upd(); }),
        mkRange("xm-char-rot", "Rotation", -90, 90, 1, s.rotation_deg || 0, (v) => `${v}°`, (v, sp) => { s.rotation_deg = v; sp.textContent = `${v}°`; upd(); }),
      ]),
    ]));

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
    pane.appendChild(dom("div", { cls: "xm-ed-card" }, [
      dom("div", { cls: "xm-ed-card-title" }, [
        dom("span", { textContent: "7-Joint Forward-Kinematics Sliders" }),
        btn("xm-char-reset-pose", "Reset Pose", () => { charState.jointsCustom = false; syncFkFromPose(); rf5(); announce(`Reset 7-joint FK sliders to "${s.pose}" pose`); }),
      ]),
      dom("div", { cls: "xm-fk-grid" }, fkSpecs.map(([id, lbl, k, lo, hi]) => mkRange(
        id, lbl, lo, hi, 1, charState.jointValues[k], (v) => `${v}°`,
        (v, sp) => { charState.jointsCustom = true; charState.activePresetId = ""; charState.jointValues[k] = v; sp.textContent = `${v}°`; upd(); }
      ))),
    ]));

    pane.appendChild(dom("div", { cls: "xm-ed-card" }, [
      dom("div", { cls: "xm-ed-card-title", txt: "Hairstyle, PPE & 21 Scientific Props" }),
      dom("div", { cls: "xm-proj-grid" }, [
        selFld("xm-char-hair", "Hairstyle (8)", L.hairstyles, s.hair || "", (e) => { s.hair = e.target.value; upd(); }, "(Role Default)"),
        selFld("xm-char-accessory", "Headwear / Eyewear (8)", L.accessories, s.accessory || "", (e) => { s.accessory = e.target.value; upd(); }, "(Role Default)"),
        selFld("xm-char-clothing", "Clothing / PPE (6)", L.clothing, s.clothing || "", (e) => { s.clothing = e.target.value; upd(); }, "(Role Default)"),
        selFld("xm-char-left-prop", "Left Hand Prop (21)", L.props, s.left_prop || "", (e) => { s.left_prop = e.target.value; upd(); }, "none"),
        selFld("xm-char-right-prop", "Right Hand Prop (21)", L.props, s.right_prop || "", (e) => { s.right_prop = e.target.value; upd(); }, "none"),
      ]),
    ]));

    pane.appendChild(dom("div", { cls: "xm-ed-card" }, [
      dom("div", { cls: "xm-ed-card-title", txt: "Speech Annotation & Reusable Presets" }),
      selFld("xm-char-bubble-kind", "Annotation / Callout Style", BUBBLE_OPTS, s.bubble_kind || "line", (e) => { s.bubble_kind = e.target.value; upd(); }),
      fld("xm-char-speech", "Dialogue / Caption Text", dom("textarea", { id: "xm-char-speech", className: "xm-proj-textarea", value: s.speech || "", oninput: (e) => { s.speech = e.target.value; upd(); } })),
      inpFld("xm-char-preset-name", "Preset Name", "text", charState.presetDraftName, "oninput", (e) => { charState.presetDraftName = e.target.value; }),
      dom("div", { cls: "xm-ed-btn-row" }, [
        btn("xm-char-save-preset", "Save Character Preset", saveCurrentCharacterPreset),
        btn("xm-char-insert-btn", "Insert into Composer ->", insertFromWs5, "xm-btn xm-btn-primary"),
      ]),
      dom("div", { cls: "xm-ed-btn-row" }, [
        btn("xm-char-copy-py-btn", "Copy Character Python", copyCharPy),
        btn("xm-char-dl-png-btn", "Download Character PNG", dlCharPng),
        btn("xm-char-dl-svg-btn", "Download Character SVG", dlCharSvg),
      ]),
    ]));
  }

  function rf5() {
    renderPresetsBar();
    renderWs5Inspector();
    renderCharCanvas();
    bridge.refreshPythonSnippet();
  }

  async function copyCharPy() {
    if (navigator.clipboard) await navigator.clipboard.writeText(buildCharacterPythonSnippet());
    announce("Copied character Python snippet!");
  }

  function dlCharPng() {
    const off = document.createElement("canvas");
    off.width = 960; off.height = 680;
    const octx = off.getContext("2d");
    if (octx) paintCharScene(octx, 960, 680, false);
    const a = document.createElement("a");
    a.download = charState.previewMode === "icons" ? `icon_${charState.selectedIcon}.png` : `scientist_${charState.spec.character}_${charState.spec.pose}.png`;
    a.href = off.toDataURL("image/png");
    a.click();
    announce(`Downloaded ${a.download}`);
  }

  function dlCharSvg() {
    const fname = charState.previewMode === "icons" ? `icon_${charState.selectedIcon}.svg` : `scientist_${charState.spec.character}_${charState.spec.pose}.svg`;
    dlText(fname, exportActiveCharacterSVG());
    announce(`Downloaded ${fname}`);
  }

  (() => {
    const c = byId("xm-char-canvas");
    if (!c) return;
    let drag = false, pt0 = null, off0 = null;
    c.addEventListener("pointerdown", (e) => {
      const r = c.getBoundingClientRect();
      const [lx, ly] = [e.clientX - r.left, e.clientY - r.top];
      if (charState.previewMode === "icons") {
        for (const b of charState.iconTileBoxes) {
          if (lx >= b.x && lx <= b.x + b.w && ly >= b.y && ly <= b.y + b.h) {
            charState.selectedIcon = b.icon; rf5(); return;
          }
        }
        return;
      }
      drag = true; pt0 = [lx, ly]; off0 = (charState.spec.speech_offset || [0.34, 0.20]).slice();
      if (typeof c.setPointerCapture === "function" && e.pointerId !== undefined) c.setPointerCapture(e.pointerId);
    });
    c.addEventListener("pointermove", (e) => {
      if (!drag || !pt0 || !charState.lastPlacement) return;
      const r = c.getBoundingClientRect();
      const S = Math.max(60, charState.lastPlacement.charH);
      charState.spec.speech_offset = [
        Math.round((off0[0] + (e.clientX - r.left - pt0[0]) / S) * 100) / 100,
        Math.round((off0[1] - (e.clientY - r.top - pt0[1]) / S) * 100) / 100,
      ];
      renderCharCanvas();
    });
    c.addEventListener("pointerup", () => { drag = false; });
    c.addEventListener("keydown", (e) => {
      const { poses } = getCatalogLists();
      if (e.key === "f" || e.key === "F") {
        e.preventDefault(); charState.spec.facing = charState.spec.facing === "left" ? "right" : "left"; rf5();
      } else if (e.key === "r" || e.key === "R") {
        e.preventDefault(); charState.jointsCustom = false; syncFkFromPose(); rf5();
      } else if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        e.preventDefault();
        const cur = Math.max(0, poses.indexOf(charState.spec.pose));
        charState.spec.pose = poses[(cur + (e.key === "ArrowRight" ? 1 : poses.length - 1)) % poses.length];
        charState.jointsCustom = false; syncFkFromPose(); rf5();
      }
    });
  })();

  // -------------------------------------------------------------------------
  // Shared Composer Metadata & Live 2D/Raster Helpers (Never Stripped!)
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

  const rasterImageCache = new Map();
  let isPaintingComposer = false;

  function getCachedRasterImage(dataUri) {
    if (!dataUri || typeof Image === "undefined") return null;
    if (rasterImageCache.has(dataUri)) return rasterImageCache.get(dataUri);
    const img = new Image();
    rasterImageCache.set(dataUri, img);
    img.onload = () => {
      if (!isPaintingComposer && wsUI.getActiveWorkspace() === "composer") draw6();
    };
    img.src = dataUri;
    return img;
  }

  function build2DPlotSpecForFamily(familyId) {
    const st = wsUI.getState();
    const prev = st.plot2d.family;
    try {
      if (familyId) st.plot2d.family = familyId;
      return wsUI.buildActivePlot2DSpec();
    } finally {
      st.plot2d.family = prev;
    }
  }

  function getEightHandlesMM(n) {
    const [x0, xm, x1] = [n.x_mm, n.x_mm + n.w_mm * 0.5, n.x_mm + n.w_mm];
    const [y0, ym, y1] = [n.y_mm, n.y_mm + n.h_mm * 0.5, n.y_mm + n.h_mm];
    return [
      { key: "nw", x: x0, y: y0 }, { key: "n", x: xm, y: y0 }, { key: "ne", x: x1, y: y0 }, { key: "e", x: x1, y: ym },
      { key: "se", x: x1, y: y1 }, { key: "s", x: xm, y: y1 }, { key: "sw", x: x0, y: y1 }, { key: "w", x: x0, y: ym },
    ];
  }

  /* @xm-wave1-fallback-start */
  const GREEK_LATEX_MAP = {
    "\\alpha": "α", "\\beta": "β", "\\gamma": "γ", "\\delta": "δ", "\\epsilon": "ε",
    "\\theta": "θ", "\\lambda": "λ", "\\mu": "μ", "\\nu": "ν", "\\pi": "π",
    "\\rho": "ρ", "\\sigma": "σ", "\\tau": "τ", "\\phi": "φ", "\\chi": "χ",
    "\\psi": "ψ", "\\omega": "ω", "\\Gamma": "Γ", "\\Delta": "Δ", "\\Theta": "Θ",
    "\\Lambda": "Λ", "\\Sigma": "Sigma", "\\Phi": "Φ", "\\Psi": "Ψ", "\\Omega": "Ω",
    "\\nabla": "∇", "\\hbar": "ℏ", "\\to": "→", "\\rightarrow": "→",
    "\\rightleftharpoons": "⇌", "\\pm": "±", "\\approx": "≈", "\\le": "≤",
    "\\ge": "≥", "\\neq": "≠", "\\times": "×", "\\cdot": "·", "\\AA": "Å",
  };

  function formatMathDisplay(rawExpr) {
    let txt = String(rawExpr || "").replace(/^\$+|\$+$/g, "").trim();
    txt = txt.replace(/\\frac\{([^{}]+)\}\{([^{}]+)\}/g, "($1)/($2)").replace(/\\mathrm\{([^{}]+)\}/g, "$1");
    for (const [k, v] of Object.entries(GREEK_LATEX_MAP)) txt = txt.split(k).join(v);
    return txt.replace(/\{([^{}]*)\}/g, "$1");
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
      this.comicConfig = { rows: 1, cols: 3, col_ratios: [1.0, 1.15, 1.0], frameless_punchline: true };
      this.template_config = this.comicConfig;
      this.nodes = [];
      this.selectedIds = [];
      this.gui_only_transforms = [];
      this.raster_imports = [];
      this.componentPresets = [];
      this._undoStack = [];
      this._redoStack = [];
      this._seq = 1;
      this.applyTemplate(this.template, { recordUndo: false });
    }

    _snapshot() {
      return JSON.stringify({
        template: this.template, width_mm: this.width_mm, height_mm: this.height_mm,
        grid_mm: this.grid_mm, snap_enabled: this.snap_enabled, title: this.title,
        comicConfig: this.comicConfig, nodes: this.nodes, selectedIds: this.selectedIds,
        gui_only_transforms: this.gui_only_transforms, raster_imports: this.raster_imports, seq: this._seq,
      });
    }

    _pushUndo() {
      this._undoStack.push(this._snapshot());
      if (this._undoStack.length > 60) this._undoStack.shift();
      this._redoStack = [];
    }

    _restoreSnap(snapStr) {
      const d = JSON.parse(snapStr);
      Object.assign(this, {
        template: d.template, width_mm: d.width_mm, height_mm: d.height_mm,
        grid_mm: d.grid_mm, snap_enabled: d.snap_enabled, title: d.title,
        comicConfig: d.comicConfig || this.comicConfig, nodes: d.nodes || [],
        selectedIds: d.selectedIds || [], gui_only_transforms: d.gui_only_transforms || [],
        raster_imports: d.raster_imports || [], _seq: d.seq || (this.nodes.length + 1),
      });
      this.template_config = this.comicConfig;
    }

    canUndo() { return this._undoStack.length > 0; }
    canRedo() { return this._redoStack.length > 0; }
    undo() { if (!this._undoStack.length) return false; this._redoStack.push(this._snapshot()); this._restoreSnap(this._undoStack.pop()); return true; }
    redo() { if (!this._redoStack.length) return false; this._undoStack.push(this._snapshot()); this._restoreSnap(this._redoStack.pop()); return true; }
    _nextId(p) { return `${p}_${this._seq++}`; }
    getNodes() { return this.nodes.slice().sort((a, b) => (a.z_index || 0) - (b.z_index || 0)); }
    getNode(id) { return this.nodes.find((n) => n.node_id === id) || null; }
    getSelectedIds() { return this.selectedIds.slice(); }
    snapToGrid(v) { return (!this.snap_enabled || this.grid_mm <= 0) ? Math.round(v * 100) / 100 : Math.round(v / this.grid_mm) * this.grid_mm; }

    setBoardDimensions(w, h) {
      this._pushUndo();
      this.width_mm = Math.max(40, Number(w || this.width_mm));
      this.height_mm = Math.max(40, Number(h || this.height_mm));
    }

    applyTemplate(tplId, opts = {}) {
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
        const node = Object.assign({ node_id: this._nextId(n.kind || "node"), rotation_deg: 0, z_index: this.nodes.length + 1, visible: true, locked: false, group_id: null }, n);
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
        const cfg = (opts && (opts.rows || opts.cols || opts.col_ratios || opts.frameless_punchline !== undefined)) ? opts : (opts.comicConfig || this.comicConfig);
        this._rebuildComicPanels(cfg, false);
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
          add({ kind: "scientific_panel", name: lbl, scene_kind: "structure_3d", x_mm: 8 + idx * 70, y_mm: 16, w_mm: 64, h_mm: 84, framed: true, panel_label: lbl.split(" ")[0], title: lbl.slice(4), backdrop: "clean", preserve_physical_scale: true, unified_scale_group: "mechanism_A", camera: { azimuth: -118 + idx * 14, elevation: 24, zoom: 1.0 } });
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
      const frameless = cfgInput.frameless_punchline !== undefined ? Boolean(cfgInput.frameless_punchline) : true;
      this.comicConfig = { rows, cols, col_ratios: ratios, frameless_punchline: frameless };
      this.template_config = this.comicConfig;
      this.nodes = [];
      this._seq = 1;
      const [padX, padY, gapX, gapY] = [6, 10, 5, 6];
      const usableW = this.width_mm - 2 * padX - (cols - 1) * gapX;
      const usableH = this.height_mm - padY - 6 - (rows - 1) * gapY;
      const rSum = ratios.reduce((a, b) => a + b, 0) || cols;
      const panelH = Math.round((usableH / rows) * 10) / 10;
      const tot = rows * cols;
      const beats = [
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
          const [ch, pose, bdrop, line] = beats[idx % beats.length];
          this.nodes.push({ node_id: this._nextId("panel"), kind: "scientific_panel", name: `Comic Beat ${idx + 1}`, scene_kind: idx === 1 ? "plot_2d" : "structure_3d", plot_family: "xrd", x_mm: curX, y_mm: py, w_mm: pw, h_mm: panelH, rotation_deg: 0, z_index: this.nodes.length + 1, visible: true, locked: false, group_id: null, framed: !(frameless && isLast), panel_label: `${idx + 1}.`, title: isLast && frameless ? "" : `Beat ${idx + 1}`, backdrop: bdrop, preserve_physical_scale: true });
          this.nodes.push({ node_id: this._nextId("character"), kind: "character", name: `${ch} (${idx + 1})`, character: ch, pose, expression: isLast ? "eureka" : "neutral", facing: idx % 2 === 0 ? "right" : "left", speech: line, bubble_kind: "line", x_mm: Math.round((curX + pw * 0.14) * 10) / 10, y_mm: Math.round((py + panelH * 0.42) * 10) / 10, w_mm: Math.round(Math.min(34, pw * 0.56) * 10) / 10, h_mm: Math.round((panelH * 0.54) * 10) / 10, rotation_deg: 0, z_index: this.nodes.length + 1, visible: true, locked: false, group_id: null });
          curX = Math.round((curX + pw + gapX) * 10) / 10;
          idx++;
        }
      }
      if (this.nodes.length) this.selectedIds = [this.nodes[0].node_id];
    }

    addNode(spec) {
      this._pushUndo();
      const maxZ = this.nodes.reduce((m, n) => Math.max(m, n.z_index || 0), 0);
      const node = Object.assign({ node_id: spec.node_id || this._nextId(spec.kind || "node"), kind: "annotation", name: "Layer", x_mm: 18, y_mm: 18, w_mm: 56, h_mm: 42, rotation_deg: 0, z_index: maxZ + 1, visible: true, locked: false, group_id: null }, JSON.parse(JSON.stringify(spec)));
      if (node.kind === "raster_import") {
        node.locked_aspect = true;
        const assetId = node.asset_id || node.node_id;
        node.asset_id = assetId;
        if (!this.raster_imports.some((r) => r.asset_id === assetId)) {
          this.raster_imports.push({ asset_id: assetId, name: node.name || "imported.png", mime_type: String(node.data_uri || "").includes("svg") ? "image/svg+xml" : "image/png", width_px: Number(node.natural_w || 320), height_px: Number(node.natural_h || 240), locked_aspect: true, data_uri_or_path: node.data_uri || node.name || "imported.png" });
        }
        this._recordGuiTransform(node.node_id, "raster_import_overlay", "Static external bitmap is not an editable physical scene.");
      }
      this.nodes.push(node);
      this.selectedIds = [node.node_id];
      return node;
    }

    _recordGuiTransform(targetId, op, reason) {
      if (!this.gui_only_transforms.some((g) => g.target_id === targetId && g.operation === op)) {
        this.gui_only_transforms.push({ target_id: targetId, operation: op, reason, params: {} });
      }
    }

    updateNode(nodeId, patch, opts = {}) {
      const n = this.getNode(nodeId);
      if (!n) return null;
      if (opts.recordUndo !== false) this._pushUndo();
      Object.assign(n, patch);
      if (n.kind === "scientific_panel" && patch.preserve_physical_scale === false) {
        n.visual_stretch = true;
        this._recordGuiTransform(n.node_id, "unlock_physical_scale", "Freehand aspect stretch disables physical coordinate aspect parity.");
      } else if (n.kind === "scientific_panel" && patch.preserve_physical_scale === true) {
        n.visual_stretch = false;
        this.gui_only_transforms = this.gui_only_transforms.filter((g) => !(g.target_id === n.node_id && g.operation === "unlock_physical_scale"));
      }
      return n;
    }

    selectNodes(ids, opts = {}) {
      const list = Array.isArray(ids) ? ids : [ids];
      const expanded = new Set((opts.append || opts.additive) ? this.selectedIds : []);
      for (const id of list) {
        const n = this.getNode(id);
        if (!n) continue;
        if (opts.toggle && expanded.has(id)) expanded.delete(id);
        else {
          expanded.add(id);
          if (n.group_id) for (const p of this.nodes) if (p.group_id === n.group_id) expanded.add(p.node_id);
        }
      }
      this.selectedIds = [...expanded];
      return this.selectedIds;
    }

    hitTestNodeMM(xMm, yMm) {
      for (const n of this.getNodes().reverse()) {
        if (n.visible && xMm >= n.x_mm && xMm <= n.x_mm + n.w_mm && yMm >= n.y_mm && yMm <= n.y_mm + n.h_mm) return n;
      }
      return null;
    }

    hitTestResizeHandleMM(xMm, yMm, tolMm = 3.2) {
      if (this.selectedIds.length !== 1) return null;
      const n = this.getNode(this.selectedIds[0]);
      if (!n || n.locked || !n.visible) return null;
      for (const h of getEightHandlesMM(n)) {
        if (Math.hypot(xMm - h.x, yMm - h.y) <= tolMm) return { node_id: n.node_id, handle: h.key };
      }
      return null;
    }

    marqueeSelectMM(rect, opts = {}) {
      const x0 = Number(rect.x1 ?? rect.x_mm ?? 0);
      const y0 = Number(rect.y1 ?? rect.y_mm ?? 0);
      const x1 = Number(rect.x2 ?? (x0 + Number(rect.w_mm || 0)));
      const y1 = Number(rect.y2 ?? (y0 + Number(rect.h_mm || 0)));
      const [left, right, top, bot] = [Math.min(x0, x1), Math.max(x0, x1), Math.min(y0, y1), Math.max(y0, y1)];
      const hits = this.nodes.filter((n) => n.visible && !n.locked && n.x_mm + n.w_mm >= left && n.x_mm <= right && n.y_mm + n.h_mm >= top && n.y_mm <= bot).map((n) => n.node_id);
      return this.selectNodes(hits, opts);
    }

    computeSmartGuides(movingIds, candRect) {
      const mSet = new Set(Array.isArray(movingIds) ? movingIds : []);
      const guides = [];
      let snapDx = 0, snapDy = 0;
      const xT = [this.width_mm * 0.5], yT = [this.height_mm * 0.5];
      for (const n of this.nodes) {
        if (!n.visible || mSet.has(n.node_id)) continue;
        xT.push(n.x_mm, n.x_mm + n.w_mm * 0.5, n.x_mm + n.w_mm);
        yT.push(n.y_mm, n.y_mm + n.h_mm * 0.5, n.y_mm + n.h_mm);
      }
      for (const cx of [candRect.x_mm, candRect.x_mm + candRect.w_mm * 0.5, candRect.x_mm + candRect.w_mm]) {
        const hit = xT.find((t) => Math.abs(t - cx) <= 1.6);
        if (hit !== undefined) { snapDx = hit - cx; guides.push({ axis: "x", pos_mm: hit }); break; }
      }
      for (const cy of [candRect.y_mm, candRect.y_mm + candRect.h_mm * 0.5, candRect.y_mm + candRect.h_mm]) {
        const hit = yT.find((t) => Math.abs(t - cy) <= 1.6);
        if (hit !== undefined) { snapDy = hit - cy; guides.push({ axis: "y", pos_mm: hit }); break; }
      }
      return { guides, snapDx, snapDy };
    }

    moveNodes(ids, dxMm, dyMm, opts = {}) {
      const targets = (ids || this.selectedIds).map((id) => this.getNode(id)).filter((n) => n && !n.locked);
      if (!targets.length) return [];
      if (opts.recordUndo !== false) this._pushUndo();
      for (const n of targets) {
        n.x_mm = Math.round((opts.snap ? this.snapToGrid(n.x_mm + dxMm) : n.x_mm + dxMm) * 100) / 100;
        n.y_mm = Math.round((opts.snap ? this.snapToGrid(n.y_mm + dyMm) : n.y_mm + dyMm) * 100) / 100;
      }
      return targets;
    }

    resizeNode(nodeId, bounds, opts = {}) {
      const n = this.getNode(nodeId);
      if (!n || n.locked) return null;
      if (opts.recordUndo !== false) this._pushUndo();
      let { x_mm, y_mm, w_mm, h_mm } = bounds;
      w_mm = Math.max(10, w_mm); h_mm = Math.max(10, h_mm);
      if ((n.kind === "raster_import" || n.locked_aspect) && n.w_mm > 0 && n.h_mm > 0) {
        const asp = n.w_mm / n.h_mm;
        if (bounds.handle === "n" || bounds.handle === "s") w_mm = h_mm * asp;
        else h_mm = w_mm / asp;
      }
      Object.assign(n, { x_mm: Math.round(x_mm * 100) / 100, y_mm: Math.round(y_mm * 100) / 100, w_mm: Math.round(w_mm * 100) / 100, h_mm: Math.round(h_mm * 100) / 100 });
      return n;
    }

    duplicateNodes(ids) {
      const src = (ids || this.selectedIds).map((id) => this.getNode(id)).filter(Boolean);
      if (!src.length) return [];
      this._pushUndo();
      const maxZ = this.nodes.reduce((m, n) => Math.max(m, n.z_index || 0), 0);
      const created = src.map((n, i) => {
        const copy = Object.assign(JSON.parse(JSON.stringify(n)), {
          node_id: this._nextId(n.kind || "node"), name: `${n.name} (copy)`,
          x_mm: Math.min(this.width_mm - 12, Math.round((n.x_mm + 6) * 100) / 100),
          y_mm: Math.min(this.height_mm - 12, Math.round((n.y_mm + 6) * 100) / 100),
          z_index: maxZ + i + 1, locked: false,
        });
        this.nodes.push(copy);
        return copy.node_id;
      });
      this.selectedIds = created;
      return created;
    }

    deleteNodes(ids) {
      const delSet = new Set(ids || this.selectedIds);
      const rem = this.nodes.filter((n) => delSet.has(n.node_id) && !n.locked);
      if (!rem.length) return 0;
      this._pushUndo();
      const remIds = new Set(rem.map((n) => n.node_id));
      this.nodes = this.nodes.filter((n) => !remIds.has(n.node_id));
      this.selectedIds = this.selectedIds.filter((id) => !remIds.has(id));
      return rem.length;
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
      for (const n of this.nodes) if (gids.has(n.group_id) || list.includes(n)) n.group_id = null;
    }

    setLocked(nodeId, locked) { return this.updateNode(nodeId, { locked: Boolean(locked) }); }
    setVisible(nodeId, visible) { return this.updateNode(nodeId, { visible: Boolean(visible) }); }

    reorderLayer(nodeId, dir) {
      const ord = this.getNodes();
      const idx = ord.findIndex((n) => n.node_id === nodeId);
      if (idx < 0) return;
      this._pushUndo();
      const [it] = ord.splice(idx, 1);
      if (dir === "front") ord.push(it);
      else if (dir === "back") ord.unshift(it);
      else if (dir === "forward") ord.splice(Math.min(ord.length, idx + 1), 0, it);
      else if (dir === "backward") ord.splice(Math.max(0, idx - 1), 0, it);
      ord.forEach((n, i) => { n.z_index = i + 1; });
    }

    alignNodes(ids, mode) {
      const list = (ids || this.selectedIds).map((id) => this.getNode(id)).filter((n) => n && !n.locked);
      if (list.length < 2) return;
      this._pushUndo();
      const [minX, maxR, minY, maxB] = [
        Math.min(...list.map((n) => n.x_mm)), Math.max(...list.map((n) => n.x_mm + n.w_mm)),
        Math.min(...list.map((n) => n.y_mm)), Math.max(...list.map((n) => n.y_mm + n.h_mm)),
      ];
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
      const prop = axis === "horizontal" ? "x_mm" : "y_mm";
      list.sort((a, b) => a[prop] - b[prop]);
      const step = (list[list.length - 1][prop] - list[0][prop]) / (list.length - 1);
      list.forEach((n, i) => { n[prop] = Math.round((list[0][prop] + i * step) * 100) / 100; });
    }

    saveComponentPreset(name, spec) {
      const id = this._nextId("comp_preset");
      this.componentPresets.push({ id, name, spec: JSON.parse(JSON.stringify(spec)) });
      return id;
    }
  }

  function drawPlotMiniCanvas(ctx, rx, ry, rw, rh, spec, t) {
    const mod = getPlots();
    if (mod && typeof mod.renderPlot2DCanvasJS === "function" && spec && spec.rawDataset) {
      try {
        ctx.save(); ctx.beginPath(); ctx.rect(rx, ry, rw, rh); ctx.clip(); ctx.translate(rx, ry);
        mod.renderPlot2DCanvasJS(ctx, spec.rawDataset, { width: rw, height: rh, widthPx: rw, heightPx: rh, preset: t.preset, precise: t.precise, background: t.bg, title: "" });
        ctx.restore();
        return;
      } catch (_) { ctx.restore(); }
    }
    ctx.save();
    ctx.strokeStyle = t.ink; ctx.lineWidth = t.sw.primary;
    ctx.strokeRect(rx + 6, ry + 6, Math.max(12, rw - 12), Math.max(12, rh - 12));
    ctx.restore();
  }

  function drawPlotMiniSVG(rx, ry, rw, rh, spec, t) {
    const mod = getPlots();
    if (mod && typeof mod.exportPlot2DSVGJS === "function" && spec && spec.rawDataset) {
      try {
        const raw = mod.exportPlot2DSVGJS(spec.rawDataset, { width: Math.round(rw), height: Math.round(rh), widthPx: Math.round(rw), heightPx: Math.round(rh), preset: t.preset, precise: t.precise, background: t.bg, title: "", includeFontFace: false });
        const inner = raw.replace(/^[\s\S]*?<svg[^>]*>/i, "").replace(/<\/svg>\s*$/i, "").replace(/@font-face\s*\{[^}]*\}/g, "");
        return `<g transform="translate(${rx.toFixed(1)} ${ry.toFixed(1)})">${inner}</g>`;
      } catch (_) { /* fallback below */ }
    }
    return `<rect x="${(rx + 6).toFixed(1)}" y="${(ry + 6).toFixed(1)}" width="${Math.max(12, rw - 12).toFixed(1)}" height="${Math.max(12, rh - 12).toFixed(1)}" fill="none" stroke="${escXml(t.ink)}" stroke-width="${t.sw.primary.toFixed(2)}"/>`;
  }

  function computeUnifiedScales(nodes, s) {
    const groups = new Map();
    for (const n of nodes) {
      if (n.visible && n.kind === "scientific_panel" && n.scene_kind !== "plot_2d" && n.unified_scale_group) {
        if (!groups.has(n.unified_scale_group)) groups.set(n.unified_scale_group, []);
        groups.get(n.unified_scale_group).push(n);
      }
    }
    const out = new Map();
    if (typeof bridge.computeStructureSubScale !== "function") return out;
    for (const [gid, list] of groups.entries()) {
      let sh = Infinity;
      for (const n of list) {
        const res = bridge.computeStructureSubScale({ width: Math.max(28, n.w_mm * s - 8), height: Math.max(28, n.h_mm * s - 26) }, { camera: n.camera, style: n.style });
        if (res && Number.isFinite(res.autoPxPerA) && res.autoPxPerA > 0) sh = Math.min(sh, res.autoPxPerA);
      }
      if (sh < Infinity) out.set(gid, sh);
    }
    return out;
  }

  function renderFallbackBoardCanvas(ctx, sess, tf, opts = {}) {
    const t = getTheme();
    const rm = getRig();
    const nodes = getSessionNodes(sess);
    const { scale: s, offsetX: bx, offsetY: by } = tf;
    const [bw, bh] = [sess.width_mm * s, sess.height_mm * s];
    ctx.save();
    ctx.fillStyle = t.dark ? "#0F131A" : "#E2E8F0"; ctx.fillRect(0, 0, tf.cssW, tf.cssH);
    ctx.fillStyle = t.bg; ctx.fillRect(bx, by, bw, bh);
    ctx.strokeStyle = t.ink; ctx.lineWidth = t.sw.frame; ctx.strokeRect(bx, by, bw, bh);
    const uMap = computeUnifiedScales(nodes, s);

    for (const n of nodes) {
      if (!n.visible) continue;
      const [rx, ry, rw, rh] = [bx + n.x_mm * s, by + n.y_mm * s, Math.max(8, n.w_mm * s), Math.max(8, n.h_mm * s)];
      if (n.kind === "scientific_panel") {
        if (n.framed !== false) { ctx.fillStyle = t.bg; ctx.fillRect(rx, ry, rw, rh); ctx.strokeStyle = t.ink; ctx.lineWidth = t.sw.frame; ctx.strokeRect(rx, ry, rw, rh); }
        const tp = (n.title || n.panel_label) ? 20 : 6;
        const ir = { x: rx + 4, y: ry + tp, width: Math.max(24, rw - 8), height: Math.max(24, rh - tp - 4) };
        if (n.scene_kind === "plot_2d") drawPlotMiniCanvas(ctx, ir.x, ir.y, ir.width, ir.height, build2DPlotSpecForFamily(n.plot_family || (n.plot_params && n.plot_params.family)), t);
        else if (typeof bridge.renderStructureToSubCanvas === "function") bridge.renderStructureToSubCanvas(ctx, ir, { camera: n.camera, style: n.style, background: t.bg, precise: t.precise, pxPerAngstrom: n.unified_scale_group ? uMap.get(n.unified_scale_group) : undefined });
        ctx.font = "bold 13px 'Patrick Hand', sans-serif"; ctx.fillStyle = t.ink; ctx.textBaseline = "top";
        if (n.panel_label) { ctx.textAlign = "left"; ctx.fillText(String(n.panel_label), rx + 5, ry + 3); }
        if (n.title) { ctx.textAlign = "center"; ctx.fillText(String(n.title), rx + rw * 0.5, ry + 3); }
      } else if (n.kind === "character" && rm) {
        const rig = rm.solveCharacterKinematicsJS(n);
        const sp = n.speech ? { text: n.speech, kind: n.bubble_kind || "line", offset: n.speech_offset || [0.30, 0.18] } : null;
        rm.renderCharacterCanvasJS(ctx, rig, { x: rx + rw * 0.5, y: ry + rh * 0.94, heightPx: Math.max(28, rh * 0.84), rotationDeg: n.rotation_deg || 0, speech: sp }, { preset: t.preset, precise: t.precise, background: t.bg });
      } else if (n.kind === "annotation") {
        const sub = n.subkind || "text";
        if (sub === "scroll_card") {
          ctx.fillStyle = t.parchment; ctx.fillRect(rx, ry, rw, rh);
          ctx.strokeStyle = t.ink; ctx.lineWidth = t.sw.overlay; ctx.strokeRect(rx, ry, rw, rh);
          ctx.fillStyle = t.ink; ctx.font = "bold 13px 'Patrick Hand', sans-serif";
          if (n.title) ctx.fillText(String(n.title), rx + 7, ry + 16);
          ctx.font = "12px 'Patrick Hand', sans-serif";
          String(n.text || "").split(/\n/).slice(0, 5).forEach((ln, i) => ctx.fillText(ln, rx + 7, ry + 32 + i * 15));
        } else if (sub === "icon_prop" && rm) {
          rm.renderIconCanvasJS(ctx, n.icon_name || "flask", { x: rx + rw * 0.5, y: ry + rh * 0.48, sizePx: Math.max(20, Math.min(rw, rh) * 0.72) }, { preset: t.preset, precise: t.precise, background: t.bg });
        } else {
          ctx.font = "13px 'Patrick Hand', sans-serif"; ctx.fillStyle = t.ink; ctx.textAlign = "center";
          ctx.fillText(sub === "equation" ? formatMathDisplay(n.text || "$E=h\\nu$") : String(n.text || n.name || ""), rx + rw * 0.5, ry + rh * 0.55);
        }
      } else if (n.kind === "raster_import") {
        ctx.fillStyle = t.surface; ctx.fillRect(rx, ry, rw, rh);
        const img = getCachedRasterImage(n.data_uri);
        if (img && img.complete && img.naturalWidth > 0 && typeof ctx.drawImage === "function") ctx.drawImage(img, rx + 2, ry + 2, Math.max(4, rw - 4), Math.max(4, rh - 4));
        ctx.strokeStyle = "#D97706"; ctx.strokeRect(rx, ry, rw, rh);
        ctx.fillStyle = t.ink; ctx.font = "10px sans-serif"; ctx.textAlign = "left";
        ctx.fillText("[Imported Raster — Locked Aspect]", rx + 6, ry + 13);
      }
    }
    if (opts.showHandles) {
      const sel = getSessionSelectedIds(sess);
      for (const id of sel) {
        const n = getSessionNode(sess, id);
        if (!n || !n.visible) continue;
        ctx.strokeStyle = n.locked ? "#D97706" : "#2563EB"; ctx.lineWidth = 1.6;
        ctx.strokeRect(bx + n.x_mm * s, by + n.y_mm * s, n.w_mm * s, n.h_mm * s);
        if (sel.length === 1 && !n.locked) {
          for (const h of getEightHandlesMM(n)) {
            ctx.fillStyle = "#FFFFFF"; ctx.fillRect(bx + h.x * s - 4, by + h.y * s - 4, 8, 8);
            ctx.strokeRect(bx + h.x * s - 4, by + h.y * s - 4, 8, 8);
          }
        }
      }
    }
    ctx.restore();
  }

  function exportFallbackBoardSVG(sess) {
    const t = getTheme();
    const rm = getRig();
    const nodes = getSessionNodes(sess);
    const [svgW, svgH] = [Math.max(120, Math.round(sess.width_mm * MM_PX)), Math.max(90, Math.round(sess.height_mm * MM_PX))];
    const uMap = computeUnifiedScales(nodes, MM_PX);
    const els = [
      `<svg xmlns="http://www.w3.org/2000/svg" width="${svgW}" height="${svgH}" viewBox="0 0 ${svgW} ${svgH}" data-template="${escXml(sess.template)}" role="img" aria-label="${escXml(sess.title || "Scientific Board")}">`,
      `<defs><style type="text/css"><![CDATA[\n${getFontCss()}\nsvg { font-family: 'Patrick Hand', 'Comic Neue', sans-serif; }\n]]></style></defs>`,
      `<rect width="${svgW}" height="${svgH}" fill="${escXml(t.bg)}"/>`,
    ];
    nodes.forEach((n, idx) => {
      if (!n.visible) return;
      const [rx, ry, rw, rh] = [n.x_mm * MM_PX, n.y_mm * MM_PX, Math.max(8, n.w_mm * MM_PX), Math.max(8, n.h_mm * MM_PX)];
      if (n.kind === "scientific_panel") {
        els.push(`<g class="xm-board-panel" data-node-id="${escXml(n.node_id)}">`);
        if (n.framed !== false) els.push(`<rect x="${rx.toFixed(1)}" y="${ry.toFixed(1)}" width="${rw.toFixed(1)}" height="${rh.toFixed(1)}" rx="4" ry="4" fill="${escXml(t.bg)}" stroke="${escXml(t.ink)}" stroke-width="${t.sw.frame.toFixed(2)}"/>`);
        const tp = (n.title || n.panel_label) ? 20 : 6;
        const ir = { x: rx + 4, y: ry + tp, width: Math.max(24, rw - 8), height: Math.max(24, rh - tp - 4) };
        if (n.scene_kind === "plot_2d") els.push(drawPlotMiniSVG(ir.x, ir.y, ir.width, ir.height, build2DPlotSpecForFamily(n.plot_family || (n.plot_params && n.plot_params.family)), t));
        else if (typeof bridge.renderStructureToSubSVG === "function") els.push(bridge.renderStructureToSubSVG(ir, { camera: n.camera, style: n.style, background: t.bg, precise: t.precise, pxPerAngstrom: n.unified_scale_group ? uMap.get(n.unified_scale_group) : undefined, idPrefix: `xm-board-s3d-${idx + 1}` }));
        if (n.panel_label) els.push(`<text x="${(rx + 6).toFixed(1)}" y="${(ry + 14).toFixed(1)}" fill="${escXml(t.ink)}" font-size="13" font-weight="bold">${escXml(n.panel_label)}</text>`);
        if (n.title) els.push(`<text x="${(rx + rw * 0.5).toFixed(1)}" y="${(ry + 14).toFixed(1)}" fill="${escXml(t.ink)}" font-size="13" font-weight="bold" text-anchor="middle">${escXml(n.title)}</text>`);
        els.push("</g>");
      } else if (n.kind === "character" && rm) {
        const sp = n.speech ? { text: n.speech, kind: n.bubble_kind || "line", offset: n.speech_offset || [0.30, 0.18] } : null;
        els.push(rm.renderCharacterSVGJS(rm.solveCharacterKinematicsJS(n), { x: rx + rw * 0.5, y: ry + rh * 0.94, heightPx: Math.max(28, rh * 0.84), rotationDeg: n.rotation_deg || 0, speech: sp }, { preset: t.preset, precise: t.precise, background: t.bg }));
      } else if (n.kind === "annotation") {
        if (n.subkind === "icon_prop" && rm) els.push(rm.renderIconSVGJS(n.icon_name || "flask", { x: rx + rw * 0.5, y: ry + rh * 0.48, sizePx: Math.max(20, Math.min(rw, rh) * 0.72) }, { preset: t.preset, precise: t.precise, background: t.bg }));
        else els.push(`<text x="${(rx + rw * 0.5).toFixed(1)}" y="${(ry + rh * 0.55).toFixed(1)}" fill="${escXml(t.ink)}" font-size="13" text-anchor="middle">${escXml(n.subkind === "equation" ? formatMathDisplay(n.text) : (n.text || n.title || n.name))}</text>`);
      } else if (n.kind === "raster_import" && n.data_uri) {
        els.push(`<image href="${escXml(n.data_uri)}" x="${rx.toFixed(1)}" y="${ry.toFixed(1)}" width="${rw.toFixed(1)}" height="${rh.toFixed(1)}" preserveAspectRatio="xMidYMid meet"/>`);
      }
    });
    els.push("</svg>");
    return els.join("\n");
  }

  function buildFallbackComposerPython(sess) {
    const t = getTheme();
    const nodes = getSessionNodes(sess);
    const lines = ['"""Reproducible xkcd-matchem multi-panel figure composition."""', ""];
    for (const g of (sess.gui_only_transforms || [])) lines.push(`# NOTE [GUI-ONLY OPERATION]: ${String(g.target_id || "panel").slice(0, 22)} -> ${String(g.operation || "override").slice(0, 22)}`);
    for (const r of (sess.raster_imports || [])) lines.push(`# NOTE [GUI-ONLY OPERATION]: Raster '${String(r.name || r.asset_id).slice(0, 28)}' (locked_aspect)`);
    if ((sess.gui_only_transforms || []).length || (sess.raster_imports || []).length) lines.push("");
    lines.push("import xkcd_matchem as xm", "");
    const smp = bridge.getCurrentSample() || {};
    const sName = (!smp.is_uploaded && smp.source_sample && !/\.cube$/i.test(smp.source_sample)) ? smp.source_sample : "si_diamond.cif";
    lines.push(Array.isArray(smp.frames) && smp.frames.length > 1 ? `atoms = xm.load_trajectory(${pyStr(sName)})[0]` : `atoms = xm.load(${pyStr(sName)})`, "");
    const sa = [`preset=${pyStr(t.preset)}`];
    if (t.precise) sa.push("precise=True");
    lines.push(`${wrapPy("with ", "xm.xkcd_style", sa)}:`);
    if (sess.template === "comic_strip_3p") {
      const cfg = sess.comicConfig || { cols: 3, col_ratios: [1, 1, 1], frameless_punchline: true };
      const nPan = Math.max(1, nodes.filter((n) => n.kind === "scientific_panel").length || 3);
      const ca = [String(nPan), `ncols=${cfg.cols || 3}`, `col_ratios=(${(cfg.col_ratios || [1, 1, 1]).map((v) => Number(v).toFixed(2)).join(", ")},)`, `preset=${pyStr(t.preset)}`];
      if (cfg.frameless_punchline) ca.push(`frameless_panels=(${nPan - 1},)`);
      lines.push(wrapPy("strip = ", "xm.plot_comic_strip", ca, "    "));
      return lines.join("\n").trimEnd() + "\n";
    }
    lines.push(wrapPy("board = ", "xm.Board", [`width_mm=${Number(sess.width_mm).toFixed(1)}`, `height_mm=${Number(sess.height_mm).toFixed(1)}`, `preset=${pyStr(t.preset)}`], "    "));
    const isPer = Boolean(bridge.getBaseData() && bridge.getBaseData().cell);
    let idx = 0;
    for (const n of nodes) {
      if (!n.visible) continue;
      if (n.kind === "scientific_panel") {
        idx++;
        const cv = `card_${idx}`;
        const ca = [`x_mm=${Number(n.x_mm).toFixed(1)}`, `y_mm=${Number(n.y_mm).toFixed(1)}`, `w_mm=${Number(n.w_mm).toFixed(1)}`, `h_mm=${Number(n.h_mm).toFixed(1)}`];
        const ts = [n.panel_label, n.title].filter(Boolean).join(" ").trim().slice(0, 34);
        if (ts) ca.push(`title=${pyStr(ts)}`);
        lines.push(wrapPy(`${cv} = `, "board.add_card", ca, "    "));
        lines.push(`    xm.${n.scene_kind === "plot_2d" && isPer ? "plot_xrd" : isPer ? "plot_crystal" : "plot_molecule"}(atoms, ax=${cv}.axes)`);
      } else if (n.kind === "annotation" && n.subkind === "scroll_card") {
        idx++;
        const sv = `scroll_${idx}`;
        lines.push(wrapPy(`${sv} = `, "board.add_scroll_card", [`x_mm=${Number(n.x_mm).toFixed(1)}`, `y_mm=${Number(n.y_mm).toFixed(1)}`, `w_mm=${Number(n.w_mm).toFixed(1)}`, `h_mm=${Number(n.h_mm).toFixed(1)}`, `title=${pyStr(String(n.title || "Notes").slice(0, 26))}`], "    "));
        lines.push(`    ${sv}.write_line(0, ${pyStr(String(n.text || "Key scientific note.").split(/\n/)[0].slice(0, 42))})`);
      } else if (n.kind === "character") {
        const cx = Math.max(0.08, Math.min(0.92, (n.x_mm + n.w_mm * 0.5) / Math.max(1, sess.width_mm)));
        const cy = Math.max(0.08, Math.min(0.92, 1.0 - (n.y_mm + n.h_mm * 0.9) / Math.max(1, sess.height_mm)));
        lines.push(wrapPy("", "xm.draw_stick_scientist", ["board.overlay", `(${cx.toFixed(2)}, ${cy.toFixed(2)})`, `character=${pyStr(n.character || "cueball")}`, `pose=${pyStr(n.pose || "stand")}`], "    "));
      }
    }
    return lines.join("\n").trimEnd() + "\n";
  }

  function serializeFallbackComposition(sess) {
    const nodes = getSessionNodes(sess);
    const panels = [], characters = [], annotations = [];
    for (const n of nodes) {
      if (n.kind === "scientific_panel") panels.push(Object.assign({}, n, { label: n.panel_label || "", scene_id: n.scene_id || (n.scene_kind === "plot_2d" ? "scene_plot_2d_active" : "scene_structure_3d") }));
      else if (n.kind === "character") characters.push(Object.assign({}, n));
      else if (n.kind === "annotation") annotations.push(Object.assign({}, n, { node_kind: "annotation", kind: n.subkind === "scroll_card" ? "narration" : (n.bubble_kind || "line") }));
    }
    return {
      template: sess.template || "graphical_abstract", title: sess.title || "Scientific Composition",
      width_mm: Number(sess.width_mm || 160), height_mm: Number(sess.height_mm || 90),
      grid_mm: Number(sess.grid_mm || 5), snap_enabled: Boolean(sess.snap_enabled),
      comic_config: sess.comicConfig ? JSON.parse(JSON.stringify(sess.comicConfig)) : undefined,
      panels, characters, annotations, nodes: JSON.parse(JSON.stringify(nodes)),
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
    if (comp.comic_config) { sess.comicConfig = JSON.parse(JSON.stringify(comp.comic_config)); sess.template_config = sess.comicConfig; }
    if (Array.isArray(comp.nodes) && comp.nodes.length > 0) sess.nodes = JSON.parse(JSON.stringify(comp.nodes));
    sess.selectedIds = sess.nodes.length ? [sess.nodes[0].node_id] : [];
  }
  /* @xm-wave1-fallback-end */

  // -------------------------------------------------------------------------
  // XMComposerEngine Adapter & Workspace 6 WYSIWYG Board Composer
  // -------------------------------------------------------------------------
  function createSession() {
    const ext = getEng();
    if (ext && typeof ext.ComposerSessionJS === "function") {
      try { return new ext.ComposerSessionJS({ template: "graphical_abstract" }); } catch (_) { /* fallback */ }
    }
    return new FallbackComposerSession({ template: "graphical_abstract" });
  }

  let cs = createSession();

  const getSessionNodes = (s = cs) => typeof s.getNodes === "function" ? s.getNodes() : (Array.isArray(s.nodes) ? s.nodes.slice().sort((a, b) => (a.z_index || 0) - (b.z_index || 0)) : []);
  const getSessionNode = (s, id) => typeof s.getNode === "function" ? s.getNode(id) : (getSessionNodes(s).find((n) => n.node_id === id) || null);
  const getSessionSelectedIds = (s = cs) => typeof s.getSelectedIds === "function" ? s.getSelectedIds() : (Array.isArray(s.selectedIds) ? s.selectedIds.slice() : []);

  function applySessionTemplate(tplId, extra = {}) {
    if (typeof cs.applyTemplate === "function") cs.applyTemplate(tplId, extra);
    else if (typeof cs.loadTemplate === "function") cs.loadTemplate(tplId, extra);
  }

  function extractSubArgs(args) {
    let targetCtx = null, rectObj = null;
    const nodeOrOpts = {};
    for (const a of args) {
      if (!a || typeof a !== "object") continue;
      if (!targetCtx && (typeof a.save === "function" || typeof a.fillRect === "function")) targetCtx = a;
      else if (!rectObj && (a.width !== undefined || a.w !== undefined) && a.x_mm === undefined) {
        rectObj = { x: Number(a.x || 0), y: Number(a.y || 0), width: Number(a.width ?? a.w ?? 180), height: Number(a.height ?? a.h ?? 140) };
      } else if (a.ctx && !targetCtx) {
        targetCtx = a.ctx;
        if (a.rect) rectObj = a.rect;
        Object.assign(nodeOrOpts, a.node || {}, a);
      } else Object.assign(nodeOrOpts, a);
    }
    return { targetCtx, rectObj, nodeOrOpts };
  }

  function bridgeStructCanvas(...args) {
    if (typeof bridge.renderStructureToSubCanvas !== "function") return null;
    const { targetCtx, rectObj, nodeOrOpts } = extractSubArgs(args);
    if (!targetCtx) return null;
    if (nodeOrOpts.scene_kind === "structure_2d" && !nodeOrOpts.structure_id && !nodeOrOpts.structure_data) return null;
    return bridge.renderStructureToSubCanvas(targetCtx, rectObj || nodeOrOpts, nodeOrOpts);
  }

  function bridgeStructSVG(...args) {
    if (typeof bridge.renderStructureToSubSVG !== "function") return "";
    const { rectObj, nodeOrOpts } = extractSubArgs(args);
    if (nodeOrOpts.scene_kind === "structure_2d" && !nodeOrOpts.structure_id && !nodeOrOpts.structure_data) return "";
    return bridge.renderStructureToSubSVG(rectObj || nodeOrOpts, nodeOrOpts);
  }

  const ui6 = {
    viewMode: "canvas",
    active: false,
    zoom: 1.0,
    panX: 0,
    panY: 0,
    layersOpen: true,
    activeGuides: [],
    marqueeMM: null,
    lastBoardTransform: null,
  };

  function computeTransform(cssW, cssH, sess = cs) {
    const [wMm, hMm] = [Math.max(20, Number(sess.width_mm || 160)), Math.max(20, Number(sess.height_mm || 90))];
    const base = Math.min(Math.max(40, cssW - 36) / wMm, Math.max(40, cssH - 36) / hMm);
    const scale = base * Math.max(0.4, Math.min(3.0, ui6.zoom));
    const offsetX = (cssW - wMm * scale) * 0.5 + ui6.panX;
    const offsetY = (cssH - hMm * scale) * 0.5 + ui6.panY;
    return {
      cssW, cssH, scale, offsetX, offsetY,
      pxToMm: (px, py) => [(px - offsetX) / scale, (py - offsetY) / scale],
      mmToPx: (mx, my) => [offsetX + mx * scale, offsetY + my * scale],
    };
  }

  function buildEngineOpts(extra = {}) {
    const t = getTheme();
    const proj = wsUI.getState().project;
    const activePlot = wsUI.buildActivePlot2DSpec();
    const datasets = Object.assign(
      { [activePlot.rawDataset.name || "dataset_2d_active"]: activePlot.rawDataset, [`dataset_${activePlot.family}`]: activePlot.rawDataset },
      ...proj.savedPlots.map((p) => ({ [p.datasetId]: p.dataset }))
    );
    const imgCache = {};
    for (const n of getSessionNodes()) {
      if (n.kind === "raster_import" && n.data_uri) {
        const img = getCachedRasterImage(n.data_uri);
        if (img) { imgCache[n.data_uri] = img; if (n.asset_id) imgCache[n.asset_id] = img; }
      }
    }
    return Object.assign({
      preset: t.preset,
      precise: t.precise,
      background: t.bg,
      fontCss: getFontCss(),
      datasets,
      structures: { active_structure: bridge.getBaseData() },
      imageCache: imgCache,
      renderStructurePanelCanvas: bridgeStructCanvas,
      renderStructurePanelSVG: bridgeStructSVG,
    }, extra);
  }

  function paintComposerBoard(ctx, cssW, cssH, showHandles) {
    isPaintingComposer = true;
    try {
      const ext = getEng();
      const tf = computeTransform(cssW, cssH, cs);
      ui6.lastBoardTransform = tf;
      if (ext && typeof ext.renderCompositionCanvasJS === "function") {
        const m = ui6.marqueeMM;
        const mRect = m ? { x_mm: Math.min(m.x0, m.x1), y_mm: Math.min(m.y0, m.y1), w_mm: Math.abs(m.x1 - m.x0), h_mm: Math.abs(m.y1 - m.y0) } : null;
        const res = ext.renderCompositionCanvasJS(ctx, cs, buildEngineOpts({
          width: cssW,
          height: cssH,
          exportClean: !showHandles,
          showInteractiveOverlays: Boolean(showHandles),
          showGrid: Boolean(showHandles && cs.snap_enabled),
          marqueeRectMM: mRect,
        }));
        if (res && typeof res.pxToMM === "function") {
          ui6.lastBoardTransform = {
            cssW, cssH, scale: res.pxPerMM || 1,
            offsetX: (res.boardPx && res.boardPx.x) || 0,
            offsetY: (res.boardPx && res.boardPx.y) || 0,
            pxToMm: res.pxToMM, mmToPx: res.mmToPx,
          };
        }
        return;
      }
      renderFallbackBoardCanvas(ctx, cs, tf, { showHandles: Boolean(showHandles) });
    } finally {
      isPaintingComposer = false;
    }
  }

  function draw6() {
    const stageEl = byId("xm-ws-stage-composer");
    if (stageEl) stageEl.dataset.compView = ui6.viewMode;
    const cv = byId("xm-composer-canvas");
    if (!cv) return;
    if (ui6.viewMode === "canvas") {
      const { ctx, cssW, cssH, backW, backH } = sizeCanvas(cv, 860, 520);
      if (ctx) paintComposerBoard(ctx, cssW, cssH, true);
      cv.dataset.backingSize = `${backW}x${backH}`;
    }
    const ro = byId("xm-composer-readout");
    if (ro) {
      const nodes = getSessionNodes();
      const sel = getSessionSelectedIds();
      const guiN = (cs.gui_only_transforms || []).length;
      ro.textContent = `Board: ${cs.width_mm}×${cs.height_mm} mm (${cs.template}) | ${nodes.length} objects (${sel.length} selected) | Snap: ${cs.snap_enabled ? `${cs.grid_mm} mm` : "OFF"}${guiN ? ` | ${guiN} GUI-only warning(s)` : ""}`;
    }
  }

  function exportActiveBoardSVG() {
    const ext = getEng();
    return (ext && typeof ext.exportCompositionSVGJS === "function")
      ? ext.exportCompositionSVGJS(cs, buildEngineOpts())
      : exportFallbackBoardSVG(cs);
  }

  function buildBaseStructureSeed() {
    return {
      structures: {
        active_structure: {
          schema_version: "1.0",
          pristine_atoms: bridge.getBaseData(),
          operations: [],
          redo_operations: [],
        },
      },
    };
  }

  function buildActiveComposerPython() {
    const ext = getEng();
    if (ext && typeof ext.compositionToPythonJS === "function") {
      const proj = typeof ext.toProjectCompositionJS === "function"
        ? ext.toProjectCompositionJS(cs, buildBaseStructureSeed())
        : cs;
      return ext.compositionToPythonJS(proj, buildEngineOpts());
    }
    return buildFallbackComposerPython(cs);
  }

  function syncWs(markActive = true) {
    if (markActive) ui6.active = true;
    const wsSt = wsUI.getState();
    if (!ui6.active) {
      if (wsSt && wsSt.project && wsSt.project.composition) {
        wsSt.project.composition.character_presets = JSON.parse(JSON.stringify(charState.presets));
      }
      return;
    }
    const ext = getEng();
    if (ext && typeof ext.toProjectCompositionJS === "function") {
      const res = ext.toProjectCompositionJS(cs, buildBaseStructureSeed());
      if (res && res.composition) {
        res.composition.character_presets = JSON.parse(JSON.stringify(charState.presets));
        wsSt.project.composition = res.composition;
        wsSt.project.extraStructures = Object.assign({}, wsSt.project.extraStructures, res.structures || {});
        wsSt.project.extraDatasets = Object.assign({}, res.datasets || {});
        wsSt.project.extraScenes = Array.isArray(res.scenes) ? res.scenes.slice() : [];
        if (Array.isArray(res.raster_imports)) wsSt.project.rasterImports = res.raster_imports;
        if (Array.isArray(res.gui_only_transforms)) wsSt.project.guiOnlyTransforms = res.gui_only_transforms;
      }
    } else {
      wsSt.project.composition = serializeFallbackComposition(cs);
      if (Array.isArray(cs.raster_imports)) {
        for (const r of cs.raster_imports) {
          if (!wsSt.project.rasterImports.some((x) => x.asset_id === r.asset_id)) wsSt.project.rasterImports.push(JSON.parse(JSON.stringify(r)));
        }
      }
      if (Array.isArray(cs.gui_only_transforms)) {
        for (const g of cs.gui_only_transforms) {
          if (!wsSt.project.guiOnlyTransforms.some((x) => x.target_id === g.target_id && x.operation === g.operation)) wsSt.project.guiOnlyTransforms.push(JSON.parse(JSON.stringify(g)));
        }
      }
    }
  }

  function restoreComposerFromProject(proj) {
    if (!proj || !proj.composition) return;
    const c = proj.composition;
    if (Array.isArray(c.character_presets) && c.character_presets.length) {
      charState.presets = JSON.parse(JSON.stringify(c.character_presets));
      renderPresetsBar();
    }
    const hasBoard = Boolean((c.template && c.template !== "single_panel") || (c.nodes && c.nodes.length) || (c.panels && c.panels.length) || (c.characters && c.characters.length) || (c.annotations && c.annotations.length));
    if (!hasBoard) return;
    ui6.active = true;
    const ext = getEng();
    if (ext && typeof ext.fromProjectCompositionJS === "function") {
      const next = ext.fromProjectCompositionJS(proj);
      if (next && typeof next === "object") cs = next;
    } else {
      restoreFallbackComposition(cs, c);
      cs.raster_imports = Array.isArray(proj.raster_imports) ? JSON.parse(JSON.stringify(proj.raster_imports)) : [];
      cs.gui_only_transforms = Array.isArray(proj.gui_only_transforms) ? JSON.parse(JSON.stringify(proj.gui_only_transforms)) : [];
    }
    rf6();
  }

  function addNodeRefresh(spec, msg) {
    const created = cs.addNode(spec);
    syncWs();
    rf6();
    if (msg) announce(msg);
    return created;
  }

  function insert3DStructurePanel() {
    const st = bridge.getState() || {};
    const smp = bridge.getCurrentSample() || {};
    const nP = getSessionNodes().filter((n) => n.kind === "scientific_panel").length;
    return addNodeRefresh({
      kind: "scientific_panel",
      name: `3D: ${smp.name || "Active Structure"}`,
      scene_kind: "structure_3d",
      structure_id: "active_structure",
      structure_data: bridge.getBaseData(),
      style: { mode: st.style || "ball_and_stick", show_cell: st.cellMode !== "off", show_bonds: true },
      camera: { azimuth: st.azimuth, elevation: st.elevation, azim: st.azimuth, elev: st.elevation, roll: st.roll, perspective: st.perspective, zoom: st.zoom },
      x_mm: 12 + (nP * 8) % 60, y_mm: 14 + (nP * 6) % 40, w_mm: 64, h_mm: 62,
      framed: true, panel_label: `(${String.fromCharCode(97 + (nP % 26))})`,
      title: String(smp.name || "3D Structure").split(" (")[0].slice(0, 24),
      backdrop: "clean", preserve_physical_scale: true,
    }, "Inserted live 3D structure panel");
  }

  function insert2DPlotPanel() {
    const fam = wsUI.getState().plot2d.family || "xrd";
    const pSpec = build2DPlotSpecForFamily(fam);
    const nP = getSessionNodes().filter((n) => n.kind === "scientific_panel").length;
    return addNodeRefresh({
      kind: "scientific_panel",
      name: `2D: ${pSpec.title || fam}`,
      scene_kind: "plot_2d",
      plot_family: fam,
      plot_type: pSpec.datasetKind || fam,
      dataset_id: (pSpec.rawDataset && pSpec.rawDataset.name) || `dataset_${fam}`,
      dataset_data: pSpec.rawDataset,
      plot_params: { family: fam },
      x_mm: 18 + (nP * 8) % 60, y_mm: 16 + (nP * 6) % 40, w_mm: 68, h_mm: 62,
      framed: true, panel_label: `(${String.fromCharCode(97 + (nP % 26))})`,
      title: String(pSpec.title || "2D Scientific Plot").slice(0, 24),
      backdrop: "clean", preserve_physical_scale: true,
    }, `Inserted live 2D ${fam} plot panel`);
  }

  function insertCharacterDialogueNode(customSpec) {
    const base = customSpec || buildActiveCharacterSpec();
    return addNodeRefresh(Object.assign({
      kind: "character", name: `Scientist (${base.character || "cueball"})`,
      x_mm: Math.round(cs.width_mm * 0.58), y_mm: Math.round(cs.height_mm * 0.38),
      w_mm: 36, h_mm: 44,
    }, base), `Inserted ${base.character || "scientist"} character`);
  }

  function insertFromWs5() {
    if (charState.previewMode === "icons") {
      addNodeRefresh({ kind: "annotation", subkind: "icon_prop", name: `Icon: ${charState.selectedIcon}`, icon_name: charState.selectedIcon, text: charState.selectedIcon, x_mm: 24, y_mm: 24, w_mm: 28, h_mm: 28 });
      wsUI.setActiveWorkspace("composer");
      announce(`Inserted "${charState.selectedIcon}" icon into Composer`);
      return;
    }
    insertCharacterDialogueNode(buildActiveCharacterSpec());
    wsUI.setActiveWorkspace("composer");
    announce(`Inserted "${charState.spec.character}" into Composer`);
  }

  function importRasterDataUri(filename, dataUri, natW = 320, natH = 240) {
    const asp = natW > 0 && natH > 0 ? natW / natH : (4 / 3);
    const wMm = 48;
    return addNodeRefresh({
      kind: "raster_import", name: filename || "external_figure.png",
      data_uri: dataUri, natural_w: natW, natural_h: natH, locked_aspect: true,
      x_mm: 22, y_mm: 22, w_mm: wMm, h_mm: Math.max(16, Math.round((wMm / asp) * 10) / 10),
    }, `Imported locked-aspect raster "${filename}"`);
  }

  function renderComposerToolbar() {
    const bar = byId("xm-comp-toolbar");
    if (!bar) return;
    bar.innerHTML = "";
    const tools = [
      ["xm-comp-add-3d", "+ 3D Structure Panel", insert3DStructurePanel],
      ["xm-comp-add-2d", "+ 2D Plot Panel", insert2DPlotPanel],
      ["xm-comp-add-char", "+ Character / Dialogue", () => insertCharacterDialogueNode()],
      ["xm-comp-add-eq", "+ Text / Math Equation", () => addNodeRefresh({ kind: "annotation", subkind: "equation", name: "Math Equation", text: "$\\Delta G^\\ddagger = \\Delta H^\\ddagger - T\\Delta S^\\ddagger$", latex: "\\Delta G^\\ddagger = \\Delta H^\\ddagger - T\\Delta S^\\ddagger", x_mm: 20, y_mm: 14, w_mm: 76, h_mm: 18 }, "Inserted math equation")],
      ["xm-comp-add-arrow", "+ Arrow / Callout", () => addNodeRefresh({ kind: "annotation", subkind: "callout", name: "Callout Arrow", text: "Rate-limiting step", label: "Rate-limiting step", x_mm: 30, y_mm: 36, w_mm: 44, h_mm: 16 }, "Inserted callout arrow")],
      ["xm-comp-add-scroll", "+ ScrollCard Note", () => addNodeRefresh({ kind: "annotation", subkind: "scroll_card", name: "ScrollCard Explainer", title: "Key Insight", text: "Auto-wrapped ruled note adapting to light & dark presets.", items: ["Auto-wrapped ruled note adapting to light & dark presets."], x_mm: 18, y_mm: 26, w_mm: 58, h_mm: 42 }, "Inserted ScrollCard note")],
      ["xm-comp-add-icon", "+ Lab Backdrop / Icon", () => addNodeRefresh({ kind: "annotation", subkind: "icon_prop", name: "Scientific Icon", icon_name: "catalyst", backdrop: "lab_bench", backdrop_kind: "lab_bench", text: "Catalyst", x_mm: 28, y_mm: 28, w_mm: 32, h_mm: 32 }, "Inserted lab backdrop & vector icon")],
      ["xm-comp-add-colorbar", "+ Colorbar / Legend", () => addNodeRefresh({ kind: "annotation", subkind: "colorbar", name: "Colorbar Scale", text: "Potential (eV)", label: "Potential (eV)", vmin: -1.0, vmax: 1.0, colormap: "coolwarm", x_mm: 24, y_mm: 62, w_mm: 64, h_mm: 20 }, "Inserted scientific colorbar")],
      ["xm-comp-add-raster", "+ Import PNG/SVG Image", () => byId("xm-comp-raster-input")?.click()],
      ["xm-comp-undo", "Undo", () => { if (cs.undo()) { syncWs(); rf6(); } }],
      ["xm-comp-redo", "Redo", () => { if (cs.redo()) { syncWs(); rf6(); } }],
    ];
    for (const [id, lbl, fn] of tools) bar.appendChild(btn(id, lbl, fn, "xm-btn xm-comp-tool-btn"));
  }

  function setComposerViewMode(mode) {
    ui6.viewMode = mode === "stack" ? "stack" : "canvas";
    const isSt = ui6.viewMode === "stack";
    const [cB, sB, cW, sW] = [byId("xm-comp-mode-canvas"), byId("xm-comp-mode-stack"), byId("xm-composer-wrap"), byId("xm-comp-stack-editor")];
    if (cB) { cB.classList.toggle("active", !isSt); cB.setAttribute("aria-selected", !isSt ? "true" : "false"); }
    if (sB) { sB.classList.toggle("active", isSt); sB.setAttribute("aria-selected", isSt ? "true" : "false"); }
    if (cW) cW.style.display = isSt ? "none" : "flex";
    if (sW) sW.style.display = isSt ? "flex" : "none";
    rf6();
  }

  function buildAnnTextPatch(n, val) {
    const p = { text: val };
    if (n.subkind === "equation") p.latex = val.replace(/^\$+|\$+$/g, "");
    else if (n.subkind === "scroll_card") p.items = String(val).split(/\r?\n/).filter(Boolean);
    else if (n.subkind === "callout" || n.subkind === "arrow" || n.subkind === "colorbar") p.label = val;
    return p;
  }

  function buildSceneSrcPatch(val) {
    if (val === "structure_3d") return { scene_kind: "structure_3d", structure_id: "active_structure", structure_data: bridge.getBaseData() };
    const pSpec = build2DPlotSpecForFamily(val);
    return { scene_kind: "plot_2d", plot_family: val, plot_type: pSpec.datasetKind || val, dataset_id: pSpec.rawDataset.name || `dataset_${val}`, dataset_data: pSpec.rawDataset, plot_params: { family: val } };
  }

  function renderStackEditor() {
    const box = byId("xm-comp-stack-editor");
    if (!box || ui6.viewMode !== "stack") return;
    box.innerHTML = "";
    const nodes = getSessionNodes();
    const sel = new Set(getSessionSelectedIds());
    const L = getCatalogLists();
    const srcItems = [{ v: "structure_3d", t: "Live 3D Structure (WS1)" }, ...wsUI.getPlotFamilies().map((f) => ({ v: f.id, t: `2D: ${f.label}` }))];

    box.appendChild(dom("div", { cls: "xm-ws-sci-note" }, [
      dom("strong", { textContent: "Touch Panel & Card Stack Editor: " }),
      "Edit panel titles, swap live 3D structures & 2D plots, update character dialogue, and reorder cards cleanly on narrow screens.",
    ]));

    nodes.forEach((n, idx) => {
      const cid = `xm-stack-item-${idx}`;
      const hdr = dom("div", { cls: "xm-stack-card-hdr" }, [
        dom("strong", { textContent: `${idx + 1}. ${n.name || n.kind}` }),
        n.kind === "raster_import" ? dom("span", { cls: "xm-raster-badge", txt: "[Imported Raster — Locked Aspect]" }) : null,
        dom("div", { cls: "xm-ed-btn-row" }, [
          btn(`${cid}-up`, "Move Up", () => { cs.reorderLayer(n.node_id, "backward"); syncWs(); rf6(); }, "xm-btn", { "aria-label": `Move ${n.name} up` }),
          btn(`${cid}-down`, "Move Down", () => { cs.reorderLayer(n.node_id, "forward"); syncWs(); rf6(); }, "xm-btn", { "aria-label": `Move ${n.name} down` }),
          btn(`${cid}-del`, "Delete", () => { cs.deleteNodes([n.node_id]); syncWs(); rf6(); }, "xm-btn", { "aria-label": `Delete ${n.name}` }),
        ]),
      ]);
      const fields = [];
      if (n.kind === "scientific_panel") {
        const curSrc = n.scene_kind === "plot_2d" ? (n.plot_family || (n.plot_params && n.plot_params.family) || "xrd") : "structure_3d";
        fields.push(
          inpFld(`${cid}-lbl`, "Panel Label", "text", n.panel_label || "", "onchange", (e) => { cs.updateNode(n.node_id, { panel_label: e.target.value }); draw6(); }),
          inpFld(`${cid}-title`, "Panel Title", "text", n.title || "", "onchange", (e) => { cs.updateNode(n.node_id, { title: e.target.value, name: e.target.value || n.name }); draw6(); }),
          selFld(`${cid}-src`, "Embedded Scene Source", srcItems, curSrc, (e) => { cs.updateNode(n.node_id, buildSceneSrcPatch(e.target.value)); syncWs(); rf6(); })
        );
      } else if (n.kind === "character") {
        fields.push(
          selFld(`${cid}-char`, "Character", L.characters, n.character || "cueball", (e) => { cs.updateNode(n.node_id, { character: e.target.value }); draw6(); }),
          selFld(`${cid}-pose`, "Pose", L.poses, n.pose || "stand", (e) => { cs.updateNode(n.node_id, { pose: e.target.value }); draw6(); }),
          inpFld(`${cid}-speech`, "Dialogue Text", "text", n.speech || "", "onchange", (e) => { cs.updateNode(n.node_id, { speech: e.target.value }); draw6(); })
        );
      } else if (n.kind === "annotation") {
        const curTxt = n.text || n.latex || (Array.isArray(n.items) ? n.items.join("\n") : "") || n.label || "";
        fields.push(inpFld(`${cid}-txt`, "Text / $Equation$", "text", curTxt, "onchange", (e) => { cs.updateNode(n.node_id, buildAnnTextPatch(n, e.target.value)); draw6(); }));
      }
      box.appendChild(dom("div", { cls: `xm-stack-card${sel.has(n.node_id) ? " selected" : ""}`, id: cid }, [hdr, fields.length ? dom("div", { cls: "xm-stack-grid" }, fields) : null]));
    });
  }

  function renderWs6Inspector() {
    const pane = byId("xm-ws-inspector-composer");
    if (!pane) return;
    pane.innerHTML = "";
    const nodes = getSessionNodes();
    const selIds = getSessionSelectedIds();
    const selNode = selIds.length ? getSessionNode(cs, selIds[0]) : null;
    const L = getCatalogLists();
    const srcItems = [{ v: "structure_3d", t: "Live 3D Structure (WS1)" }, ...wsUI.getPlotFamilies().map((f) => ({ v: f.id, t: `2D: ${f.label}` }))];

    const snapChk = dom("input", { id: "xm-comp-snap-grid", type: "checkbox", checked: Boolean(cs.snap_enabled), "aria-label": "Snap objects to millimeter grid", onchange: (e) => { cs.snap_enabled = Boolean(e.target.checked); draw6(); } });
    const setDim = (w, h) => {
      if (typeof cs.setBoardDimensions === "function") cs.setBoardDimensions(w, h);
      else { cs.width_mm = w; cs.height_mm = h; }
      syncWs(); rf6();
    };
    const boardKids = [
      dom("div", { cls: "xm-ed-card-title", txt: "Template & Millimeter Board" }),
      selFld("xm-comp-template", "Starter Template (7)", COMPOSER_TEMPLATES.map((t) => ({ v: t.id, t: t.label })), cs.template || "graphical_abstract", (e) => {
        applySessionTemplate(e.target.value);
        ui6.zoom = 1; ui6.panX = 0; ui6.panY = 0;
        syncWs(); rf6(); announce(`Loaded "${e.target.value}" template`);
      }),
      dom("div", { cls: "xm-proj-grid" }, [
        inpFld("xm-comp-width-mm", "Width (mm)", "number", cs.width_mm || 160, "onchange", (e) => setDim(Math.max(60, Number(e.target.value)), cs.height_mm), { min: "60", max: "1200", step: "5" }),
        inpFld("xm-comp-height-mm", "Height (mm)", "number", cs.height_mm || 90, "onchange", (e) => setDim(cs.width_mm, Math.max(50, Number(e.target.value))), { min: "50", max: "1200", step: "5" }),
        inpFld("xm-comp-grid-mm", "Grid Step (mm)", "number", cs.grid_mm || 5, "onchange", (e) => { cs.grid_mm = Math.max(1, Number(e.target.value)); draw6(); }, { min: "1", max: "25", step: "1" }),
        dom("div", { cls: "xm-ed-field" }, [dom("label", { for: "xm-comp-snap-grid", className: "xm-ed-label", txt: "Snap Grid" }, [snapChk])]),
      ]),
    ];

    if (cs.template === "comic_strip_3p") {
      const cc = cs.template_config || cs.comicConfig || { rows: 1, cols: 3, col_ratios: [1, 1, 1], frameless_punchline: true };
      const rebuildComic = (patch) => {
        const nextCfg = Object.assign({ rows: cc.rows || 1, cols: cc.cols || 3, col_ratios: cc.col_ratios || [1, 1, 1], frameless_punchline: cc.frameless_punchline !== false }, patch);
        if (typeof cs._rebuildComicPanels === "function") cs._rebuildComicPanels(nextCfg, true);
        else applySessionTemplate("comic_strip_3p", nextCfg);
        syncWs(); rf6();
      };
      const flChk = dom("input", { id: "xm-comp-comic-frameless", type: "checkbox", checked: cc.frameless_punchline !== false, "aria-label": "Frameless final punchline panel", onchange: (e) => rebuildComic({ frameless_punchline: Boolean(e.target.checked) }) });
      boardKids.push(
        dom("div", { cls: "xm-proj-grid" }, [
          inpFld("xm-comp-comic-rows", "Comic Rows", "number", cc.rows || 1, "onchange", (e) => rebuildComic({ rows: Math.max(1, Number(e.target.value)) }), { min: "1", max: "4" }),
          inpFld("xm-comp-comic-cols", "Comic Cols", "number", cc.cols || 3, "onchange", (e) => rebuildComic({ cols: Math.max(1, Number(e.target.value)) }), { min: "1", max: "5" }),
        ]),
        inpFld("xm-comp-comic-ratios", "Col Width Ratios", "text", (cc.col_ratios || [1, 1, 1]).join(", "), "onchange", (e) => {
          const parsed = e.target.value.split(/[\s,]+/).map(Number).filter((v) => Number.isFinite(v) && v > 0);
          if (parsed.length) rebuildComic({ col_ratios: parsed });
        }),
        dom("label", { for: "xm-comp-comic-frameless", className: "xm-ed-label" }, [flChk, " Frameless Punchline Panel"])
      );
    }
    pane.appendChild(dom("div", { cls: "xm-ed-card" }, boardKids));

    const alignActs = [
      ["xm-align-left", "Align Left", () => cs.alignNodes(selIds, "left")],
      ["xm-align-center", "Center", () => cs.alignNodes(selIds, "center")],
      ["xm-align-right", "Align Right", () => cs.alignNodes(selIds, "right")],
      ["xm-align-top", "Align Top", () => cs.alignNodes(selIds, "top")],
      ["xm-align-middle", "Middle", () => cs.alignNodes(selIds, "middle")],
      ["xm-align-bottom", "Align Bottom", () => cs.alignNodes(selIds, "bottom")],
      ["xm-dist-h", "Distribute H", () => cs.distributeNodes(selIds, "horizontal")],
      ["xm-dist-v", "Distribute V", () => cs.distributeNodes(selIds, "vertical")],
      ["xm-group-btn", "Group", () => cs.groupNodes(selIds)],
      ["xm-ungroup-btn", "Ungroup", () => cs.ungroupNodes(selIds)],
      ["xm-dup-btn", "Duplicate", () => cs.duplicateNodes(selIds)],
      ["xm-del-btn", "Delete", () => cs.deleteNodes(selIds)],
    ];
    pane.appendChild(dom("div", { cls: "xm-ed-card" }, [
      dom("div", { cls: "xm-ed-card-title", txt: "Align, Distribute & Group" }),
      dom("div", { cls: "xm-align-grid" }, alignActs.map(([id, lbl, fn]) => btn(id, lbl, () => { fn(); syncWs(); rf6(); }))),
    ]));

    const layerRows = nodes.slice().reverse().map((n, idx) => dom("div", { cls: `xm-layer-row${selIds.includes(n.node_id) ? " selected" : ""}` }, [
      btn(`xm-layer-sel-${idx}`, `${n.name || n.kind}${n.group_id ? " [G]" : ""}`, (e) => { cs.selectNodes([n.node_id], { additive: e.shiftKey, append: e.shiftKey, toggle: e.shiftKey }); rf6(); }, "xm-layer-select-btn"),
      n.kind === "raster_import" ? dom("span", { cls: "xm-raster-badge", txt: "[Imported Raster — Locked Aspect]" }) : null,
      dom("div", { cls: "xm-layer-actions" }, [
        btn(`xm-layer-vis-${idx}`, n.visible === false ? "Show" : "Hide", () => { cs.setVisible(n.node_id, n.visible === false); syncWs(); rf6(); }, "xm-btn xm-layer-icon-btn", { "aria-label": `${n.visible === false ? "Show" : "Hide"} ${n.name}` }),
        btn(`xm-layer-lock-${idx}`, n.locked ? "Unlock" : "Lock", () => { cs.setLocked(n.node_id, !n.locked); syncWs(); rf6(); }, "xm-btn xm-layer-icon-btn", { "aria-label": `${n.locked ? "Unlock" : "Lock"} ${n.name}` }),
        btn(`xm-layer-up-${idx}`, "Up", () => { cs.reorderLayer(n.node_id, "forward"); syncWs(); rf6(); }, "xm-btn xm-layer-icon-btn", { "aria-label": `Bring ${n.name} forward` }),
        btn(`xm-layer-down-${idx}`, "Dn", () => { cs.reorderLayer(n.node_id, "backward"); syncWs(); rf6(); }, "xm-btn xm-layer-icon-btn", { "aria-label": `Send ${n.name} backward` }),
      ]),
    ]));
    pane.appendChild(dom("details", { id: "xm-comp-layers-details", className: "xm-comp-details", open: ui6.layersOpen, ontoggle: (e) => { ui6.layersOpen = Boolean(e.target.open); } }, [
      dom("summary", { textContent: `Layers & Objects (${nodes.length})` }),
      dom("div", { cls: "xm-layers-list" }, layerRows),
    ]));

    if (!selNode) return;
    const patchSel = (p, full = false) => {
      cs.updateNode(selNode.node_id, p);
      syncWs();
      if (full) rf6(); else { draw6(); bridge.refreshPythonSnippet(); }
    };

    const insp = [
      dom("div", { cls: "xm-ed-card-title", txt: `Selected: ${selNode.name || selNode.kind}` }),
      inpFld("xm-insp-name", "Layer Name", "text", selNode.name || "", "onchange", (e) => patchSel({ name: e.target.value }, true)),
      dom("div", { cls: "xm-proj-grid" }, [
        inpFld("xm-insp-x", "X (mm)", "number", selNode.x_mm, "onchange", (e) => patchSel({ x_mm: Number(e.target.value) }), { step: "1" }),
        inpFld("xm-insp-y", "Y (mm)", "number", selNode.y_mm, "onchange", (e) => patchSel({ y_mm: Number(e.target.value) }), { step: "1" }),
        inpFld("xm-insp-w", "W (mm)", "number", selNode.w_mm, "onchange", (e) => patchSel({ w_mm: Math.max(8, Number(e.target.value)) }), { min: "8", step: "1" }),
        inpFld("xm-insp-h", "H (mm)", "number", selNode.h_mm, "onchange", (e) => patchSel({ h_mm: Math.max(8, Number(e.target.value)) }), { min: "8", step: "1" }),
      ]),
    ];

    if (selNode.kind === "scientific_panel") {
      const curSrc = selNode.scene_kind === "plot_2d" ? (selNode.plot_family || (selNode.plot_params && selNode.plot_params.family) || "xrd") : "structure_3d";
      const frChk = dom("input", { id: "xm-insp-framed", type: "checkbox", checked: selNode.framed !== false, "aria-label": "Draw framed panel border", onchange: (e) => patchSel({ framed: Boolean(e.target.checked) }) });
      const phChk = dom("input", { id: "xm-insp-phys-scale", type: "checkbox", checked: selNode.preserve_physical_scale !== false, "aria-label": "Preserve physical coordinate scale", onchange: (e) => patchSel({ preserve_physical_scale: Boolean(e.target.checked), visual_stretch: !e.target.checked }, true) });
      insp.push(
        dom("div", { cls: "xm-proj-grid" }, [
          inpFld("xm-insp-panel-label", "Panel Label (a)/(b)", "text", selNode.panel_label || "", "onchange", (e) => patchSel({ panel_label: e.target.value })),
          inpFld("xm-insp-panel-title", "Panel Title", "text", selNode.title || "", "onchange", (e) => patchSel({ title: e.target.value })),
        ]),
        selFld("xm-insp-scene-src", "Embedded Live Scene", srcItems, curSrc, (e) => patchSel(buildSceneSrcPatch(e.target.value), true)),
        selFld("xm-insp-backdrop", "Lab / Scene Backdrop", SCENE_BACKDROPS, selNode.backdrop || "clean", (e) => patchSel({ backdrop: e.target.value })),
        dom("label", { for: "xm-insp-framed", className: "xm-ed-label" }, [frChk, " Framed Panel Border"]),
        dom("label", { for: "xm-insp-phys-scale", className: "xm-ed-label" }, [phChk, " Preserve Physical Coordinate Scale"])
      );
      if (selNode.preserve_physical_scale === false) {
        insp.push(dom("div", { id: "xm-insp-gui-scale-warn", className: "xm-ed-banner warn", txt: "Warning: Physical-scale lock disabled — recorded in gui_only_transforms (# NOTE [GUI-ONLY OPERATION] in Python codegen)." }));
      }
    } else if (selNode.kind === "character") {
      insp.push(
        dom("div", { cls: "xm-proj-grid" }, [
          selFld("xm-insp-char", "Character", L.characters, selNode.character || "cueball", (e) => patchSel({ character: e.target.value })),
          selFld("xm-insp-pose", "Pose", L.poses, selNode.pose || "stand", (e) => patchSel({ pose: e.target.value })),
        ]),
        selFld("xm-insp-bubble", "Callout Kind", BUBBLE_OPTS, selNode.bubble_kind || "line", (e) => patchSel({ bubble_kind: e.target.value })),
        fld("xm-insp-speech", "Dialogue Text", dom("textarea", { id: "xm-insp-speech", className: "xm-proj-textarea", value: selNode.speech || "", oninput: (e) => patchSel({ speech: e.target.value }) }))
      );
    } else if (selNode.kind === "annotation") {
      if (selNode.subkind === "scroll_card") insp.push(inpFld("xm-insp-sc-title", "ScrollCard Header", "text", selNode.title || "", "oninput", (e) => patchSel({ title: e.target.value })));
      if (selNode.subkind === "icon_prop") insp.push(selFld("xm-insp-icon", "Vector Icon (18)", L.icons, selNode.icon_name || "flask", (e) => patchSel({ icon_name: e.target.value })));
      const curTxt = selNode.text || selNode.latex || (Array.isArray(selNode.items) ? selNode.items.join("\n") : "") || selNode.label || "";
      insp.push(fld("xm-insp-text", "Text / $Equation$ Content", dom("textarea", { id: "xm-insp-text", className: "xm-proj-textarea", value: curTxt, oninput: (e) => patchSel(buildAnnTextPatch(selNode, e.target.value)) })));
    } else if (selNode.kind === "raster_import") {
      insp.push(
        dom("div", { cls: "xm-raster-badge", txt: "[Imported Raster — Locked Aspect]" }),
        dom("div", { cls: "xm-ed-banner warn", txt: "External PNG/SVG graphic preserves natural aspect ratio and is recorded in project.raster_imports + gui_only_transforms." })
      );
    }
    pane.appendChild(dom("div", { cls: "xm-ed-card" }, insp));
  }

  function rf6() {
    renderComposerToolbar();
    renderWs6Inspector();
    renderStackEditor();
    draw6();
    bridge.refreshPythonSnippet();
  }

  // Pointer Drag, 8-Handle Resize, Smart Snap, Marquee, Pinch & Keyboard
  (() => {
    const c = byId("xm-composer-canvas");
    if (!c) return;
    let dragMode = null, startMm = [0, 0], lastMm = [0, 0], resizeTarget = null, origRect = null, undoRec = false;
    const ptrs = new Map();
    let pinchD0 = 0, pinchZ0 = 1.0;

    const toMm = (cx, cy) => {
      const r = c.getBoundingClientRect();
      const tf = ui6.lastBoardTransform || computeTransform(r.width || 800, r.height || 500, cs);
      return tf.pxToMm(cx - r.left, cy - r.top);
    };

    c.addEventListener("pointerdown", (e) => {
      c.focus();
      ptrs.set(e.pointerId || 1, [e.clientX, e.clientY]);
      if (ptrs.size === 2) {
        const pts = [...ptrs.values()];
        pinchD0 = Math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]) || 1;
        pinchZ0 = ui6.zoom; dragMode = "pinch"; return;
      }
      const [mx, my] = toMm(e.clientX, e.clientY);
      startMm = [mx, my]; lastMm = [mx, my]; undoRec = false; ui6.activeGuides = [];

      const hHit = typeof cs.hitTestResizeHandleMM === "function" ? cs.hitTestResizeHandleMM(mx, my, 3.5) : null;
      if (hHit) {
        const nodeId = hHit.node_id || hHit.nodeId;
        const n = getSessionNode(cs, nodeId);
        if (n && !n.locked) {
          if (typeof cs.beginTransaction === "function") cs.beginTransaction();
          dragMode = "resize"; resizeTarget = { nodeId, handle: hHit.handle };
          origRect = { x_mm: n.x_mm, y_mm: n.y_mm, w_mm: n.w_mm, h_mm: n.h_mm };
          if (typeof c.setPointerCapture === "function" && e.pointerId !== undefined) c.setPointerCapture(e.pointerId);
          return;
        }
      }

      const hit = typeof cs.hitTestNodeMM === "function" ? cs.hitTestNodeMM(mx, my) : null;
      const hitId = hit ? (hit.node_id || hit) : null;
      if (hitId) {
        const curSel = getSessionSelectedIds();
        if (e.shiftKey) cs.selectNodes([hitId], { additive: true, append: true, toggle: true });
        else if (!curSel.includes(hitId)) cs.selectNodes([hitId]);
        const hn = getSessionNode(cs, hitId);
        dragMode = (hn && !hn.locked) ? "move" : null;
        if (dragMode && typeof cs.beginTransaction === "function") cs.beginTransaction();
        renderWs6Inspector(); draw6();
      } else {
        if (!e.shiftKey) cs.selectNodes([]);
        dragMode = "marquee"; ui6.marqueeMM = { x0: mx, y0: my, x1: mx, y1: my };
        renderWs6Inspector(); draw6();
      }
      if (typeof c.setPointerCapture === "function" && e.pointerId !== undefined) c.setPointerCapture(e.pointerId);
    });

    c.addEventListener("pointermove", (e) => {
      if (ptrs.has(e.pointerId || 1)) ptrs.set(e.pointerId || 1, [e.clientX, e.clientY]);
      if (dragMode === "pinch" && ptrs.size === 2) {
        const pts = [...ptrs.values()];
        ui6.zoom = Math.max(0.5, Math.min(2.5, pinchZ0 * ((Math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]) || 1) / pinchD0)));
        draw6(); return;
      }
      if (!dragMode) return;
      const [mx, my] = toMm(e.clientX, e.clientY);
      if (dragMode === "move") {
        const [dx, dy] = [mx - lastMm[0], my - lastMm[1]];
        if (Math.abs(dx) < 0.05 && Math.abs(dy) < 0.05) return;
        cs.moveNodes(getSessionSelectedIds(), dx, dy, { recordUndo: !undoRec, snap: false, smartGuides: true });
        ui6.activeGuides = cs.active_guides || [];
        undoRec = true; lastMm = [mx, my]; draw6();
      } else if (dragMode === "resize" && resizeTarget && origRect) {
        const [totDx, totDy] = [mx - startMm[0], my - startMm[1]];
        const h = resizeTarget.handle;
        let { x_mm, y_mm, w_mm, h_mm } = origRect;
        if (h.includes("e")) w_mm += totDx;
        if (h.includes("s")) h_mm += totDy;
        if (h.includes("w")) { x_mm += totDx; w_mm -= totDx; }
        if (h.includes("n")) { y_mm += totDy; h_mm -= totDy; }
        cs.resizeNode(resizeTarget.nodeId, { x_mm, y_mm, w_mm: Math.max(10, w_mm), h_mm: Math.max(10, h_mm), handle: h }, { recordUndo: !undoRec });
        undoRec = true; draw6();
      } else if (dragMode === "marquee" && ui6.marqueeMM) {
        ui6.marqueeMM.x1 = mx; ui6.marqueeMM.y1 = my; draw6();
      }
    });

    c.addEventListener("pointerup", (e) => {
      ptrs.delete(e.pointerId || 1);
      if (dragMode === "move" && cs.snap_enabled && !(cs.active_guides || []).length) {
        for (const id of getSessionSelectedIds()) {
          const n = getSessionNode(cs, id);
          if (n && !n.locked && typeof cs.snapToGrid === "function") {
            n.x_mm = cs.snapToGrid(n.x_mm); n.y_mm = cs.snapToGrid(n.y_mm);
          }
        }
      } else if (dragMode === "marquee" && ui6.marqueeMM) {
        const m = ui6.marqueeMM;
        if (Math.hypot(m.x1 - m.x0, m.y1 - m.y0) > 1.5 && typeof cs.marqueeSelectMM === "function") {
          cs.marqueeSelectMM({ x1: m.x0, y1: m.y0, x2: m.x1, y2: m.y1 }, { additive: e.shiftKey, append: e.shiftKey });
        }
      }
      if ((dragMode === "move" || dragMode === "resize") && typeof cs.commitTransaction === "function") {
        cs.commitTransaction();
      }
      const had = Boolean(dragMode);
      dragMode = null; resizeTarget = null; ui6.marqueeMM = null; ui6.activeGuides = [];
      if (had) { syncWs(); rf6(); }
    });

    c.addEventListener("keydown", (e) => {
      const mod = Boolean(e.ctrlKey || e.metaKey);
      const step = e.shiftKey ? 5 : 1;
      const sel = getSessionSelectedIds();
      const nudgeOpts = { snap: false, smartGuides: false };
      if (e.key === "ArrowLeft") { e.preventDefault(); cs.moveNodes(sel, -step, 0, nudgeOpts); syncWs(); rf6(); }
      else if (e.key === "ArrowRight") { e.preventDefault(); cs.moveNodes(sel, step, 0, nudgeOpts); syncWs(); rf6(); }
      else if (e.key === "ArrowUp") { e.preventDefault(); cs.moveNodes(sel, 0, -step, nudgeOpts); syncWs(); rf6(); }
      else if (e.key === "ArrowDown") { e.preventDefault(); cs.moveNodes(sel, 0, step, nudgeOpts); syncWs(); rf6(); }
      else if (e.key === "Delete" || e.key === "Backspace") { e.preventDefault(); cs.deleteNodes(sel); syncWs(); rf6(); }
      else if (mod && (e.key === "d" || e.key === "D")) { e.preventDefault(); cs.duplicateNodes(sel); syncWs(); rf6(); }
      else if (mod && (e.key === "g" || e.key === "G")) { e.preventDefault(); if (e.shiftKey) cs.ungroupNodes(sel); else cs.groupNodes(sel); syncWs(); rf6(); }
      else if (mod && (e.key === "z" || e.key === "Z")) { e.preventDefault(); if (e.shiftKey) cs.redo(); else cs.undo(); syncWs(); rf6(); }
      else if (mod && (e.key === "y" || e.key === "Y")) { e.preventDefault(); cs.redo(); syncWs(); rf6(); }
      else if (e.key === "[" || e.key === "]") {
        e.preventDefault();
        if (typeof cs.cycleSelection === "function") cs.cycleSelection(e.key === "]" ? 1 : -1);
        else {
          const vis = getSessionNodes().filter((n) => n.visible !== false);
          if (!vis.length) return;
          const cur = sel.length ? vis.findIndex((n) => n.node_id === sel[0]) : -1;
          cs.selectNodes([vis[(Math.max(0, cur) + (e.key === "]" ? 1 : vis.length - 1)) % vis.length].node_id]);
        }
        rf6();
      }
    });
  })();

  async function copyCompPy() {
    if (navigator.clipboard) await navigator.clipboard.writeText(buildActiveComposerPython());
    announce("Copied Composer Python script!");
  }

  function dlBoardPng() {
    const off = document.createElement("canvas");
    off.width = Math.min(MAX_PX, Math.max(320, Math.round(cs.width_mm * 4.2) + 36));
    off.height = Math.min(MAX_PX, Math.max(240, Math.round(cs.height_mm * 4.2) + 36));
    const octx = off.getContext("2d");
    if (octx) paintComposerBoard(octx, off.width, off.height, false);
    const a = document.createElement("a");
    a.download = `board_${cs.template || "composition"}.png`;
    a.href = off.toDataURL("image/png");
    a.click();
    announce(`Downloaded clean ${a.download}`);
  }

  function dlBoardSvg() {
    const fname = `board_${cs.template || "composition"}.svg`;
    dlText(fname, exportActiveBoardSVG());
    announce(`Downloaded vector ${fname}`);
  }

  // -------------------------------------------------------------------------
  // Integrated Offline Help, Conventions & Keyboard Shortcut Modal
  // -------------------------------------------------------------------------
  const helpState = { open: false, tab: "workspaces", returnFocusEl: null };

  function renderHelpModal() {
    const modal = byId("xm-help-modal");
    if (!modal) return;
    modal.innerHTML = "";
    if (!helpState.open) { modal.style.display = "none"; modal.setAttribute("aria-hidden", "true"); return; }
    modal.style.display = "flex"; modal.setAttribute("aria-hidden", "false");

    const body = dom("div", { cls: "xm-help-body", id: "xm-help-body" });
    if (helpState.tab === "workspaces") {
      for (const [t, d] of [
        ["1. 3D Structure & Defects", "Interactive 3D orbital, crystal & molecule viewport with 230 ITA space groups, 118-element Periodic Table doping, (hkl) slabs, point/planar defects, LLL MIC validation, Split Diff, and 1-click Live Powder XRD."],
        ["2. 2D Plots & Spectra", "Six-Pillar 2D Canvas & standalone SVG plotter across 10 domain families (XRD, IR/Raman/UV-Vis, 1H NMR, Shirley XPS, Bands/DOS, COHP/Phonons, Electrochemistry, Thermo/Defects, NEB, MLIP Parity)."],
        ["3. Trajectories & Animations", "Synchronized 2D ΔE(t) / RMSD(t) / d(t) sparkline scrubber driving live 3D frame seeking, Ping-Pong bounce, and 360° turntable orbit."],
        ["4. Project (.xkcdmc.json)", "Self-contained v1.0 project archive preserving M3 edit history, pinned 2D datasets, multi-panel compositions, reproducibility warnings, and Python codegen."],
        ["5. Character & Props", "17 scientific character roles, 29 poses, 7-joint FK sliders, 10 emotes, 21 props, 18 vector scientific icons, reusable presets, and Insert into Composer."],
        ["6. Figure & Comic Composer", "Millimeter WYSIWYG figure, 16:9 slide, poster, variable-ratio/frameless comic strip, and unified-Å mechanism storyboard editor with mobile Panel & Card Stack Editor."],
      ]) body.appendChild(dom("div", { cls: "xm-ws-sci-note" }, [dom("strong", { textContent: `${t}: ` }), d]));
    } else if (helpState.tab === "science") {
      for (const [t, d] of [
        ["Sketch vs. Precise Mode", "Toggle 'Precise' in Appearance to disable sketch wiggle (sketch=(0, 0, 0)) for exact quantitative peak, band-edge, and phase-boundary inspection while retaining 4-tier StrokeHierarchy and Okabe-Ito palettes."],
        ["Geometric Validation != DFT Thermodynamic Stability", "Live LLL minimum-image validateStructureJS checks covalent clashes, < 8.0 Å periodic defect self-image separation, and partial occupancies only. It never implies DFT electronic convergence, phonon dynamical stability, or convex-hull stability. Structural relaxation is never run implicitly; use opt-in xm.relax_structure(atoms, calculator=...) in Python."],
        ["Physical Coordinate Integrity & GUI-Only Warnings", "Mechanism storyboards unify px/Å across Reactant, TS, and Product panels. Unlocking physical scale or importing flattened PNG/SVG rasters records gui_only_transforms / raster_imports and emits # NOTE [GUI-ONLY OPERATION] comments in Python."],
        ["Commercial-Safe Font Licensing (Patrick Hand)", "All Studio defaults, presets, and standalone SVG embeds ship with Patrick Hand (SIL Open Font License 1.1) and Comic Neue (SIL OFL 1.1). Non-commercial CC BY-NC 3.0 fonts are strictly opt-in in Python and hard-blocked when XM_COMMERCIAL_SAFE=1."],
      ]) body.appendChild(dom("div", { cls: "xm-ed-card" }, [dom("div", { cls: "xm-ed-card-title", txt: t }), dom("div", { textContent: d })]));
    } else {
      const rows = [
        ["?", "Open / close Studio Help & Shortcuts dialog"],
        ["Escape", "Close open modal, mobile bottom sheet, or popover & restore focus"],
        ["ArrowLeft / ArrowRight (Tabs)", "Roving keyboard switch across Workspaces 1–6"],
        ["Arrows / +/- / R (3D Canvas)", "Orbit 3D camera, zoom in/out, reset viewpoint"],
        ["[ / ] (3D Edit or Composer)", "Cycle canonical atom sites (WS1) or board objects (WS6)"],
        ["F / R (Character Canvas)", "Flip character facing / Reset 7-joint FK pose"],
        ["Arrow / Shift+Arrow (Composer)", "Nudge selected object(s) by 1 mm / 5 mm"],
        ["Delete / Backspace (Composer)", "Delete selected unlocked object(s)"],
        ["Ctrl/Cmd + D (Composer)", "Duplicate selected object(s)"],
        ["Ctrl/Cmd + G / Shift+G", "Group / Ungroup selected objects"],
        ["Ctrl/Cmd + Z / Shift+Z", "Undo / Redo composition command"],
      ];
      body.appendChild(dom("div", { cls: "xm-proj-table-wrap" }, [
        dom("table", { cls: "xm-proj-table", id: "xm-help-shortcuts-table" }, [
          dom("thead", null, [dom("tr", null, [dom("th", { scope: "col", txt: "Shortcut" }), dom("th", { scope: "col", txt: "Action" })])]),
          dom("tbody", null, rows.map(([k, d]) => dom("tr", null, [dom("td", null, [dom("span", { cls: "xm-help-kbd", txt: k })]), dom("td", { textContent: d })]))),
        ]),
      ]));
    }

    const tabs = [
      ["workspaces", "1. Six Workspaces Guide"],
      ["science", "2. Scientific Conventions & Fonts"],
      ["shortcuts", "3. Keyboard Shortcuts"],
    ];
    modal.onclick = () => setHelpOpen(false);
    modal.appendChild(dom("div", { cls: "xm-help-dialog", id: "xm-help-dialog", onclick: (e) => e.stopPropagation() }, [
      dom("div", { cls: "xm-help-hdr" }, [
        dom("h2", { cls: "xm-help-title", id: "xm-help-title", txt: "xkcd-matchem Offline Studio Guide & Shortcuts" }),
        btn("xm-help-close", "Close (Esc)", () => setHelpOpen(false), "xm-btn", { "aria-label": "Close Studio help dialog" }),
      ]),
      dom("div", { cls: "xm-help-tabs", role: "tablist", "aria-label": "Help Sections" }, tabs.map(([tid, lbl]) => btn(
        `xm-help-tab-${tid}`, lbl, () => { helpState.tab = tid; renderHelpModal(); byId(`xm-help-tab-${tid}`)?.focus(); },
        `xm-btn xm-help-tab${helpState.tab === tid ? " active" : ""}`,
        { role: "tab", "aria-selected": helpState.tab === tid ? "true" : "false" }
      ))),
      body,
    ]));
  }

  function setHelpOpen(nextOpen) {
    const tBtn = byId("xm-help-toggle");
    const was = helpState.open;
    helpState.open = Boolean(nextOpen);
    if (tBtn) tBtn.setAttribute("aria-expanded", helpState.open ? "true" : "false");
    if (helpState.open && !was) helpState.returnFocusEl = document.activeElement || tBtn;
    renderHelpModal();
    if (helpState.open) byId("xm-help-close")?.focus();
    else if (was) {
      const target = helpState.returnFocusEl || tBtn;
      if (target && typeof target.focus === "function") target.focus();
    }
  }

  // -------------------------------------------------------------------------
  // Wiring: Workspace Hooks, Snippet Provider, Action Buttons & Modals
  // -------------------------------------------------------------------------
  const prevProv = typeof bridge.getPythonSnippetProvider === "function" ? bridge.getPythonSnippetProvider() : null;
  bridge.setPythonSnippetProvider((ctxObj) => {
    const ws = wsUI.getActiveWorkspace();
    if (ws === "character") return buildCharacterPythonSnippet();
    if (ws === "composer") return buildActiveComposerPython();
    return typeof prevProv === "function" ? prevProv(ctxObj) : null;
  });

  if (typeof wsUI.registerWorkspaceHooks === "function") {
    wsUI.registerWorkspaceHooks({
      onActivate(wsId) {
        if (wsId === "character") rf5();
        else if (wsId === "composer") { ui6.active = true; syncWs(true); rf6(); }
      },
      onBeforeBuildProject() { syncWs(false); },
      onProjectOpened(proj) { restoreComposerFromProject(proj); },
      onContextUpdate() {
        const cur = wsUI.getActiveWorkspace();
        if (cur === "character") renderCharCanvas();
        else if (cur === "composer") draw6();
      },
    });
  }

  for (const [id, fn] of [
    ["xm-comp-mode-canvas", () => setComposerViewMode("canvas")],
    ["xm-comp-mode-stack", () => setComposerViewMode("stack")],
    ["xm-char-act-insert", insertFromWs5],
    ["xm-char-act-copy-py", copyCharPy],
    ["xm-char-act-dl-png", dlCharPng],
    ["xm-char-act-dl-svg", dlCharSvg],
    ["xm-comp-act-copy-py", copyCompPy],
    ["xm-comp-act-dl-png", dlBoardPng],
    ["xm-comp-act-dl-svg", dlBoardSvg],
    ["xm-comp-act-save-proj", () => { syncWs(); if (typeof wsUI.saveProjectDownload === "function") wsUI.saveProjectDownload(); }],
    ["xm-help-toggle", () => setHelpOpen(!helpState.open)],
  ]) byId(id)?.addEventListener("click", fn);

  byId("xm-comp-raster-input")?.addEventListener("change", (e) => {
    const file = e.target.files && e.target.files[0];
    if (!file || typeof FileReader === "undefined") return;
    const rd = new FileReader();
    rd.onload = () => {
      const uri = String(rd.result || "");
      if (typeof Image !== "undefined") {
        const im = new Image();
        im.onload = () => importRasterDataUri(file.name, uri, im.naturalWidth || 320, im.naturalHeight || 240);
        im.onerror = () => importRasterDataUri(file.name, uri, 320, 240);
        im.src = uri;
      } else importRasterDataUri(file.name, uri, 320, 240);
    };
    rd.readAsDataURL(file);
  });

  W.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && helpState.open) {
      e.preventDefault(); e.stopImmediatePropagation(); setHelpOpen(false); return;
    }
    const tag = (e.target && e.target.tagName) ? e.target.tagName.toLowerCase() : "";
    if (tag === "input" || tag === "select" || tag === "textarea") return;
    if (e.key === "?" && !e.ctrlKey && !e.metaKey) { e.preventDefault(); setHelpOpen(!helpState.open); }
  }, true);

  syncWs(false);

  const charAPI = {
    getState: () => charState,
    getCatalogLists,
    buildActiveCharacterSpec,
    buildCharacterPythonSnippet,
    exportActiveCharacterSVG,
    applyCharacterPreset,
    saveCurrentCharacterPreset,
    insertIntoComposer: insertFromWs5,
    refreshWorkspace5: rf5,
  };
  const compAPI = {
    getState: () => ui6,
    getSession: () => cs,
    setSession: (s) => { cs = s; rf6(); },
    getTemplates: () => COMPOSER_TEMPLATES.slice(),
    applyTemplate: (id, o) => { applySessionTemplate(id, o); syncWs(); rf6(); },
    setViewMode: setComposerViewMode,
    insert3DStructurePanel,
    insert2DPlotPanel,
    insertCharacterDialogueNode,
    importRasterDataUri,
    exportActiveBoardSVG,
    buildActiveComposerPython,
    syncComposerToWorkspaceState: syncWs,
    restoreComposerFromProject,
    refreshWorkspace6: rf6,
    setHelpOpen,
    isHelpOpen: () => helpState.open,
  };
  W.XMStudioCharacterUI = charAPI; G.XMStudioCharacterUI = charAPI;
  W.XMStudioComposerUI = compAPI; G.XMStudioComposerUI = compAPI;
})();

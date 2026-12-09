/* ==========================================================================
   xkcd-matchem Documentation Runtime (100% Offline, Zero External CDNs)
   - Offline TeX-to-semantic-HTML math renderer for Sphinx math nodes
   - Locally scrollable table wrappers for narrow mobile viewports (320px+)
   - Live pydata-sphinx-theme data-theme sync to embedded Studio iframes
   ========================================================================== */
(function () {
  "use strict";

  var GREEK_LOWER = {
    alpha: "\u03b1",
    beta: "\u03b2",
    gamma: "\u03b3",
    delta: "\u03b4",
    epsilon: "\u03b5",
    varepsilon: "\u03b5",
    zeta: "\u03b6",
    eta: "\u03b7",
    theta: "\u03b8",
    vartheta: "\u03d1",
    iota: "\u03b9",
    kappa: "\u03ba",
    lambda: "\u03bb",
    mu: "\u03bc",
    nu: "\u03bd",
    xi: "\u03be",
    pi: "\u03c0",
    rho: "\u03c1",
    sigma: "\u03c3",
    tau: "\u03c4",
    upsilon: "\u03c5",
    phi: "\u03d5",
    varphi: "\u03c6",
    chi: "\u03c7",
    psi: "\u03c8",
    omega: "\u03c9"
  };

  var GREEK_UPPER = {
    Gamma: "\u0393",
    Delta: "\u0394",
    Theta: "\u0398",
    Lambda: "\u039b",
    Xi: "\u039e",
    Pi: "\u03a0",
    Sigma: "\u03a3",
    Upsilon: "\u03a5",
    Phi: "\u03a6",
    Psi: "\u03a8",
    Omega: "\u03a9"
  };

  var REL_OPS = {
    times: "\u00d7",
    cdot: "\u00b7",
    pm: "\u00b1",
    mp: "\u2213",
    le: "\u2264",
    leq: "\u2264",
    ge: "\u2265",
    geq: "\u2265",
    ll: "\u226a",
    gg: "\u226b",
    lesssim: "\u2272",
    gtrsim: "\u2273",
    neq: "\u2260",
    ne: "\u2260",
    approx: "\u2248",
    equiv: "\u2261",
    sim: "\u223c",
    mid: "\u2223",
    setminus: "\u2216",
    subset: "\u2282",
    subseteq: "\u2286",
    supset: "\u2283",
    supseteq: "\u2287",
    to: "\u2192",
    rightarrow: "\u2192",
    longrightarrow: "\u27f6",
    leftarrow: "\u2190",
    leftrightarrow: "\u2194",
    leftrightarrows: "\u21c4",
    rightleftharpoons: "\u21cc",
    Rightarrow: "\u21d2",
    mapsto: "\u21a6",
    propto: "\u221d",
    in: "\u2208",
    notin: "\u2209"
  };

  var MISC_SYMS = {
    sum: "\u2211",
    prod: "\u220f",
    int: "\u222b",
    oint: "\u222e",
    partial: "\u2202",
    nabla: "\u2207",
    infty: "\u221e",
    forall: "\u2200",
    exists: "\u2203",
    ddagger: "\u2021",
    dagger: "\u2020",
    dots: "\u2026",
    ldots: "\u2026",
    cdots: "\u22ef",
    uparrow: "\u2191",
    downarrow: "\u2193",
    Vert: "\u2016",
    vert: "|",
    emptyset: "\u2205",
    varnothing: "\u2205",
    top: "\u22a4",
    perp: "\u22a5",
    langle: "\u27e8",
    rangle: "\u27e9",
    AA: "\u00c5",
    circ: "\u2218",
    degree: "\u00b0",
    hbar: "\u210f",
    ell: "\u2113"
  };

  var BLACKBOARD_MAP = {
    C: "\u2102",
    H: "\u210d",
    N: "\u2115",
    P: "\u2119",
    Q: "\u211a",
    R: "\u211d",
    Z: "\u2124"
  };

  var CALLIGRAPHIC_MAP = {
    E: "\u2130",
    F: "\u2131",
    H: "\u210b",
    L: "\u2112",
    M: "\u2133",
    S: "\ud835\udcae"
  };

  var ACCENT_MARKS = {
    hat: "\u0302",
    widehat: "\u0302",
    bar: "\u0304",
    overline: "\u0304",
    tilde: "\u0303",
    widetilde: "\u0303",
    vec: "\u20d7",
    dot: "\u0307",
    ddot: "\u0308"
  };

  var NAMED_OPS = {
    min: true,
    max: true,
    log: true,
    ln: true,
    sin: true,
    cos: true,
    tan: true,
    exp: true,
    lim: true,
    det: true,
    arg: true,
    cos2: true
  };

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function skipSpaces(src, idx) {
    while (idx < src.length && /\s/.test(src.charAt(idx))) {
      idx += 1;
    }
    return idx;
  }

  function readBracedLiteral(src, idx) {
    idx = skipSpaces(src, idx);
    if (src.charAt(idx) !== "{") {
      var ch = idx < src.length ? src.charAt(idx) : "";
      return { text: ch, next: idx + (ch ? 1 : 0) };
    }
    idx += 1;
    var depth = 1;
    var out = "";
    while (idx < src.length && depth > 0) {
      var c = src.charAt(idx);
      if (c === "\\" && idx + 1 < src.length) {
        var nxt = src.charAt(idx + 1);
        if (
          nxt === "{" ||
          nxt === "}" ||
          nxt === "%" ||
          nxt === "_" ||
          nxt === "&" ||
          nxt === " "
        ) {
          out += nxt;
          idx += 2;
          continue;
        }
        if (/[A-Za-z]/.test(nxt)) {
          var mEnd = idx + 1;
          while (mEnd < src.length && /[A-Za-z]/.test(src.charAt(mEnd))) {
            mEnd += 1;
          }
          var mName = src.slice(idx + 1, mEnd);
          if (mName === "AA") {
            out += "\u00c5";
            idx = mEnd;
            continue;
          }
          if (Object.prototype.hasOwnProperty.call(MISC_SYMS, mName)) {
            out += MISC_SYMS[mName];
            idx = mEnd;
            continue;
          }
          if (Object.prototype.hasOwnProperty.call(GREEK_LOWER, mName)) {
            out += GREEK_LOWER[mName];
            idx = mEnd;
            continue;
          }
          if (Object.prototype.hasOwnProperty.call(GREEK_UPPER, mName)) {
            out += GREEK_UPPER[mName];
            idx = mEnd;
            continue;
          }
        }
        if (nxt === ",") {
          out += "\u2009";
          idx += 2;
          continue;
        }
        if (nxt === ";") {
          out += "\u2004";
          idx += 2;
          continue;
        }
      }
      if (c === "{") {
        depth += 1;
        out += c;
      } else if (c === "}") {
        depth -= 1;
        if (depth > 0) {
          out += c;
        }
      } else {
        out += c;
      }
      idx += 1;
    }
    return { text: out, next: idx };
  }

  function readDelimiter(src, idx) {
    idx = skipSpaces(src, idx);
    if (idx >= src.length) {
      return { html: "", next: idx };
    }
    if (src.charAt(idx) === "\\") {
      var j = idx + 1;
      if (j < src.length && !/[A-Za-z]/.test(src.charAt(j))) {
        var esc = src.charAt(j);
        var dSym = esc === "|" ? "\u2016" : esc;
        return {
          html: '<span class="xm-m-delim">' + escapeHtml(dSym) + "</span>",
          next: j + 1
        };
      }
      while (j < src.length && /[A-Za-z]/.test(src.charAt(j))) {
        j += 1;
      }
      var cmd = src.slice(idx + 1, j);
      var sym = MISC_SYMS[cmd] || cmd;
      return {
        html: '<span class="xm-m-delim">' + escapeHtml(sym) + "</span>",
        next: j
      };
    }
    var ch = src.charAt(idx);
    if (ch === ".") {
      return { html: "", next: idx + 1 };
    }
    return {
      html: '<span class="xm-m-delim">' + escapeHtml(ch) + "</span>",
      next: idx + 1
    };
  }

  function readGroupOrAtom(src, idx, mode) {
    idx = skipSpaces(src, idx);
    if (idx >= src.length) {
      return { html: "", next: idx };
    }
    if (src.charAt(idx) === "{") {
      var inner = parseSequence(src, idx + 1, true, mode);
      return { html: inner.html, next: inner.next };
    }
    return readBaseAtom(src, idx, mode);
  }

  function readBaseAtom(src, idx, mode) {
    if (idx >= src.length) {
      return { html: "", next: idx };
    }
    var ch = src.charAt(idx);

    if (ch === "{") {
      var grp = parseSequence(src, idx + 1, true, mode);
      return { html: grp.html, next: grp.next };
    }

    if (ch === "\\") {
      var j = idx + 1;
      if (j >= src.length) {
        return { html: "", next: j };
      }
      var first = src.charAt(j);
      if (!/[A-Za-z]/.test(first)) {
        var spaceHtml = "";
        if (first === ",") {
          spaceHtml = "&#8201;";
        } else if (first === ";") {
          spaceHtml = "&#8196;";
        } else if (first === " ") {
          spaceHtml = "&nbsp;";
        } else if (first === "!") {
          spaceHtml = "";
        } else if (first === "\\") {
          spaceHtml = "<br />";
        } else if (first === "|") {
          spaceHtml = '<span class="xm-m-delim">\u2016</span>';
        } else {
          spaceHtml = '<span class="xm-m-punc">' + escapeHtml(first) + "</span>";
        }
        return { html: spaceHtml, next: j + 1 };
      }

      while (j < src.length && /[A-Za-z]/.test(src.charAt(j))) {
        j += 1;
      }
      var cmd = src.slice(idx + 1, j);

      if (
        cmd === "left" ||
        cmd === "right" ||
        cmd === "middle" ||
        cmd === "bigl" ||
        cmd === "bigr" ||
        cmd === "Bigl" ||
        cmd === "Bigr"
      ) {
        return readDelimiter(src, j);
      }
      if (cmd === "quad") {
        return { html: "&emsp;", next: j };
      }
      if (cmd === "qquad") {
        return { html: "&emsp;&emsp;", next: j };
      }
      if (cmd === "sqrt") {
        var sqPos = skipSpaces(src, j);
        var rootIdxHtml = "";
        if (src.charAt(sqPos) === "[") {
          var rb = src.indexOf("]", sqPos + 1);
          if (rb > sqPos) {
            rootIdxHtml =
              '<sup class="xm-m-sup">' +
              parseSequence(src.slice(sqPos + 1, rb), 0, false, "math").html +
              "</sup>";
            sqPos = rb + 1;
          }
        }
        var rad = readGroupOrAtom(src, sqPos, "math");
        return {
          html:
            '<span class="xm-m-sqrt">' +
            rootIdxHtml +
            '&radic;<span class="xm-m-radicand">' +
            rad.html +
            "</span></span>",
          next: rad.next
        };
      }
      if (cmd === "mathbb") {
        var bbLit = readBracedLiteral(src, j);
        var bbOut = "";
        for (var bi = 0; bi < bbLit.text.length; bi += 1) {
          var bc = bbLit.text.charAt(bi);
          bbOut += BLACKBOARD_MAP[bc] || escapeHtml(bc);
        }
        return {
          html: '<span class="xm-m-rm">' + bbOut + "</span>",
          next: bbLit.next
        };
      }
      if (cmd === "mathcal") {
        var calLit = readBracedLiteral(src, j);
        var calOut = "";
        var allMapped = true;
        for (var ci = 0; ci < calLit.text.length; ci += 1) {
          var cc = calLit.text.charAt(ci);
          if (CALLIGRAPHIC_MAP[cc]) {
            calOut += CALLIGRAPHIC_MAP[cc];
          } else {
            allMapped = false;
            calOut += escapeHtml(cc);
          }
        }
        return {
          html:
            '<span class="' +
            (allMapped ? "xm-m-rm" : "xm-m-cal") +
            '">' +
            calOut +
            "</span>",
          next: calLit.next
        };
      }
      if (Object.prototype.hasOwnProperty.call(ACCENT_MARKS, cmd)) {
        var accArg = readGroupOrAtom(src, j, mode);
        var mark = ACCENT_MARKS[cmd];
        var accented = accArg.html.replace(
          /([^>])((?:<\/[^>]+>)+)$/,
          "$1" + mark + "$2"
        );
        if (accented === accArg.html) {
          accented = accArg.html + mark;
        }
        return { html: accented, next: accArg.next };
      }
      if (cmd === "xrightarrow") {
        var xaPos = skipSpaces(src, j);
        if (src.charAt(xaPos) === "[") {
          var xrb = src.indexOf("]", xaPos + 1);
          if (xrb > xaPos) {
            xaPos = xrb + 1;
          }
        }
        var xaTop = readGroupOrAtom(src, xaPos, "math");
        return {
          html:
            '<span class="xm-m-xarrow"><span class="xm-m-xarrow-top">' +
            xaTop.html +
            '</span><span class="xm-m-xarrow-line">&longrightarrow;</span></span>',
          next: xaTop.next
        };
      }
      if (cmd === "pmod") {
        var modArg = readGroupOrAtom(src, j, "math");
        return {
          html:
            '<span class="xm-m-rm">&nbsp;(mod&nbsp;' +
            modArg.html +
            ")</span>",
          next: modArg.next
        };
      }
      if (cmd === "frac" || cmd === "tfrac" || cmd === "dfrac") {
        var num = readGroupOrAtom(src, j, "math");
        var den = readGroupOrAtom(src, num.next, "math");
        return {
          html:
            '<span class="xm-m-frac"><span class="xm-m-num">' +
            num.html +
            '</span><span class="xm-m-den">' +
            den.html +
            "</span></span>",
          next: den.next
        };
      }
      if (cmd === "text" || cmd === "mbox") {
        var lit = readBracedLiteral(src, j);
        return {
          html: '<span class="xm-m-text">' + escapeHtml(lit.text) + "</span>",
          next: lit.next
        };
      }
      if (cmd === "mathrm" || cmd === "operatorname") {
        var rm = readGroupOrAtom(src, j, "upright");
        return {
          html: '<span class="xm-m-rm">' + rm.html + "</span>",
          next: rm.next
        };
      }
      if (cmd === "mathbf" || cmd === "boldsymbol") {
        var bf = readGroupOrAtom(src, j, "bold");
        return {
          html: '<strong class="xm-m-bf">' + bf.html + "</strong>",
          next: bf.next
        };
      }
      if (cmd === "begin" || cmd === "end") {
        var env = readBracedLiteral(src, j);
        return { html: "", next: env.next };
      }
      if (NAMED_OPS[cmd]) {
        return {
          html: '<span class="xm-m-op">' + escapeHtml(cmd) + "</span>",
          next: j
        };
      }
      if (Object.prototype.hasOwnProperty.call(GREEK_LOWER, cmd)) {
        var cls = mode === "upright" ? "xm-m-rm" : mode === "bold" ? "xm-m-bf" : "xm-m-var";
        return {
          html: '<span class="' + cls + '">' + GREEK_LOWER[cmd] + "</span>",
          next: j
        };
      }
      if (Object.prototype.hasOwnProperty.call(GREEK_UPPER, cmd)) {
        return {
          html: '<span class="xm-m-rm">' + GREEK_UPPER[cmd] + "</span>",
          next: j
        };
      }
      if (Object.prototype.hasOwnProperty.call(REL_OPS, cmd)) {
        return {
          html: '<span class="xm-m-rel">' + REL_OPS[cmd] + "</span>",
          next: j
        };
      }
      if (Object.prototype.hasOwnProperty.call(MISC_SYMS, cmd)) {
        return {
          html: '<span class="xm-m-sym">' + MISC_SYMS[cmd] + "</span>",
          next: j
        };
      }
      return {
        html: '<span class="xm-m-rm">' + escapeHtml(cmd) + "</span>",
        next: j
      };
    }

    if (/[0-9]/.test(ch)) {
      var k = idx + 1;
      while (k < src.length && /[0-9.]/.test(src.charAt(k))) {
        k += 1;
      }
      return {
        html: '<span class="xm-m-numlit">' + escapeHtml(src.slice(idx, k)) + "</span>",
        next: k
      };
    }

    if (/[A-Za-z]/.test(ch)) {
      if (mode === "upright") {
        return {
          html: '<span class="xm-m-rm">' + ch + "</span>",
          next: idx + 1
        };
      }
      if (mode === "bold") {
        return {
          html: '<strong class="xm-m-bf">' + ch + "</strong>",
          next: idx + 1
        };
      }
      return {
        html: '<var class="xm-m-var">' + ch + "</var>",
        next: idx + 1
      };
    }

    if (ch === "+" || ch === "=" || ch === "<" || ch === ">") {
      return {
        html: '<span class="xm-m-bin">' + escapeHtml(ch) + "</span>",
        next: idx + 1
      };
    }

    if (ch === "-") {
      return {
        html: '<span class="xm-m-bin">&minus;</span>',
        next: idx + 1
      };
    }

    return {
      html: '<span class="xm-m-punc">' + escapeHtml(ch) + "</span>",
      next: idx + 1
    };
  }

  function parseSequence(src, idx, stopOnBrace, mode) {
    var parts = [];
    while (idx < src.length) {
      idx = skipSpaces(src, idx);
      if (idx >= src.length) {
        break;
      }
      var peek = src.charAt(idx);
      if (stopOnBrace && peek === "}") {
        idx += 1;
        break;
      }

      var baseHtml = "";
      if (peek !== "_" && peek !== "^") {
        var atom = readBaseAtom(src, idx, mode);
        baseHtml = atom.html;
        idx = atom.next;
      }

      var subHtml = null;
      var supHtml = null;
      while (idx < src.length) {
        var sp = skipSpaces(src, idx);
        var nextCh = src.charAt(sp);
        if (nextCh === "_") {
          var subArg = readGroupOrAtom(src, sp + 1, mode);
          subHtml = subArg.html;
          idx = subArg.next;
        } else if (nextCh === "^") {
          var supArg = readGroupOrAtom(src, sp + 1, mode);
          supHtml = supArg.html;
          idx = supArg.next;
        } else {
          break;
        }
      }

      if (subHtml !== null && supHtml !== null) {
        parts.push(
          baseHtml +
            '<span class="xm-m-scripts"><sup class="xm-m-sup">' +
            supHtml +
            '</sup><sub class="xm-m-sub">' +
            subHtml +
            "</sub></span>"
        );
      } else if (subHtml !== null) {
        parts.push(baseHtml + '<sub class="xm-m-sub">' + subHtml + "</sub>");
      } else if (supHtml !== null) {
        parts.push(baseHtml + '<sup class="xm-m-sup">' + supHtml + "</sup>");
      } else {
        parts.push(baseHtml);
      }
    }
    return { html: parts.join(""), next: idx };
  }

  function renderTexToHtml(rawTex) {
    var trimmed = String(rawTex || "").trim();
    if (
      (trimmed.slice(0, 2) === "\\(" && trimmed.slice(-2) === "\\)") ||
      (trimmed.slice(0, 2) === "\\[" && trimmed.slice(-2) === "\\]")
    ) {
      trimmed = trimmed.slice(2, -2).trim();
    }
    return parseSequence(trimmed, 0, false, "math").html;
  }

  function renderOfflineMath(root) {
    if (!root || !root.querySelectorAll) {
      return;
    }
    var nodes = root.querySelectorAll("span.math, div.math");
    for (var i = 0; i < nodes.length; i += 1) {
      var node = nodes[i];
      if (node.getAttribute("data-xm-math") === "rendered") {
        continue;
      }
      var raw = node.textContent || "";
      var cleanLabel = raw
        .trim()
        .replace(/^\\[\(\[]/, "")
        .replace(/\\[\)\]]$/, "")
        .trim();
      node.setAttribute("aria-label", cleanLabel);
      node.setAttribute("data-xm-math", "rendered");
      node.innerHTML =
        '<span class="xm-math-expr">' + renderTexToHtml(raw) + "</span>";
    }
  }

  function wrapResponsiveTables(root) {
    if (!root || !root.querySelectorAll) {
      return;
    }
    var tables = root.querySelectorAll(".bd-article table.table");
    for (var i = 0; i < tables.length; i += 1) {
      var tbl = tables[i];
      if (
        tbl.parentElement &&
        tbl.parentElement.classList.contains("xm-table-scroll")
      ) {
        tbl.classList.add("xm-wrapped-table");
        continue;
      }
      var wrapper = document.createElement("div");
      wrapper.className = "xm-table-scroll";
      wrapper.setAttribute("tabindex", "0");
      wrapper.setAttribute("role", "region");
      wrapper.setAttribute("aria-label", "Scrollable data table");
      tbl.parentNode.insertBefore(wrapper, tbl);
      wrapper.appendChild(tbl);
      tbl.classList.add("xm-wrapped-table");
    }
  }

  function currentDocTheme() {
    var attr = document.documentElement.getAttribute("data-theme");
    if (attr === "dark" || attr === "light") {
      return attr;
    }
    if (
      window.matchMedia &&
      window.matchMedia("(prefers-color-scheme: dark)").matches
    ) {
      return "dark";
    }
    return "light";
  }

  function broadcastThemeToStudios() {
    var theme = currentDocTheme();
    var iframes = document.querySelectorAll(
      "iframe.xm-studio-iframe, iframe[src*='interactive_studio.html']"
    );
    var origin =
      window.location && window.location.origin && window.location.origin !== "null"
        ? window.location.origin
        : "*";
    for (var i = 0; i < iframes.length; i += 1) {
      var frame = iframes[i];
      try {
        if (frame.contentDocument && frame.contentDocument.documentElement) {
          frame.contentDocument.documentElement.setAttribute(
            "data-doc-theme",
            theme
          );
          frame.contentDocument.documentElement.setAttribute(
            "data-ui-theme",
            theme
          );
        }
      } catch (_err) {
        /* Cross-origin guard */
      }
      try {
        if (frame.contentWindow && frame.contentWindow.postMessage) {
          frame.contentWindow.postMessage(
            { type: "xm-doc-theme", theme: theme, mode: theme },
            origin
          );
          frame.contentWindow.postMessage(
            { type: "xm-theme", theme: theme, mode: theme },
            origin
          );
        }
      } catch (_err2) {
        /* Ignore detached frame */
      }
    }
  }

  function initStudioThemeSync() {
    var iframes = document.querySelectorAll(
      "iframe.xm-studio-iframe, iframe[src*='interactive_studio.html']"
    );
    for (var i = 0; i < iframes.length; i += 1) {
      iframes[i].addEventListener("load", broadcastThemeToStudios);
    }
    broadcastThemeToStudios();
    if (typeof MutationObserver !== "undefined") {
      var obs = new MutationObserver(function (mutations) {
        for (var m = 0; m < mutations.length; m += 1) {
          if (mutations[m].attributeName === "data-theme") {
            broadcastThemeToStudios();
            break;
          }
        }
      });
      obs.observe(document.documentElement, {
        attributes: true,
        attributeFilter: ["data-theme"]
      });
    }
  }

  function initXmDocs() {
    renderOfflineMath(document);
    wrapResponsiveTables(document);
    initStudioThemeSync();
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = { renderTexToHtml: renderTexToHtml };
  }

  if (typeof window !== "undefined") {
    window.xmRenderTexToHtml = renderTexToHtml;
    if (window.__xmDocsInit) {
      return;
    }
    window.__xmDocsInit = true;
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", initXmDocs);
    } else {
      initXmDocs();
    }
  }
})();

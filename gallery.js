/* Example gallery, image-swap galleries, drawing counts, repeat trainings and leakage tables.
   Data: window.EXAMPLES (examples.js) and window.SITE_DATA (data.js). */
(function () {
  "use strict";
  var EX = window.EXAMPLES, D = window.SITE_DATA;
  if (!EX || !D) return;
  var $ = function (s, r) { return (r || document).querySelector(s); };
  var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };
  function esc(s) {
    return String(s == null ? "" : s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }
  function sgn(v) { return (v > 0 ? "+" : v < 0 ? "−" : "±") + Math.abs(v).toFixed(1); }
  function badge(ok, ans) {
    var a = (ans === null || ans === undefined || ans === "") ? "no answer" : ans;
    var cls = ok === true ? "ok" : ok === false ? "bad" : "na";
    var mark = ok === true ? "✓" : ok === false ? "✗" : "";
    return '<span class="ans ' + cls + '">' + mark + " " + esc(a) + "</span>";
  }
  function img(src, alt) {
    return '<img loading="lazy" src="' + esc(src) + '" alt="' + esc(alt) + '">';
  }

  /* ------------------------------------------------------------------ example gallery */
  var NOTES = {
    "VSP_maze_trainfmt": "ThinkMorph draws the solution path and reads its answer off the drawing. SenseNova’s drawing is a faded copy of the maze with no path, and here it gives no valid move list. Show-o2 draws the right path plus a stray arrow and still answers correctly.",
    "VStarBench": "SenseNova zooms in on the glove; ThinkMorph and Show-o2 redraw the whole scene. All three answer correctly — and probing shows the answer is already fixed before the image is drawn.",
    "ChartQA_h_bar": "ThinkMorph boxes the bars. SenseNova said it would “highlight the left portion” but produced a completely white image — and still answered correctly.",
    "BLINK_Jigsaw": "ThinkMorph fills the missing corner with an invented face that matches neither candidate, yet picks the right candidate. SenseNova stacks the two images.",
    "VisPuzzle": "Both models redraw the assembled room. A model trained on answers alone, with no drawing at all, scores 98.7% on this benchmark.",
    "PixmoCount": "Asked to count people, SenseNova U1-SFT crops two of them, labels the crop, and answers 1. Without drawing it answers 4, which is correct. Across counting benchmarks drawing costs it 13.6 points."
  };
  var host = $("#ex-gallery"), tabs = $("#ex-tabs");
  if (host && tabs) {
    tabs.innerHTML = EX.examples.map(function (e, i) {
      var lab = { "VStarBench": "Visual search (V*)", "ChartQA_h_bar": "Chart (ChartQA)", "BLINK_Jigsaw": "Jigsaw (BLINK)",
                  "VisPuzzle": "VisPuzzle", "PixmoCount": "Counting" }[e.bench] || e.task;
      return '<button data-ex="' + i + '"' + (i === 0 ? ' class="on"' : "") + ">" + esc(lab) + "</button>";
    }).join("");
    var show = function (i) {
      var e = EX.examples[i];
      var opts = e.options && Object.keys(e.options).length ? '<ol class="ex-opts">' + Object.keys(e.options).map(function (k) {
        return '<li' + (String(e.gold).trim().toUpperCase().charAt(0) === k ? ' class="gold"' : "") + "><b>" + k + ".</b> " + esc(e.options[k]) + "</li>";
      }).join("") + "</ol>" : "";
      var inputs = [e.input].concat(e.inputs_more || []).map(function (s, k) {
        return '<figure class="ex-fig">' + img(s, "input " + (k + 1)) + "</figure>";
      }).join("");
      var gts = (e.gt ? [e.gt] : []).concat(e.gts || []).map(function (g) {
        return '<figure class="ex-fig gt">' + img(g.img, g.label) + '<figcaption><span class="who">' + esc(g.label) + "</span></figcaption></figure>";
      }).join("");
      var models = e.models.map(function (m) {
        var pics = m.imgs ? m.imgs : (m.img ? [m.img] : []);
        var body = pics.length ? pics.map(function (s) { return img(s, m.model + " drawing"); }).join("")
                               : '<div class="noimg">no image drawn</div>';
        return '<figure class="ex-fig">' + body + '<figcaption><span class="who">' + esc(m.model) + "</span>" + badge(m.ok, m.ans) +
               (m.pre ? '<span class="pre">“' + esc(m.pre) + "”</span>" : "") + "</figcaption></figure>";
      }).join("");
      host.innerHTML =
        '<div class="ex-grid">' +
          '<div class="ex-q">' +
            '<div class="ex-bench">' + esc(e.bench) + " · item " + e.idx + "</div>" +
            '<p class="ex-text">' + esc(e.question) + "</p>" + opts +
            (e.gold ? '<div class="ex-gold">Correct answer: <b>' + esc(e.gold) + "</b></div>" : "") +
            '<div class="ex-inputs">' + inputs + "</div>" +
          "</div>" +
          '<div class="ex-draw">' +
            '<div class="ex-sub">' + (gts ? "Ground truth and the models’ own thinking images" : "The models’ own thinking images") + "</div>" +
            '<div class="ex-figs">' + gts + models + "</div>" +
            '<p class="ex-note">' + esc(NOTES[e.bench] || (e.task === "Maze" ? NOTES.VSP_maze_trainfmt : "")) + "</p>" +
          "</div>" +
        "</div>";
    };
    show(0);
    $$("button", tabs).forEach(function (b) {
      b.addEventListener("click", function () {
        $$("button", tabs).forEach(function (x) { x.classList.toggle("on", x === b); });
        show(Number(b.getAttribute("data-ex")));
      });
    });
  }

  /* ------------------------------------------------------------------ swap galleries */
  function s2row(model, label) {
    var rows = (D.stage2 || {})[model] || [];
    for (var i = 0; i < rows.length; i++) if (rows[i].label === label) return rows[i];
    return null;
  }
  var ORACLE_TM_MAZE = { gt: 19.5, gt_wrong: -69.1, black: -51.3, other: -69.5 };  // training-format maze, 298 drawn items (oracle table; gen 72.8)
  function swapPanel(el, sw, row, extraDelta, note, baseGen) {
    if (!el || !sw) return;
    var cells = sw.conds.map(function (c) {
      var d = c.cond === "gen" ? null : (extraDelta[c.cond] !== undefined ? extraDelta[c.cond] : (row && row.conds[c.cond] ? row.conds[c.cond][0] : null));
      var sig = row && row.conds[c.cond] && row.conds[c.cond][1] ? "*" : "";
      var dcls = d === null ? "" : (d <= -5 ? " neg" : d >= 5 ? " pos" : " flat");
      return '<figure class="sw-fig' + (c.cond === "gen" ? " own" : "") + '">' + img(c.img, c.label) +
        '<figcaption><span class="who">' + esc(c.label) + "</span>" +
        (c.ans !== null && c.ans !== undefined ? badge(c.ok, c.ans) : "") +
        (d !== null ? '<span class="dlt' + dcls + '">' + sgn(d) + sig + "</span>" : (c.cond === "gen" ? '<span class="dlt base">' + (baseGen !== undefined ? baseGen.toFixed(1) + "%" : row ? row.gen.toFixed(1) + "%" : "") + "</span>" : "")) +
        "</figcaption></figure>";
    }).join("");
    el.innerHTML = '<div class="sw-head"><div class="sw-in">' + img(sw.input, "input") + '</div><div class="sw-meta"><div class="ex-bench">' +
      esc(sw.model) + " · " + esc(sw.bench) + " · item " + sw.idx + '</div><p class="ex-text">' + esc(sw.question) + "</p>" +
      (sw.gold ? '<div class="ex-gold">Correct answer: <b>' + esc(sw.gold) + "</b></div>" : "") +
      '<p class="ex-note">' + note + "</p></div></div>" + '<div class="sw-grid">' + cells + "</div>";
  }
  swapPanel($("#sw-maze"), EX.swaps.maze, null, ORACLE_TM_MAZE,
    "Same text up to the drawing; only the image in the drawing’s place changes. The badge is ThinkMorph’s answer on <i>this</i> maze. The number is the change in accuracy over all 298 mazes it drew (72.8% with its own drawing), where we measured it. Shown a wrong path, it answers with exactly that path, as on 170 of the 298 mazes.", 72.8);
  swapPanel($("#sw-vstar"), EX.swaps.vstar, s2row("U1-8B-MoT-SFT", "V*"), {},
    "The same replacements for SenseNova U1-SFT on V*. Whatever it is shown — black, noise, someone else’s drawing — it gives the same answer. The number is the change in accuracy over the 191 V* items.");

  /* ------------------------------------------------------------------ thinking images per item */
  var dcEl = $("#hm-draw");
  if (dcEl && D.drawCount) {
    var DC = D.drawCount, cats = D.categories;
    var nb = cats.reduce(function (n, c) { return n + c.benches.length; }, 0);
    var cols = "176px " + Array(nb + 1).join("minmax(0,1fr) ");
    var h = ['<div class="hm hm30" style="grid-template-columns:' + cols + '"><div></div>'];
    cats.forEach(function (c, gi) { h.push('<div class="cat' + (gi ? " gap" : "") + '" style="grid-column:span ' + c.benches.length + '">' + esc(c.label) + "</div>"); });
    h.push("<div></div>");
    var NW = window.SITE_NEW || { set: {}, note: "" };
    cats.forEach(function (c, gi) { c.benches.forEach(function (b, j) { var nw = NW.set[b[0]]; h.push('<div class="cl v' + (gi && j === 0 ? " gap" : "") + (nw ? " nw" : "") + '">' + esc(b[1] + (nw ? " *" : "")) + "</div>"); }); });
    DC.models.forEach(function (m) {
      h.push('<div class="rl">' + esc(m.replace("SenseNova ", "")) + "</div>");
      cats.forEach(function (c, gi) {
        c.benches.forEach(function (b, j) {
          var g = gi && j === 0 ? " gap" : "";
          var v = (DC.mean[m] || {})[b[0]], z = (DC.pct0[m] || {})[b[0]];
          if (v === undefined) { h.push('<div class="c na' + g + '" data-tip="' + esc(m + " \u00b7 " + b[1] + ": evaluation in progress") + '">&middot;</div>'); return; }
          var a = Math.min(Math.abs(v - 1) / 1.0, 1), col = v >= 1 ? "184,75,36" : "28,98,130";
          var bg = "rgba(" + col + "," + (0.06 + 0.84 * a).toFixed(2) + ")";
          h.push('<div class="c' + g + '" style="background:' + bg + ";color:" + (a > 0.55 ? "#fff" : "var(--ink)") +
                 '" data-tip="' + esc(m + " \u00b7 " + b[1] + ": " + v.toFixed(2) + " images per item; no image on " + z.toFixed(0) + "% of items") + '">' + v.toFixed(1) + "</div>");
        });
      });
    });
    h.push("</div>");
    h.push(NW.note);
    dcEl.innerHTML = h.join("");
    var tb = $("#tbl-draw tbody");
    if (tb) tb.innerHTML = DC.summary.map(function (r) {
      return "<tr><td><b>" + esc(r[0]) + "</b></td><td>" + r[1].toLocaleString() + "</td><td>" + r[2].toFixed(2) + "</td><td>" + r[3].toFixed(1) + "%</td><td>" + r[4].toFixed(1) + "%</td><td>" + r[5].toFixed(1) + "%</td></tr>";
    }).join("");
  }

  /* ------------------------------------------------------------------ repeat trainings, leakage */
  var rt = $("#tbl-runs tbody");
  if (rt && D.runs) rt.innerHTML = D.runs.rows.map(function (r, i) {
    return "<tr" + (i === 0 ? ' class="hl"' : "") + "><td><b>" + esc(r[0]) + "</b></td><td>" + esc(r[1]) + "</td><td>" + r[2].toLocaleString() + "</td><td>" + esc(r[3]) +
           '</td><td class="num">' + r[4].toFixed(1) + '</td><td class="num">' + (r[5] === null ? "—" : r[5].toFixed(1)) + "</td></tr>";
  }).join("");
  function leakRows(sel, rows) {
    var el = $(sel);
    if (el) el.innerHTML = rows.map(function (r) {
      return "<tr><td><b>" + esc(r[0]) + '</b></td><td class="num">' + r[1].toFixed(1) + '</td><td class="num">' + r[2].toFixed(1) + '</td><td class="num">' + r[3].toFixed(1) + "</td></tr>";
    }).join("");
  }
  if (D.leakage) { leakRows("#tbl-leak-vp tbody", D.leakage.vispuzzle); leakRows("#tbl-leak-maze tbody", D.leakage.maze); }
})();

/* Demystifying Interleaved Visual Reasoning — pure HTML heatmaps, tables & controls */
(function () {
  "use strict";
  var D = window.SITE_DATA;
  if (!D) return;

  var $ = function (s, r) { return (r || document).querySelector(s); };
  var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };

  /* ---------- Diverging color scale harmonized with Editorial Prussian-Teal & Terracotta */
  var BLUE = [28, 98, 130], ORANGE = [184, 75, 36];
  function cellStyle(d, scale) {
    if (d === null || d === undefined || isNaN(d)) return "";
    var a = 0.10 + 0.80 * Math.min(Math.abs(d) / scale, 1.0);
    var rgb = d >= 0 ? BLUE : ORANGE;
    var fg = a > 0.54 ? "#ffffff" : "var(--ink)";
    return "background:rgba(" + rgb[0] + "," + rgb[1] + "," + rgb[2] + "," + a.toFixed(2) + ");color:" + fg;
  }

  function fmtSigned(v, nd) {
    var d = nd === undefined ? 1 : nd;
    var r = Number(v).toFixed(d);
    if (r === "0" || r === "-0" || r === "0.0" || r === "-0.0") {
      return d === 0 ? "0" : (v >= 0 ? "+0.0" : "\u22120.0");
    }
    return (v >= 0 ? "+" : "\u2212") + Math.abs(Number(v)).toFixed(d);
  }

  function esc(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }

  /* ---------- Render color keys */
  $$("[data-hmkey]").forEach(function (el) {
    var sc = Number(el.getAttribute("data-hmkey")) || 25;
    var lo = el.getAttribute("data-lo") || "Lower";
    var hi = el.getAttribute("data-hi") || "Higher";
    el.innerHTML =
      '<span class="sw" style="' + cellStyle(-sc, sc) + '"></span>' +
      '<span class="klab">' + esc(lo) + '</span>' +
      '<span class="sw" style="' + cellStyle(-sc / 3, sc) + '"></span>' +
      '<span class="sw" style="background:var(--hm-ref)"></span>' +
      '<span class="sw" style="' + cellStyle(sc / 3, sc) + '"></span>' +
      '<span class="sw" style="' + cellStyle(sc, sc) + '"></span>' +
      '<span class="klab">' + esc(hi) + '</span>';
  });

  /* ---------- Setup: 6 categories x NB benchmarks board */
  var NB = D.categories.reduce(function (n, c) { return n + c.benches.length; }, 0);
  // The 6 subsets added 2026-12-16 carry a "*" and the accent colour in every board and heat map
  var newSet = {};
  (D.newBenches || []).forEach(function (b) { newSet[b] = true; });
  var NEW_NOTE = '<p class="hm-new"><b>*</b> Added later (6 benchmarks): perspective taking (ViewSpatial Person, MindCube), ' +
    'path tracing (TopViewRS Path, m2sv) and multi-view counting (All-Angles Count, VSI Count). ' +
    'Only these 6 add &ldquo;Think step by step.&rdquo; to the question, in every mode.</p>';
  window.SITE_NEW = { set: newSet, note: NEW_NOTE };
  var setupGrid = $("#setup-bench-grid");
  if (setupGrid) {
    setupGrid.innerHTML = D.categories.map(function (c) {
      return '<div class="bcat">' +
        '<div class="bcat-hd"><b>' + esc(c.label) + '</b><span>' + c.benches.length + '</span></div>' +
        '<div class="bcat-list">' +
          c.benches.map(function (b) {
            return newSet[b[0]] ? '<span class="bchip nw">' + esc(b[1]) + ' *</span>' : '<span class="bchip">' + esc(b[1]) + '</span>';
          }).join("") +
        '</div></div>';
    }).join("") + (D.newBenches ? '<div style="grid-column:1/-1">' + NEW_NOTE + '</div>' : "");
  }

  /* ---------- Pure HTML NB-benchmark CSS-grid heatmap */
  var daggerSet = {};
  (D.daggerBenches || []).forEach(function (b) { daggerSet[b] = true; });

  function renderHeat30(el, rows, opts) {
    opts = opts || {};
    var scale = opts.scale || 25;
    var lw = opts.lw || 176;
    var useDagger = !!opts.dagger;
    var cols = lw + "px " + Array(NB + 1).join("minmax(0,1fr) ") + "52px";
    var h = ['<div class="hm hm30" style="grid-template-columns:' + cols + '">', '<div></div>'];

    // Category header row
    D.categories.forEach(function (cat, gi) {
      h.push('<div class="cat' + (gi ? ' gap' : '') + '" style="grid-column:span ' + cat.benches.length + '">' + esc(cat.label) + '</div>');
    });
    h.push('<div class="cat gap">Mean</div>');

    // Vertical benchmark label row
    h.push('<div></div>');
    D.categories.forEach(function (cat, gi) {
      cat.benches.forEach(function (b, j) {
        var nm = b[1] + (useDagger && daggerSet[b[0]] ? " \u2020" : "") + (newSet[b[0]] ? " *" : "");
        h.push('<div class="cl v' + (gi && j === 0 ? ' gap' : '') + (newSet[b[0]] ? ' nw' : '') + '">' + esc(nm) + '</div>');
      });
    });
    h.push('<div class="cl v gap">' + NB + ' Benchmarks</div>');

    // Data rows
    rows.forEach(function (row) {
      var boldMap = {};
      (row.bold || []).forEach(function (b) { boldMap[b] = true; });
      var sp = row.sep ? " sep" : "";
      h.push('<div class="rl' + sp + '">' + esc(row.label) + '</div>');
      var got = [];
      D.categories.forEach(function (cat, gi) {
        cat.benches.forEach(function (b, j) {
          var bid = b[0], bname = b[1];
          var g = (gi && j === 0 ? " gap" : "") + sp + (boldMap[bid] ? " b" : "");
          var v = row.vals ? row.vals[bid] : undefined;
          if (v === null || v === undefined) {
            h.push('<div class="c na' + g + '" data-tip="' + esc(row.label + " \u00b7 " + bname + ": evaluation in progress") + '">&middot;</div>');
            return;
          }
          got.push(v);
          if (row.kind === "abs") {
            h.push('<div class="c ref' + g + '" data-tip="' + esc(row.label + " \u00b7 " + bname + ": " + v.toFixed(1) + "%") + '">' + Math.round(v) + '</div>');
          } else {
            var tip = row.label + " \u00b7 " + bname + ": " + fmtSigned(v, 1) + " pts" + (boldMap[bid] ? " (p < 0.01)" : "");
            h.push('<div class="c' + g + '" style="' + cellStyle(v, scale) + '" data-tip="' + esc(tip) + '">' + fmtSigned(v, 0) + '</div>');
          }
        });
      });

      // Mean cell
      if (got.length < NB) {
        var subMean = got.length ? (got.reduce(function (a, b) { return a + b; }, 0) / got.length) : 0;
        var mTip = got.length + " / " + NB + " benchmarks evaluated" + (got.length ? " (mean over " + got.length + ": " + (row.kind === "abs" ? subMean.toFixed(1) + "%" : fmtSigned(subMean, 1) + " pts") + ")" : "");
        h.push('<div class="c na gap' + sp + '" data-tip="' + esc(mTip) + '">' + got.length + '</div>');
      } else {
        var m = got.reduce(function (a, b) { return a + b; }, 0) / NB;
        if (row.kind === "abs") {
          h.push('<div class="c ref b gap' + sp + '" data-tip="' + esc(row.label + " \u00b7 " + NB + "-benchmark mean: " + m.toFixed(1) + "%") + '">' + m.toFixed(1) + '</div>');
        } else {
          h.push('<div class="c b gap' + sp + '" style="' + cellStyle(m, scale) + '" data-tip="' + esc(row.label + " \u00b7 " + NB + "-benchmark mean: " + fmtSigned(m, 1) + " pts") + '">' + fmtSigned(m, 1) + '</div>');
        }
      }
    });

    h.push('</div>');
    if (D.newBenches) h.push(NEW_NOTE);
    el.innerHTML = h.join("");
  }

  /* ---------- Stage 1: ThinkMorph & SenseNova */
  var hmTm = $("#hm-tm"), capTm = $("#cap-tm");
  if (hmTm && D.stage1.tm) {
    renderHeat30(hmTm, D.stage1.tm.rows, { lw: 152, dagger: true });
    if (capTm) capTm.textContent = D.stage1.tm.caption;
  }

  var hmSn = $("#hm-sn"), capSn = $("#cap-sn"), snFacts = $("#sn-facts");
  function showSnModel(key) {
    var m = D.stage1[key];
    if (!m || !hmSn) return;
    renderHeat30(hmSn, m.rows, { lw: 152, dagger: false });
    if (capSn) capSn.textContent = m.caption;
    if (snFacts) snFacts.style.display = key === "u1sft" ? "" : "none";
  }
  showSnModel("u1sft");
  $$("#sn-mode-tabs button").forEach(function (btn) {
    btn.addEventListener("click", function () {
      $$("#sn-mode-tabs button").forEach(function (b) { b.classList.toggle("on", b === btn); });
      showSnModel(btn.getAttribute("data-model"));
    });
  });

  /* ---------- Stage 2: 17 swap conditions x 11 benchmarks */
  var hmS2 = $("#hm-stage2"), capS2 = $("#cap-stage2"), titleS2 = $("#s2-title");
  var S2_LABELS = {
    "ThinkMorph-7B": "ThinkMorph-7B",
    "U1-8B-MoT-SFT": "SenseNova U1-SFT",
    "U1-8B-MoT": "SenseNova U1-8B-MoT",
    "U1-Interleaved": "SenseNova U1-Interleaved",
    "U1.5-8B-MoT": "SenseNova U1.5"
  };

  function renderStage2(modelKey) {
    var rows = D.stage2[modelKey];
    if (!rows || !hmS2) return;
    var isTm = modelKey === "ThinkMorph-7B";
    var hasExtra = modelKey === "U1-8B-MoT-SFT";
    var flatConds = [];
    var groupStarts = {};
    D.stage2Groups.forEach(function (g, gi) {
      if (gi > 0) groupStarts[flatConds.length] = true;
      g.conds.forEach(function (c) { flatConds.push(c); });
    });

    var cols = "146px 46px " + Array(flatConds.length + 1).join("minmax(0,1fr) ") + (hasExtra ? "62px" : "");
    var h = ['<div class="hm hm17" style="grid-template-columns:' + cols.trim() + '">', '<div></div>', '<div></div>'];

    D.stage2Groups.forEach(function (g, gi) {
      h.push('<div class="cat' + (gi ? ' gap' : '') + '" style="grid-column:span ' + g.conds.length + '">' + esc(g.label) + '</div>');
    });
    if (hasExtra) h.push('<div class="cat gap">Drawer</div>');

    h.push('<div></div>');
    h.push('<div class="cl">gen</div>');
    flatConds.forEach(function (c, i) {
      h.push('<div class="cl' + (groupStarts[i] ? ' gap' : '') + '">' + esc(c[1]) + '</div>');
    });
    if (hasExtra) h.push('<div class="cl gap">vs. U1</div>');

    rows.forEach(function (r) {
      var rLab = r.label.replace("VSP Maze", "Maze") + " (" + r.drawn + ")";
      h.push('<div class="rl">' + esc(rLab) + '</div>');
      h.push('<div class="c ref" data-tip="' + esc(r.label + " \u00b7 gen: " + r.gen.toFixed(1) + "% (" + r.drawn + "/" + r.total + " drawn)") + '">' + Math.round(r.gen) + '</div>');

      flatConds.forEach(function (c, i) {
        var pair = r.conds[c[0]] || [0, 0];
        var v = pair[0], st = pair[1];
        var g = groupStarts[i] ? " gap" : "";
        var txt = fmtSigned(v, 1);
        var bold = "";
        if (isTm) {
          if (st === 1) txt += "*";
          if (st >= 2) bold = " b";
        } else {
          if (st) txt += "*";
        }
        var tip = r.label + " \u00b7 " + c[1] + ": " + fmtSigned(v, 1) + " pts vs. gen";
        h.push('<div class="c' + bold + g + '" style="' + cellStyle(v, 25) + '" data-tip="' + esc(tip) + '">' + txt + '</div>');
      });

      if (hasExtra) {
        var dv = r.diff_drawer || 0;
        h.push('<div class="c gap" style="' + cellStyle(dv, 25) + '" data-tip="' + esc(r.label + " \u00b7 U1-SFT gen \u2212 U1 gen: " + fmtSigned(dv, 1) + " pts") + '">' + fmtSigned(dv, 1) + '</div>');
      }
    });

    h.push('</div>');
    hmS2.innerHTML = h.join("");
    if (titleS2) titleS2.textContent = S2_LABELS[modelKey] || modelKey;
    if (capS2) {
      capS2.textContent = isTm
        ? "Point difference vs. ThinkMorph's own generated image (gen, % in first column; drawn item count in parentheses). Bold: Bonferroni-significant; * p < 0.05 (paired McNemar); Maze uses original prompt."
        : ("Point difference vs. " + (S2_LABELS[modelKey] || modelKey) + "'s own generated image (gen, % in first column; drawn item count in parentheses). * p < 0.05 (paired McNemar); Maze uses original prompt." +
           (hasExtra ? " Rightmost column: U1-SFT gen \u2212 U1 gen (identical understanding weights, different drawing expert; 0 / 11 significant)." : ""));
    }
  }
  renderStage2("ThinkMorph-7B");
  $$("#stage2-tabs button").forEach(function (btn) {
    btn.addEventListener("click", function () {
      $$("#stage2-tabs button").forEach(function (b) { b.classList.toggle("on", b === btn); });
      renderStage2(btn.getAttribute("data-s2"));
    });
  });

  /* ---------- Stage 2b: Ground-truth oracle grid & readability HTML table */
  var hmOra = $("#hm-oracle");
  if (hmOra && D.oracleCols && D.oracleRows) {
    var oCols = "238px 50px " + Array(D.oracleCols.length).join("minmax(0,1fr) ");
    var oh = ['<div class="hm hm-ora" style="grid-template-columns:' + oCols.trim() + '">', '<div></div>'];
    D.oracleCols.forEach(function (c, i) {
      var lbl = c.replace("Oracle GT", "True Image").replace("Wrong Path/Box", "Wrong Image").replace("BBox Full", "Full + Box");
      oh.push('<div class="cl' + (i === 6 ? ' gap' : '') + '">' + esc(lbl) + '</div>');
    });
    D.oracleRows.forEach(function (r, ri) {
      var sep = ri === 4 ? " sep" : "";
      oh.push('<div class="rl' + sep + '">' + esc(r.label) + '</div>');
      var sigMap = {};
      (r.sig || []).forEach(function (idx) { sigMap[idx] = true; });
      r.vals.forEach(function (v, i) {
        var g = (i === 6 ? " gap" : "") + sep;
        if (v === null || v === undefined) {
          oh.push('<div class="c na' + g + '">&middot;</div>');
        } else if (i === 0) {
          oh.push('<div class="c ref' + g + '" data-tip="' + esc(r.label + " \u00b7 gen: " + v.toFixed(1) + "%") + '">' + Math.round(v) + '</div>');
        } else {
          var star = sigMap[i] ? "*" : "";
          oh.push('<div class="c' + g + '" style="' + cellStyle(v, 40) + '" data-tip="' + esc(r.label + " \u00b7 " + D.oracleCols[i] + ": " + fmtSigned(v, 1) + " pts") + '">' + fmtSigned(v, 1) + star + '</div>');
        }
      });
    });
    oh.push('</div>');
    hmOra.innerHTML = oh.join("");
  }

  var rcBody = $("#tbl-readcheck tbody");
  if (rcBody && D.readcheckRows) {
    rcBody.innerHTML = D.readcheckRows.map(function (r, i) {
      return '<tr>' +
        '<td><b>' + esc(r.model) + '</b></td>' +
        '<td class="up">' + esc(r.vstar_crop) + '</td>' +
        '<td' + (r.jigsaw_gt.indexOf("+") === 0 && r.jigsaw_gt.indexOf("*") > -1 ? ' class="up"' : '') + '>' + esc(r.jigsaw_gt) + '</td>' +
        '<td class="down">' + esc(r.jigsaw_wrong) + '</td>' +
        '<td>' + esc(r.maze_none) + '</td>' +
        '<td class="up">' + esc(r.maze_gt) + '</td>' +
        '<td' + (r.maze_wrong.indexOf("*") > -1 ? ' class="down"' : '') + '>' + esc(r.maze_wrong) + '</td>' +
        '<td>' + (i === 0 ? '<b>' + esc(r.copy_rate) + '</b>' : esc(r.copy_rate)) + '</td>' +
        '</tr>';
    }).join("");
  }

  /* ---------- Mechanism: 28-layer HTML strip (Layers 0..27, highlight 16..20) */
  var layerStrip = $("#layer-strip");
  if (layerStrip) {
    var segs = [];
    for (var l = 0; l < 28; l++) {
      var hl = l >= 16 && l <= 20;
      segs.push('<div class="layer-seg' + (hl ? ' hl' : '') + '" data-tip="' +
        esc("Layer " + l + (hl ? ": attention knockout drops Maze from 35.8% \u2192 24.3%" : ": attention knockout leaves Maze at 32\u201336%")) +
        '">' + (hl || l === 0 || l === 27 ? l : "") + '</div>');
    }
    layerStrip.innerHTML = segs.join("");
  }

  /* ---------- Stage 3: Training ablations (30 benchmarks) */
  var hmTr = $("#hm-training"), capTr = $("#cap-training");
  function showTraining(mode) {
    var cfg = D.stage3[mode];
    if (!cfg || !hmTr) return;
    renderHeat30(hmTr, cfg.rows, { lw: 196, dagger: false });
    if (capTr) capTr.textContent = cfg.caption;
  }
  showTraining("standard");
  $$("#training-tabs button").forEach(function (btn) {
    btn.addEventListener("click", function () {
      $$("#training-tabs button").forEach(function (b) { b.classList.toggle("on", b === btn); });
      showTraining(btn.getAttribute("data-tr"));
    });
  });

  /* ---------- Q4: Cross-backbone SFT (30 benchmarks) */
  var hmSft = $("#hm-sft"), capSft = $("#cap-sft"), titleSft = $("#sft-title"), factsSft = $("#sft-facts");
  function showSft(key) {
    var cfg = D.sft[key];
    if (!cfg || !hmSft) return;
    renderHeat30(hmSft, cfg.rows, { lw: 178, dagger: false });
    if (titleSft) titleSft.textContent = cfg.name;
    if (capSft) capSft.textContent = cfg.caption;
    if (factsSft) {
      factsSft.innerHTML = (cfg.facts || []).map(function (f) {
        return '<div class="fact-box"><div class="fk">' + esc(f[0]) + '</div><div class="fv">' + esc(f[1]) + '</div></div>';
      }).join("");
    }
  }
  showSft("showo2");
  $$("#sft-tabs button").forEach(function (btn) {
    btn.addEventListener("click", function () {
      $$("#sft-tabs button").forEach(function (b) { b.classList.toggle("on", b === btn); });
      showSft(btn.getAttribute("data-sft"));
    });
  });

  /* ---------- Hover tooltip for HTML cells */
  var tipEl = $("#tooltip");
  document.addEventListener("mouseover", function (e) {
    var t = e.target.closest("[data-tip]");
    if (!t || !tipEl) return;
    tipEl.textContent = t.getAttribute("data-tip");
    tipEl.classList.add("show");
  });
  document.addEventListener("mousemove", function (e) {
    if (!tipEl || !tipEl.classList.contains("show")) return;
    var x = Math.min(e.clientX + 14, window.innerWidth - 292);
    var y = Math.max(10, e.clientY - 38);
    tipEl.style.left = x + "px";
    tipEl.style.top = y + "px";
  });
  document.addEventListener("mouseout", function (e) {
    if (!tipEl) return;
    var t = e.target.closest("[data-tip]");
    if (t && !t.contains(e.relatedTarget)) tipEl.classList.remove("show");
  });

  /* ---------- Sticky nav & scroll reveal (XVReason pattern) */
  var rev = $$(".reveal");
  if ("IntersectionObserver" in window) {
    var rio = new IntersectionObserver(function (es) {
      es.forEach(function (e) {
        if (e.isIntersecting) { e.target.classList.add("in"); rio.unobserve(e.target); }
      });
    }, { rootMargin: "0px 0px -6% 0px" });
    rev.forEach(function (el) { rio.observe(el); });
  } else {
    rev.forEach(function (el) { el.classList.add("in"); });
  }

  var nav = $("#nav"), links = $$("#nav .nav-links a");
  var targets = links.map(function (a) { return $(a.getAttribute("href")); });
  function onScroll() {
    if (!nav) return;
    nav.classList.toggle("stuck", nav.getBoundingClientRect().top <= 0 && window.scrollY > 10);
    var y = window.scrollY + 120, cur = -1;
    targets.forEach(function (t, i) { if (t && t.offsetTop <= y) cur = i; });
    if (window.innerHeight + window.scrollY >= document.body.scrollHeight - 4) cur = targets.length - 1;
    links.forEach(function (a, i) { a.classList.toggle("on", i === cur); });
  }
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  /* ---------- Copy BibTeX */
  var copyBtn = $("#copy-bib"), bibPre = $("#bib-code");
  if (copyBtn && bibPre) {
    copyBtn.addEventListener("click", function () {
      navigator.clipboard.writeText(bibPre.innerText).then(function () {
        copyBtn.textContent = "Copied";
        setTimeout(function () { copyBtn.textContent = "Copy"; }, 1500);
      });
    });
  }
})();

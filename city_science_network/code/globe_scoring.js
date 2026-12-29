<script>
window.addEventListener('load', function() {
  var bar = document.querySelector('.statsTabBtn'); if (!bar) return; bar = bar.parentNode;
  var btn = document.createElement('button'); btn.className = 'statsTabBtn'; btn.setAttribute('data-tab', 'scoring_all'); btn.textContent = 'Scoring';
  bar.appendChild(btn);
  var panel = document.createElement('div'); panel.id = 'statsTab_scoring_all'; panel.className = 'statsTabPanel'; panel.style.display = 'none';
  panel.style.cssText += ';overflow:auto;max-height:calc(min(100vh - 150px,780px) - 75px)';
  bar.parentNode.appendChild(panel);
  var nm = function(c) { return c.replace(/_/g, ' ').replace(/\b\w/g, function(x) { return x.toUpperCase(); }); };
  var f = function(v, k) { return v == null ? '' : k ? (100 * v).toFixed(1) : v.toFixed(2); };
  var rows = [], presets = [], curveOn = { what: 'headway' }, cit = { show: 'share', per: 'capita', sc: 'Fit' }, r2City = 'all';
  var opt = function(v, t, s) { return '<option value="' + v + '"' + (s ? ' selected' : '') + '>' + t + '</option>'; };
  /* Custom scoring: the scoring is computed in a city page (all the places follow it there), so the globe opens the city shown and its Configure popup */
  function openStats(d, tab) {
    var p = d.getElementById('statsPanel'), b = d.getElementById('statsButton'), q = d.querySelector('.statsTabBtn[data-tab="' + tab + '"]'); if (p && b && !p.offsetHeight) b.click(); if (q) q.click();
  }
  /* the settings of the scenarios (goals, headway factor) and the custom one: in the ranking of the city's page as well */
  window.__scnEdit = function() {
    try { switchToCity(currentKey); } catch (e) { return; }
    var n = 0, t = setInterval(function() {
      var w = document.getElementById('cityIframe').contentWindow, d = w && w.document; if (++n > 240) { clearInterval(t); return; }
      if (!w || !w.__scnSettings || !w.__scoreScnCfg || !w.__scoreRows && !d.getElementById('rkScen')) return;
      openStats(d, 'ranking'); var s = d.getElementById('rkScen'); if (!s) return; clearInterval(t); w.__scnSettings(); s.value = scn.scen === 'all' ? 'dial' : scn.scen; s.dispatchEvent(new w.Event('change', { bubbles: true }));
    }, 500);
  };
  function openCustom() {
    try { switchToCity(currentKey); } catch (e) { return; }
    var n = 0, t = setInterval(function() {
      var w = document.getElementById('cityIframe').contentWindow, d = w && w.document, b = d && d.getElementById('scoreConfigure');
      if (b && w.__scoreApi && w.__scoreApi.presets().length) { clearInterval(t); openStats(d, 'scoring'); b.click(); }
      else if (++n > 240) clearInterval(t);
    }, 500);
  }
  /* the dots of the graphs (dotcard.js): the map of their city opens there */
  window.__placesUrl = function() { return __srcBase() + currentKey + '/web/' + currentKey + '/places.json'; };
  window.__goToCity = function(id) { switchToCity(id); };   // a row of the ranking
  window.__goToDot = function(lon, lat, where, city) {
    var p = document.getElementById('statsPanel'), b = document.getElementById('statsButton'), n = 0; if (p && b && p.style.display !== 'none') b.click();
    try { switchToCity(city || currentKey); } catch (e) { return; }
    var t = setInterval(function() {
      var w = document.getElementById('cityIframe').contentWindow; if (++n > 240) { clearInterval(t); return; }
      if (w && w.__goToPlace && w.__mainMap && w.__mainMap.loaded && w.__mainMap.loaded()) { clearInterval(t); w.__goToPlace(lon, lat, where); }
    }, 250);
  };
  window.__scnContext = function() { return { sc: cit.sc }; };   // the scoring of the Transit share tab is also the one of the ranking's scenarios
  /* The Transit share tab (share_curves.js) */
  function drawShare(el) {
    el.innerHTML = '<label style="display:block;margin-bottom:8px">Scoring<select id="gsShSc" style="width:100%">' + opt('Fit', 'Fit', cit.sc === 'Fit') + opt('Literature', 'Literature', cit.sc === 'Literature') + '</select></label><div id="gsShare"></div>';
    document.getElementById('gsShSc').addEventListener('change', function(ev) { cit.sc = ev.target.value; drawShare(el); });
    window.__shareCurves(document.getElementById('gsShare'), rows, '', nm, cit.sc, 'share_points.json');
  }
  function draw() {
    panel.innerHTML = '<div id="gsR2"></div><button id="gsCustom" type="button" style="margin-top:6px;min-height:34px;padding:3px 12px;border:1px solid rgba(110,125,145,.45);background:none;color:inherit;font-size:13px;cursor:pointer">Configure</button><div id="gsFn" style="margin-top:14px"></div>';
    if (presets.length) window.__scoreCurves(document.getElementById('gsFn'), presets.map(function(p) { return { name: p.name, cur: p.params, map: null, band: p.band }; }), curveOn);   // headway, mode, walk and speed: the same in every city
    window.__scoreR2Table(document.getElementById('gsR2'), rows, '', nm, null, r2City);
    document.getElementById('gsR2').addEventListener('change', function(e) { r2City = e.target.value; });

    var cu = document.getElementById('gsCustom'); if (cu) cu.addEventListener('click', openCustom);
  }
  window.addEventListener('scoremoney', draw);

  /* Correlation and Potential: the census correlation and the density -> level of service curve of one city or of one model fitted on all cities together (corr_all.json, scoring/pooled_stats.py) */
  function mkTab(label, id) {
    var b = document.createElement('button'); b.className = 'statsTabBtn'; b.setAttribute('data-tab', id); b.textContent = label; bar.appendChild(b);
    var p = document.createElement('div'); p.id = 'statsTab_' + id; p.className = 'statsTabPanel'; p.style.display = 'none';
    p.style.cssText += ';overflow:auto;max-height:calc(min(100vh - 150px,780px) - 75px)'; bar.parentNode.appendChild(p); return [b, p, id];
  }
  /* Scenarios: every city today and under the scenarios (the lines of score_donut.js, as in the ranking of the city pages) */
  var tabS = mkTab('Scenarios', 'scn_all'), scn = { scen: 'all', show: 'los' }; bar.insertBefore(tabS[0], btn);
  window.__shareTab(drawShare);
  function drawScn() {
    if (!rows.length || !window.__rkScenario) return;
    var sel = function(id, t, os, v) { return '<label style="flex:1;font:11px sans-serif">' + t + '<select id="' + id + '" style="width:100%">' + os.map(function(o) { return opt(o[0], o[1], o[0] === v); }).join('') + '</select></label>'; };
    tabS[1].innerHTML = '<div style="display:flex;gap:6px;margin-bottom:6px">' + sel('gsScn', 'Scenario', [['all', 'All scenarios'], ['dial', 'Headway \u00d7' + (window.__goals && window.__goals.headway ? +window.__goals.headway().toFixed(3) : 0.5)], ['goal', 'Level of service goal'], ['share', 'Transit share goal']], scn.scen) +
      sel('gsScnShow', 'Rank by', [['los', 'Level of service'], ['share', 'Transit share'], ['money', 'Costs']], scn.show) + '</div><div id="gsScnBox"></div>';
    [['gsScn', 'scen'], ['gsScnShow', 'show']].forEach(function(p) { document.getElementById(p[0]).addEventListener('change', function(ev) { scn[p[1]] = ev.target.value; drawScn(); }); });
    window.__rkScenario(document.getElementById('gsScnBox'), scn.scen, scn.show, 'metro', rows, drawScn);
  }
  window.addEventListener('scoremoney', function() { if (window.__statsTab === 'scn_all') drawScn(); });
  var tabC = mkTab('Correlation', 'corr_all'), tabP = mkTab('Potential', 'pot_all');
  bar.insertBefore(tabC[0], tabS[0]); tabS[0].after(tabP[0]);   // the order of the other maps: Ranking, Correlation, Scenarios, Potential, Transit share, Scoring
  var cor = null, srcId = 'all';
  function srcOf() { return cor && cor.sources.filter(function(x) { return x.id === srcId; })[0]; }
  function srcSel() { return '<div style="margin:2px 0 8px;"><b>Model</b> <select id="gcSrc" style="max-width:70%;">' + cor.sources.map(function(x) { return opt(x.id, x.id === 'all' ? x.name : nm(x.id), x.id === srcId); }).join('') + '</select></div>'; }
  function corView() {
    var x = srcOf(), c = x && x.correlation;
    if (!c || !c.variables || !c.variables.length) return srcSel() + '<div style="padding:8px;color:#666;">Not enough cells or census variables in this area to rank the census correlations.</div>';
    var v = c.variables.slice().sort(function(a, b) { return Math.abs(b.influence || 0) - Math.abs(a.influence || 0); }).filter(function(r, i, a) { var k = function(q) { return String((cor.labels && cor.labels[q.name]) || nm(q.name)).replace(/\s+within\s+[\d.,]+\s*(km|m)\b/i, '').trim().toLowerCase(); }; return a.findIndex(function(q) { return k(q) === k(r); }) === i; }).slice(0, 30), scl = v.filter(function(r) { return !window.__corPopColumn(r.name); }), mx = Math.max.apply(null, (scl.length ? scl : v).map(function(r) { return Math.abs(r.influence || 0); }).concat([1e-9]));
    var sum = c.r2_density != null ? '<div style="margin:4px 0 6px;">R&sup2; <b>' + Math.round(100 * c.r2_density) + '%</b> density alone &rarr; <b>' + Math.round(100 * c.r2_top) + '%</b> with the top five</div>' : '';
    return srcSel() + sum + '<table style="border-collapse:collapse;font:12px sans-serif;width:100%;"><tr style="color:#555"><th style="text-align:left">Variable</th><th style="text-align:left;width:46%">One effect for the whole area<div style="display:flex;gap:6px;font-weight:400;font-size:10.5px;"><div style="flex:1;display:flex;justify-content:space-between;"><span>&minus;' + mx.toFixed(2) + 'x</span><span>0</span><span>+' + mx.toFixed(2) + 'x</span></div><span style="min-width:44px;"></span></div></th></tr>' +
      v.map(function(r) { var e = r.influence || 0, w = Math.min(100, 100 * Math.abs(e) / mx);
        return '<tr style="border-top:1px solid #eee"><td style="padding:3px 4px 3px 0;">' + ((cor.labels && cor.labels[r.name]) || nm(r.name)) + '</td><td><div style="display:flex;align-items:center;gap:6px;"><div style="flex:1;background:#eef1f4;height:10px;border-radius:3px;overflow:hidden;position:relative;"><div style="position:absolute;top:0;height:100%;' + (e < 0 ? 'right' : 'left') + ':50%;width:' + (w / 2).toFixed(1) + '%;background:' + (e < 0 ? '#c0392b' : '#2e8b57') + ';"></div><div style="position:absolute;left:50%;top:0;width:1px;height:100%;background:#888;"></div></div><span style="min-width:44px;text-align:right;">' + (e > 0 ? '+' : '') + e.toFixed(2) + 'x</span></div></td></tr>'; }).join('') + '</table>';
  }
  function potView() {
    var x = srcOf(), c = x && x.equity_curve;
    if (!c || !c.x || !c.x.length) return srcSel() + '<div style="padding:8px;color:#666;">The curve between density and level of service needs a density column and enough cells with service in this area.</div>';
    var W = 420, H = 270, L = 44, R = 10, T = 10, B = 36, xs = c.x.concat(c.by || []), x0 = Math.min.apply(null, xs), x1 = Math.max.apply(null, xs), sx = function(v) { return L + (v - x0) / (x1 - x0 || 1) * (W - L - R); }, sy = function(v) { return T + (100 - Math.max(0, Math.min(100, v))) / 100 * (H - T - B); };
    var line = function(px, py) { return px.map(function(a, i) { return (i ? 'L' : 'M') + sx(a).toFixed(1) + ' ' + sy(py[i]).toFixed(1); }).join(''); };
    var low = function(v) { var q = c.qx, n = q.length, i = 1; if (v <= q[0]) return c.qy[0]; if (v >= q[n - 1]) return c.qy[n - 1]; while (q[i] < v) i++; return c.qy[i - 1] + (c.qy[i] - c.qy[i - 1]) * (v - q[i - 1]) / (q[i] - q[i - 1]); };   // the worst of the peers
    var band = c.x.map(function(a, i) { return (i ? 'L' : 'M') + sx(a).toFixed(1) + ' ' + sy(c.y[i]).toFixed(1); }).join('') + c.x.slice().reverse().map(function(a, i, arr) { var j = arr.length - 1 - i; return 'L' + sx(a).toFixed(1) + ' ' + sy(Math.min(0.75 * c.y[j], c.y[j] + low(a))).toFixed(1); }).join('') + 'Z';
    var ticks = ''; for (var k = Math.ceil(x0 / Math.LN10); k <= Math.floor(x1 / Math.LN10); k++) ticks += '<text x="' + sx(k * Math.LN10).toFixed(1) + '" y="' + (H - B + 14) + '" font-size="10" text-anchor="middle" fill="#555">' + (k >= 3 ? Math.pow(10, k) / 1000 + 'k' : Math.pow(10, k)) + '</text>';
    for (var t = 0; t <= 100; t += 25) ticks += '<text x="' + (L - 5) + '" y="' + (sy(t) + 3) + '" font-size="10" text-anchor="end" fill="#555">' + t + '</text><line x1="' + L + '" x2="' + (W - R) + '" y1="' + sy(t) + '" y2="' + sy(t) + '" stroke="#eee"/>';
    return srcSel() + '<svg viewBox="0 0 ' + W + ' ' + H + '" style="width:100%;max-width:520px;height:auto;"><path d="' + band + '" fill="#3a6ea8" opacity="0.15"/>' + ticks +
      '<path d="' + line(c.x, c.y) + '" fill="none" stroke="#3a6ea8" stroke-width="2"/>' + (c.bx && c.by ? '<path d="' + line(c.by, c.bx) + '" fill="none" stroke="#c0763a" stroke-width="2" stroke-dasharray="5 3"/>' : '') +
      '<text x="' + ((L + W - R) / 2) + '" y="' + (H - 4) + '" font-size="11" text-anchor="middle" fill="#333">Density (people per km&sup2;)</text><text transform="rotate(-90)" x="' + (-(T + H - B) / 2) + '" y="12" font-size="11" text-anchor="middle" fill="#333">Level of service</text></svg>' +
      '<div style="font-size:11px;color:#444;margin-top:4px;"><span style="color:#3a6ea8;">&#9644;</span> Level of service by density &nbsp; <span style="color:#c0763a;">&#9644;&#9644;</span> Density by level of service</div>';
  }
  function drawCor() {
    if (!cor) return;
    tabC[1].innerHTML = corView(); tabP[1].innerHTML = potView();
    [tabC[1], tabP[1]].forEach(function(p) { var s = p.querySelector('#gcSrc'); if (s) s.addEventListener('change', function(ev) { srcId = ev.target.value; drawCor(); }); });
  }
  var corLoading = false;
  function loadCor() { if (cor || corLoading) return; corLoading = true; fetch('corr_all.json').then(function(r) { return r.json(); }).then(function(d) { cor = d; drawCor(); }); }
  fetch('scoring_all.json').then(function(r) { return r.json(); }).then(function(d) { rows = window.__scoreRows = d.table; presets = d.presets || []; window.__scoreNm = nm; draw(); drawScn(); if (window.__statsTab === 'ranking' && window.__renderActiveTab) window.__renderActiveTab(); });
  [[btn, panel, 'scoring_all'], tabS, tabC, tabP].forEach(function(t) {
    t[0].addEventListener('click', function() {
      if (t[2] === 'scn_all') setTimeout(drawScn, 0);
      if (t[2] === 'corr_all' || t[2] === 'pot_all') loadCor();
      window.__statsTab = t[2];
      document.querySelectorAll('.statsTabBtn').forEach(function(b) { b.classList.remove('active'); }); t[0].classList.add('active');
      document.querySelectorAll('.statsTabPanel').forEach(function(p) { p.style.display = 'none'; }); t[1].style.display = 'block';
    });
  });
});
</script>

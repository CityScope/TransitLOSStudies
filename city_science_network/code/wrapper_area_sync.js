
<script>
// The wrapper's own stats panel and the open city's map share one Area: choosing it in either changes the map mask, the top score and both panels.
(function() {
  var fr = document.getElementById('cityIframe'), touched = 0;
  if (!fr) return;
  function child() { try { return fr.contentWindow; } catch (e) { return null; } }
  function push() { var w = child(); if (w && w.__setArea && window.__currentArea && w.__currentArea !== window.__currentArea) { try { w.__setArea(window.__currentArea); } catch (e) {} } }
  document.addEventListener('change', function(e) {
    if (e.target && /AreaSelect$/.test(e.target.id) && !/Compare/.test(e.target.id)) { touched = Date.now(); setTimeout(push, 60); }
  }, true);
  fr.addEventListener('load', function() { setTimeout(push, 2500); setTimeout(push, 6000); });
  setInterval(function() {
    var w = child();
    if (Date.now() - touched < 3000 || !w || !w.__currentArea || !window.__setArea) return;
    if (w.__currentArea !== window.__currentArea) window.__setArea(w.__currentArea);
  }, 1200);
})();
</script>

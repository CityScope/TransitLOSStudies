<script>
// The address follows the map: <base>/<city>/ while a city is open, <base>/ on the world map. Opening an address with a city starts on that city.
(function() {
  var keys = CITIES.map(function(c) { return c.key; });
  function base() { return location.pathname.replace(new RegExp('(' + keys.join('|') + ')/?(combined_map\\.html)?$'), '').replace(/combined_map\.html$/, ''); }
  function put(path) { try { if (location.pathname !== path) history.replaceState(null, '', path + location.search + location.hash); } catch (e) { /* not allowed here */ } }
  var city = switchToCity, over = switchToOverview;
  switchToCity = function(k) { var r = city.apply(this, arguments); put(base() + k + '/'); return r; };
  switchToOverview = function() { var r = over.apply(this, arguments); put(base()); return r; };
  var sel = selectCity;
  selectCity = function(k) { var r = sel.apply(this, arguments); if (typeof __mode === 'undefined' || __mode === MODE_CITY) put(base() + k + '/'); return r; };
  put(typeof __mode !== 'undefined' && __mode === MODE_OVERVIEW ? base() : base() + currentKey + '/');
})();
</script>

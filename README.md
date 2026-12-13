# Sanborn Urban Core

Interactive map overlaying Sanborn fire-insurance sheets on a modern basemap: Cincinnati's urban core (1891–1950, georeferenced by OldInsuranceMaps.net / Library of Congress) and Newport, Bellevue and Dayton, KY (1909/10, University of Kentucky Libraries scans, georeferenced here).

**Status:** 70 Kentucky sheets placed against TIGER streets and the Ohio River bank; some are approximate (key-map placement only) and are flagged in `work/newport1910_georef*.json`. Covington, the 1950 Kentucky sets, and the Cincinnati basin gap are not done.

- `index.html` is the map (built by `build_map.py` from `template.html`); `overlay/newport1910/` holds the warped sheet images.
- `scripts/` are the georeferencing steps (numbered); `labeler/` is a local sheet-alignment checker.
- Raw scans (`scans/`) are not in the repo.

Found: most Newport/Bellevue/Dayton sheets align to within a few metres of current streets. Not found: reliable street anchors for the eastern hill sheets (34, 39, 40), where street names have changed or vanished.

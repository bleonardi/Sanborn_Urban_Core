# Sanborn Urban Core

Interactive map overlaying Sanborn fire-insurance sheets on a modern basemap: Cincinnati's urban core (1891–1950, georeferenced by OldInsuranceMaps.net / Library of Congress) and Newport, Bellevue, Dayton and Fort Thomas, KY (1909/10 base plus a 1950-era corrected edition, University of Kentucky and Library of Congress scans, georeferenced here).

**Status:** 70 Kentucky 1910 sheets placed against TIGER streets and the Ohio River bank; some are approximate (key-map placement only) and are flagged in `work/newport1910_georef*.json`. The Kentucky "1950" layer is 69 Newport/Bellevue/Dayton sheets registered to their 1910 twins plus about 17 Fort Thomas sheets (75–97) placed from the key map and hand nudged in the checker (street-fitted where modern streets survive, OCR street-name labels used as anchors). Not done: Covington, the Cincinnati basin gap (OldInsuranceMaps volumes 008, 015, 018, 022–024 missing), Newport 1950 sheets 42, 43, 48, 54, 67, Fort Thomas sheet 77.

**Caveat on the Kentucky "1950" edition:** the Library of Congress "1950" Newport volume is the 1909/10 atlas with paste-over corrections, so its street grid and base drawing are 1909. The Fort Thomas sheets are separate additions dated July 1926 (sheet 96: July 1942). They are not a clean 1950 survey.

- `index.html` is the map (built by `build_map.py` from `template.html`); `overlay/newport1910/` holds the warped sheet images.
- `scripts/` are the georeferencing steps (numbered); `labeler/` is a local sheet-alignment checker.
- Raw scans (`scans/`) are not in the repo.

Found: most Newport/Bellevue/Dayton sheets align to within a few metres of current streets. Not found: reliable street anchors for the eastern hill sheets (34, 39, 40), where street names have changed or vanished.

# Data availability

## Included in this repository

- Code: full `surrogate_safety_abm` package. 581 tests passing.
- OSM intersection geometry: `data/intersections/` contains raw `.osm`,
  `.graphml`, and `.gpkg` extracts for two Vadodara intersections:
  - Qismat Chowk: `qismat_chowck.*`, target node `8499269593`
  - Akota Garden:  `Akota_garden.*`, target node `8631923919`

These extracts are sufficient to reproduce every simulation result
that uses the two-site geometry:

  surrogate-safety simulate --site qismat_chowck --vehicle-count 20 --duration 60
  surrogate-safety simulate --site Akota_garden  --vehicle-count 20 --duration 60

## Not included

- Observed trajectory data at Vaidya intersection (`Sama_video.mp4`
  and the 116 extracted trajectories / 96 SSM episodes referenced in
  Table 2 of the paper). The underlying video is not redistributed
  because [reason: third-party source / privacy / size / retention].
  The compiled per-episode SSM values are available from the
  corresponding author on reasonable request.
- Original video footage at Qismat Chowk and Akota Garden: no video
  has been recorded at these sites yet; simulation uses OSM geometry
  only.

## What the paper can honestly claim

Supported by code and tests in this repository:

- SSM formulas (TTC, PET, DRAC) and accuracy metrics are tested
  against standard references (scipy, sklearn, mpmath, statistics).
- Simulation runs at two real Vadodara intersections with
  OpenStreetMap-derived geometry (Qismat Chowk, Akota Garden).
- The lat/lon to metre conversion and compass-bearing computation
  are verified three independent ways (equirectangular, WGS84
  geodesic, spherical geodesic) against hand-computed reference
  values at the equator, Vadodara, and the southern hemisphere.
- Determinism: same seed produces identical output; different seed
  produces different output (verified on both real sites).
- CLI and Python API produce identical results on the same seed.

## What the paper cannot claim

The following claims would be false and must not appear in the paper:

- 'Validated against observed data at Vaidya': the observed
  trajectory data is not in the repository, so this claim cannot
  be verified by a reviewer.
- 'Calibrated via grid search': the evasive braking thresholds
  (soft=2.0 s, hard=1.0 s in `cli.py`) were selected by manual
  inspection and are hardcoded; no fit code exists.
- 'Multi-city validation': Surat and Ahmedabad are city-profile
  parameter sets only; no video/observed validation exists for
  either.

## Requesting data

Observed data may be available on reasonable request to the
corresponding author: [email placeholder - fill in before submission]

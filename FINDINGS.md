# Session findings — 2026-12-05

Commit: 4bcab61

1. fit_ttc_gpd on baseline — no independent MLE oracle exists in mainstream Python.
2. ✅ RESOLVED 2026-12-06 — summarise_ttc / summarise_drac previously used
   `summarise` itself as leg 2 (identical to leg 1) and leg 3
   (reversed input), so a bug in `summarise` could not be caught.
   Rewrote both tests: leg 2 = manual extract + hand-computed stats,
   leg 3 = numpy (mean/median/percentile/min/max). Manifest answer_key
   changed from `inlined_summarise` to `numpy`. Order-independence
   moved to separate non-three-way tests.
3. colab.sh needs git identity patch (runtime reset wipes .git/config identity; hit twice).
4. Two zone radii: intersection_zone_m (10m, used) vs conflict_zone_radius_m (5m, grep shows unused).
5. PET: validated in ssm/pet.py but never called from engine.py. Paper computes TTC + DRAC only.
6. Real-site run: Qismat 49 episodes / 2% serious; Akota 49 episodes / 6% serious. Caveats:
   single seed 42, one sub-10m arm per site, 1 lane per arm hardcoded.

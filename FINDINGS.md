# Session findings — 2026-12-05

Commit: 4bcab61

1. fit_ttc_gpd on baseline — no independent MLE oracle exists in mainstream Python.
2. summarise_ttc / summarise_drac answer_key = "inlined_summarise" — possible rule-2 violation, not audited.
3. colab.sh needs git identity patch (runtime reset wipes .git/config identity; hit twice).
4. Two zone radii: intersection_zone_m (10m, used) vs conflict_zone_radius_m (5m, grep shows unused).
5. PET: validated in ssm/pet.py but never called from engine.py. Paper computes TTC + DRAC only.
6. Real-site run: Qismat 49 episodes / 2% serious; Akota 49 episodes / 6% serious. Caveats:
   single seed 42, one sub-10m arm per site, 1 lane per arm hardcoded.

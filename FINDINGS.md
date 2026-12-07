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
3. ✅ RESOLVED 2026-12-06 — colab.sh now sets repo-local git identity
   (GIT_USER_NAME / GIT_USER_EMAIL env overrides) so a fresh runtime can
   commit without manual setup.
4. ✅ RESOLVED 2026-12-06 — conflict_zone_radius_m (5m) is a dead field:
   only intersection_zone_m (10m) is used by the engine. Field kept but
   annotated RESERVED; cite intersection_zone_m (10 m) in methods, not 5 m.
5. PET: validated in ssm/pet.py but never called from engine.py. Paper computes TTC + DRAC only.
6. Real-site run: Qismat 49 episodes / 2% serious; Akota 49 episodes / 6% serious. Caveats:
   single seed 42, one sub-10m arm per site, 1 lane per arm hardcoded.

7. OPEN 2026-12-06 — `release.py` reads `os.environ` for `GH_TOKEN`; Colab
   Secrets live in `userdata`. Every release call needs an extra
   `env={"GH_TOKEN": userdata.get("GH_TOKEN")}`. Fix: add
   `--token-from-colab` flag or have `colab.sh` export the secret.

8. OPEN 2026-12-06 — `release` doesn't resume interrupted runs. If the
   process dies between PR creation and check polling, re-running fails
   with "nothing to commit" (working tree clean). Should detect an
   existing open PR for the branch and jump straight to polling.
   Discovered when Colab dropped the runtime mid-release; the push + PR
   creation succeeded and only the merge needed manual completion.

9. OPEN 2026-12-07 — behavioural calibration is partial. Speed
   (`approach_speed_85_kph`) and gap acceptance (`critical_gap_mean_s`,
   `critical_gap_std_s`) ARE city-parameterised via `generate_agents()` →
   `sample_speed_mps()` / `sample_critical_gap_s()`. Braking behaviour is NOT:
   `EvasiveBrakingModel()` uses defaults, or the `--behaviours calibrated`
   override in `cli.py` uses hardcoded constants
   (`_CALIBRATED_SOFT_TTC_S=2.0`, `_CALIBRATED_HARD_TTC_S=1.0`), not fitted
   data. Paper methods must state which parameters come from the Vadodara
   profile and which are defaults.

10. RESOLVED 2026-12-07 — `make_city_behaviours(city)` renamed to
    `standard_behaviours()`. Original accepted a city, did `del city`, and
    returned the same stack — docstring lied. Now `cli._resolve_behaviours
    ('standard')` delegates to it (PR #41).

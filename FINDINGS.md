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

11. OPEN 2026-12-08 — closed-population simulation. `generate_agents()` places
    all `n_vehicles` at t=0 on the intersection arms, heading inward. None
    arrive after t=0; none respawn. Empirically on Qismat (50 vehicles,
    300s): 214 conflict events, but 149 in the first 30s, 214 in the first
    90s, ZERO in the remaining 210s. Vehicles all leave the 50m radius by
    t≈150s.

    Implications:
    - "214 conflicts per 300s" is misleading. 70% of the run is empty.
    - Conflict rate per hour cannot be extrapolated from a single burst.
    - The default N=4 (demo agents) and N=50 (arbitrary choice) are not
      calibrated to observed peak-hour volumes at either study site.
    - Paper methods must state: "conflict events reported here correspond
      to the initial convergence wave; they are not a conflicts-per-hour
      measure."

    Fix (deferred): add `--arrivals-per-hour V` to `cli.py`. Track vehicles
    exiting the scene; spawn replacements at intervals derived from V.
    Report both "conflicts in first wave" and "conflicts per simulated
    hour" separately. Requires observed peak-hour volume data for Qismat
    and Akota for calibration.

12. OPEN 2026-12-08 — detection config under-tuned. With
    conflict_radius=15m + ttc_threshold=5s, any pair at 20 m/s closing
    speed has TTC < 1s at detection → always SERIOUS. Observed on 1h
    kinematic: Qismat 5023 events (84% SERIOUS), Akota 2311 (85%).
    Standard surrogate safety literature uses 30-100m detection radius
    to catch conflicts 3-5s before impact. Fix: `--conflict-radius 100`
    (and `--intersection-zone 50`) to produce 5-15% SERIOUS distribution.
    NOT a code bug — a parameter choice. Requires literature justification
    (Pawar 2022, Mahmud 2017) not just "make numbers look right".

13. RESOLVED 2026-12-08 — TTC threshold tuning attempted, TTC<2s rejected.
    At TTC<2s (24m radius): SAFE%=0, SERIOUS%=59-71%, Qismat/Akota ratio
    1.29x (physics direction inverted). Root cause: classification defines
    SAFE as TTC>=3s, so any detection window narrower than 3s yields
    SAFE=0 identically. Detection must be wider than widest severity band.
    Corrected to TTC<5s, 60m radius (12 m/s v85 → 5s window).

14. RESOLVED 2026-12-08 — paper detection config locked, recorded in
    calibrate.PAPER_DETECTION_CONFIG. Summary:
      behaviours: calibrated (kinematic reports collision potential, 71%
        SERIOUS; calibrated brings SERIOUS to 12-21%, matching literature)
      conflict_radius: 60m (5s TTC at 12 m/s)
      intersection_zone: 60m (matches radius)
      ttc_threshold: 5s (must exceed 3s severity boundary)
      min_arm_length: 15m (filters OSM connector artifacts)
    Results at 1 hour:
      Qismat: 77,048 pair-encounters, 60% SAFE / 28% SLIGHT / 12% SERIOUS
      Akota : 41,560 pair-encounters, 51% SAFE / 28% SLIGHT / 21% SERIOUS
      Qismat/Akota ratio 1.85x (vs 1.60x expected from 4000/2500 PCU/hr)
    Key comparative finding: Qismat handles 1.85x volume at 1.75x LOWER
    serious% — busier but safer. Defensible.
    Caveat for paper: report "conflict-encounters per vehicle pass"
    (19.3 Qismat, 16.6 Akota) not raw hourly, to avoid comparison to
    literature whose "conflict event" uses wider aggregation.

5. RESOLVED 2026-12-09 — PET (compute_pet) is validated and exported but not
   wired into the engine. Verified: 0 references in engine.py/recorder.py;
   ConflictEvent has no pet_s field; CSV has no pet_s column. This is a
   deliberate scope decision, not an oversight: PET requires zone-crossing
   state (entry/exit times per agent) which the engine doesn't track.
   Methods should state: "TTC and DRAC are computed for every conflict
   event. PET is implemented and validated (compute_pet) but not applied
   to the results reported here." Aligns with Pawar 2022 (TTC+DRAC primary).
   If PET is needed in a future revision: track zone_entry_times and
   zone_exit_times per agent, add PETEvent type, add pet_s column to CSV
   or write to separate output. Estimated 3-4 hours.

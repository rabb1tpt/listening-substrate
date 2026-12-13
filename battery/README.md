# Behaviour battery: battery-01 (simulated, software track)

**Rule:** a software result can show at most that a model 'does more than its code says'. It is never evidence of ingress.

The protocol, thresholds, simulator and frozen analysis were committed before any run (commit bfe005e, 'battery-01 pre-registration'). The full spec is in protocol.yaml.

## What was tested
- Model: the stage0 reduced phase model of 74HC14 RC oscillators (f0 1500 Hz, frequency spread 0.5%). The network itself was never trained.
- Inputs and outputs: audio-band tones injected at one or two stimulus cells (s1, and a neighbour s2). The response is the phase-locking value (PLV, 0 to 1) of the cells farthest from s1 to each tone.
- Substrates:
  - cube8, fire24, earth24, air48;
  - five degree-3 random24 graphs;
  - two nulls for each substrate: uncoupled (no links) and shuffled (degree-preserving rewiring with the weights shuffled; a configuration model, as in Biswas et al.).
- Scale: 32 individuals × 4 noise trials, analysed on the 32 individual means.
- Regimes: R1 (K 20, noise 0.25; the Stage 0 value), R2 (K 150), R3 (K 150, noise 2.0).
- Behaviours: habituation (with a recovery requirement, plus dishabituation and 3 s retention reported), sensitization (at 0.2, 2 and 10 s), Pavlovian association (paired vs unpaired and vs CS-alone, tested at 0.5, 5 and 20 s), and zero-shot rhythm anticipation (an omitted beat, periodic vs jittered).
- Criteria:
  - present: mean ≥ 0.03 PLV (1 rad/s for anticipation), AND one-sample p < alpha, AND beats the uncoupled null with Hedges g ≥ 0.5;
  - wiring-specific: also beats the shuffled null;
  - alpha = 0.05/108 = 4.6e-4 (Bonferroni), 20,000-permutation tests.
- Source: Biswas, Manicka, Hoel & Levin (2021), 'Gene regulatory networks exhibit several kinds of memory', iScience 24(3):102131, doi 10.1016/j.isci.2021.102131 (verified on PMC). Their types (UCS-based, pairing, transfer, associative, consolidation) were adapted for oscillators. The habituation and sensitization criteria come from the classic behavioural literature (recalled, unverified).

## Results
- No behaviour passed in any substrate or regime (0 of 108 cells). The details are in results/battery_table.md and .csv.
- All behaviour indices were within ±0.025 PLV of zero. The closest misses were cube8 sensitization at R2 (+0.042, p 0.013) and random24-e association at R3 (+0.025, p 0.034). Neither is near the corrected alpha.
- Plato vs random: fire24 vs earth24, fire24 vs pooled random24 and earth24 vs pooled random24 showed no significant difference on any behaviour, in any regime (36 comparisons).
- The networks do respond (they pass the signal along):
  - R1: transmission 0.01 to 0.05 PLV, so four substrates are below the 'responds' line;
  - R2 and R3: 0.04 to 0.42 (cube8 is highest, since it is the shortest path).
- Not pre-registered (exploratory): at R2, fire24's response cell locked less than earth24's (PLV about 0.22 vs 0.28), with transmission 0.076 vs 0.120. That is a difference in routing, not in memory.

## Honest reading
- The null was largely predictable from the model. A phase model has no slow variable: no fatigue, no plasticity, no hysteresis state. Phase disturbances relax in roughly 1/K (about 50 ms at K 20, about 7 ms at K 150), and every test delay was at least 0.2 s. Any memory would have needed long-lived multistable locking patterns, and none appeared.
- So this run says: this code, as written, does not do more than it says. That is a clean baseline, not a finding about the substrates.
- Real 74HC14 boards do have slow variables: die self-heating, supply sag, capacitor dielectric absorption and Schmitt-threshold drift. That is where untrained habituation-like behaviour could appear on hardware. It is also why a hardware behaviour must be compared with a simulation that includes those mundane slow variables before it counts as a gap.

## Files
- protocol.yaml, bsim.py, protocols.py, run.py, analysis.py (frozen), report.py
- results/battery_results.json, results/battery_table.md, results/battery_table.csv, results/battery_summary.png
- raw/*.npz: per-run arrays (git-ignored; included in the zip)

Re-run: cd battery && ../.venv/bin/python run.py 8 && ../.venv/bin/python analysis.py && ../.venv/bin/python report.py (about 12 min on 8 cores).

## battery-02: slow classical effects (added 2026-12-13)
Protocol and frozen analysis committed before any run: commit a595f11 (battery/slow_effects/protocol_slow.yaml, slowsim.py, run_slow.py, analysis_slow.py).
- Slow effects added to each simulated cell, with a switch back to the fast-only model (slow=None reproduces battery-01 bitwise): chip self-heating plus shared board/tin warm-up and ambient drift, a load-dependent shared supply rail with ripple, three-branch dielectric absorption, and per-cell threshold and hysteresis drift. Constants are labelled [DS] datasheet-derived, [LIT] literature, or [GUESS] in slowsim.py. Sources: TI SN74HC14 datasheet (SCLS085L, RthJA 60.7 to 151.7 C/W, thresholds), Nexperia 74HC_HCT14 (DeltaICC), Vishay 40301 (dielectric absorption by dielectric), Tiwari, Electronic Design 2010 (74HC14 oscillator drift up to about 1 %/C).
- Runs: main (s=1, all regimes, 108 cells), sweep s = 0.3, 3, 10, 30, 100 (R2; R1 and R3 at s=10 and 100), warm-up ages 0, 5 min, 3 h, alphaT sign flip, and a one-component-at-a-time ablation at s=100 (the pre-registered rule: no pass anywhere, so s=100).
- Result: 0 of 488 cells passed the frozen rule. See results/slow_effects/slow_table.md, slow_table.csv, slow_summary.png.
- Re-run: cd battery/slow_effects && ../../.venv/bin/python run_slow.py main 8 (then sweep, warmup, sign, ablation) && ../../.venv/bin/python analysis_slow.py && ../../.venv/bin/python report_slow.py (about 3 hours on 8 cores).
- Limits: a phase model; how stimulus activity drives power, rail load and dielectric absorption is a guess; at large s the slow frequency shifts detune cells from the tone and transmission collapses, so those cells cannot show a behaviour in this model.


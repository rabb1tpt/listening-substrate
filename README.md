# Listening Substrate: Stage 0 part A (laptop rehearsal, simulated)

This is a method rehearsal in software. No result here is evidence of ingress. The 'hardware' is a second simulated parameter draw with a known injected effect.

## What is here
- stage0/sim: reduced model of 74HC14 RC relaxation oscillators as coupled phase oscillators (Kuramoto form), resistive coupling weighted by 1/R per the Page build rule, with frequency spread, white phase noise, temperature and supply-voltage frequency dependence. Boards: cube8, fire24, earth24 (same cubic 24-node graph, different edge-length weights), random24 control.
- Why a phase model: at 1.5 kHz with weak resistive coupling, a relaxation oscillator's state is well summarised by its phase; the readout uses edge counts and phase differences, which a phase model gives. It misses waveform shape, hysteresis-threshold detail and strong-coupling locking (a guess that this is fine for power planning, not for predicting real accuracy).
- Task: delayed XOR, y(t) = u(t-1) XOR u(t-2), 50 ms windows, logistic readout trained once at 25 C and frozen (stage0/sim/readout.py). Residual = observed minus simulated accuracy per 6-hour block.
- stage0/analysis/analysis.py: frozen analysis, committed before any data (see git log). Card rule: two-sided p < 0.025 AND |mean D| >= 0.02. Also an adjusted OLS test with temperature, battery voltage and time regressors.
- stage0/schedule/blinding.py: seeded tin/open schedule (random order within neighbouring block pairs), SHA-256 seed commit, X/Y coding, reveal step that checks the hash.
- stage0/synth: surfaces.py (accuracy vs temperature/voltage surfaces for hardware and sim draws), blocks.py (block-level Monte Carlo: diurnal temperature, tin thermal lag/offset, NiMH sag, drift, handling noise), power.py (power sweep + confounds), demo_dataset.py (one full blinded run end to end).

## Run
    python3 -m venv .venv && .venv/bin/pip install numpy scipy matplotlib networkx
    cd stage0
    ../.venv/bin/python -m schedule.blinding commit      # creates secrets/seed.txt (git-ignored) + schedule/seed.sha256
    ../.venv/bin/python synth/surfaces.py                # about 3 min on 4 cores
    REPS=1000 ../.venv/bin/python synth/power.py         # about 1 min
    ../.venv/bin/python synth/demo_dataset.py
    ../.venv/bin/python -m schedule.blinding code data/raw_blocks.csv data/data_coded.csv
    ../.venv/bin/python -m analysis.analysis data/data_coded.csv results/demo_results_coded.json
    ../.venv/bin/python -m schedule.blinding reveal results/demo_results_coded.json

## Results (fire24, 1000 reps per point; noise levels are guesses)
- MDE (80% power) under the card rule: about 0.023 accuracy at 2, 4, 6 and 8 weeks. The 0.02 margin is the binding limit; sampling noise is small (SE of mean D about 0.0006 at 4 weeks).
- Significance alone would detect about 0.004 at any of these N (about 0.005 to 0.009 with noise x3).
- False-positive rate at zero effect: 0.000 under the card rule (all N); p < 0.025 alone: 0.02 to 0.034 (plain), 0.000 to 0.004 (adjusted, which is conservative because its SE is about 2x the paired SE).
- Confounds at zero true effect, 4 weeks: none flagged under the card rule (biases stay below 0.02). But p < 0.025 alone was hit in 79% (tin 2 C warmer), 31% (5 C warmer), 28% (unregulated battery sag with swaps at the tin), 30% (both). With temperature and voltage regressors: 4%, 15%, 2%, 13%. See results/confounds.md.
- Odd point, unexplained: the 2 C offset triggers more often than 5 C. Likely the quadratic hardware-minus-sim surface crossing zero; treat as a warning that the size of a confound does not predict its bias.
- Demo run (injected +0.030): recovered +0.030 (plain) and +0.030 (adjusted), both flagged; reveal mapped X = open, Y = tin.

## Caveats
- The reduced model's delayed-XOR accuracy is near chance (0.50 to 0.55) for these parameter draws; an earlier exploratory draw reached 0.59. Real breadboard accuracy is unknown.
- Noise magnitudes (drift, handling, unmodelled) are guesses. Calibrate them in the first week of real hardware runs before freezing n.
- The demo seed has been revealed. Commit a fresh seed before any real run.

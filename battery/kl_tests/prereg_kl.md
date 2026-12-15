# kl-tests: pre-registration (written and committed before any test data were generated)

Five tests suggested by Kaufman & Levin (2026), "God Might Give It to Prince": On the Origin of Talent and the Receiver Theory
of Genius, Preprints.org, doi 10.20944/preprints202612.1538.v1 (sections 5.3, 5.2.1, 5.2.2, 4.4, 5.2.3). Software track only.
Model: the battery's reduced phase model (bsim.py, stage0 phase model of coupled 74HC14 RC oscillators, rotating frame at
f0 = 1500 Hz, sine coupling, additive phase noise), fast-only (no battery-02 slow effects). Regimes as in battery-01:
R1_page (K 20, noise 0.25), R2_strong (K 150, noise 0.25), R3_strong_noisy (K 150, noise 2.0). Substrates: cube8, fire24,
earth24, air48, random24-a..e. Nulls as in battery-01: uncoupled (same cells and I/O, no links) and shuffled (per individual a
degree-preserving rewiring with link lengths shuffled; a configuration model as in Biswas et al. 2021).
All seeds are new (91000-99999, analysis 20261215/20261216); none was used in battery-01/02 or in any pilot.

Framing. A simulation can show unexpected competence (Zhang, Goldstein & Levin's sorting algorithms are an example), so every
test below is built so that a surprise could show up: readouts are evaluated only on stimuli and individuals never used to fit
them, nothing is tuned, and each verdict compares the form against nulls. A positive result here would be a simulation result.
The separate, narrower open question, a gap between hardware and a faithful simulation, needs hardware and is not tested here.
Any hit must pass the simulator check before it is reported as a finding.

Code: battery/kl_tests/klsim.py (simulators; simulate_battery reproduces bsim.simulate bit for bit, check_klsim.py),
stimuli.py, run_kl.py (runs), analysis_kl.py (FROZEN analysis), simcheck.py (FROZEN simulator check).
Raw data: battery/raw_kl/ (git-ignored). Results: battery/results/kl_tests/.

## Test 1. Unseen regularity (sec 5.3, "the most direct test")
Question: can the substrate tell grammatical from ungrammatical tone sequences it was never fitted on?
- Grammar: Reber (1967) finite-state grammar, letters T P S X V; all 67 grammatical strings of length 3-9. Each grammatical
  string gets one length-matched ungrammatical partner by a single random letter substitution (checked ungrammatical, new).
  Split by string, stratified by length: half the pairs train, half test (seed 5301).
- Stimulus: letter = tone at s1 (battery I/O cells), detuning -8, -4, 0, +4, +8 Hz from f0 for T P S X V, amplitude 80 rad/s
  ("test"), 250 ms tone + 50 ms gap per letter. 1 s settle; strings right-aligned so every string ends at the same time;
  then a 300 ms end window with no drive. 16 individuals (eps sd 0.005) x 2 noise trials x 134 strings per substrate x kind.
- Readouts (fitted): END = state in the end window; INTEG = average over the string. Features per cell: time mean of
  exp(i(theta_j - psi)) (psi = phase of the network order parameter; real and imaginary part) and mean phase velocity minus
  own detuning (/10). Ridge regression (lambda 1 on standardised features, fixed, never tuned) on labels.
  Fit on train strings x individuals 0-7; evaluate on test strings x individuals 8-15 (unseen strings and unseen copies).
- Statistic: test AUC. Chance null: 1000 permutations of labels across train strings, refit, test AUC (one-sided).
  Real vs uncoupled / vs shuffled: paired permutation swapping the two models' standardised test scores per test string
  (2000, one-sided, real > null).
- Zero-fit metrics (no fitting at all): response-cell PLV to the active tone, mean order parameter during the string (R_seq)
  and in the end window (R_end). Per individual: mean(grammatical) - mean(ungrammatical). Two-sided: sign-flip one-sample
  (20000) and two-sample permutation vs uncoupled and vs shuffled (battery-01 helper), Hedges g.
- Input baselines (reported, effort reference): the same ridge on (a) a perfect right-aligned positional one-hot copy of the
  string, (b) bigram counts.
- Verdicts: readout "competent" = AUC >= 0.55, q_chance < 0.05, q_vs_uncoupled < 0.05, dAUC vs uncoupled >= 0.05;
  "wiring-specific" adds q_vs_shuffled < 0.05 and dAUC vs shuffled >= 0.05. Zero-fit "hit" = q_one < 0.05, q_vs_uncoupled < 0.05,
  |g| >= 0.5; wiring-specific adds q_vs_shuffled < 0.05 and |g| >= 0.5.

## Test 2. Rule density (sec 5.2.1)
Question: does any competence measure follow formal structure when interval statistics are identical?
- Stimuli: pulse trains at s1 (100 ms pulses, amplitude 250 rad/s, +2 Hz), 12 inter-onset intervals, four each of 0.2, 0.3,
  0.5 s, so every train has the same interval multiset and total length. Level 3 = rule (periodic abcabcabcabc or mirror
  abccbaabccba, 6 letter-to-interval mappings each); level 2 = rule with 1 transposition of two unequal intervals; level 1 =
  3 transpositions; level 0 = random permutation (8 draws per rule sequence per level; seed 5302). Mappings 0-2 train, 3-5 test.
  16 individuals x 300 trains, 1 trial. End window 500 ms after the last pulse.
- Zero-fit metrics: PLV_resp, R_seq, R_end. Per individual, OLS slope of the level means against level (0..3).
  Two-sided tests as in test 1 (one-sample, vs uncoupled, vs shuffled), Hedges g.
- Readout: ridge (as test 1) predicting level from END and INTEG features; fit on train mappings x individuals 0-7, test on
  test mappings x individuals 8-15. Statistic: Spearman rho(prediction, level). Chance null: 1000 permutations of levels
  across train items. Real vs nulls: item-level swap permutation (2000, one-sided).
- Verdicts: readout competent = rho >= 0.10, q_chance < 0.05, q_vs_uncoupled < 0.05, drho >= 0.10 (wiring: + vs shuffled).
  Zero-fit hit as in test 1.

## Test 3. Lesions (sec 5.2.2 and James's criterion, sec 4.4)
Question: does cutting the form release a new, specific competence the intact form lacks, beyond plain degradation?
- Forms cube8 (12 links, 8 cells) and fire24 (36 links, 24 cells). Lesions: every single-link cut, every single-cell isolation
  (the cell keeps running, all its links cut). Physical cut: no renormalisation of the remaining links. I/O cells fixed.
- Random-lesion null: 10 degree-preserving rewirings of each form (link lengths shuffled; seed 97000+), each intact plus 3
  random single-link cuts and 1 random cell isolation (40 random lesions per form).
- Battery: battery-01 protocols and frozen indices (habituation, sensitization, association, anticipation; transmission
  reported), 32 individuals x 4 trials, all three regimes, common random numbers across lesions (new seeds 98000+).
- Statistics per lesion x behaviour: delta = lesioned - intact (paired by individual); one-sided sign-flip p_up (20000);
  dz = mean/sd. "Present" uses battery-01's rule with nominal 0.05 (mean >= min effect, one-sample p, vs uncoupled p,
  g >= 0.5, transmission >= 0.03, plus recovery / CS-alone checks).
- Verdict: "release" = q_up < 0.05 (BH within the Plato-lesion family; the random family gets its own BH), delta >= battery
  minimum effect (PLV 0.03, velocity 1.0 rad/s), dz >= 0.5, present in the lesioned form and NOT present intact.
  "Specific" = a release in exactly one behaviour for that lesion. Comparison with the null: number of releases and
  the delta distributions (Plato vs random lesions, two-sided permutation of mean delta, BH over cells).

## Test 4. Effort ledger (sec 4.4, Levin's "delta between the effort put into an embodiment and the competencies that are observed")
Descriptive, no hypothesis test. effort_ledger.yaml lists every hand-set design constant, every tuned parameter (planned: none),
every pilot or tuning run, and the readout budget. The report puts next to each competence result: readout parameters fitted
(features + 1), training samples, label-null refits, simulated seconds of compute; and the deltas
competence(real) - max(competence of nulls) and AUC(real) - AUC(input baselines).

## Test 5. Multiples (sec 5.2.3)
Question: do independent copies of the same form converge on the same locking pattern more often than chance?
- Free-running copies (no drive): 8 individuals (frequency draws) x 8 initial conditions = 64 copies per form; K in
  {20, 40, 80, 150}, noise 0.25; 10 s settle, 5 s measured, phases sampled every 5 ms.
- Pattern: partition of cells into locked clusters (pairwise PLV of theta_i - theta_j >= 0.95, connected components).
- Statistic: A_diff = mean adjusted Rand index over pairs of copies from different individuals (A_same reported for
  same-individual pairs; exact-match rate reported).
- Nulls: combinatorial (each copy's cell labels permuted independently, cluster sizes kept; 1000, one-sided) and structural
  (39 degree-preserving rewirings, 64 copies each, same frequency draws; two-sided empirical p of A_diff_real against the
  39 rewired A_diff values). Uncoupled reported.
- Verdicts: "multiples" = q_comb < 0.05, A_diff - comb-null mean >= 0.05, at least 25 % of copies show a nontrivial
  partition (not all-singletons, not one cluster). "Form-specific" adds q_rewired < 0.05 and |A_diff - rewired mean| >= 0.05.
- Expected caveat, stated in advance: beating the combinatorial null follows from local coupling (neighbours lock together),
  so it is not a surprise by itself; the form-specific comparison is the one that could surprise. The hardware-vs-simulation
  version of multiples needs hardware and is not run.

## Correction
BH (Benjamini-Hochberg) within each test family over all its primary p values: test 1 (readout chance, vs uncoupled, vs
shuffled for 27 cells x 2 readouts; zero-fit one-sample, vs uncoupled, vs shuffled for 27 cells x 3 metrics), test 2 (same
layout), test 3 (Plato lesions x 4 behaviours x 3 regimes; random family separately), test 5 (comb and rewired p for 36 cells).
A global BH over all primary p values is also reported (min q).

## Simulator check (frozen in simcheck.py)
Every hit is rerun with dt halved (0.5 ms, Euler-Maruyama) and with the stochastic Heun integrator (1 ms), and re-analysed
with the same code. A hit survives only if, in both variants, its criteria hold with raw p < 0.05 (single cell) and its effect
keeps its sign and is at least 50 % of the original. Only survivors are reported as findings; all hits are listed either way.

## Honesty rules
Report every number, including nulls and failures. If a hit is a direct consequence of the model's simplicity, say so.
Anything changed after data are seen is labelled exploratory and kept apart from these verdicts.

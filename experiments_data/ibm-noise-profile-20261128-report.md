# IBM noise-profile comparison

Read-only provider calibration retrieval. No circuits were submitted and no QPU time was consumed.

Snapshot set: `20261128T201817-0500`. All values describe provider estimates, not observed fault labels.

| Backend | Saved calibration | Latest calibration |
|---|---|---|
| ibm_marrakesh | 2026-11-22 13:17:23-05:00 | 2026-11-28T19:50:49-05:00 |
| ibm_fez | 2026-11-12T18:35:50-05:00 | 2026-11-28T19:35:28-05:00 |
| ibm_kingston | 2026-11-12T17:56:52-05:00 | 2026-11-28T20:04:09-05:00 |

## Usable calibration medians

| Metric | Marrakesh saved / latest | Fez saved / latest | Kingston saved / latest |
|---|---:|---:|---:|
| T1 (microseconds) | 171.2 / 156.6 | 134.3 / 129.9 | 250.8 / 272.5 |
| T2 (microseconds) | 96.85 / 80.66 | 99.71 / 95.15 | 147.7 / 138.3 |
| Readout error (%) | 1.819 / 1.678 | 1.221 / 1.08 | 1.123 / 0.9583 |
| SX error (%) | 0.03807 / 0.03596 | 0.02843 / 0.03084 | 0.02589 / 0.02572 |
| X error (%) | 0.03807 / 0.03596 | 0.02843 / 0.03084 | 0.02589 / 0.02572 |
| CZ error (%) | 0.2874 / 0.2763 | 0.2442 / 0.2447 | 0.1839 / 0.1792 |
| Provider init error (%) | 0.2977 / 0.3213 | unreported / 0.218 | unreported / 0.1964 |
| Reset error (%) | unreported / unreported | unreported / unreported | unreported / unreported |
| Reset duration (microseconds) | 2.72 / 2.72 | 1.684 / 1.684 | 2.212 / 2.212 |

## Coverage and connectivity

- ibm_marrakesh: CZ couplers 176 -> 176; added 0 / removed 0. Flagged errors: sx_error: 5 -> 4, cz_error: 1 -> 1.
- ibm_fez: CZ couplers 176 -> 176; added 0 / removed 0. Flagged errors: sx_error: 3 -> 1, cz_error: 1 -> 1.
- ibm_kingston: CZ couplers 176 -> 176; added 0 / removed 0. Flagged errors: sx_error: 4 -> 2, cz_error: 4 -> 4.

## Figures

![overview](ibm-noise-profile-20261128-overview.png)

![paired-changes](ibm-noise-profile-20261128-paired-changes.png)

![distributions](ibm-noise-profile-20261128-distributions.png)

![qubit-maps](ibm-noise-profile-20261128-qubit-maps.png)

## Interpretation limits

- Per-snapshot medians use that snapshot's usable cohort; paired CSV deltas use the same component at both dates.
- Error values >=1 and nonphysical durations/coherence are flagged and excluded from usable summaries, never silently converted to zero.
- Null values remain unreported. Absence of reset error, leakage or crosstalk estimates does not imply those channels are zero.
- CZ reverse signatures collapse to one physical pair using their maximum. The raw properties retain original gate records.
- The November 22 Marrakesh profile retains older instruction signatures/reset timing. Its reset-duration comparison is therefore qualified.
- Two snapshots show calibration changes, not a measured drift distribution or causal explanation of logical failures.
- Scalar gate errors do not determine physical X/Y/Z rates. Validate a routed noise model against held-out detector correlations and logical outcomes.

All 4 historical comparisons, exact parameter timestamps, raw provider payloads, SHA-256 fingerprints and paired CSV are preserved with the snapshot set.

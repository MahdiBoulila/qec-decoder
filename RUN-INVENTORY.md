# Experiment provenance audit — November 5, 2026

This inventory separates the origin of measurement data from classical decoding. PyMatching always ran locally in these experiments.

## Project checklist — updated December 1, 2026

### Completed

- [x] **PDF batch extraction pipeline** (`pdf_extract.py`). Batch-extract text from PDF research papers with layout-aware pdfplumber + pypdf metadata. Outputs per-PDF markdown, `manifest.json`, and optional `ALL_EXTRACTED.md` combine mode. Tested on 6 arXiv papers (400K chars). See README.
- [x] Retrieve fresh November 28 calibration profiles for Marrakesh, Fez and Kingston; compare four saved snapshots with matched-component deltas, coverage flags, distributions and coupling maps. Metadata retrieval consumed no QPU time.
- [x] Publish the source files to the private [qec-decoder repository](https://github.com/MahdiBoulila/qec-decoder). Clone it into a clean checkout, boot the Observatory in `qiskit-env`, and verify the six built-in Stim demos and a shot replay.
- [x] Run the X/Z memory sweep in Stim at distances 7, 9, and 11. On IBM, retrieve the distance-7 pilots and their calibration and job metrics. See the [memory sweep and pilots](#november-11-2026-x-and-z-memory-at-distances-7-9-and-11).
- [x] Load and visualize the Sycamore hardware archive, save and load 256 original distance-7 Pauli+ records, and generate a local SI1000 dataset. Run initial same-shot, same-model Sycamore decoder comparisons and record published decoder benchmarks. See the [archive explorer](#original-pauli-subset-and-sycamore-explorer) and the [literature registry](#november-10-alphaqubit-and-decoder-literature-registry).
- [x] Complete the IBM ancilla preparation comparison at 50,000 shots per arm, distance, logical basis, and round count (3, 5, 7). Across the tested conditions, randomized preparation increased decoded failures by 0.46 percentage points at distance 3. The distance-5 interval includes zero. See the [full comparison](#50000-shots-per-condition-for-ancilla-preparation-at-distances-3-and-5).
- [x] Replay and score the 1.2 million IBM ancilla shots by distance, basis, duration, and schedule. Check whether a per-round fit is supported. See the [saved-shot analysis](#ancilla-schedule-and-per-round-analysis).
- [x] Verify IBM ancilla reuse support on the Open Plan and compile a shared-ancilla example for Marrakesh. See the [hardware feasibility check](#ancilla-reuse-on-hardware).
- [x] Build a 156-qubit distance-9 source schedule with five shared ancillas, verify its modeled fault distance in both bases, and compile both circuits for Marrakesh.
- [x] Trace the five-fault witnesses through both saved native circuits, verify their detector cancellation independently, and test degree-aware ancilla placements.
- [x] Instrument routing to associate native fault locations with moving source states; test calibration-weighted placements, three additional reuse sets/extraction schedules, and ancilla-only transport. All tested d9 routes still admit shorter logical faults.
- [x] Compile and validate short d3/d5 X/Z memory circuits, refresh Marrakesh calibration, and complete a 24,000-shot hardware pilot at 1/2/3/5/7 rounds with physical preparation/readout controls. The pilot used 10 QPU seconds. Decoded stationary-LER fits are unreliable; see the November 22 short-memory results below.

### Next

1. [ ] **Top priority: explore noise profiles across quantum machines.** Compare time-stamped IBM calibration snapshots first, then other accessible providers where comparable characterization is available. Inventory one- and two-qubit gate errors/durations, T1/T2 and idle exposure, asymmetric readout, reset behavior, leakage, crosstalk, and drift where reported or independently measurable. Preserve missing values and distinguish provider estimates from experimentally inferred channels; scalar gate errors do not identify X/Y/Z fault rates. Test whether each profile predicts held-out detector statistics and logical failures, including the compiled routing operations, before using it to choose placements or decoder weights.
2. [ ] Study the coupling graph and candidate routing schedules before extending the distance-9 layout search. All-pairs shortest distances and path counts are computed for the saved November 12 Marrakesh graph. Compare near-shortest, calibration-weighted alternatives and track logical-state movement, idle time, and routed fault witnesses in both bases.
3. [ ] Improve the completed short d3/d5 baseline: preserve circuit distance through routing, include routed-noise decoder weights, and revisit stationary LER only after resolving the short-duration model mismatch. The pilot reduced d3 CZ count but increased d5 CZ count relative to the historical hardware circuits. Keep physical SPAM controls separate from encoded-memory preparation/readout effects.
4. [ ] Extend the same-shot Sycamore benchmarks to more patches and durations using a common detector error model. Compare ordinary and correlated PyMatching, belief matching, and local tensor contraction where tractable. Record setup time, batch throughput, and single-shot latency separately. Archived tensor-network predictions provide accuracy comparisons on larger cases.
5. [ ] Prototype a small IBM dynamic-circuit recovery experiment using a causal syndrome history. Verify the conditional recovery in simulation, then measure feedback latency and logical outcomes on hardware.
6. [ ] Build a history-aware neural decoder baseline with explicit detector coordinates and final-readout boundaries. Train on the local SI1000 dataset and score on held-out shots against ordinary and correlated PyMatching. Keep AlphaQubit as a published reference pending a verified runnable release.
7. [ ] Co-design routing and extraction ordering to remove correlated faults aligned with logical strings. Native-gate/state provenance is now captured, but degree-aware/calibration-aware placement and ancilla-only transport still admit five-fault logical errors. Next constrain ancilla transport faults and extraction hook orientation, then certify a circuit-distance lower bound in both bases before calling a route distance nine.
8. [ ] Refresh IBM QPU usage and verify extra-credit eligibility before scheduling a larger hardware sweep. The November 22 pre-pilot check showed 145 QPU seconds remaining; the new pilot consumed 10 seconds (135 expected afterward, pending another live usage check). IBM Quantum Credits, IQM Resonance, and AWS research credits were reviewed as possible sources of additional hardware access.

| Experiment | Measurement origin | Circuits/shots | Status |
|---|---|---|---|
| Initial repetition-code example | Noisy Stim simulation | Distance 3, 3 rounds; 10,000 shots | Completed |
| Repetition-code sweep | Noisy Stim simulation | Distances 3/5, rounds 1/3/5; 10,000 shots per case | Completed |
| Repetition translation check | Ideal Qiskit Aer simulation | Distance 3, 3 rounds; 256 shots | Completed |
| Repetition-code IBM job | Real IBM `ibm_fez` hardware | Distance 3, 3 rounds; 256 shots | Completed, results retrieved |
| Surface-code IBM smoke test | Real IBM `ibm_marrakesh` hardware | Distance 7 source patch, 7 rounds, logical-Z memory; exactly 10 shots | Completed; [report](runs/ibm-surface-d7-10shots/report.md) |
| Surface-code IBM 100-shot comparison | Real IBM `ibm_marrakesh` hardware | Byte-identical compiled circuit and execution options to the 10-shot test; exactly 100 shots | Completed; [comparison](runs/ibm-surface-d7-10-vs-100/report.md) |
| Surface-code IBM 1,000-shot comparison | Real IBM `ibm_marrakesh` hardware | Same compiled circuit/options; exactly 1,000 additional shots | Completed; appended inside existing 100-shot and comparison files |
| Surface-code baseline sweep | Noisy Stim simulation | Distance 7, rounds 3/7/11, X/Z memory; 10,000 shots per case | Completed |
| Surface-code translation checks | Ideal Qiskit Aer simulation | Distance 7, 7 rounds, X/Z memory; 256 shots per basis | Completed |
| PyMatching 2 option comparison | Reuse of saved surface-code Stim shots | Ordinary/correlated, packed/unpacked | Completed; no new quantum executions |

Initial repetition runs exist under both the original `.venv` and `conda-2026-11-04` directories. These are reruns with the same circuit/seed settings, not independent evidence to pool without checking provenance.

## Actual hardware result

Job ID: `dbllarl8mdtc73d6d5p0`. See [the retrieved JSON](runs/conda-2026-11-04/ibm-d3/benchmark-pymatching.json) and [measurement audit](runs/conda-2026-11-04/ibm-d3/audit.json).

The device executed the five-qubit repetition circuit, including repeated ancilla measurements and reset. The circuit contained no decoder-directed data recovery. Stim's simulated noise instructions were removed before QPU execution. PyMatching weights came from the input Stim noise model, rather than an IBM-calibrated model.

There were 126 fired detector checks across 2,048 opportunities, distributed across 59 shots. All 256 measured logical observables and all 256 predicted logical flips were zero. Thus ordinary decoding and an always-predict-no-flip baseline each had zero observed logical failures. Correlated matching replay also had zero failures. This small hardware sample cannot establish a decoder advantage.

The later distance-7 IBM smoke test is job `dbmbrgt8ft8s738uj9ag` on `ibm_marrakesh`: exactly 10 shots, with 5/10 uncorrected logical errors, 7/10 ordinary matching failures and 6/10 correlated matching failures. Generic routing produced 6,345 CZ gates and depth 1,525; the actual routed circuit passed a 10-shot ideal validation before submission. The model weights do not include the extra routed hardware noise, and no preserved circuit-level distance or decoder advantage is established. See [hardware report](runs/ibm-surface-d7-10shots/report.md).

The previously reported distance-7 improvements (1.31% to 0.68% for X memory, 0.99% to 0.55% for Z memory at seven rounds) remain **simulation** results on the same saved shots; they must not be attributed to this hardware trial.

The subsequent 100-shot hardware job is `dbmcdbu74qds73ds2410`. It produced 53/100 uncorrected logical errors, 56/100 ordinary matching failures, and 50/100 correlated matching failures. The comparison script verifies identical backend, compiled QPY fingerprint, source circuit and execution options between the 10- and 100-shot jobs. Separate execution times leave possible hardware drift; more shots narrow sampling uncertainty and do not change the correction policy. See [10-versus-100 report](runs/ibm-surface-d7-10-vs-100/report.md).

The 1,000-shot job `dbmcp6l8mdtc73d7o9rg` completed on the same backend with the identical compiled circuit and options. It produced 493/1,000 uncorrected logical errors, 489/1,000 ordinary matching failures, and 494/1,000 correlated matching failures. Detector-event fraction was 43.322%; reported QPU usage was 3 seconds. Results and losslessly compressed raw records are under `additional_experiments.shots1000` in the existing 100-shot manifest, and `additional_trials.shots1000` in the existing comparison JSON. No new files were added for this experiment. The existing comparison report now includes all three shot counts.

## November 9: 1% model and hardware reruns

The same saved compiled distance-7 source circuit was submitted again on `ibm_marrakesh`. Only the decoder prior changed to 0.01; native noise was not controlled and no Pauli faults were injected. Each shot has seven syndrome rounds, 385 measured bits and 336 detector entries. All three jobs completed and their raw records and execution calibrations were retrieved.

| Shots | IBM job ID | Uncorrected failures | Ordinary matching | Correlated matching | Detector fraction |
|---:|---|---:|---:|---:|---:|
| 10 | `dbp684oqtr0c738dqr30` | 4 | 6 | 6 | 44.82% |
| 100 | `dbp688tt7fqc7388r5i0` | 49 | 54 | 49 | 44.42% |
| 1,000 | `dbp68ctt7fqc7388r5m0` | 489 | 485 | 506 | 44.79% |

Reported QPU usage was 2, 2 and 3 seconds respectively. These near-50% logical failure rates establish no decoder advantage. The heavy routing and unmatched noise model remain material limitations. This is offline decoding, not active in-circuit data correction.

All three execution calibrations report median T1 163.68 microseconds, T2 92.88 microseconds, readout error 1.660%, and two-qubit gate error 0.2679% (provider calibration updated November 9 at 18:48 Eastern). These are provider estimates, not observed X/Y/Z fault frequencies. Job records are stored under `additional_experiments.p010-10`, `p010-100`, and `p010-1000` in the existing 100-shot manifest, with losslessly compressed raw data. The existing comparison report contains Wilson intervals and both historical and new priors.

The local p=0.01 sweep used 10,000 simulated shots for each X/Z memory at 3, 7 and 11 rounds. Results and raw samples are appended under `additional_sweeps.p010` in the existing sweep JSON. The PyMatching performance comparison is appended under `additional_comparisons.p010`. Packed and unpacked predictions agree for all six cases. The local observatory exposes these simulated records alongside the hardware data and clearly labels their provenance. No new files were added.

## Meaning of the hardware result fields

- `failures`: number of shots for which predicted logical-observable flips disagreed with measured observable flips relative to the ideal reference.
- `logical_error_per_shot`: failures divided by shots. This is a logical-result metric, not the fraction of physical gates/qubits that failed.
- `wilson_95_interval`: binomial Wilson score interval. Zero observed failures in 256 shots gives an upper endpoint of about 1.48%; it does not establish zero true error probability.
- `raw_observable_error_per_shot`: logical-observable flips before decoder adjustment. In this circuit the observable is the last data measurement, not the complete data bitstring or a majority vote.
- `detector_event_fraction`: fired detector entries divided by all detector entries. This is not the fraction of shots with an event and not an inferred physical error probability.
- `decoder_build_seconds`: local time to derive the detector error model and construct/configure the matching graph.
- `decode_seconds`: local batch decode wall time, excluding QPU execution, queueing, retrieval, and measurement-to-detector conversion.
- `decode_shots_per_second`: shots divided by that batch decode time. It is amortized throughput, not a single-shot or per-round feedback deadline measurement.
- `num_qubits=5`: three data qubits and two syndrome ancillas in this legacy circuit.
- `num_detectors=8`: two initial boundary checks, four inter-round checks and two final boundary checks per shot.
- `num_measurements=9`: six ancilla results plus three final data measurements per shot.
- `source=ibm`: the shot records came from IBM hardware. The decoder itself ran locally.
- `circuit_metadata={}`: no custom circuit metadata was present in the returned result.
- `scheduler_timing=null` and `stretch_values=null`: those optional compilation details were not populated; these values do not indicate a zero-duration circuit or failed execution.

Sources for optional metadata: [IBM circuit timing](https://quantum.cloud.ibm.com/docs/en/guides/qiskit-runtime-circuit-timing), [IBM Sampler results](https://quantum.cloud.ibm.com/docs/guides/sampler-input-output).

<!-- alphaqubit-literature-review -->

## November 10: AlphaQubit and decoder literature registry

AlphaQubit was **not deployed**. The [2024 paper](https://www.nature.com/articles/s41586-024-08148-8) supplies architecture pseudocode; an official runnable release with trained weights was not located in the reviewed sources. The [independent reference implementation](https://github.com/friedy10/friedyqubit) explicitly disclaims affiliation and reproduction of the paper's accuracy. AlphaQubit 2 is a distinct later architecture: [arXiv v2, March 11, 2026](https://arxiv.org/html/2512.07737v2). Its throughput result does not establish an IBM feedback integration.

The database is stored under `literature_database` in the existing [comparison JSON](runs/pymatching2-comparison/comparison.json). It contains 10 decoder/variant entries, 17 scoped benchmark observations, 9 source entries, availability assessments, integration requirements and a metric policy. This is a curated starting set, not an exhaustive state-of-the-art ranking. Tesseract is catalogued as an official open-source candidate; numeric points were not extracted for it. Missing values are null, never fabricated zeroes.

The original Nature PDF was retrieved and losslessly archived **inside that same JSON**, at `literature_database.paper_archives.alphaqubit-2024`, using gzip/base64 with a SHA-256 checksum and CC BY 4.0 attribution. Its decompressed size is 5,849,106 bytes. This preserves the paper without adding a file. The original can also be read via the [publisher PDF](https://www.nature.com/articles/s41586-024-08148-8.pdf). The [readable benchmark report](runs/pymatching2-comparison/report.md#decoder-literature-database) is generated from the registry.

From the `qec-pipeline` directory in `qiskit-env`:

```powershell
python -B compare_pymatching.py --literature
python -B compare_pymatching.py --literature-decoder alphaqubit
python -B compare_pymatching.py --literature-decoder alphaqubit2-rt --literature-json
```

These commands read saved literature and run no quantum experiments. JSON output omits embedded PDF bytes while retaining archival metadata. Existing local benchmark records were preserved and fingerprinted. The existing simulator/IBM decoder selection still offers its previously implemented decoders; this task does not add a misleading AlphaQubit option.

Before a neural decoder can be evaluated on our data, it needs a verified implementation/checkpoint, a mapping for our d7 geometry, detector ordering, basis and final-readout boundaries, and independent held-out validation. Training and evaluation must use disjoint samples; hardware splits should account for acquisition/job boundaries. Compare predictions on identical held-out shots with ordinary and correlated matching, reporting failures, uncertainty, paired disagreements and timing separately. A logical-flip predictor alone does not supply the per-data-qubit recovery needed for correction graphics or active feedback.

Published per-cycle rates and our seven-round IBM per-shot failure probabilities have different definitions. Keep them separate. For a stationary independent parity-flip memory model, `P(R) = (1 - (1 - 2e)^R)/2`; dividing a large failure probability by seven is not a valid substitute for a per-round fit. Throughput, final inference latency and QPU measurement/transport/feedforward latency are separate metrics. Dedicated TPU/FPGA results do not become speeds attainable by our local Python process.

<!-- sycamore-dataset-download -->

## November 10: Sycamore memory dataset downloaded

Downloaded the official [Zenodo dataset, DOI 10.5281/zenodo.6804040](https://zenodo.org/records/6804040) to `runs/sycamore-memory/google_qec3v5_experiment_data.zip` (315,490,804 bytes). Official MD5 `a7fd8b481c3087090093106382dc217d` matched; every ZIP member passed CRC validation. SHA-256: `ef569742126b305e163cc7fccbf6275e03bdd54d090dffb1aef12a78af0a74c4`.

The archive contains 2,095 members totalling 548,415,888 uncompressed bytes, including an additional repetition-code experiment. It remains compressed. No downloaded code was executed and no decoder benchmark was run. Provenance, the complete archive README and the surface-code configuration inventory are stored in `literature_database.datasets.sycamore-memory-6804040` in the existing comparison JSON.

Verified directly from the archive: 130 surface-code configurations, 50,000 shots each, for 6,500,000 surface-code shots. There are four distance-3 patch locations and one distance-5 patch, both X/Z memory bases, and 13 durations (1,3,...,25 syndrome rounds). Measurement and detector file dimensions agree with their circuit annotations; actual observable labels contain one binary entry per shot. These are Google hardware measurements, distinct from our IBM runs. The stored model circuits approximate hardware noise; simulated noise models are not the measurement source.

This is a particular study design, not a universal standard. Varying durations and testing both bases are common memory-benchmark practices; patch counts, odd-only round counts and 50,000 shots are chosen settings. The AlphaQubit study fits per-round errors over durations 3,5,...,25 (excluding the one-round case). Later Willow work uses different durations. For new neural decoders, preserve held-out shots and apply the even-trained DEM only to odd shots, and vice versa, as recommended by the archive README. The supplied historical decoder predictions can be compared without possessing their internal decoder implementation, but are not local runtime measurements.

<!-- si1000-original-data-availability -->

## November 10: Original SI1000 sample availability check

The user requested the original authors' SI1000 Stim-simulated samples and explicitly declined generated or third-party substitutes. The complete public `gdm-qec` listing was inspected: 601 objects, comprising the README and 600 Pauli+ shards across distances 3/5/7/9/11 and train/eval/test splits. No SI1000-named sample objects were present. The README labels this release Pauli+; its total sample-release size is approximately 11.9 TB. Pauli+ and SI1000 are different models.

The [AlphaQubit data-availability statement](https://www.nature.com/articles/s41586-024-08148-8) links the Pauli+ simulation release and the Sycamore hardware dataset. An original SI1000 raw-sample download was not located in the reviewed public release. This does not establish that the authors have no additional unpublished data.

The original authors' [release README](https://storage.googleapis.com/gdm-qec/README) and complete lightweight object manifest were downloaded into `literature_database.datasets.gdm-qec-release` inside the existing comparison JSON, with the SI1000 request assessment recorded there. No SI1000 samples were downloaded or generated, and no Pauli+ shards or third-party datasets were substituted. No additional files were created for this availability check. Obtaining the exact original SI1000 samples requires an author-provided release link or access arrangement.

<!-- local-si1000-and-repository-review -->

## November 10: Local SI1000 dataset and repository review

Created our own SI1000 memory samples in `local_datasets.si1000-v1` in the existing [sweep JSON](runs/surface-d7-baseline/sweep/benchmark.json). This is a local, Pauli-only Stim simulation, not original AlphaQubit data or hardware observations. The 12 unchanged X/Z circuits come from [Craig Gidney's published circuit archive](https://zenodo.org/records/7487893), DOI 10.5281/zenodo.7487893, CC BY 4.0; archive and individual circuit checksums are retained. The source circuits use the superconducting-inspired SI1000 model, including its nonuniform gate, idle, measurement and reset noise. They are not our earlier uniform-noise generator relabelled as SI1000.

Parameters: distances 3, 5, 7; rounds equal to distance; both X/Z memory bases; p=0.001 and p=0.003; 50,000 shots per configuration. Each configuration has separately seeded train/validation/test streams of 30,000/10,000/10,000 shots, for 600,000 shots total. This initial set has one duration per distance, so it does not support a multi-duration per-round decay fit. It has no analogue I/Q, leakage or crosstalk channels. Ancilla resets follow the published circuits; this is not an ancilla-reset ablation.

All 36 splits passed payload checksums, regenerated detector/label checksums and tensor-shape checks. Every source circuit passed a 64-shot ideal detector/logical check. Raw measurements are stored losslessly as little-endian packed bits with compressed NumPy payloads inside the existing JSON. Stim/NumPy versions, seeds and circuit hashes are saved; exact seeded reproduction assumes compatible simulator versions and execution behavior. No new files were created.

Test-set baselines (10,000 identical shots per row; all values are failures per shot, not fitted per-round rates):

| Distance / rounds | Basis | SI1000 p | Raw failures | MWPM failures | Correlated failures |
|---|---|---:|---:|---:|---:|
| 3 / 3 | X | 0.001 | 506 | 32 | 38 |
| 3 / 3 | Z | 0.001 | 529 | 34 | 30 |
| 3 / 3 | X | 0.003 | 1413 | 271 | 265 |
| 3 / 3 | Z | 0.003 | 1381 | 303 | 291 |
| 5 / 5 | X | 0.001 | 1206 | 10 | 10 |
| 5 / 5 | Z | 0.001 | 1150 | 13 | 9 |
| 5 / 5 | X | 0.003 | 2746 | 233 | 201 |
| 5 / 5 | Z | 0.003 | 2757 | 258 | 211 |
| 7 / 7 | X | 0.001 | 1958 | 4 | 0 |
| 7 / 7 | Z | 0.001 | 1997 | 7 | 3 |
| 7 / 7 | X | 0.003 | 4024 | 189 | 105 |
| 7 / 7 | Z | 0.003 | 3911 | 171 | 97 |

Full benchmark records include per-shot error rates, Wilson intervals and host decoding timings. A zero-failure row is not evidence of zero logical error. Different distances also use different durations, so do not treat this table as a same-duration scaling benchmark.

To regenerate under a new dataset key, from `qec-pipeline` in `qiskit-env`:

```powershell
python -B sweep.py --out runs/surface-d7-baseline/sweep --si1000-dataset-key si1000-v2 --distances 3 5 7 --bases x z --si1000-noises 0.001 0.003 --split-shots 30000 10000 10000 --seed 20261110
```

Existing keys are rejected, preserving saved samples. SI1000 mode uses the pinned circuits' duration (rounds=distance), `--si1000-noises`, and `--split-shots`; the earlier uniform sweep's `--noise`, `--rounds` and `--shots` are not its settings.

A geometry-aware training loader is available in the existing sweep module:

```python
# Read a saved configuration and build decoder inputs separately from its held-out answer labels.
import json
from pathlib import Path
from sweep import si1000_training_arrays
saved = json.loads(Path("runs/surface-d7-baseline/sweep/benchmark.json").read_text(encoding="utf-8"))
case = saved["local_datasets"]["si1000-v1"]["cases"][0]
arrays = si1000_training_arrays(case, "train")
inputs, labels = arrays["inputs"], arrays["labels"]
```

Input arrays: ancilla measurements `[shots, rounds, d^2-1]`; detector events `[shots, rounds+1, d^2-1]`; a detector-presence mask `[rounds+1, d^2-1]`; stabilizer coordinates `[d^2-1, 2]`. The extra frame preserves final-boundary detector checks. Initial/final absent checks are masked rather than presented as measured zeroes. Labels `[shots, 1]` are logical flips and are not included in the inputs. Full final data measurements remain in the archival payload for audit, not in the returned input dictionary. Detector mapping uses coordinates and measurement-record support, not an assumed flat reshape. Our earlier IBM p=1% decoder assumptions and saved experiments were unchanged.

### Review of shizi-dai/AlphaQubit

Reviewed commit `8d0adb7378596c6a09fc7f0ee73da804408d8ebf` of the [requested repository](https://github.com/shizi-dai/AlphaQubit). It is an MIT-licensed independent reconstruction. Its README reports no loss improvement after about 120 epochs; it does not establish the paper's reported accuracy. A 2.1 MB independent `AlpfaQubit/test.pth` exists but was not loaded or treated as official weights. No repository source or training script was executed.

Static review findings:

- [Transformer lines 171, 279, 584 and 638](https://github.com/shizi-dai/AlphaQubit/blob/8d0adb7378596c6a09fc7f0ee73da804408d8ebf/SyndromeTransformer/SyndromeTransformer.py#L638): `torch.tensor(existing_tensor)` detaches copies from the existing computation graph, including the decoder state before readout. Upstream gradient flow is broken through those operations. This needs repair and a gradient test before trusting training.
- [Data preparation](https://github.com/shizi-dai/AlphaQubit/blob/8d0adb7378596c6a09fc7f0ee73da804408d8ebf/AlpfaQubit/dataPreparation.py#L74): detector columns are concatenated beside measurements without spatial/time remapping. In the downloaded d5/r3/Z hardware example, the first 24 detector columns represent 12 checks at t=0 and 12 at t=1; they are not one complete 24-ancilla round. Final-boundary checks also need explicit handling.
- [Training setup](https://github.com/shizi-dai/AlphaQubit/blob/8d0adb7378596c6a09fc7f0ee73da804408d8ebf/modelTrain_BZ_d5.py#L131): defaults target d5/Z with 24 checks, and the random split has no locally seeded generator. Adapting to d7, reproducing splits and validating checkpoints requires additional work.

The repository remains undeployed. Next checks for a repaired reconstruction: verify nonzero upstream gradients; overfit a tiny synthetic batch; then compare held-out logical failures with ordinary/correlated matching on identical records. This review does not attribute a published AlphaQubit accuracy to this repository.

Two-fold cross-validation means train/tune on half A and evaluate on B, then train/tune on B and evaluate on A. Each prediction is held out from the model that produced it. The AlphaQubit hardware study uses even/odd shot halves, with validation inside the training half. Our local dataset instead uses a fixed three-way split, preserving the test set for future decoder comparisons.

<!-- pauli-plus-prefix-inspection -->

## Original AlphaQubit Pauli+ release: verified sample format

The [paper's data-availability statement](https://www.nature.com/articles/s41586-024-08148-8) links the [Pauli+ release](https://storage.googleapis.com/gdm-qec/README) and [Sycamore hardware archive](https://zenodo.org/records/6804040). The former is accessible via the public Google Cloud Storage object endpoint; the paper's `storage.mtls.cloud.google.com` browser URL is not needed to retrieve public objects. The release README lists distances 3/5/7/9/11 and 100M train, 5M eval, and 5M test samples per distance. The full object listing totals 11.9 TB.

Verified that HTTP range reads work on original object `pauliplus--d=7--split=test.tfrecord-00008` (generation 1725960752042825, 9,269,404,356 bytes). A bounded 256 KiB prefix returned HTTP 206 and was enough to parse the first gzip-compressed TFRecord example in memory without installing TensorFlow. The sample has `[26,48]` float32 arrays for detector events, stabilizer measurements and their two companion leakage channels, plus a `[7]` uint8 equivalent-logical-measurement vector. This is 48 check positions over 25 rounds plus the final boundary in the inspected record. The README uses the first logical entry for scoring. The source loader also supplies stabilizer coordinates. Shapes describe this inspected record; do not assume identical duration in every record without checking.

For distance 7 alone: train is 100 shards (1.857 TB), eval is 10 shards (92.85 GB), and test is 10 shards (92.86 GB). The smallest d7 test shard is about 9.27 GB. Only schema/provenance from the bounded read was saved in `literature_database.datasets.gdm-qec-release.d7_original_prefix_inspection`; no full Pauli+ shard was downloaded. Pauli+ has leakage and richer readout information than our local Pauli-only SI1000 data. The Sycamore ZIP contains measured hardware data, and the locally generated SI1000 dataset is a separate simulation artifact.

<!-- original-pauli-subset-and-sycamore-explorer -->

## Original Pauli+ subset and Sycamore explorer

The Pauli+ subset contains the first 256 complete records from the authors' distance-7 test shard `pauliplus--d=7--split=test.tfrecord-00008`. A 6 MiB range request returned HTTP 206. Each retained frame passed its original TFRecord length and payload checksums. The records are saved with the source object generation and SHA-256 in the existing [literature JSON](runs/pymatching2-comparison/comparison.json) at `literature_database.datasets.gdm-qec-release.d7_original_subset`. The contiguous prefix is suitable for loader checks and inspecting data shapes.

From `qec-pipeline` in `qiskit-env`:

```python
# Decode the saved original records using NumPy and the Python standard library.
from sweep import load_pauli_plus_subset
samples = load_pauli_plus_subset("runs/pymatching2-comparison/comparison.json")
syndrome = samples["detector_events"]
leakage = samples["detector_events_leakage"]
labels = samples["equivalent_logical_qubit_measurements"][:, 0]
print(syndrome.shape, leakage.shape, labels.shape)
```

The output shapes are `(256, 26, 48)`, `(256, 26, 48)` and `(256,)`. The loader also returns `stabilizer_measurements` and `stabilizer_measurements_leakage`. The 26 frames include the final boundary. The authors' loader defines the coordinates for the 48 stabilizer positions. [Pauli+ README](https://storage.googleapis.com/gdm-qec/README)

Start the local viewer with `python -B compare_hardware_shots.py --serve --port 8766` and open [Sycamore archive](http://127.0.0.1:8766/sycamore). It reads the ZIP in place and shows logical failures versus round count for each patch, per-configuration failure counts and intervals, detector activity across shot blocks, and detector maps for individual shots. In Python, `sycamore_summary()` loads aggregate results and `sycamore_shot(configuration_id, shot_index)` replays a shot. Replay verifies the published detector and logical-flip values by converting the archived measurements with their per-shot sweep bits.

The explorer covers 6.5 million surface-code shots across 130 configurations. All four archived decoder prediction sets are scored against the same observable labels. In distance-5 Z memory at 25 rounds, 25,108 of 50,000 shots had an uncorrected logical flip. Archived PyMatching predictions failed on 21,929 shots, and tensor-network predictions failed on 18,847. Tensor network alone was correct on 11,844 shots and PyMatching alone on 8,762. Across the four distance-3 Z patches at the same duration, tensor-network failure ranged from 37.47% to 40.84%, and detector activity ranged from 13.54% to 15.09%. These percentages describe whole shots or detector opportunities. The ZIP also contains a repetition-code experiment, which is outside the surface-code explorer. [Sycamore dataset](https://zenodo.org/records/6804040)

For scaling, compare matching storage durations and logical bases across distances and report the spread across patches. Fit logical error per round from multiple durations, including a preparation/readout term, before estimating the suppression factor between distances. Under controlled simulated noise, repeat this across physical error rates to study the threshold. On hardware, track routing, calibration and cycle timing alongside logical performance.

## November 11, 2026: X and Z memory at distances 7, 9, and 11

Stim ran all combinations of both bases, all three distances, 5/10/15/20/25 rounds, and 10/100/1,000/10,000 shots: 120 independently seeded runs and 333,300 shots. The circuit noise is the generated Stim model at p=1%. Results, Wilson intervals, timestamps, seeds and packed raw measurements are under `additional_sweeps.xz-d7-d9-d11-grid` in `runs/surface-d7-baseline/sweep/benchmark.json`. Compare raw and offline PyMatching failure on the same shots. To reproduce in the `qiskit-env` environment:

```powershell
python -B sweep.py --out runs/surface-d7-baseline/sweep --append-key xz-d7-d9-d11-grid --distances 7 9 11 --rounds 5 10 15 20 25 --bases x z --shot-counts 10 100 1000 10000 --noise 0.01 --seed 20261111
```

IBM job [dbq70egqtr0c738fei4g](https://quantum.cloud.ibm.com/jobs/dbq70egqtr0c738fei4g) completed on `ibm_marrakesh` with 10 shots per basis at distance 7 and five rounds. X had 5 raw and 6 matching failures; Z had 7 raw and 7 matching failures. Both circuits passed ideal routed validation. The 1% hardware label refers to the offline decoder prior. The 156-qubit backends on the Open account fit the 97-qubit d7 layout by count; standard d9 and d11 require 161 and 241 qubits. Routing and small samples preclude a hardware scaling conclusion. Source circuits, compiled circuits, shots, job metadata and calibration are in `memory_pilots.xz-d7-r5-n10` in `runs/ibm-surface-d7-100shots/manifest.json`.

The Observatory groups IBM hardware and Stim runs separately. Select a run, then choose **Rename selected experiment**; a blank name restores its default. Run timestamps use the local timezone. For IBM experiments, **Pull hardware data** refreshes existing job measurements and available execution-time calibration; **Download IBM metrics (JSON)** includes qubit calibration, gate error and duration, and job timestamps and usage where IBM returns them. These are calibration estimates and execution metadata; the shot records do not carry underlying fault labels.

## Logical memory benchmarks: rounds 1–25 and mean LER by distance

Sources: [Bausch et al., AlphaQubit, Nature 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11602728/), [Google’s original surface-code experiment](https://www.nature.com/articles/s41586-022-05434-1), and the [released Sycamore shots and predictions](https://zenodo.org/records/6804040).

A detector event is a parity that differs from its expected value, usually the XOR of consecutive stabilizer measurements. The detector event fraction is fired detectors divided by all evaluated detectors across shots. Our aggregate includes preparation and final readout boundaries. The AlphaQubit paper uses detection-event density as a diagnostic in Fig. 4a. A detector event is a syndrome symptom; one physical fault can fire multiple detectors. Logical failure per shot is the fraction of final logical outcomes decoded incorrectly. LER measures the fitted logical error per correction round.

### Logical failure probability per shot versus correction rounds

Archive predictions scored against released hardware logical labels. Each measured row combines 400,000 shots at d3 (four patches × two bases × 50,000) and 100,000 shots at d5 (one patch × two bases × 50,000). Even round counts have no archive observations. These are archived decoder predictions; the archive predates AlphaQubit.

| Rounds | d3 PyMatching | d3 MWPM-Corr | d3 tensor network | d5 PyMatching | d5 MWPM-Corr | d5 tensor network |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.71% | 1.71% | 1.67% | 0.86% | 0.85% | 0.81% |
| 2 | — | — | — | — | — | — |
| 3 | 8.95% | 8.34% | 7.45% | 7.73% | 6.79% | 5.43% |
| 4 | — | — | — | — | — | — |
| 5 | 15.50% | 14.12% | 12.52% | 14.60% | 12.76% | 10.50% |
| 6 | — | — | — | — | — | — |
| 7 | 20.78% | 18.95% | 16.77% | 20.60% | 17.96% | 14.89% |
| 8 | — | — | — | — | — | — |
| 9 | 25.02% | 22.88% | 20.43% | 25.24% | 21.94% | 18.52% |
| 10 | — | — | — | — | — | — |
| 11 | 28.68% | 26.40% | 23.88% | 29.67% | 26.03% | 22.48% |
| 12 | — | — | — | — | — | — |
| 13 | 32.35% | 29.94% | 27.16% | 32.78% | 29.23% | 24.95% |
| 14 | — | — | — | — | — | — |
| 15 | 35.03% | 32.60% | 29.85% | 35.96% | 32.42% | 28.16% |
| 16 | — | — | — | — | — | — |
| 17 | 37.70% | 35.25% | 32.49% | 38.16% | 34.94% | 30.57% |
| 18 | — | — | — | — | — | — |
| 19 | 39.15% | 36.93% | 34.30% | 40.37% | 37.21% | 33.43% |
| 20 | — | — | — | — | — | — |
| 21 | 41.12% | 38.92% | 36.62% | 41.77% | 38.67% | 34.90% |
| 22 | — | — | — | — | — | — |
| 23 | 42.21% | 40.07% | 37.70% | 43.44% | 40.47% | 36.74% |
| 24 | — | — | — | — | — | — |
| 25 | 43.28% | 41.40% | 39.25% | 44.48% | 41.80% | 38.62% |

### Mean LER by code distance

Fit log(1 − 2E(n)) = a + bn for each basis and patch separately, with a free intercept, then compute LER = (1 − exp(b))/2. The archive fits use rounds 3, 5, …, 25. Each distance mean weights basis and patch fits equally. These are unweighted fits to full archived predictions without fold-level bootstrap uncertainty. The paper rows are the authors’ published estimates, which use their fit and aggregation procedure.

| Source and decoder | d3 | d5 | d7 | d9 | d11 |
|---|---:|---:|---:|---:|---:|
| Sycamore archive, PyMatching | 4.000% | 4.434% | — | — | — |
| Sycamore archive, Correlated matching | 3.494% | 3.652% | — | — | — |
| Sycamore archive, Tensor network | 3.062% | 2.983% | — | — | — |
| AlphaQubit paper, Sycamore, AlphaQubit | 2.901% ± 0.023 pp | 2.748% ± 0.015 pp | — | — | — |
| AlphaQubit paper, Sycamore, tensor network | 3.028% ± 0.023 pp | 2.915% ± 0.016 pp | — | — | — |
| Observatory Stim, 1% generated circuit noise, PyMatching | — | — | 2.190% | 2.174% | 2.270% |

The local Stim fits use 5, 10, 15, 20 and 25 rounds with 10,000 shots per basis and duration. The IBM runs have too few comparable durations to estimate a decay slope. Sycamore hardware, local Stim and the paper’s future-device Pauli+ simulation are separate benchmarks.

### Noise generation and decoding in the paper

- **Pauli and DEM pretraining.** Stim samples independent weighted detector error mechanisms. The authors built one set of DEMs by fitting even-fold detection correlations and another from gate calibration including XEB. SI1000 provides a separate hardware-agnostic circuit Pauli prior with operation-dependent noise.
- **Pauli+.** A Pauli-frame simulation adds stochastic leakage states and transitions, leakage-dependent partner errors, and twirled correlated CZ cross-talk. Readout is augmented with a soft analogue signal that models measurement noise and relaxation. The simulated future device produces roughly 6% detection-event density.
- **MWPM-Corr.** This is a correlated matching decoder applied to samples. The authors used a tuned circuit-noise-derived DEM and, in their soft-readout benchmark, analogue reliability. The tuning approximates the richer simulator’s noise effects.

For Fig. 4’s d11 hard-input Pauli+ comparison the paper reports approximately 0.0041% per round for ordinary PyMatching, 0.0012% for MWPM-Corr and 0.0009% for AlphaQubit. Those are simulated benchmarks.

## Full-width transverse-field Ising experiment on Marrakesh

IBM job [dbq9so7v5hds73dfm4i0](https://quantum.cloud.ibm.com/jobs/dbq9so7v5hds73dfm4i0) ran on all 156 qubits, using 176 native heavy-hex edges and no routing SWAPs. Five circuits ran with 1,000 shots each. The interaction is ferromagnetic, H = −J Σ ZZ − h Σ X, from the all-zero state. Interacting circuits use J = 1, h = 0.7, and one or two second-order product-formula steps. Time is in units of 1/J for the interacting cases. These are raw physical-qubit measurements.

| Circuit | CZ count | Ideal mean Z | IBM mean Z | Shot SE | IBM mean nearest-neighbor ZZ |
|---|---:|---:|---:|---:|---:|
| readout-control | 0 | 1.0000 | 0.9509 | 0.0007 | 0.9059 |
| field-only-control | 0 | 0.4357 | 0.4373 | 0.0023 | 0.1953 |
| ising-t04-one-step | 352 | 0.9358 | 0.8406 | 0.0014 | 0.7258 |
| ising-t08-one-step | 352 | 0.8424 | 0.7396 | 0.0018 | 0.5766 |
| ising-t08-two-steps | 704 | 0.8492 | 0.7325 | 0.0020 | 0.6097 |

The ideal reference computes the single-site expectations of the same product-formula circuit using exact state vectors on each backward causal cone. Shot standard errors use the variation across shot-level magnetizations, preserving correlations within a shot. The two-step circuit at t = 0.8 doubles the CZ count. Its raw magnetization is farther from its own ideal value than the one-step circuit is from its reference.

IBM usage was 4 QPU seconds. The bitstrings, edge list, compiled circuits, per-qubit means and job metadata are in the existing 100-shot manifest under ising_experiments.heavyhex-156-tfim. Use collect-ising with the same experiment key to retrieve the existing job again.

## Distance-3 memory with randomized ancilla preparation

IBM job [`dbqcgrvv5hds73dfqn80`](https://quantum.cloud.ibm.com/jobs/dbqcgrvv5hds73dfqn80) completed on `ibm_marrakesh`. The pilot compared standard extraction with four precomputed randomized schedules at each duration in both logical bases. The schedules were generated with a recorded seed and paired with their complements, so each ancilla-round position was prepared in |0⟩ and |+⟩ equally often within the randomized arm. Each schedule used 250 shots. The standard arm used 1,000 shots per basis and duration. The native reset returned ancillas to |0⟩. Changes in preparation, coupling gates and readout preserved the intended check. All 30 circuits shared an initial layout and passed 16 noiseless replay shots each after compilation.

| Logical basis | Rounds | Standard failures / 1,000 | Randomized failures / 1,000 | Standard detector fraction | Randomized detector fraction |
|---|---:|---:|---:|---:|---:|
| X | 3 | 441 | 469 | 34.55% | 34.02% |
| X | 5 | 495 | 493 | 35.82% | 35.99% |
| X | 7 | 491 | 486 | 36.47% | 36.69% |
| Z | 3 | 324 | 346 | 30.59% | 31.18% |
| Z | 5 | 435 | 405 | 33.55% | 34.03% |
| Z | 7 | 459 | 478 | 34.68% | 35.32% |

All failure counts use the same standard Stim detector model and PyMatching prior at p=0.005 in both arms. They describe whole shots. The directions of the differences vary by basis and duration, and several points are close to 50% logical failure. The pilot does not establish an advantage or a reliable comparative per-round fit.

IBM reported 6 QPU seconds. Raw bitstrings, schedules, source and compiled circuits, per-arm Wilson intervals and job metrics are saved in the existing 100-shot manifest under `ancilla_experiments.d3-ancilla-random-frames`. To retrieve the existing results again, run `hardware_trial.py collect-ancilla --out runs/ibm-surface-d7-100shots --experiment d3-ancilla-random-frames`.

## 50,000-shot ancilla preparation comparison at distances 3 and 5

The two jobs used the IBM Marrakesh device. Each distance had 25,000 standard and 25,000 randomized shots across logical X and Z memory at 3, 5, and 7 rounds. The randomized arm used eight compiled schedules per basis and duration, with four seeded draws and their four complements. Each pair had equal shots. Standard and randomized circuits used the same initial placement within a distance. The decoder used the same standard Stim model and 0.005 prior within each comparison.

| Distance | Logical basis | Rounds | Shots per arm | Standard decoded failures | Randomized decoded failures | Standard detector fraction | Randomized detector fraction |
|---:|---|---:|---:|---:|---:|---:|---:|
| 3 | X | 3 | 4,168 | 1,955 | 1,909 | 33.30% | 32.26% |
| 3 | X | 5 | 4,166 | 2,067 | 2,077 | 33.71% | 34.17% |
| 3 | X | 7 | 4,166 | 2,008 | 2,118 | 34.68% | 34.83% |
| 3 | Z | 3 | 4,168 | 1,084 | 1,169 | 27.71% | 29.01% |
| 3 | Z | 5 | 4,166 | 1,467 | 1,561 | 30.62% | 31.74% |
| 3 | Z | 7 | 4,166 | 1,731 | 1,854 | 32.17% | 33.28% |
| 5 | X | 3 | 4,168 | 2,115 | 2,058 | 39.87% | 38.81% |
| 5 | X | 5 | 4,166 | 2,072 | 2,118 | 41.04% | 40.00% |
| 5 | X | 7 | 4,166 | 2,064 | 2,102 | 40.40% | 40.75% |
| 5 | Z | 3 | 4,168 | 1,701 | 1,777 | 34.19% | 35.17% |
| 5 | Z | 5 | 4,166 | 2,053 | 2,047 | 37.29% | 37.70% |
| 5 | Z | 7 | 4,166 | 2,054 | 2,125 | 38.20% | 39.04% |

| Distance | Standard | Randomized | Difference, randomized minus standard (95% interval) | QPU usage | IBM job |
|---:|---:|---:|---:|---:|---|
| 3 | 10,312/25,000 (41.25%) | 10,688/25,000 (42.75%) | +1.50 pp (+0.65 to +2.36 pp) | 18 s | [`dbqdj19abdes73fo3620`](https://quantum.cloud.ibm.com/jobs/dbqdj19abdes73fo3620) |
| 5 | 12,059/25,000 (48.24%) | 12,227/25,000 (48.91%) | +0.67 pp (-0.20 to +1.55 pp) | 19 s | [`dbqdj90k09pc73at2vdg`](https://quantum.cloud.ibm.com/jobs/dbqdj90k09pc73at2vdg) |

The approximate intervals account for shot noise within each tested circuit condition. They do not include between-schedule or between-job drift and do not establish generalization to new schedules. Exact schedules, raw measurements, transpiled circuits and benchmark records are in the existing hardware manifest under ancilla_experiments. The earlier distance-3 pilot is stored separately.

## 50,000 shots per condition for ancilla preparation at distances 3 and 5

The two jobs used the IBM Marrakesh device. Each distance had 300,000 standard and 300,000 randomized shots across logical X and Z memory at 3, 5, and 7 rounds. The randomized arm used eight compiled schedules per basis and duration, with four seeded draws and their four complements. Each schedule had 6,250 shots. Standard and randomized circuits used the same initial placement within a distance. The decoder used the same standard Stim model and 0.005 prior within each comparison.

### Ancilla schedule and per-round analysis

Replayed all 1.2 million saved shots with ordinary PyMatching and the original Stim detector models. The per-schedule scores reproduced the stored aggregate shot and failure counts. The [schedule CSV](../output/ibm-ancilla-schedules.csv) contains 108 circuit rows, including the standard circuit (schedule 0), each randomized circuit, exact ancillas prepared in the plus basis by round, and detector-event fractions. Compare the [failure curves](../experiments_data/ibm-ancilla-logical-failure.png) and [schedule effects](../experiments_data/ibm-ancilla-schedule-effects.png). The earlier pilot runs are separate experiments.

| Distance | Basis | Randomized minus standard at 3, 5, 7 rounds (percentage points) | Standard fitted LER | Randomized fitted LER |
|---|---|---|---|---|
| 3 | X | +0.00, −0.05, +0.36 | 25.1% [20.7%, 28.2%] | 26.3% [22.0%, 28.3%] |
| 3 | Z | +0.98, +0.60, +0.88 | 12.7%, poor fit | 13.3%, poor fit |
| 5 | X | −0.15, −0.12, −0.40 | Unresolved | Unresolved |
| 5 | Z | +0.85, −0.18, +0.19 | 26.6%, poor fit | 27.7% [23.8%, 28.4%], boundary fit |

The binomial model is P(fail at round count r) = [1 − A(1 − 2e)^r]/2, with per-round error e and a free preparation/readout amplitude A between zero and one. Brackets give nominal 95% profile likelihood intervals conditional on that model and the tested schedules. Distance-3 X intervals overlap. Both distance-3 Z fits and the standard distance-5 Z fit hit the amplitude limit A = 1 and show excess lack of fit in the binomial deviance. The randomized distance-5 Z fit also hits that limit. Distance-5 X is close to 50% at all three durations, with profile intervals spanning 0–50% per round. These results give no reliable estimate of error suppression with distance or comparative LER improvement from randomization.

Individual randomized schedule differences range from −1.68 to +2.23 percentage points relative to the corresponding standard circuit. Schedule intervals reflect shot noise and share the standard reference within each condition. They do not capture schedule selection, job drift, or multiplicity. Schedules are drawn separately by duration, so one schedule ID does not follow a fixed circuit history from 3 to 7 rounds.

The [combined IBM benchmark graph](../experiments_data/ibm-logical-failures-and-ler.png) shows the distance-3/5 ancilla experiments alongside the distance-7 pilots and explains the available per-round fits. Companion views show [logical failure per shot versus rounds](../experiments_data/ibm-ancilla-logical-failure.png), [detector event fraction versus rounds](../experiments_data/ibm-ancilla-detector-events.png), and [fitted logical error per round versus distance](../experiments_data/ibm-ancilla-ler.png). The last view retains X/Z results separately because the distance-5 X rate is unresolved and several Z fits hit the preparation/readout boundary.

### Ancilla reuse on hardware

The IBM Open Plan targets Fez, Kingston, and Marrakesh advertised mid-circuit measurement, reset, conditional gates, and fused measurement/reset instruction names. In the installed Runtime 0.45.1, locally compiled a four-qubit repetition-code circuit for Marrakesh with one ancilla measuring two checks in sequence. Both measure/reset and MidCircuitMeasure plus conditional X compiled. Aer verified the plain reset circuit for no fault and an X fault on each data qubit. IBM documents the fused MeasureReset helper for Runtime 0.50.0 or newer. [IBM dynamic circuits](https://eu-de.quantum.cloud.ibm.com/docs/en/ibm-quantum-compute/execute-dynamic-circuits) · [IBM calibrated instructions](https://quantum.cloud.ibm.com/docs/en/ibm-quantum-compute/custom-calibration)

A rotated distance-9 patch requires 81 data qubits and 80 check measurements per round. A 156-qubit target leaves at most 75 physical check ancillas, before routing overhead. A candidate schedule must reassign at least five check measurements to ancillas that already measured a different check in that round. Keep distinct classical bits for each check result. Validate coupling, ordering and hook faults, regenerate detector definitions from the schedule, and check circuit-level distance and duration before QPU submission. A published IBM surface-code experiment demonstrates fused measurement/reset as a cycle optimization. [IBM surface-code experiment](https://arxiv.org/abs/2610.23840)

The implemented schedule uses five weight-two boundary checks whose two data neighbors already belong to the adjacent host check. Each host performs its usual check, measures and resets, then measures its assigned boundary check. The candidate has 81 data qubits and 75 ancillas. Stim detector coordinates and logical readout are preserved by remapping record indices. At nine rounds, each basis has 801 measurement bits and 720 detectors.

Generate either basis with `python -B pipeline.py example --distance 9 --rounds 9 --basis x --reuse-ancillas --out surface-d9-reuse-x.stim` (use `z` for Z memory). At p = 0.01, each source circuit has a nine-fault undetectable logical error. Projecting the undecomposed detector model onto the logical basis's check family produces at most two retained detector endpoints per mechanism and has graphlike minimum nine. Every fault set invisible to the full detector set is also invisible to this projection, which establishes a lower bound of nine for the source model. The source model covers gate, reset, measurement, and per-round data faults.

Both circuits were compiled for Marrakesh at optimization level 1 and seed 42 and passed 32 ideal routed Aer shots each. Each routed circuit has 17,079 CZ gates, versus 2,592 source CX gates. Target-based estimated circuit duration is about 277 µs. A separate fault search on the routed Clifford circuit found a five-fault undetectable logical error in both bases, using independent 1% faults on CZ, SX, reset, and readout. The routed circuit has modeled fault distance at most five under this model. No hardware shots were submitted.

### Marrakesh layout search and calibration

#### November 22 fault tracing and degree-aware placement

The five-fault witnesses were extracted from both saved seed-2 native circuits with one canonical representative fault location per graphlike mechanism. Each individual Pauli fault was propagated through the complete Clifford circuit. In X memory, the five contributions flip final source-data sets {47,49}, {43,45}, {51}, {34,36}, and {60,77}. In Z memory the sets are {41,60}, {5,24}, {81}, {100,117}, and {134,153}. In each basis, the combined syndrome is zero and the logical observable flips. Independently inserting all five faults into the ideal compiled circuit gave zero detectors and a logical flip in all 64 Stim shots per basis. See the [native fault locations and propagation](../output/d9-five-fault-trace.json), [detector cancellation chains](../experiments_data/d9-five-fault-detector-chains.png), [data footprints](../experiments_data/d9-five-fault-data-footprints.png), and [single-fault propagation](../experiments_data/d9-single-fault-propagation.png).

For example, a Z fault on physical 106 after X-memory ISA instruction 983 (SX) becomes Y on 106 after SX at 986. CZ(106,105) at 987 propagates it to Y106 Z105. After the remaining circuit, source data readouts 47 and 49 flip. Gate indices are zero-based. These are representative gate-level fault locations in the routed circuit. The old QPY artifacts lack native-gate provenance connecting each pulse to an original check or routing SWAP, so attributing every pulse uniquely to routing requires compiler instrumentation.

The device graph was refreshed from the live IBM account on November 22 and matched the saved graph exactly. Reconstructed as Qiskit CouplingMap, it contains 352 directed entries for 176 distinct CZ connections. The [printed edge list](../experiments_data/marrakesh-qiskit-coupling-map.txt) and [numbered degree-colored map](../experiments_data/marrakesh-qiskit-coupling-map.png) are saved, with a [PDF](../experiments_data/marrakesh-qiskit-coupling-map.pdf) for printing. The rendering uses the CouplingMap edges and explicit lattice positions because CouplingMap.draw requires unavailable Graphviz. The [refresh record](../output/marrakesh-coupling-refresh.json) retains the retrieval time and edges.

Degree-aware candidate layouts were compiled on the saved graph with exact Clifford synthesis, optimization level 2 and seed 42. All generated CZ gates were verified against the coupling map, and each witness passed deterministic measurement-frame replay.

| Initial placement | Ancillas on degree-three sites | Reused hosts on degree-three sites | CZ per basis | X/Z logical fault witnesses |
|---|---:|---:|---:|---|
| Baseline | 20 | 2 | 14,001 | 5 / 5 |
| Prioritize five hosts | 22 | 5 | 14,073 | 5 / 5 |
| Prioritize all ancillas | 48 | 4 | 14,244 | 5 / 5 |
| Both goals | 48 | 5 | 14,490 | 5 / 5 |

Only 48 physical sites have degree three. These counts describe initial placement; routing subsequently moves states. Degree-aware placement alone did not recover distance nine. The observed mechanism permits one physical fault to affect two final data readouts along a logical error pattern. The next compilation experiment must constrain this propagation through extraction ordering, routing, or additional detection information, and audit both bases again. A failed search for shorter errors alone would not certify distance nine. See the [degree-aware results](../output/d9-degree-aware-results.json) and reproducible scripts [fault audit](../output/d9_fault_audit.py) and [layout search](../output/d9_degree_layouts.py).

Add `--reuse-seed N` to the distance-9 generator to draw five eligible boundary checks without replacement for a simulation circuit. The selected assignments stay fixed throughout that circuit and its shots. Different seeds can select different sets, and each new set needs its own distance and routing checks.

Eight pairs of reuse and transpiler seeds were compiled for Marrakesh at optimization level 2. The best Z-memory candidate by CZ count used reuse seed 2 and transpiler seed 42. The same settings yielded 14,001 CZ gates in both bases, down 18.0% from the previous route. Both passed an ideal routed Aer replay. The target-estimated duration was about 218 µs. See the [layout search](../output/d9-layout-search.json).

The [Fez](../output/ibm_fez-calibration.json), [Kingston](../output/ibm_kingston-calibration.json), and [Marrakesh](../output/ibm_marrakesh-calibration.json) snapshots include coupling maps, per-qubit coherence and readout data, and instruction errors and durations. Reset duration is reported but reset error is absent. Marrakesh reported eight 100% SX error entries and three qubits with incomplete coherence data. The calibrated simulation treats these entries as a stress case, using a fully depolarizing channel for sentinel gate entries or missing idle coherence and ideal reset apart from its timing.

The selected schedule retained modeled source distance nine in both bases. The optimized routed circuits still had five-fault logical witnesses in both X and Z under the same 1% circuit fault check used for the original route. The calibration-derived model also produced five-fault witnesses. These are upper bounds on routed fault distance.

The Marrakesh calibration stress simulation used 50,000 shots per basis at nine rounds with the selected reuse schedule fixed. X memory had 24,914 raw and 25,073 decoded failures, with 45.55% detector activity. Z memory had 24,804 raw and 25,117 decoded failures, with 45.29% detector activity. Ordinary PyMatching used the source DEM with the 1% prior. One simulated duration supports a failure probability per shot. See the [simulation plot](../experiments_data/d9-marrakesh-calibrated-simulation.png) and the reports for [X memory](../output/d9-marrakesh-simulation-x.json) and [Z memory](../output/d9-marrakesh-simulation-z.json).

On November 13, six additional distinct reuse sets (seeds 8–13) and the seed-2 baseline were audited in both bases. Every route had a five-fault undetectable logical witness. The detector-family projection was not graphlike after routing, so these are upper bounds and do not certify exact routed distance. Seed 2 ranked first on CZ count, with 14,001 per basis versus 14,007 for seed 9. The saved coupling map matched the live Marrakesh target. See the [ranking](../output/d9-routed-layout-ranking.json).

On November 18, the saved coupling graph was analyzed over all 12,090 unordered qubit pairs. It has 156 vertices, 176 undirected native CZ connections, diameter 32, and mean shortest distance 12.64 edges. There are 6,048 pairs with a unique shortest path and a maximum of 69 shortest alternatives for a pair. Distances and path counts are stored under `coupling_graph_study` in the existing ranking JSON. These graph paths are building blocks for routing a circuit. Gate ordering, state permutations, simultaneous operations, and faults also determine a valid extraction schedule.

An independent 50,000-shot simulation per basis used the saved November 12 calibration and nine rounds. X had 25,096 raw and 25,113 decoded failures, with 45.54% detector activity. Z had 24,964 raw and 25,153 decoded failures, with 45.29% detector activity. See the [X](../output/d9-marrakesh-ranked-simulation-x.json) and [Z](../output/d9-marrakesh-ranked-simulation-z.json) reports. The [connection sketch](../experiments_data/d9-ancilla-reuse-connections.png) shows the five host ancillas. Each retired boundary ancilla shares both data neighbors with its host, so the host can measure the boundary check using two links it already uses for the four-data check. The compiled circuits use 176 distinct native CZ edges per basis.

Quantinuum Nexus supports measuring and resetting the same ion on Helios, as well as dynamic allocation. Its 98 physical qubits make it a candidate for smaller reuse experiments. Amazon Braket documents mid-circuit measurement and conditional reset on IQM Garnet and Emerald through experimental dynamic circuits, and IQM documents Qiskit reset support on compatible Resonance targets. Physical connectivity and supported operations are specific to each device. [Quantinuum MCMR](https://docs.quantinuum.com/systems/trainings/helios/getting_started/mcmr.html) · [Helios](https://www.quantinuum.com/products-solutions/quantinuum-systems/helios) · [Braket IQM dynamic circuits](https://docs.aws.amazon.com/braket/latest/developerguide/braket-experimental-capabilities.html) · [IQM Qiskit guide](https://docs.iqm.tech/iqm-client/user_guide_qiskit.html)

| Distance | Logical basis | Rounds | Shots per arm | Standard decoded failures | Randomized decoded failures | Standard detector fraction | Randomized detector fraction |
|---:|---|---:|---:|---:|---:|---:|---:|
| 3 | X | 3 | 50,000 | 22,770 | 22,771 | 33.09% | 32.24% |
| 3 | X | 5 | 50,000 | 24,514 | 24,490 | 34.00% | 33.93% |
| 3 | X | 7 | 50,000 | 24,731 | 24,913 | 35.04% | 34.98% |
| 3 | Z | 3 | 50,000 | 14,406 | 14,896 | 28.02% | 28.94% |
| 3 | Z | 5 | 50,000 | 19,464 | 19,764 | 31.13% | 31.87% |
| 3 | Z | 7 | 50,000 | 21,934 | 22,373 | 32.70% | 33.28% |
| 5 | X | 3 | 50,000 | 24,931 | 24,855 | 40.26% | 39.25% |
| 5 | X | 5 | 50,000 | 24,979 | 24,921 | 41.44% | 40.21% |
| 5 | X | 7 | 50,000 | 25,132 | 24,934 | 41.04% | 40.82% |
| 5 | Z | 3 | 50,000 | 22,336 | 22,761 | 34.80% | 35.79% |
| 5 | Z | 5 | 50,000 | 24,694 | 24,606 | 37.94% | 38.05% |
| 5 | Z | 7 | 50,000 | 24,807 | 24,902 | 38.85% | 39.21% |

| Distance | Standard | Randomized | Difference, randomized minus standard (95% interval) | QPU usage | IBM job |
|---:|---:|---:|---:|---:|---|
| 3 | 127,819/300,000 (42.61%) | 129,207/300,000 (43.07%) | +0.46 pp (+0.21 to +0.71 pp) | 190 s | [`dbqe0b1abdes73fo41sg`](https://quantum.cloud.ibm.com/jobs/dbqe0b1abdes73fo41sg) |
| 5 | 146,879/300,000 (48.96%) | 146,979/300,000 (48.99%) | +0.03 pp (-0.22 to +0.29 pp) | 200 s | [`dbqe0jhabdes73fo42kg`](https://quantum.cloud.ibm.com/jobs/dbqe0jhabdes73fo42kg) |

The approximate intervals account for shot noise within each tested circuit condition. They do not include between-schedule or between-job drift and do not establish generalization to new schedules. Exact schedules, raw measurements, transpiled circuits and benchmark records are in the existing hardware manifest under ancilla_experiments. The earlier distance-3 pilot is stored separately.


## November 22: state provenance, extraction schedules, and short-memory hardware pilot

### Routed d9 fault mechanisms and additional ancillas

The instrumented compiler captures the circuit after routing, tracks the source-state identity through every SWAP, and translates each routed operation separately into native gates. This is a separate, deliberately instrumented recompilation; the pulse locations must not be presented as a unique reconstruction of the older optimized QPY circuit. Each instrumented basis has 13,899 CZ gates and 3,769 SWAPs, including 962 data-to-data SWAPs. Its five-fault witness was replayed independently: all detector events cancel and the logical observable flips.

In instrumented X memory, fault-containing SWAPs are on physical pairs (106,105), (118,109), (83,82), (103,104), and (111,112). The source-state roles at those times are ancilla/data, data/ancilla, data/data, data/data, and data/data. In instrumented Z memory, all five fault-containing SWAPs are between data states: physical pairs (133,119), (150,149), (92,93), (94,95), and (72,71). The JSON records native ISA indices, Pauli faults, source-state identities, individual detector endpoints, spreading CZ operations, and final readout effects. A fault inside a SWAP decomposition can spread to multiple data states; the five contributions combine into an undetectable logical pattern.

An explicit ancilla transport route moves the ancilla toward each interaction and reverses the transport afterward, restoring the placement. It eliminates data-to-data SWAPs entirely, yet still has a five-fault witness in both bases and costs 40,824 CZ gates per basis. Ancilla/data transport therefore also needs fault-tolerant treatment.

Calibration-weighted placement and three additional reuse/extraction candidates were compared using the saved November 12 profile, keeping that comparison fixed. Each reuse set is fixed throughout its circuit and shots. All candidates have nine syndrome rounds.

| Reuse seed | Extraction CX layer order | Source graphlike witness X/Z | Routed witness X/Z | Native CZ per basis |
|---:|---|---|---|---:|
| 14 | 0,1,2,3 | 9 / 9 | 5 / 5 | 16,233 |
| 15 | 3,2,1,0 | 9 / 9 | 5 / 5 | 17,964 |
| 16 | 0,2,1,3 | 5 / 5 | 4 / 4 | 16,518 |

Seed 16 is rejected because the extraction schedule already reduces the source witness. A witness gives an upper bound on circuit fault distance; these entries do not certify a lower bound. Deterministic detectors alone do not guarantee preservation of distance. Uniform 1% native Clifford fault mechanisms are used to search for witnesses, without claiming a full leakage/idle noise model. No new d9 hardware job was submitted.

Artifacts: [state movement diagram](../experiments_data/d9-routing-state-movements.png), [instrumented provenance](../output/d9-routing-provenance.json), [calibration/extraction candidates](../output/d9-calibration-extraction-results.json), [ancilla transport test](../output/d9-ancilla-shuttle-results.json). Reproducible study: [d9_calibration_study.py](../output/d9_calibration_study.py); updated gate-level replay: [d9_fault_audit.py](../output/d9_fault_audit.py). The pipeline generator now accepts an explicit extraction-layer permutation through `--cx-order` with ancilla reuse.

### New short-duration IBM memory baseline

A fresh Marrakesh calibration dated November 22, 2026, 13:17:23 EST was retrieved before the pilot. A placement initially prepared with the older profile was discarded after the live calibration exposed a large readout error. The final placement filters readout error above 8%, SX error above 1%, CZ error above 4%, missing coherence data, and disconnected remaining components. Placement selection compares calibration-weighted annealing and multiple SABRE seeds. Filters improve the selected calibration profile but do not establish a fault-tolerant embedding.

The hardware pilot used d3 and d5, logical X and Z, and rounds 1, 2, 3, 5, 7: twenty memory circuits. Four additional uncoded physical preparation/readout controls use the initial data sites with reset and basis rotations. These controls do not measure the complete encoded-memory SPAM channel or the final routed data sites. All twenty memory circuits and four controls passed 16 ideal Aer shots each before submission. At seven rounds the final d3 circuits use 606 CZ gates (historical circuit: 642); d5 uses 2,822 (historical circuit: 2,549). Thus the d5 gate-count goal remains unmet. Native circuit fault searches find witnesses of two faults for d3 and three for d5; these are nominal source distances, not preserved routed distances.

The selected pilot allocation was 1,000 shots per circuit/control: 24,000 total. Circuit publication order was randomized with a recorded seed, hardware initialization enabled, and gate/readout twirling disabled. The execution cap was 30 QPU seconds. Job `dc1jj5eq4uuc73a415h0` completed on `ibm_marrakesh`, consuming 10 QPU seconds. Raw measurements are stored losslessly in the hardware JSON; PyMatching decoding ran locally afterward using the source DEM at p=0.005. That decoder prior omits the extra routing fault mechanisms; calibration-aware placement must not be confused with a calibrated routed decoder model.

| Source distance / memory | 1 round | 2 rounds | 3 rounds | 5 rounds | 7 rounds |
|---|---:|---:|---:|---:|---:|
| d3 X | 199/1,000 | 408/1,000 | 449/1,000 | 481/1,000 | 501/1,000 |
| d3 Z | 105/1,000 | 319/1,000 | 361/1,000 | 442/1,000 | 512/1,000 |
| d5 X | 380/1,000 | 509/1,000 | 482/1,000 | 522/1,000 | 520/1,000 |
| d5 Z | 153/1,000 | 375/1,000 | 466/1,000 | 516/1,000 | 512/1,000 |

Entries are decoded logical failures. Mean physical control wrong-outcome rates were 1.69% (d3 X), 1.66% (d3 Z), 1.44% (d5 X), and 1.31% (d5 Z). Individual d5 control sites reached 13.6%; calibration readout error averages the two preparation outcomes and does not bound the observed zero-preparation error of every site.

The duration model is P_fail(r) = [1 - A(1-2e)^r]/2. Fits use binomial likelihood, profiling A over [0,1] and e over [0,0.5]; nominal 95% intervals use a likelihood-ratio cutoff of 3.84. Every decoded fit hits A=1 and has approximate goodness-of-fit p<0.05: d3 X e=24.3% (p=0.00026), d3 Z e=16.7% (p=4.6e-10), d5 X e=39.2% (p=0.029), d5 Z e=22.4% (p=1.3e-11). These are diagnostic model outputs, **not reliable stationary LER measurements**. Boundary parameters also limit the nominal asymptotic confidence interpretation. The shorter points expose a sharp early failure increase and later saturation near 50%; independently transpiled durations can differ in routing, so duration alone does not isolate a uniform cycle error. Observed rates and Wilson intervals remain the primary results.

Artifacts: [hardware failure plot](../experiments_data/ibm-short-memory-hardware-results.png), [current initial placements](../experiments_data/ibm-clean-memory-initial-layouts.png), [gate costs](../experiments_data/ibm-clean-memory-baseline-costs.png), [prepared circuits and fault audits](../output/ibm-clean-memory-baselines.json), [hardware records and fits](../output/ibm-clean-memory-hardware.json), [raw live calibration](../output/ibm-clean-memory-live-calibration.json), [normalized current profile](../output/ibm_marrakesh-calibration-20261122.json).

Validation: the pipeline suite passed all 38 tests, including extraction-order checks. Native witnesses were independently replayed and the submitted circuits passed ideal Aer checks. These local changes and research artifacts have not been pushed to GitHub.


## November 23: correcting the interpretation of initial d3 placement

The earlier initial-role map is not a directly connected surface-code patch. The exact source-to-physical interaction audit finds 24 required check/data pairs for d3, with only eight adjacent at the initial placement; d5 has 80 required pairs, only 27 initially adjacent. The standard d3 one-ancilla-per-check interaction graph has degree-four checks and cannot be a static direct subgraph of the saved degree-at-most-three Marrakesh graph. This rules out that direct embedding, not all fault-tolerant implementations with routing, bridges or modified codes.

The [corrected source/hardware overlay](../experiments_data/d3-marrakesh-required-vs-native.pdf) distinguishes required interactions from native couplers. Red dashed pairs are missing direct interactions, not actual routing paths. The [actual native-gate graph](../experiments_data/d3-marrakesh-actual-native-cz.pdf) is read from the submitted one-round d3 Z QPY: 66 CZ operations on seventeen distinct hardware edges, with node colors indicating initial roles only. The [interaction audit](../experiments_data/d3-marrakesh-placement-audit.json) lists every check support and native-edge multiplicity.

A consolidated [LaTeX research report](../output/pdf/qec-observatory-research.tex) and [compiled PDF](../output/pdf/qec-observatory-research.pdf) cover the experimental families, supported conclusions, caveats, and proposed hypotheses with sketches. Writing the report and the placement audit submitted no additional hardware jobs.


## November 28: proposed additional IBM QPU-time budget

Recommendation: request **5 additional QPU hours**, comprising four hours of experiment allocations plus one hour of reserve. This is a proposed allocation, not a submission or an execution commitment. No new hardware jobs were run to prepare it. The 156-qubit Ising experiment is excluded from the research budget.

Observed anchors: the previous d3/d5 ancilla jobs used 190 + 200 = 390 QPU seconds for 1.2 million shots (about 0.325 ms per shot, including reported job overhead). The 24,000-shot short-memory pilot used 10 seconds (about 0.417 ms per shot). Neither value is a universal time per shot: duration, reset/readout, repetition delay, compilation and service overhead affect usage. Gate count alone cannot determine the requested hours.

| Work package | Proposed design | Total circuit conditions / shots | Allocation |
|---|---|---|---:|
| Targeted noise characterization | Two accessible IBM backends, four acquisition windows per backend, 400 probe circuits per window, 2,048 shots per circuit | 3,200 conditions; 6,553,600 shots | 0.75 h |
| Clean d3/d5 memory baselines | Two distances, X/Z, rounds 1/2/3/5/7/11/15, two backends, two acquisition windows, 50,000 shots per condition | 112 conditions; 5,600,000 shots | 0.75 h |
| Routing/SWAP candidate screening | Eight layouts/routes, d3/d5, X/Z, three durations 3/7/11, two acquisition windows, 10,000 shots per condition, on one selected backend | 192 conditions; 1,920,000 shots | 0.50 h |
| Controlled ancilla-reuse comparison | Four arms including a dedicated-ancilla control and three reuse/schedule variants, d3/d5, X/Z, rounds 1/3/5/7/11, two acquisition windows, 50,000 shots per condition, on one backend | 160 conditions; 8,000,000 shots | 1.25 h |
| Conditional d9 validation | At most three finalists, X/Z, rounds 1/3/5/7/9, two acquisition windows, up to 50,000 shots per condition, on one backend | Up to 60 conditions; 3,000,000 shots | 0.75 h |
| Reserve | Additional sub-jobs, timing variation, repeated acquisition blocks and validation/control work | Not precommitted to a shot count | 1.00 h |
| **Total request** | **4.00 h allocated + 1.00 h reserve** | **Up to 25,073,600 planned shots before reserve** | **5.00 h** |

The noise probes are targeted measurements of preparation/readout/reset, coherence and selected gate/crosstalk behavior, using parallel probes where appropriate. They are not complete tomography of a 156-qubit noise channel. Leakage and analogue readout channels are included only where the hardware exposes suitable information. Pulling provider calibration metadata itself needs no QPU executions.

Planning assumptions for effective per-shot execution including initialization/repetition delay are 0.35 ms for probes, 0.40 ms for short baselines, 0.50 ms for routing and reuse studies, and 0.80 ms for d9 finalists. Approximate sub-job overhead is added separately: 8/16/16/16/12 sub-jobs respectively. These grouping counts are assumptions; the service may split jobs further. The resulting nominal estimate is 3.3416 h; rounded work-package ceilings total 4 h, with a further 1 h reserve. Exact compiled schedules and first pilot usage must replace these assumptions before large submission.

Run 1,000- or 10,000-shot screens before committing the remainder of a 50,000-shot condition. Reject ideal-semantics failures and known structurally weak candidates through classical audits first. The d9 allocation is conditional on improved fault behavior relative to existing five-fault witnesses and informative small hardware pilots. It is not a claim that current circuits preserve distance nine. If that gate is not met, leave the allocation unused or explicitly re-plan it for the smaller-code/noise studies. Avoid extending already saturated memories simply to consume shots.

Classical compilation, state-movement tracing, fault searches, calibration-model simulation, Sycamore archive analysis and decoder replay on saved shots have **zero QPU-hour allocation**. They should do most candidate screening. Keep initialization/repetition-delay settings controlled, and report circuit durations, calibration timestamps, logical failures, detector activity, uncertainty and actual QPU usage.

IBM's current Credits page describes projects making progress in 3–10 QPU hours and requires an eligible institutional applicant. Its workload documentation estimates usage from circuit execution/repetition time plus sub-job overhead; session mode can also charge active elapsed time. Use job/batch execution without unnecessary reserved idle periods for this plan. Dry-run availability depends on the access plan and installed Runtime support; it is not assumed for the existing Open Plan setup.

Sources: [IBM workload usage](https://quantum.cloud.ibm.com/docs/en/ibm-quantum-compute/estimate-job-run-time) and [IBM Quantum Credits](https://www.ibm.com/quantum/quantum-credits), checked November 28, 2026.


### November 28: ten-slide research presentation

Created an editable [ten-slide research deck](../output/presentations/qec-observatory-research-10-slides.pptx) focused on ancilla reuse and SWAP optimization. It covers data provenance, controlled-model decoder gains, the 1.2-million-shot ancilla study, short-duration IBM baselines, the corrected d3 coupling map, d9 qubit-count feasibility, routed fault witnesses, six unresolved research questions, and the proposed five-hour QPU budget. Sources and limitations are in the slide notes. The Ising experiment is outside the current presentation scope. No new hardware jobs were run.


## November 28: fresh three-machine noise profiles and repository update

Read provider calibration properties and current Targets for all three 156-qubit Open Plan machines. Latest provider dates are November 28 at 19:50:49 EST (Marrakesh), 19:35:28 EST (Fez), and 20:04:09 EST (Kingston). Raw and normalized snapshots, per-parameter dates, manifests with SHA-256 hashes, four saved-date comparisons, and paired changes are under `output/noise_profiles/20261128T201817-0500/`. This operation submitted no circuits and used zero QPU seconds.

The primary comparison uses Marrakesh's November 22 saved profile and the November 12 Fez/Kingston profiles. A separate comparison retains the older November 12 Marrakesh baseline. Usable median changes: Marrakesh T1 -8.52%, T2 -16.72%, readout error -7.72%, SX error -5.55%, CZ error -3.86%; Fez T1 -3.28%, T2 -4.58%, readout error -11.50%, SX error +8.49%, CZ error +0.17%; Kingston T1 +8.64%, T2 -6.36%, readout error -14.67%, SX error -0.65%, CZ error -2.57%. These are relative changes of usable distribution medians, not logical-error changes or the median paired delta.

All three graphs retain 176 unique CZ couplers with no added/removed links. Fresh flagged 100% SX entries number four on Marrakesh, one on Fez and two on Kingston; flagged CZ links number one, one and four. Missing/flagged values stay explicit and are omitted from usable medians and paired changes. The profiles expose provider initialization estimates and reset duration; they do not expose a full reset/leakage/crosstalk channel. November 22 Marrakesh reset timing retains November 12 information and is labeled accordingly.

The [report](../experiments_data/ibm-noise-profile-20261128-report.md) links the [median overview](../experiments_data/ibm-noise-profile-20261128-overview.png), [matched changes](../experiments_data/ibm-noise-profile-20261128-paired-changes.png), [error distributions](../experiments_data/ibm-noise-profile-20261128-distributions.png), and [qubit change maps](../experiments_data/ibm-noise-profile-20261128-qubit-maps.png), with matching PDFs. `noise_profiles.py` supports account-backed read-only collection and offline reproduction. Four unit tests cover units, null/sentinel handling, physical-ID matching and reverse CZ deduplication.

The repository update includes the current source, corrected data/ancilla mapping and recovered-routing views, fresh noise-profile explorer, selected baseline measurement/QPY evidence, calibration snapshots, graphs, report and slide deck. Large legacy shot/dataset archives, environments and credentials are excluded. A shared path helper supports both the nested working source folder and flat GitHub checkout; optional legacy archives no longer prevent inspecting the bundled clean d5 shots. Byte-preserving Git attributes keep calibration and circuit fingerprints reproducible across platforms.

The prepared flat checkout's test suite completed 41 tests with two optional-archive skips. The initial sandbox-only test attempt could not access TQEC's external cache; the cache-enabled verification passed. Additional local HTTP checks verify the included hardware/noise routes before publication. This is a calibration comparison, not a new experiment establishing hardware drift, Pauli fault rates, or a better logical decoder.
# Local IBM archive — November 29, 2026

The research workspace now contains a private, ignored `local_data/ibm/` archive:
7 QEC jobs, 272 saved cases/PUBs and 1,336,020 register-shot records (25.33 MiB).
The clean baseline job `dc1jj5eq4uuc73a415h0` was retrieved again from IBM; all
24 PUBs match the original saved measurement arrays exactly. Other entries were
imported from existing local case records and retain that provenance. Legacy
single-circuit records remain in their original run directories. No new QPU work
was submitted. The source repository includes the archive CLI, offline browser
and account tutorial, not these private archives or credentials.

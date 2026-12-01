# Crumble → Stim → IBM Quantum → decoding → benchmarks

For account setup, local IBM job downloads and offline browsing, follow the
[IBM account and local-data tutorial](IBM-ACCOUNT-TUTORIAL.md). The **Local IBM data**
page preserves Sampler registers independently of the circuit-aware QEC replay.

## Start the Observatory

Run from the source directory: `qec-pipeline` in the research workspace, or the
repository root in a fresh `qec-decoder` checkout.

```powershell
conda activate qiskit-env
python -m pip install -r requirements.txt
python -B compare_hardware_shots.py --serve --port 8765
```

Open [the Observatory](http://127.0.0.1:8765/). The repository includes the November 22
short-memory hardware records and their compiled circuits. Without local hardware
records, the viewer starts with six simulated distance-3 memory replays.
The Sycamore views use the [Google Quantum AI archive](https://zenodo.org/records/6804040).
Put the downloaded ZIP at `runs/sycamore-memory/google_qec3v5_experiment_data.zip` and refresh.

The current research focus is **ancilla reuse, SWAP routing, and hardware noise profiles**.
We have d3/d5 hardware memory baselines and a 156-qubit d9 source schedule with five
shared ancillas. The routed d9 circuits still admit short logical fault patterns;
qubit-count feasibility does not establish preserved circuit distance. The d7
memory experiments remain historical baselines. See [the distance-7 design and limits](SURFACE-D7.md)
and the [research inventory](RUN-INVENTORY.md). The present hardware decoder runs offline.

## Compare current IBM noise profiles

The read-only collector uses your own saved IBM Quantum account. It submits no
circuits and consumes no QPU execution time:

```powershell
python noise_profiles.py --baseline-dir output --output output/noise_profiles --figures-dir experiments_data
```

This preserves fresh raw and normalized snapshots for Marrakesh, Fez, and Kingston,
matches physical qubits and CZ links across saved dates, and creates a comparison
JSON, paired CSV, Markdown report, and PNG/PDF figures. All graphs are under
`experiments_data/`. The IBM view lists each backend and snapshot date; differences
stay within the same machine. The initial d3-patch filter applies only to Marrakesh.

To reproduce the checked-in November 28 comparison without an IBM account:

```powershell
python noise_profiles.py --snapshot-dir output/noise_profiles/20261128T201817-0500 --baseline-dir output --figures-dir experiments_data
```

The collector flags missing and 100%/nonphysical entries rather than substituting
zero. Per-snapshot medians and matched-component changes have different cohorts.
Provider calibration estimates do not uniquely identify physical X/Y/Z channels,
leakage, crosstalk, or the faults in a hardware shot.

Source, selected small research artifacts, original compiled baseline circuits,
plots, and the research report/deck are included. Large shot archives, downloaded
datasets, environments, and credentials remain local. The 1.2-million-shot study
is summarized in the inventory; its complete legacy manifest is not bundled.

```text
Crumble export (.stim, including DETECTOR and OBSERVABLE_INCLUDE)
    ├── noisy Stim model → decoder graph + local Monte Carlo baseline
    └── remove simulated noise → Qiskit → transpile → IBM SamplerV2
                                                       ↓
                                              per-shot measurements
                                                       ↓
                  Stim measurement-to-detector converter (same record order)
                                                       ↓
                         PyMatching MWPM → predicted observable flips
                                                       ↓
               compare with observed flips → logical failure statistics
```

Syndrome extraction is performed by the ancilla gates and measurements in the circuit. Decoding here is offline, after execution; there is no real-time feedback or active recovery. PyMatching is the initial decoder; `--decoder none` provides an uncorrected baseline on the same records.

The environment already uses **PyMatching 2.4.0** (sparse blossom). `local` and `collect` also accept `--decoder pymatching-correlated` to enable two-pass correlated matching. This can improve accuracy at extra decoding cost; packing input bits is a separate representation optimization. Ordinary matching remains the default.

After creating the default surface-code sweep, compare ordinary/correlated and packed/unpacked variants on identical stored shots:

```powershell
python compare_pymatching.py --input runs\surface-d7-baseline\sweep --out runs\pymatching2-comparison
```

The comparison saves `report.md` and `comparison.json`, including paired error comparisons, repeated batch timings, and whole-shot single-call latency percentiles. These CPU timings exclude the IBM control loop and do not establish real-time feedback capability. Use a fresh output directory on each run.

Replay the retrieved five-qubit IBM measurements through ordinary matching, correlated matching, a small exact DEM maximum-likelihood decoder, and an uncorrected baseline without contacting IBM:

```powershell
python replay_ibm_decoders.py --run runs\conda-2026-11-04\ibm-d3 --out runs\ibm-decoder-comparison
```

This saves a comparison report and per-shot predictions. The exact decoder is exponential in detector/observable count and is guarded against large inputs; it is a reference for the small repetition test, not a distance-7 implementation. No new jobs are submitted by this command.

For controlled hardware shot-count comparisons, the existing `hardware_trial.py` supports up to 1,000 shots. The earlier directory-based workflow is retained for historical reproducibility. Use the in-place workflow below to avoid creating any new files; only submission consumes a new set of QPU shots.

```powershell
python -B hardware_trial.py submit-extra --out runs\ibm-surface-d7-100shots --shots 1000 --experiment shots1000
python -B hardware_trial.py collect-extra --out runs\ibm-surface-d7-100shots --experiment shots1000
```

The additional job reuses the exact compiled circuit and options. Its record is appended under `additional_experiments.shots1000` in the existing manifest and benchmark JSON files. Original 10/100-shot files retain their original top-level records. The existing shot-count comparison JSON/Markdown is extended in place. Raw new shots are stored losslessly as compressed NumPy bytes encoded in JSON; `hardware_trial.decode_measurements(payload)` reads them directly into memory without extracting a new file. `-B` disables Python bytecode-file creation. Reusing an already submitted experiment key is rejected to prevent duplicate QPU jobs.

## Local quick start (PowerShell, workspace root)

```powershell
conda activate qiskit-env
python -m pip install -r qec-pipeline\requirements.txt
Set-Location qec-pipeline
python pipeline.py example --basis z --out surface-d7-z.stim
python pipeline.py example --basis x --out surface-d7-x.stim
python -m unittest -v
python pipeline.py local surface-d7-z.stim --out runs\surface-d7-z --shots 10000
python pipeline.py local surface-d7-z.stim --out runs\surface-d7-z-ideal --engine aer --shots 256
python pipeline.py prepare surface-d7-z.stim --out runs\surface-d7-z-prepared
python sweep.py --out runs\surface-d7-sweep --shots 10000
```

The Stim run uses the noise in the input circuit. The Aer run checks the **ideal**, translated circuit, with all Stim noise removed. It is a translation check, not a prediction of IBM performance. Existing run directories are never overwritten by these commands.

To edit visually, use Crumble's **Show Import/Export** box to import `surface-d7-z.stim`, then export the edited Stim text to a new `.stim` file. Keep detector and observable annotations. You can generate a local editor page with:

```powershell
python -c "import stim; from pathlib import Path; Path('crumble.html').write_text(str(stim.Circuit.from_file('surface-d7-z.stim').diagram('interactive')), encoding='utf-8')"
```

## Local circuit observatory and 1% reruns

From this directory in `qiskit-env`, run `python -B compare_hardware_shots.py --serve --port 8765`, then open [QEC Observatory](http://127.0.0.1:8765/). The frontend is embedded in the existing Python file; it needs no build step or new files. Keep the terminal running while using the app; Ctrl+C stops it.

Choose an experiment, shot and syndrome round to inspect raw check outcomes and detector events. Play animates the recorded rounds. The matching overlay shows an offline decoder hypothesis using the complete shot, including final data readout. It is not a recording of physical faults or live feedback. The Pauli sandbox instead propagates a known X/Y/Z through the ideal source circuit, one Clifford layer at a time; it does not reconstruct faults in the routed IBM circuit. Click qubits to inspect them. Edit Stim previews changes in memory without saving or submitting them. Pull hardware data retrieves the selected existing IBM job and its execution calibration; it does not submit a job.

The `p010` entries are the completed 10-, 100-, and 1,000-shot reruns on `ibm_marrakesh`, with the same compiled circuit and **1% decoder noise assumptions**. No extra faults were injected and native hardware noise was not set to 1%. Defaults for newly generated model circuits and sweeps are now 1%; historical source circuits and records retain their original 0.5% model. See [the shot comparison](runs/ibm-surface-d7-10-vs-100/report.md) and [run inventory](RUN-INVENTORY.md).

Provider T1/T2, readout and gate-error estimates are displayed separately. Individual physical X/Y/Z, random-error, leakage and decoherence histories are not identifiable from these syndrome records alone. The app reports this limitation rather than assigning invented fault rates. The layout depicts the source code patch, not the physical routed chip layout.

Detected parity violations now have an amber alert, a ring and `!` badge on each affected check, and clickable detector IDs. A separate detector-event history preserves their pattern across rounds; it is distinct from the raw measurement history. Next detection advances to the next event-bearing boundary. Playback pauses on detection by default and can be allowed to continue with the checkbox.

Following inspection of [Crumble online](https://algassert.com/crumble) and its standard surface-code example, the Pauli sandbox also shows component-copy arrows for the current entangling layer, an injection triangle, and X (red), Z (blue), Y (green) Pauli letters. Modeled detector alerts appear only when their required readouts exist. This is ideal source-circuit propagation, not a physical-fault reconstruction from IBM data. The existing counterfactual test verifies both the response and event availability against a known injected fault.

### TQEC 3D tab: native logical spacetime models

The default simulation mode is now **Causal 3D memory · ideal checks**. It opens a distance-7 canonical surface-code memory patch inside TQEC's logical memory volume and runs seven correction rounds. Next layer shows actual Clifford propagation, including X/Z components copied through entangling gates. The moving plane represents circuit/correction time. Before recovery and After recovery jump between the known simulated Pauli frame immediately before the proposed recovery and the residual frame after it has been applied. Next round and Play correction rounds continue the cycle.

Colored X/Y/Z letters are known simulated frame components, amber check markers are ideal syndrome readouts, and purple P:X/P:Y/P:Z labels identify predicted recovery operations. The decoder uses current check bits, never future measurements or the displayed fault locations. Ancilla frames are cleared on measurement/reset; data-frame recovery is applied before the next round's sampled noise. The round table and per-qubit table compare before, prediction and after. A residual stabilizer-equivalent Pauli can be harmless; a logical error can remain despite satisfied checks. Displayed state is an error frame, not a full many-qubit quantum state.

This active-memory mode has perfect extraction gates, checks and recovery, with depolarizing data noise only between rounds. Its canonical Stim extraction circuit is illustratively embedded into the logical TQEC volume rather than presented as a TQEC-compiled CNOT. The displayed selected-shot circuit prepares an encoded CSS state, inserts the exact sampled Pauli faults and chosen per-round recovery gates, and performs final data readout. Tests independently sample this circuit in Stim and compare all extraction results with the animation. The offline TQEC-compiled circuit mode remains available for gate/readout-noisy memory and CNOT examples, with full-shot inferred graph paths instead of causal physical recovery. Active CNOT and noisy-measurement online recovery are not claimed.

TQEC 3D integrates the installed `tqec` 0.2 library in `qiskit-env`. It constructs and validates actual gallery BlockGraphs for logical Z memory, logical CNOT and three compressed CNOTs. TQEC generates the native COLLADA geometry and Three.js viewer entirely in memory. Left-drag orbits, the wheel zooms, and right-drag pans. Select a logical correlation surface and cut away minus-Y faces to inspect its interior; Reset 3D view restores the fitted camera. Inventory rows show the library's block coordinates, kinds, port labels and pipe connections.

The open-port CNOT graph has six solid blocks, four logical ports, nine pipes and four correlation surfaces. The axes are logical spacetime coordinates: X/Y spatial, Z temporal. Face bases and geometric axis colors are distinct conventions. Correlation surfaces represent supported logical Pauli flow, not sampled physical errors or decoder corrections. Compile & simulate closes ports in Z, updates the rendered blocks and inventory, and generates a physical Stim circuit at scale k=1/2/3 (nominal distances 3/5/7). The nominal scale is not certification of circuit distance. Existing hardware shots are not mapped onto these objects. The previous QEC rounds and experiment replay remain separate tabs.

Circuit simulation defaults to uniform circuit noise p=1%, 16 shots, seed 42, k=3. Compilation runs in a background thread with progress reporting and an in-memory detector database. A scoped TQEC 0.2 serial-detector adapter avoids automatic Windows worker spawning. Ideal compiled circuits are reused when noise, seed or shot count changes. The physical circuit is displayed as an initial eight-TICK timeline excerpt and complete noisy Stim text.

Each noise instruction is sampled explicitly: DEPOLARIZE1, DEPOLARIZE2, X/Y/Z_ERROR and measurement-result flips. The chosen Pauli instructions are applied to a concrete circuit, which is then sampled; readout flips are applied to their corresponding records. Thus the fault table contains known simulation truth rather than inferred faults. PyMatching receives only the converted full-shot detector syndrome. Unsupported noise and record-controlled feedback are rejected. The decoder returns logical-frame predictions and matching-graph edges, not a unique physical data-qubit recovery string.

3D layers show circuit geometry, known sampled faults (red X, blue Z, green Y, orange readout), detector events (amber), predicted graph-recovery paths (purple), and decoded outcomes. The tick slider and Play circuit time progressively reveal events; lowering block opacity exposes the overlays. Clicking a sampled fault focuses its projected position. Positions are a normalized spacetime projection onto nearby block faces, not a compiler-certified physical-qubit-to-block map; exact qubit IDs and ticks remain in the event records, with spatial coordinates available in the full circuit. Boundary recovery endpoints are schematic. The decoder uses the full shot even when the slider shows an earlier time, so this is offline decoding, not active in-round correction. The decoded stage reports observed logical flips XOR predicted flips, retaining historical fault records. A graph syndrome explained by matching is not evidence of logical success.

The native renderer's four fixed Three.js 0.138.0 modules are fetched from the official package CDN through a whitelisted local endpoint and cached in server memory. Initial viewer loading needs internet access. No HTML, COLLADA, JavaScript asset, detector-database or simulation files are written. TQEC may access its standard application-data directory on import. Its dependency is recorded in the existing requirements file. Sources: [TQEC compilation and simulation](https://tqec.github.io/tqec/user_guide/quick_start.html), [TQEC graph construction and native viewer](https://tqec.github.io/tqec/user_guide/build_computation.html), [TQEC project](https://github.com/tqec/tqec).

### QEC rounds tab: a causal simulation with applied recovery

The regular QEC tab now has a QEC grid selector: rotated planar, unrotated planar, and torus / periodic toric code. Selecting a grid changes its actual stabilizer matrices, qubit count and decoder, and starts a fresh batch with the displayed parameters. Each topology remembers its own size; planar defaults are distance 7, and the basic torus defaults to L=3. Size 3–9 is supported.

Plaquettes use the RGB Pauli convention: X red, Z blue, Y green. These CSS codes have only X/Z stabilizer checks, so Y appears as a data-error label, not a third plaquette family. Filled polygons show each check's data-qubit support. The rotated code has weight-2 triangular boundary caps and weight-4 bulk checks; the unrotated code has weight-3 boundary and weight-4 bulk checks. Amber outlines indicate fired ideal checks. Predicted recovery remains purple to distinguish it from known simulated errors. Show check couplings optionally overlays the ancilla-to-data links.

The torus is shown as a flat periodic fundamental domain: opposite edges are identified, and seam copies bearing the same qubit ID represent the same qubit. Seam-crossing plaquettes and couplings wrap instead of drawing false long diagonals. The toric model has 2L² data qubits, L² X checks, L² Z checks and two logical qubits. Its logical-class display is ordered X₁,X₂,Z₁,Z₂. Matching uses the periodic check matrices; tests verify commuting stabilizers, anticommuting logical pairs, correction of single-qubit X/Y/Z faults, and survival of a noncontractible logical loop. At L=3 the example has 18 data qubits and 18 measured checks (16 independent checks).

QEC rounds is a separate in-memory CSS-code simulation, defaulting to the distance-7 rotated patch. Other defaults are 1% total depolarizing data noise per qubit per round, seven rounds, 100 shots, and seed 42. Each injected Pauli is equally likely X/Y/Z. Every round has four display stages: noise, ideal syndrome extraction, decoder prediction, and corrected residual frame. Play correction rounds advances through all stages; the slider, stage buttons and round table support direct inspection. A new batch initially selects the first shot and round containing a fault; all shots still enter the benchmark.

Independent X/Z PyMatching receives only the current ideal check bits and proposes a Pauli recovery. That recovery is actually XORed into the simulated frame before the next round's noise is generated. This implementation does not use the hardware viewer's representative-frame construction or its logical-class adjustment. Known truth appears as colored X/Y/Z letters and is used for scoring, never as decoder input. Purple P badges are predicted corrections; amber ! marks fired ideal checks. The selected-node panel separates the new fault, pre-correction truth, prediction and residual truth.

Measurements and recovery are perfect and instantaneous in this model. Noise is applied between rounds, without gate faults, ancilla faults, readout errors, decoherence timing, or decoder latency. It therefore does not model the existing circuit-level Stim runs or IBM jobs. There is no need for future or historical noisy readouts to decode this ideal-syndrome model. Noisy syndrome extraction would require a different temporal decoder and noise model.

The table compares QEC logical failures after each round with uncorrected logical-observable flips on a paired branch receiving exactly the same injected faults. Both residual logical components are available as simulation truth, not simultaneous hardware measurements. Remaining stabilizer-equivalent Paulis are harmless; a logical error can survive with all checks satisfied. Zero observed failures is not proof of zero true error probability. Batch parameters and raw simulation state stay in memory, and no files or hardware jobs are created. At the default seed, 100 shots contain 334 injected Paulis across seven rounds; zero QEC logical failures were observed, versus 40 uncorrected observable-flip samples at round seven. These numbers apply only to this ideal-check data-noise model.

### Predicted data recovery and before/after comparison

The Predicted final data recovery panel compares all 49 measured final data bits with a predicted virtual adjustment. Show predicted data corrections selects final readout and adds purple dashed circles with X/Z badges on selected data qubits. Data readout view switches the patch between measured bits and virtually adjusted bits. Amber detector events and the original stored measurements remain unchanged. Clicking a data qubit shows both values and the predicted frame separately.

The full-history PyMatching DEM returns logical-observable flips, not a unique physical Pauli string. The displayed frame is therefore a **representative**, constructed using auxiliary unit-weight matching on the final CSS stabilizer checks. If needed, a straight logical string changes its class to match the full-history decoder's prediction. It is not a physical mechanism reconstructed from matched DEM edges, and it is not asserted to minimize weight within the selected logical class. Only the readout-sensitive component is shown: X for Z-memory readout, Z for X-memory readout; complementary phase components are undetermined. Unsupported edited circuits display an unavailable message instead of inventing a frame.

For hardware shot 0, ordinary matching yields 14 representative X updates. Its logical flip changes from measured 1 to virtually adjusted 0. Final spatial-check violations change from 14/24 to 0/24. The latter is enforced by construction and cannot establish logical success: a wrong logical class can also satisfy every spatial check. This display neither changes historical syndrome events nor applies correction pulses to the QPU. The existing benchmark's logical predictions and failure counts are unchanged.

### Walkthrough: hardware shot 0 from the 1,000-shot p=1% run

Choose `IBM · 1000 shots · p=1% prior`, Measured / sampled replay, shot `0`, and Ordinary matching. This is job `dbp68ctt7fqc7388r5m0`. Shot numbers are zero-based. The interface uses an IBM Carbon-inspired light console, embedded IBM Plex Sans, square panels and blue controls. Fonts and their SIL license are embedded in the existing Python source; the browser makes no external font requests.

Circles represent data qubits; purple and teal squares represent X- and Z-check ancillas, respectively. Check type is not an inferred error type. Digits on squares are measured ancilla outcomes. Amber marks detector parity violations computed from those measurements. Blue cells in the history grid mean measured `1`; gray means `0`.

| View | Measured ancilla ones | Detector events |
|---|---:|---:|
| Round 1 | 23 | 8 |
| Round 2 | 31 | 26 |
| Round 3 | 21 | 26 |
| Round 4 | 25 | 20 |
| Round 5 | 26 | 25 |
| Round 6 | 23 | 17 |
| Round 7 | 29 | 22 |
| Final data readout | Not an ancilla round | 9 |

For example, click q2 at code coordinate (2, 0), an X-check ancilla. Its seven measured bits are `0,1,1,0,1,1,1`. At round 2 it has a detector event because `0 XOR 1 = 1`. At round 3 its measured bit is still `1`, but `1 XOR 1 = 0`, so no detector event fires there. First-round preparation boundaries and final data-readout boundaries use their annotated parity rules rather than this simple two-round comparison. Ancillas are measured and reset between rounds; the data qubits continue storing the state.

The inspector shows 153 fired detectors out of 336 for the entire shot. Both observed logical flip and ordinary matching's predicted logical flip are `1`, so the decoded residual is `1 XOR 1 = 0`: Logical match. This does not certify an error-free physical trajectory. Enabling Show decoder hypothesis adds purple dashed matching-graph edges, projected onto the source patch. It does not reveal measured error locations, and projection can hide time-separated or boundary edges. Switching decoders leaves raw measurements and detector bits unchanged.

The 44.8% KPI and benchmark table aggregate all 1,000 shots; they do not describe just this shot. All decoding uses the complete shot offline, including final readout. Moving the round slider reveals recorded data, not a causal decoder being executed on the QPU. The Pauli sandbox is a separate ideal-model experiment with a deliberately specified fault.

Design references: [Carbon typography](https://www.carbondesignsystem.com/building-blocks/foundations/typography/overview), [Carbon color](https://www.carbondesignsystem.com/building-blocks/foundations/color/overview), [IBM Plex](https://github.com/IBM/plex).

## IBM Open Plan

Use your free Open Plan instance CRN and an available backend from your IBM dashboard. IBM currently documents 10 minutes per rolling 28-day window. Small jobs can still spend substantial time on mid-circuit measurement and reset; 256 shots is a starting point, not a guaranteed quota estimate. Job mode is used without sessions.

The submission example below reproduces the **legacy five-qubit repetition circuit**, not the new distance-7 surface code. Before submitting surface-d7 files, assess hardware routing, measurement/reset duration, and effective fault propagation as described in [SURFACE-D7.md](SURFACE-D7.md). No distance-7 hardware performance is established by the local runs.

Set credentials locally, outside this chat. The CLI accepts `QISKIT_IBM_TOKEN`, or a previously saved Runtime account. It never writes tokens into run artifacts.

```powershell
$env:QISKIT_IBM_TOKEN = '<your API key>'
$openInstance = '<your OPEN PLAN instance CRN>'
# Read-only: inspect the backends accessible through that instance.
python -c "import os; from qiskit_ibm_runtime import QiskitRuntimeService; s=QiskitRuntimeService(channel='ibm_quantum_platform', token=os.environ['QISKIT_IBM_TOKEN'], instance='$openInstance'); print([b.name for b in s.backends(operational=True, simulator=False)])"

# This command submits an actual QPU job and consumes quota.
python pipeline.py submit example.stim --instance $openInstance --backend '<available backend>' --shots 256 --out runs\ibm-d3

# Run after completion (or allow this command to wait for the job).
python pipeline.py collect runs\ibm-d3
python pipeline.py collect runs\ibm-d3 --decoder none
```

Backend selection is explicit. The supplied instance must be your Open Plan instance; the program does not infer billing plan from its CRN. Backend availability and support for mid-circuit measurement/reset must be verified through the chosen account. Hardware execution has not been validated until a real job completes.

## Benchmark protocol and artifacts

The default local sweep now uses distance 7, rounds 3/7/11, and both logical-X and logical-Z memory. To reproduce the legacy repetition sweep, specify `--code repetition --distances 3 5 --rounds 1 3 5 --bases z`. For local decoder comparisons use the same `--seed` and circuit; for hardware use `collect` twice with the two decoder options. Use 10,000 local shots initially and increase if confidence intervals remain too wide.

Each run saves the exact Stim circuit, a SHA-256 circuit fingerprint, dependency versions, shot records (`measurements.npy`), and JSON statistics. Hardware submission also saves pre-transpile and ISA QPY circuits, layout, operation counts, backend and job ID. `prepare` saves QPY and a text drawing without contacting IBM.

Reported quantities:

- Logical failure probability **per shot**, with a 95% Wilson interval; zero observed failures still has a nonzero upper bound.
- Raw observable flip rate and detector event fraction.
- Decoder graph construction time, batch decode wall time and throughput; these are host measurements, not real-time hardware latency or QPU execution time.

The decoder graph comes from the **input Stim noise model**. It is not automatically calibrated from IBM gate errors, routing, idle times or readout errors. Treat the first hardware results as an end-to-end demonstration; calibrated decoder weights and noise-aware scheduling are follow-up work. Detector definitions are retained classically, rather than sent as hardware instructions.

Supported translation: `R/RX/RY`, `M/MX/MY`, `MR/MRX/MRY`, `H/X/Y/Z/S/S_DAG`, `CX/CY/CZ/SWAP`, expanded `REPEAT`, `TICK`, detector/observable/coordinate annotations. Stim stochastic noise is removed for hardware. Other operations, including `MPP`, record-controlled feedback and inverted measurement targets, fail explicitly. Decompose unsupported operations with a measurement-order-preserving method before using this pipeline; do not simply delete them.

Sources: [Crumble manual](https://github.com/quantumlib/Stim/blob/main/glue/crumble/README.md), [Stim formats and measurement conversion](https://github.com/quantumlib/Stim/blob/main/doc/usage_command_line.md), [PyMatching](https://pymatching.readthedocs.io/), [IBM Sampler results](https://quantum.cloud.ibm.com/docs/en/guides/sampler-input-output), [IBM plans](https://quantum.cloud.ibm.com/docs/en/guides/plans-overview).



<!-- decoder-literature-entry -->

## PDF batch extraction

Extract text from research papers and technical documents in batch:

```powershell
python pdf_extract.py ~/Documents/papers --out ~/papers_extracted
python pdf_extract.py ~/Documents/papers --combine  # single output file
python pdf_extract.py ~/Documents/papers --recursive  # recurse into subdirs
python pdf_extract.py ~/Downloads --min-size 1024  # skip tiny files
```

Produces per-PDF markdown files, a `manifest.json` summary, and optionally `ALL_EXTRACTED.md`. Uses pdfplumber (layout-aware) with pypdf fallback for metadata. Requires `venv-pdf`. See `pdf_extract.py --help` for full options.

## Decoder literature database

The [literature report](runs/pymatching2-comparison/report.md#decoder-literature-database) and `literature_database` in the existing [comparison JSON](runs/pymatching2-comparison/comparison.json) contain a dated, cited seed catalogue of high-accuracy and fast QEC decoders. Read it with `python -B compare_pymatching.py --literature`; filter with `--literature-decoder alphaqubit`, or request machine-readable metadata with `--literature-json`.

The original AlphaQubit PDF is archived inside that JSON without adding files. AlphaQubit and AlphaQubit 2 remain literature-only: official runnable weights were not found during this review. Published rates, simulated noise and accelerator throughput are kept distinct from our IBM observations. See [integration assessment and metric definitions](RUN-INVENTORY.md#november-10-alphaqubit-and-decoder-literature-registry).


## IBM hardware tab

The IBM hardware tab displays the bundled offline `ibm_marrakesh` coupling snapshot: 156 physical sites and 176 undirected links. Switch between the full chip and the submitted d3 Z-memory circuit’s used sites; optional edge labels count its 66 native CZ uses. Click a site or use the selector to inspect its direct neighbors and initial role. The snapshot date is unknown; this is not live calibration or a current fleet inventory.

The independent routing lesson steps through initial placement, a SWAP, a CZ, and an optional restoring SWAP on physical links 5–6–7. State-role labels move; physical links stay fixed. This lesson is not the actual submitted circuit’s SWAP history. The compiler panel explains optimization levels and routing methods and generates Qiskit example code without compiling or submitting a job.

The data in `ibm_hardware_snapshot.json` is copied from `experiments_data/marrakesh-qiskit-coupling-map.txt` and `experiments_data/d3-marrakesh-placement-audit.json` in the parent research workspace, so the viewer remains usable when the pipeline directory is copied on its own. `ibm_hardware.py` supplies the read-only API payload and tab UI.


### Verified submitted routing and Marrakesh noise evidence

IBM hardware now includes the submitted d3 Z-memory condition with an explanation of the experiment, actual 1,000-shot outcome, a color/number/vertex/edge legend, a verified routing-stage timeline, and a separate exact saved-native-instruction view. Colors follow circuit-state roles after complete SWAPs; physical p-labels and hardware links remain fixed. The routing timeline is compiler instruction order, not a physical pulse schedule. Native synthesis can merge instructions across routing operations.

`build_marrakesh_evidence.py` reconstructs the saved compilation recipe with post-routing instrumentation. The recovered circuit has 14 SWAPs, and its final native instruction stream/global phase and final layout match the saved 66-CZ QPY referenced by job dc1jj5eq4uuc73a415h0. The script records source/artifact/calibration fingerprints and compares levels 1 and 2 using the same placement, filtered graph and seed, validating both on 16 ideal shots. This is a verified reconstruction rather than an original pass log. Rebuild locally with `python -B build_marrakesh_evidence.py`; it never accesses an IBM account or submits jobs.

The noise workspace indexes the available local provider calibration snapshots (including job-execution snapshots), per-site and CZ-link metrics, date differences, 20 clean-memory hardware conditions, 4 SPAM controls, existing ancilla/shot-count/pilot studies, fit diagnostics, and related research artifacts. It preserves original files and shows source paths and SHA-256 fingerprints. Execution snapshots and calibration dates remain distinct. Refresh evidence index rereads saved files; Export organized profile JSON exports the organized evidence without raw shots, QPY blobs or account credentials. Clean-memory conditions link into existing shot replay as read-only archives.

This is an evidence organization layer for building a noise model, not a fitted full channel. Reported gate errors are not uniquely determined X/Y/Z probabilities. SPAM combines several effects, and logical memory outcomes depend on the code, routing, duration and decoder. Dedicated characterization remains necessary for leakage, reset, coherent errors, crosstalk, temporal correlations, and idle dynamics. The panel includes a measurement plan.

Run evidence checks with `python -B -m unittest test_marrakesh_evidence -v`.


### Theoretical d3 mapping

IBM hardware → Theoretical d3 mapping shows the source code graph and initial Marrakesh placement side by side. Select any vertex or use the circuit-qubit selector to link its theoretical coordinate and physical site. Blue solid requirements are directly connected at the initial placement; amber dashed requirements need routing and are not physical couplers or actual SWAP paths. Purple dotted curves relate the two drawings of the same selected state. The graph contains 17 source qubits, 24 required pairs, and 8 initially direct pairs, verified against saved source coordinates, layout and hardware edges. The assignment table lists all 17 mappings. The separate recovered-routing panel tracks subsequent state movement.


### Observed distance-5 hardware shots

IBM hardware → Observed d5 shots indexes the clean-memory/SPAM group (12 conditions, 12,000 shots), ancilla-50k-d5 (54 conditions, 50,000 shots), and ancilla-50k-per-condition-d5 (54 conditions, 600,000 shots). The inspector reads losslessly stored hardware measurements and shows individual bits with source-round labels and actual physical measurement operands from the saved native QPY. Fired detector parities and logical readout are derived from the saved source circuit; ordinary PyMatching predictions and decoded residuals are explicitly marked as model-dependent offline inference. No gate-level physical faults, Pauli identities or leakage trajectories are identified. SPAM wrong bits are control mismatches, not diagnosed causes.

The selected condition has a 50-shot page and per-shot CSV export. `export_d5_observed.py` produces all 662,000 per-shot summary records plus a provenance index in the parent output directory, and independently checks every recomputed raw/decoded group total against the stored reports. Rebuild with `python -B export_d5_observed.py`. The full compressed CSV and JSON index are also linked from the panel. Calibration metrics remain available as a separate evidence layer. These exports do not submit or retrieve IBM jobs.

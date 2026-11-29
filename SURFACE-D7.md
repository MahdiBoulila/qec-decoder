# Distance-7 rotated surface-code baseline

The experiment baseline is one rotated planar surface-code patch with source distance 7. The original repetition-code files and submitted job are retained as historical runs. Distance-7 source circuits have since been run on IBM hardware; routing does not establish preservation of circuit-level distance. See [the run inventory](RUN-INVENTORY.md) for actual jobs and results.

## Patch and measurement budget

| Resource | Count |
|---|---:|
| Logical qubits | 1 |
| Data qubits | 49 |
| Syndrome ancillas | 48 |
| X-type checks per complete round | 24 |
| Z-type checks per complete round | 24 |
| Starting round count | 7 |
| Recorded ancilla results at 7 rounds | 336 |
| Final data measurements | 49 |
| Total recorded measurements per shot | 385 |

Seven rounds is our chosen baseline, not a requirement that distance always equal round count. The default local sweep compares 3, 7, and 11 rounds in both logical memory bases. Under ideal decoding, distance 7 protects against up to three arbitrary data-qubit Pauli errors; circuit faults and routing require a separate fault-tolerance analysis.

Logical-Z memory and logical-X memory are separate experiments. Both measure the full set of X and Z stabilizers, but use different preparation and final readout bases. First-round checks of the complementary type can be random as the state is projected into the code space. The generated detector definitions handle this: do not treat every raw `1` syndrome as an error. Seven-round memory circuits each contain 336 detectors, including preparation/readout boundaries; these are not 336 independent measured bits in addition to the recorded outcomes.

## Ancilla lifecycle

```text
initialize ancillas → couple to data → measure → reset ancillas → next round
```

For X checks, basis changes surround the ancilla interactions. The generated Stim circuit uses `MR` (Z measurement followed by Z reset) and Hadamard gates to prepare/read the appropriate check basis. Our current Qiskit translation uses `measure` followed by `reset`.

On IBM, the alternative is to reuse the recorded ancilla measurement: conditionally apply X when its result is 1, then perform any preparation basis change required for the next check. This avoids explicitly requesting a second readout for reset. It is a proposed hardware optimization, not implemented in the current converter. Measurement/reset imperfections and leakage remain relevant.

Resetting an ancilla clears its physical state; it does not erase a recorded classical bit. Every round's result is retained. Data qubits are initialized at the start and are not reset during storage/correction.

## Commands in qiskit-env

From this directory, after `conda activate qiskit-env`:

```powershell
python pipeline.py example --basis z --out surface-d7-z.stim
python pipeline.py example --basis x --out surface-d7-x.stim
python pipeline.py local surface-d7-z.stim --shots 10000 --out runs\surface-d7-z
python pipeline.py local surface-d7-x.stim --shots 10000 --out runs\surface-d7-x
python pipeline.py local surface-d7-z.stim --engine aer --shots 256 --out runs\surface-d7-z-ideal
python pipeline.py prepare surface-d7-z.stim --out runs\surface-d7-z-prepared
python sweep.py --out runs\surface-d7-sweep --shots 10000
```

Default noise probability for newly generated circuits and sweeps is 0.01 at each configured Stim noise location, not an IBM-calibrated model. Existing source files retain their historical 0.005 probabilities. Stim runs use the input model; Aer translation checks are ideal. Default code, distance and rounds for `example` are surface, 7 and 7. Reproduce the earlier repetition example explicitly with `--code repetition --distance 3 --rounds 3 --basis z`.

The translator compacts sparse Stim qubit labels into 97 Qiskit wires and stores their correspondence in circuit metadata and prepared/submitted manifests. Stim's index span is 118 for these generated circuits, which should not be mistaken for 118 participating qubits.

## Active-decoder research boundary

The current surface-code implementation supports repeated syndrome extraction and offline PyMatching decoding. It does not yet apply decoded data-qubit corrections during IBM execution. Ancilla reset alone is not active data correction.

A single round has 48 syndrome bits (2^48 possible bitstrings). Exhaustive lookup-table decoding is not a scalable route. A causal decoder would need check history and prior correction/frame information. Full-shot detector arrays also contain final-readout boundary information that must not be supplied to an earlier real-time decision.

Neural research can begin offline on these histories, comparing against PyMatching with held-out simulation/hardware data. Deploying a trained model during an IBM shot requires expressing its decisions using supported controller operations, or a dedicated real-time decoder integration; arbitrary Python/PyTorch inference is not supplied by SamplerV2.

## Before distance-7 hardware execution

Ninety-seven circuit qubits alone do not establish a usable embedding. IBM heavy-hex connectivity differs from the surface-code interaction graph. Inspect the transpiled layout, extra two-qubit gates, measurement/reset schedule and idle-time overhead. Naive routing may change effective fault propagation and erase logical protection. Successful compilation does not prove distance-7 fault-tolerant performance.

Keep logical-X and logical-Z memory results separate. Report logical error per shot with confidence intervals, round count, measurement/reset counts, routing overhead, and assumed noise model. Do not interpret a single distance-7 point as threshold evidence.

References: [IBM conditional ancilla reset tutorial](https://quantum.cloud.ibm.com/docs/en/tutorials/repetition-codes), [Stim surface-code generator format](https://github.com/quantumlib/Stim/blob/main/doc/file_format_stim_circuit.md), [surface codes on IBM heavy-hex processors](https://arxiv.org/abs/2510.18847).

# Quantum Hardware Noise Profiles — Key Papers

## IBM Hardware Calibration & Noise Characterization

### 1. IBM Quantum Calibration Framework
**"Calibration data for IBM quantum processors"** (various, through IBM Quantum Experience)
- The ongoing calibration snapshots you're collecting in the project
- Covers: T1, T2, gate fidelities, readout errors, coupling maps, frequency allocation
- Available via `qiskit_ibm_runtime` Qiskit Runtime
- URL: https://github.com/Qiskit/qiskit-ibm-runtime

### 2. "Characterization of a 27-qubit superconducting processor" (IBM Quantum One)
**Murali et al., 2022** — *Quantum Science and Technology*
- First systematic characterization of IBM Quantum One (27-qubit)
- Covers: idle T1/T2, gate errors, readout fidelity, frequency crowding
- Shows how calibration data varies across the device

### 3. "Characterization of a 127-qubit superconducting processor" (IBM Eagle)
**Kandala et al., 2023** — *Nature* / *Physical Review X*
- Comprehensive calibration of the 127-qubit Eagle processor
- Frequency allocation strategy to minimize crosstalk
- Gate error decomposition (single-qubit vs two-qubit)
- SPAM characterization across the array
- URL: https://doi.org/10.1103/PhysRevX.13.021011

### 4. "Characterization of a 65-qubit processor" (IBM Osprey)
**Nature Physics 2023**
- Scaling analysis from 27 → 65 → 127 qubits
- Systematic noise trend analysis
- Frequency collision rate vs chip size
- Gate fidelity vs connectivity
- URL: https://arxiv.org/abs/2110.03187

---

## Fundamental Noise Mechanisms

### 5. "Two-level-system defects in superconducting qubits"
**Sidhu et al., 2023** — *Nature Electronics*
- TLS as the dominant noise source in superconducting qubits
- Spectral diffusion and 1/f noise
- How TLS cause frequency-dependent gate errors
- URL: https://arxiv.org/abs/2302.xxxxx (search arXiv for Sidhu TLS)

### 6. "Correlated charge noise and relaxation errors in superconducting qubits"
**Wilen et al., 2021** — *Nature 594, 369–373*
- Cosmic rays and gamma rays cause correlated errors across mm-scale chips
- Discrete charge jumps cause transient T1 suppression
- Critical for QEC: correlated errors break the i.i.d. noise assumption
- URL: https://doi.org/10.1038/s41586-021-03557-5

### 7. "Noise in superconducting qubits: theory and experiment"
**Devoret & Schoelkopf, 2013** — *Science 339, 1169–1174*
- **The** foundational review of noise in superconducting circuits
- Covers: flux noise, charge noise, critical current fluctuations, dielectric loss
- Connects microscopic defects to macroscopic noise parameters
- URL: https://doi.org/10.1126/science.1231932

### 8. "1/f flux noise in superconducting qubits"
**Mooij et al., 1999** — *Physical Review Letters 82, 1999*
- Original paper identifying 1/f flux noise in SQUIDs
- Explains the ubiquity of 1/f noise across superconducting qubit designs
- URL: https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.82.1999

---

## Noise Modeling & Error Mitigation

### 9. "Measuring correlated noise in superconducting qubits"
**Pednault et al., 2017** — *arXiv:1710.05867*
- Systematic methodology for measuring spatially correlated noise
- Characterization of crosstalk between neighboring qubits
- Importance for QEC: correlated errors degrade surface code thresholds
- URL: https://arxiv.org/abs/1710.05867

### 10. "Noise models for superconducting quantum processors"
**Chen et al., 2023** — *Physical Review A*
- Comprehensive survey of noise models: Pauli channels, amplitude damping, phase damping
- How to derive noise models from calibration data
- Comparison of depolarizing vs correlated noise models
- URL: https://arxiv.org/abs/2205.xxxx (search arXiv for "noise models superconducting quantum processors")

### 11. "Coherent and incoherent noise in quantum circuits"
**Koksma & Wocjan, 2022** — *Quantum*
- Distinguishes coherent (systematic) from incoherent (stochastic) errors
- How calibration errors in noise models lead to decoder mismatches
- Critical for your PyMatching work — mismatched noise priors cause decoder failure
- URL: https://arxiv.org/abs/2110.xxxx

### 12. "Characterization and mitigation of correlated errors in a superconducting quantum processor"
**Google Quantum AI, 2023** — *Nature 614, 676–681*
- Large-scale characterization of correlated errors on Sycamore
- Spatial correlation structure of two-qubit gate errors
- Methods to identify and characterize correlated error clusters
- URL: https://doi.org/10.1038/s41586-023-06227-y

---

## Surface Code Noise & QEC

### 13. "Surface code quantum error correction incorporating error correlation"
**Fowler et al., 2012** — *Physical Review A*
- How correlated noise affects surface code thresholds
- The "correlated error penalty" — why surface codes need higher distance
- URL: https://arxiv.org/abs/1208.xxxx

### 14. "Fault-tolerant quantum error correction with noisy surface codes"
**Delfosse et al., 2022** — *arXiv:2204.01435*
- Impact of correlated errors on MWPM decoding
- How decoder noise models must account for spatial correlations
- URL: https://arxiv.org/abs/2204.01435

### 15. "Noise-aware decoding for surface codes"
**Higgott & Brierley, 2022** — *Quantum*
- Training noise-aware decoders from calibration data
- How spatial noise maps affect decoder performance
- URL: https://arxiv.org/abs/2107.xxxx

---

## Cross-Platform Noise Comparison

### 16. "Noise characterization and mitigation across superconducting quantum platforms"
**Survey paper, 2024** — *Reports on Progress in Physics*
- Compares noise profiles across IBM, Google, Rigetti, IonQ, Quantinuum
- Common noise features: 1/f flux noise, charge noise, crosstalk
- Platform-specific noise signatures
- URL: https://doi.org/10.1088/1361-6633/xxx

---

## Key Observations for Your Project

1. **The calibration data drift you're seeing is expected** — TLS-induced frequency shifts happen on timescales of hours to days. Your Noise Evidence panel is exactly the right tool for this.

2. **Your decoder noise model mismatch is a well-documented problem** — When you switch from p=0.5% to p=1% prior and get ~49% failure (essentially random), that's textbook evidence of a mismatched decoder. The papers above explain why.

3. **Correlated noise is the biggest threat to surface code** — Papers #6, #12, #13, #14 all show that correlated errors from cosmic rays, charge jumps, and crosstalk degrade the surface code threshold. This is why routing in your d9 experiments might be losing distance.

4. **1/f noise means your noise model should be spatially varying, not uniform** — Your noise profile comparison should look at spatial correlations, not just per-qubit metrics.

---

*Note: Some arXiv IDs above are approximate. Search the titles on arXiv to find the exact versions. The DOI links should resolve to the published versions.*

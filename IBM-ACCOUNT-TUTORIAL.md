# Connect IBM Quantum and view your experiments locally

QEC Observatory runs on your computer. It currently has no separate hosted user
account: your local Qiskit credential profile connects to your IBM Quantum account.
GitHub provides the source code; signing into GitHub does not grant IBM access.

## 1. Start from the repository

```powershell
git clone https://github.com/MahdiBoulila/qec-decoder.git
cd qec-decoder
conda activate qiskit-env
python -m pip install -r requirements.txt
```

If needed, create the environment first with `conda create -n qiskit-env python=3.12`.
The repository is private, so cloning requires GitHub access. In the original
research workspace, run these Python commands from `qec-pipeline` instead.

## 2. Link your IBM account once

Sign in to [IBM Quantum Platform](https://quantum.cloud.ibm.com/), create an API key
from the dashboard, and copy your instance CRN from the Instances page. Use your
Open Plan instance if you are using free access. Follow IBM's
[credential setup instructions](https://quantum.cloud.ibm.com/docs/en/ibm-quantum-compute/save-credentials).

```powershell
python ibm_archive.py login --name qec-observatory
```

Paste the API key into the hidden terminal prompt and the CRN into the next prompt.
Leaving the CRN blank restricts automatic selection to Open Plan instances.
The key is never passed as a command-line argument or written into experiment
archives. Qiskit saves the profile in your user directory at
`~/.qiskit/qiskit-ibm.json`; treat that local file as a secret. This is a Qiskit
configuration file, not an encrypted Observatory credential vault.

Use `login --name qec-observatory --overwrite` to replace an expired key. Add
`--default` only if you want this profile to become Qiskit's default, including
for the existing hardware/noise collectors. The archive commands below select
the profile explicitly and do not change your existing default.

## 3. List and download existing jobs

```powershell
python ibm_archive.py --account qec-observatory jobs --limit 20
python ibm_archive.py --account qec-observatory pull YOUR_JOB_ID
```

You can provide several job IDs after `pull`. The command retrieves completed
Sampler jobs visible to the selected account and instance. It submits no circuits
and consumes no QPU execution time. Pending jobs are skipped with an error instead
of waiting. Access errors may mean the job belongs to another instance/profile.
The tool currently supports Sampler BitArray results, not Estimator results.

Each job is stored under `local_data/ibm/JOB_ID.json` relative to the project root.
Every classical register and PUB is retained, including parameter-sweep axes,
all shots and original packed bit order. SHA-256 checksums protect the saved
register arrays. Available execution-time calibration is collected separately
from measurements; an unavailable calibration endpoint is recorded in the archive.
Arbitrary job inputs, circuit objects, parameter bindings and result metadata are
not backed up by this format. Keep your submitted circuits and parameter values
with your research records. Repeating a pull preserves the existing archive.

## 4. Preserve our existing project data without IBM access

```powershell
python ibm_archive.py import-project
python ibm_archive.py list
```

This copies supported saved multi-case QEC records from local run manifests and
the included short-memory baseline into the archive. It preserves the saved case
order, which is explicitly distinguished from verified Runtime PUB order. Legacy
single-circuit runs remain in their original `runs/` files and viewer library.
The fresh checkout includes the 24-case, 1,000-shots-per-case Marrakesh baseline;
the larger private ancilla run archives are available only where already saved.
No account, token or instance field is copied from historical manifests.

## 5. Browse offline

```powershell
python -B compare_hardware_shots.py --serve --port 8765
```

Open [QEC Observatory](http://127.0.0.1:8765/) and select **Local IBM data**.
Choose a job, PUB/saved case, and classical register, then click **Show shots**.
For parameter sweeps, enter the index as a JSON array, for example `[0]`.
The page previews the first 20 shots; the disk archive contains every shot.
Refresh the page after importing another job. No IBM login is required to read
archived shots. Keep the server bound to localhost as configured.

**Experiment replay** continues to show our circuit-aware QEC datasets, including
syndrome rounds and decoder predictions. Generic jobs downloaded into Local IBM
data are raw register inspections. They are not automatically assigned a surface
code, detector model or LER: that requires their exact circuit and classical-bit
mapping. Classical outcomes alone cannot reveal the actual X/Y/Z fault history.

## 6. Load the complete data in Python

```python
from ibm_archive import load_register

bits = load_register('YOUR_JOB_ID', pub=0, register='meas')
print(bits.shape, bits.num_shots, bits.num_bits)
# For a sweep, select a setting first, for example bits = bits[0].
counts = bits.get_counts()
shot_bits = bits.to_bool_array(order='little')
# shot_bits[..., shot, classical_bit] matches our chronological measurement arrays
# only when the submitted circuit wrote successive measurements to successive bits.
```

Register names may differ from `meas`. See `python ibm_archive.py list`.
The [BitArray documentation](https://quantum.cloud.ibm.com/docs/en/api/qiskit/qiskit.primitives.BitArray)
explains packed bytes, shot axes and bitstring ordering. Multiple registers remain
separate so their mapping cannot be silently confused. Reading uses NumPy with
`allow_pickle=False` and verifies array checksums.

## 7. Save hardware characterization too

```powershell
python noise_profiles.py --baseline-dir output --output output/noise_profiles --figures-dir experiments_data
```

This uses the saved default profile and downloads current backend profiles. These
are different from job-execution calibration: always compare their timestamps.
T1/T2, readout, 1Q/2Q gate errors and durations are estimates, not measured
per-shot X/Y/Z labels. See the README for plotting saved snapshots offline.

`local_data/`, `runs/`, `.env` and the credential filename are excluded from Git.
Back up private archives separately; do not commit keys or personal hardware data.

"""Link a local IBM profile and archive completed Sampler jobs without submitting work."""
import argparse
import base64
from datetime import datetime, timezone
import getpass
import hashlib
import io
import json
from pathlib import Path
import re
import tempfile

import numpy as np
from project_paths import PROJECT_ROOT, OUTPUT_DIR, RUNS_DIR

ARCHIVE_ROOT = PROJECT_ROOT / 'local_data' / 'ibm'

# The browser reads local archives only; credentials and IBM network access stay in the CLI.
ARCHIVE_HTML = '''<!doctype html><meta charset="utf-8"><title>Local IBM data | QEC Observatory</title>
<style>body{font:16px Arial,sans-serif;background:#f4f4f4;color:#161616;margin:0}header{background:#161616;color:white;padding:24px}main{max-width:1100px;margin:32px auto;padding:24px;background:white}a{color:#0f62fe}button,select,input{padding:12px;margin:8px 8px 8px 0;border:1px solid #8d8d8d}button{background:#0f62fe;color:white;border:0}pre{background:#f4f4f4;padding:16px;overflow:auto;max-height:500px}label{display:inline-block}small{color:#525252}</style>
<header>QEC Observatory / Local IBM data</header><main><a href="/">← Observatory</a><h1>Your archived experiments</h1>
<p>Offline Sampler measurements. These are recorded classical outcomes, not identified physical errors or decoder predictions.</p>
<p>Import saved project shots with <code>python ibm_archive.py import-project</code>, or retrieve your own completed job with <code>python ibm_archive.py --account qec-observatory pull JOB_ID</code>. Refresh this page afterward.</p>
<label>Job<br><select id="job"></select></label><label>PUB / saved case<br><select id="pub"></select></label><label>Classical register<br><select id="reg"></select></label>
<label>Sweep index (JSON array)<br><input id="idx" value="[]"></label><button id="show">Show shots</button>
<p id="context"></p><small>Preview: first 20 shots at the chosen parameter setting. Bitstrings display highest-index classical bit on the left. Every shot remains in the local archive.</small><pre id="out">Loading…</pre></main>
<script>
const el=id=>document.getElementById(id);let jobs=[];
function options(id,rows){el(id).replaceChildren(...rows.map(([value,text])=>{const o=document.createElement('option');o.value=value;o.textContent=text;return o}))}
function registers(){const p=jobs[el('job').value]?.pubs[el('pub').value];options('reg',Object.keys(p?.registers||{}).map(n=>[n,n]));const c=p?.context||{};el('context').textContent=JSON.stringify(Object.fromEntries(Object.entries(c).filter(([k])=>!k.includes('circuit'))));const r=Object.values(p?.registers||{})[0];el('idx').value=JSON.stringify((r?.shape||[]).map(()=>0))}
function publications(){const j=jobs[el('job').value];options('pub',(j?.pubs||[]).map((p,i)=>[i,String(i)]));registers()}
el('job').onchange=publications;el('pub').onchange=registers;
el('show').onclick=async()=>{try{const j=jobs[el('job').value];if(!j)return;const q=new URLSearchParams({job:j.job_id,pub:el('pub').value,register:el('reg').value,index:el('idx').value});const r=await fetch('/api/ibm-archive?'+q);const d=await r.json();if(!r.ok)throw Error(d.error||'Unable to load register');el('out').textContent=JSON.stringify(d,null,2)}catch(e){el('out').textContent=e.message}};
fetch('/api/ibm-archive').then(r=>r.json()).then(d=>{jobs=d.jobs;options('job',jobs.map((j,i)=>[i,j.job_id+' · '+j.backend+' · '+j.origin]));publications();el('out').textContent=jobs.length+' local jobs. Select a register and show shots.'}).catch(e=>el('out').textContent=e.message);
</script>'''


def safe_id(value):
    """Prevent job identifiers from escaping the archive directory."""
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', value):
        raise ValueError('Invalid archive identifier')
    return value


def write_archive(job_id, pubs, *, backend=None, origin='IBM Runtime', metrics=None,
                  calibration=None, root=ARCHIVE_ROOT):
    """Write packed registers atomically; retain PUB, sweep, shot and bit axes."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    target = root / (safe_id(job_id) + '.json')
    if target.exists():
        return target
    entries = []
    for pub in pubs:
        registers = {}
        for name, bits in pub['registers'].items():
            buffer = io.BytesIO()
            np.save(buffer, bits.array, allow_pickle=False)
            raw = buffer.getvalue()
            # Compress without changing IBM's packed-byte ordering or sweep shape.
            import zlib
            registers[name] = dict(num_bits=bits.num_bits, num_shots=bits.num_shots,
                shape=list(bits.shape), encoding='npy-zlib-base64',
                sha256=hashlib.sha256(raw).hexdigest(),
                data=base64.b64encode(zlib.compress(raw)).decode('ascii'))
        entries.append(dict(registers=registers, context=pub.get('context', {})))
    document = dict(schema='qec-observatory.ibm-sampler.v1', job_id=job_id,
        backend=backend, origin=origin, archived_utc=datetime.now(timezone.utc).isoformat(),
        pubs=entries, metrics=metrics, calibration=calibration,
        scope='Sampler classical registers; not a complete Runtime job backup')
    # A temporary sibling and replace keep partial downloads out of the catalog.
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=root,
                                     suffix='.tmp', delete=False) as handle:
        json.dump(document, handle, indent=2)
        temporary = Path(handle.name)
    temporary.replace(target)
    return target


def load_register(job_id, pub=0, register=None, *, root=ARCHIVE_ROOT):
    """Verify an archived register before reconstructing the Qiskit BitArray."""
    from qiskit.primitives import BitArray
    from hardware_trial import decode_measurements
    document = json.loads((Path(root) / (safe_id(job_id) + '.json')).read_text())
    registers = document['pubs'][pub]['registers']
    if register is None:
        if len(registers) != 1:
            raise ValueError('Choose a register explicitly for a multi-register PUB')
        register = next(iter(registers))
    entry = registers[register]
    bits = BitArray(decode_measurements(entry), entry['num_bits'])
    if list(bits.shape) != entry['shape'] or bits.num_shots != entry['num_shots']:
        raise ValueError('Archived register dimensions do not match metadata')
    return bits


def catalog(root=ARCHIVE_ROOT):
    """Return lightweight offline inventory without sending shot payloads to the browser."""
    rows = []
    for path in sorted(Path(root).glob('*.json')):
        doc = json.loads(path.read_text())
        rows.append({key: doc.get(key) for key in
                     ('job_id', 'backend', 'origin', 'archived_utc', 'scope')})
        rows[-1]['pubs'] = [dict(context=pub.get('context', {}), registers={
            name: {key: value[key] for key in ('num_bits', 'num_shots', 'shape')}
            for name, value in pub['registers'].items()}) for pub in doc['pubs']]
    return rows


def pull_job(service, job_id, *, root=ARCHIVE_ROOT):
    """Retrieve existing Sampler results and execution-time characterization only."""
    from qiskit.primitives import BitArray
    from hardware_trial import hardware_calibration
    target = Path(root) / (safe_id(job_id) + '.json')
    if target.exists():
        return target
    job = service.job(job_id)
    if str(job.status()).upper() != 'DONE':
        raise ValueError('Only completed jobs can be archived')
    pubs = []
    for result in job.result():
        fields = dict(result.data.items())
        if not fields or any(not isinstance(value, BitArray) for value in fields.values()):
            raise ValueError('This archive supports Sampler BitArray results; no fields were silently dropped')
        pubs.append(dict(registers=fields))
    calibration = hardware_calibration(job)
    # Use the existing collector whitelist rather than persisting job.inputs/account settings.
    return write_archive(job_id, pubs, backend=job.backend().name,
                         calibration=calibration, root=root)


def import_project(root=ARCHIVE_ROOT):
    """Preserve already-saved QEC case shots without contacting IBM or copying credentials."""
    from qiskit.primitives import BitArray
    from hardware_trial import decode_measurements
    sources = list(RUNS_DIR.rglob('manifest.json'))
    if (OUTPUT_DIR / 'ibm-clean-memory-hardware.json').exists():
        sources.append(OUTPUT_DIR / 'ibm-clean-memory-hardware.json')
    paths = []

    def visit(node):
        # Historical manifests nest multiple jobs. Import only saved case records.
        if not isinstance(node, dict):
            return
        cases = node.get('cases', [])
        if node.get('job_id') and cases and all('measurements' in case for case in cases):
            pubs = []
            for case in cases:
                values = decode_measurements(case['measurements']).astype(bool)
                # Existing project arrays index classical bits from least significant to most.
                bits = BitArray.from_bool_array(values, order='little')
                context = {key: case[key] for key in ('id', 'distance', 'basis', 'rounds',
                    'variant', 'source_circuit', 'model_circuit', 'x_preparation_by_round') if key in case}
                if 'distance' not in context and 'distance' in node:
                    context['distance'] = node['distance']
                pubs.append(dict(registers={'meas': bits}, context=context))
            paths.append(write_archive(node['job_id'], pubs, backend=node.get('backend'),
                origin='Existing local QEC records; case order, not verified Runtime PUB order', root=root))
        for key, value in node.items():
            if isinstance(value, dict) and key != 'ising_experiments':
                visit(value)

    for source in sources:
        visit(json.loads(source.read_text()))
    return paths


def main():
    """Use interactive credentials, explicit job IDs and a local offline catalog."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--account', help='Saved Qiskit profile; otherwise use the saved default')
    parser.add_argument('--root', type=Path, default=ARCHIVE_ROOT)
    sub = parser.add_subparsers(dest='command', required=True)
    login = sub.add_parser('login')
    login.add_argument('--name', default='qec-observatory')
    login.add_argument('--default', action='store_true')
    login.add_argument('--overwrite', action='store_true')
    jobs = sub.add_parser('jobs')
    jobs.add_argument('--limit', type=int, default=20)
    pull = sub.add_parser('pull')
    pull.add_argument('job_ids', nargs='+')
    sub.add_parser('import-project')
    sub.add_parser('list')
    args = parser.parse_args()
    if args.command == 'list':
        print(json.dumps(catalog(args.root), indent=2))
        return
    if args.command == 'import-project':
        for path in import_project(args.root):
            print(path)
        return
    from qiskit_ibm_runtime import QiskitRuntimeService
    if args.command == 'login':
        token = getpass.getpass('IBM Cloud API key (hidden): ')
        instance = input('IBM instance CRN (Enter for Open Plan selection): ').strip()
        QiskitRuntimeService.save_account(channel='ibm_quantum_platform', token=token,
            instance=instance or None, plans_preference=['open'], name=args.name,
            set_as_default=args.default, overwrite=args.overwrite)
        print('Saved local Qiskit profile:', args.name)
        return
    service = QiskitRuntimeService(name=args.account) if args.account else QiskitRuntimeService()
    if args.command == 'jobs':
        for job in service.jobs(limit=args.limit):
            print(job.job_id(), job.status(), job.backend().name)
    else:
        failures = []
        for job_id in args.job_ids:
            try:
                print(pull_job(service, job_id, root=args.root))
            except Exception as error:
                # Avoid printing SDK exception text, which can contain account endpoints/settings.
                failures.append(job_id)
                print(f'{job_id}: archive failed ({type(error).__name__}); check status, access and result type')
        if failures:
            raise SystemExit(1)


if __name__ == '__main__':
    main()

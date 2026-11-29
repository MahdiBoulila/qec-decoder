"""Compare completed IBM shot-count trials of an identical compiled circuit."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import threading
import secrets
from tempfile import NamedTemporaryFile
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
from zipfile import ZipFile

import numpy as np
import pymatching
import stim
from scipy.stats import hypergeom

from pipeline import load, write_json, generated_memory
from ibm_hardware import IBM_HTML, IBM_SCRIPT, hardware_snapshot
from marrakesh_noise import NOISE_HTML, NOISE_SCRIPT, noise_evidence, routing_evidence
from d3_mapping import D3_MAPPING_HTML, D3_MAPPING_SCRIPT
from d5_observed import D5_HTML, D5_SCRIPT, observed_catalog, observed_shot
from project_paths import OUTPUT_DIR

LIBRARY_METADATA = Path(__file__).parent/'runs/ibm-surface-d7-10-vs-100/comparison.json'


@lru_cache(maxsize=1)
def _sweep_archive(path, revision):
    """Reuse the packed archive until the file changes."""
    return json.loads(path.read_text())


def _run_timestamp(status):
    """Prefer the execution timestamp; fall back to creation for older jobs."""
    timestamps = ((status.get('metrics') or {}).get('timestamps') or {})
    return timestamps.get('running') or timestamps.get('created')


def append_trial(directory, key, trial):
    """Add a shot-count experiment to existing JSON/Markdown without new files.

    Raw shots stay compressed in JSON; original small/large records are retained.
    Fingerprints prohibit silently comparing a differently routed circuit.
    """
    path = directory/'comparison.json'
    markdown = directory/'report.md'
    if not path.is_file() or not markdown.is_file():
        raise ValueError('An existing comparison is required')
    document = json.loads(path.read_text())
    reference = document['large_run']['manifest']
    for field in ['backend', 'circuit_sha256', 'isa_sha256', 'sampler_options']:
        if reference[field] != trial['manifest'][field]:
            raise ValueError(f'Added experiment differs in {field}')
    document.setdefault('additional_trials', {})[key] = trial
    write_json(path, document)
    # Regenerate the display from preserved records, not rounded percentages.
    trials = [document['small_run'], document['large_run']]
    trials.extend(document['additional_trials'].values())
    sizes = [t['manifest']['shots'] for t in trials]
    labels = [f"{t['manifest']['shots']} shots · p={100*t['manifest'].get('decoder_noise',0.005):g}% prior" for t in trials]
    lines = ['# ' + ' versus '.join(map(str, sizes)) + ' shots: same IBM circuit', '',
        f"Backend `{reference['backend']}`; identical compiled circuit and execution options; separate hardware jobs.", '',
        '| Decoder | ' + ' | '.join(f'{label} (95% Wilson interval)' for label in labels) + ' |',
        '|---|' + '---:|'*len(trials)]
    for decoder in ['none', 'pymatching', 'pymatching-correlated']:
        cells = []
        for t in trials:
            r = t['results'][decoder]
            lo, hi = r['wilson_95_interval']
            cells.append(f"{r['failures']}/{r['shots']} ({100*r['logical_error_per_shot']:.1f}%; {100*lo:.1f}%–{100*hi:.1f}%)")
        lines.append('| ' + decoder + ' | ' + ' | '.join(cells) + ' |')
    lines += ['', '## Provenance and detector activity', '']
    for t in trials:
        m = t['manifest']
        usage = t['status']['metrics']['usage'].get('quantum_seconds')
        lines.append(f"- {m['shots']} shots: job `{m['job_id']}`; detector events {t['detector_events']}/{t['detector_opportunities']} ({100*t['detector_events']/t['detector_opportunities']:.2f}%); QPU usage {usage} seconds.")
    lines += ['', *['- '+note for note in document['notes']],
        '- The additional trial measurements are losslessly encoded in the existing comparison JSON under additional_trials; no new data files were created.',
        '- More shots improve statistical precision, not protection within a shot. All decoding is offline.',
        '- p labels are decoder assumptions. The native hardware error rate was not set or controlled.',
        '- Generic routing and an unfitted source noise model do not establish preserved circuit-level distance or a decoder advantage.']
    markdown.write_text('\n'.join(lines)+'\n', encoding='utf-8')


def read_run(path):
    """Validate provenance and dimensions before loading a completed hardware trial for comparison."""
    manifest = json.loads((path/'manifest.json').read_text())
    if hashlib.sha256((path/'isa.qpy').read_bytes()).hexdigest() != manifest['isa_sha256']:
        raise ValueError(f'Compiled circuit fingerprint mismatch in {path}')
    c = load(path/'circuit.stim')
    if hashlib.sha256(str(c).encode()).hexdigest() != manifest['circuit_sha256']:
        raise ValueError(f'Stim fingerprint mismatch in {path}')
    m = np.load(path/'measurements.npy', allow_pickle=False)
    if m.shape != (manifest['shots'],c.num_measurements):
        raise ValueError(f'Shot record shape mismatch in {path}')
    dets, obs = c.compile_m2d_converter().convert(measurements=m,separate_observables=True)
    results = {}
    for decoder in ['none','pymatching','pymatching-correlated']:
        r = json.loads((path/f'benchmark-{decoder}.json').read_text())
        if r['shots'] != len(m) or r['job_id'] != manifest['job_id'] or r['source'] != 'ibm':
            raise ValueError('Benchmark provenance mismatch')
        results[decoder] = r
    status = json.loads((path/'status.json').read_text())
    return {'path':str(path.resolve()), 'manifest':manifest,'results':results,
            'measurements_sha256':hashlib.sha256((path/'measurements.npy').read_bytes()).hexdigest(),
            'detector_events':int(dets.sum()),'detector_opportunities':int(dets.size),
            'shots_with_detector_events':int(dets.any(axis=1).sum()),
            'raw_observable_flips':int(np.any(obs,axis=1).sum()),'status':status}


def viewer_catalog():
    """Load measured and simulated runs locally; never expose credentials to the browser."""
    from hardware_trial import decode_measurements
    root = Path(__file__).parent
    records = {}
    for count in [10, 100]:
        directory = root/f'runs/ibm-surface-d7-{count}shots'
        required = ('manifest.json', 'status.json', 'circuit.stim', 'measurements.npy',
                    'benchmark-none.json', 'benchmark-pymatching.json', 'benchmark-pymatching-correlated.json')
        if not all((directory/name).is_file() for name in required):
            continue
        manifest = json.loads((directory/'manifest.json').read_text())
        status = json.loads((directory/'status.json').read_text())
        base = stim.Circuit.from_file(str(directory/'circuit.stim'))
        results = {d: json.loads((directory/f'benchmark-{d}.json').read_text())
                   for d in ['none', 'pymatching', 'pymatching-correlated']}
        records[f'hw-{count}'] = {'id': f'hw-{count}', 'name': f'IBM · {count} shots',
            'source': 'hardware', 'noise': 0.005, 'rounds': 7, 'basis': 'z', 'distance': 7,
            'started_at': _run_timestamp(status),
            'job_id': manifest['job_id'], 'backend': manifest['backend'],
            'circuit': base, 'measurements': np.load(directory/'measurements.npy', allow_pickle=False),
            'results': results, 'calibration': manifest.get('calibration'),
            'directory': directory, 'trial_key': None}
        for key, trial in manifest.get('additional_experiments', {}).items():
            if 'measurements' not in trial:
                continue
            result = {d: results[d]['additional_experiments'][key] for d in results}
            identifier = 'hw-'+key
            records[identifier] = {'id': identifier, 'name': f"IBM · {trial['shots']} shots · p={100*trial.get('decoder_noise',0.005):g}% prior",
                'source': 'hardware', 'noise': trial.get('decoder_noise',0.005), 'rounds': 7, 'basis': 'z',
                'distance': 7, 'started_at': _run_timestamp(status.get('additional_experiments', {}).get(key, {})),
                'job_id': trial['job_id'], 'backend': trial['backend'],
                'circuit': stim.Circuit(trial.get('decoder_circuit', str(base))),
                'measurements': decode_measurements(trial['measurements']), 'results': result,
                'calibration': trial.get('calibration'), 'directory': directory, 'trial_key': key}
        for key, pilot in manifest.get('memory_pilots', {}).items():
            calibration = pilot.get('calibration') or {}
            for case in pilot['cases']:
                if 'measurements' not in case:
                    continue
                identifier = f"hw-{key}-{case['basis']}"
                records[identifier] = dict(id=identifier, name=f"IBM · d7 · {case['basis'].upper()} · 5 rounds · 10 shots",
                    source='hardware', noise=case['decoder_noise'], basis=case['basis'], distance=case['distance'],
                    rounds=case['rounds'], started_at=_run_timestamp({'metrics':calibration.get('job_metrics', {})}),
                    job_id=pilot['job_id'], backend=pilot['backend'], circuit=stim.Circuit(case['circuit']),
                    measurements=decode_measurements(case['measurements']), results=case['results'],
                    calibration=calibration, directory=directory, trial_key=key, pub_index=case['pub_index'])
    path = root/'runs/surface-d7-baseline/sweep/benchmark.json'
    saved = _sweep_archive(path, path.stat().st_mtime_ns) if path.is_file() else {}
    designs = {}
    for key, sweep in saved.get('additional_sweeps', {}).items():
        for case in sweep['cases']:
            identifier = f"sim-{key}-{case['id']}"
            source = case['circuit']
            if source not in designs:
                designs[source] = stim.Circuit(source)
            shots = (case['shots'] if 'packed_measurements' in case
                     else case['results'][0]['shots'])
            record = {'id': identifier,
                'name': f"Stim · d{case['distance']} · {case['basis'].upper()} · {case['rounds']} rounds · {shots:,} shots",
                'source': 'simulation', 'noise': case['noise'], 'rounds': case['rounds'], 'basis': case['basis'],
                'distance':case['distance'], 'started_at':case.get('started_at'), 'shots':shots, 'series':key,
                'job_id': None, 'backend': 'Stim', 'circuit': designs[source],
                'results': {r['decoder']: r for r in case['results']}, 'calibration': None}
            if 'packed_measurements' in case:
                record['packed_measurements'] = case['packed_measurements']
            else:
                record['measurements'] = decode_measurements(case['measurements'])
            records[identifier] = record
    clean_path = OUTPUT_DIR/'ibm-clean-memory-hardware.json'
    if clean_path.is_file():
        clean = json.loads(clean_path.read_text())
        for case in clean.get('cases', []):
            if case.get('kind') != 'memory' or 'measurements' not in case:
                continue
            identifier = 'hw-clean-'+case['id']
            records[identifier] = dict(id=identifier, name='IBM clean · '+case['id']+' · 1,000 shots',
                source='hardware', noise=.005, rounds=case['rounds'], basis=case['basis'], distance=case['distance'],
                started_at=(clean.get('metrics', {}).get('timestamps') or {}).get('running'),
                job_id=clean['job_id'], backend=clean['backend'], circuit=stim.Circuit(case['source_circuit']),
                measurements=decode_measurements(case['measurements']),
                results={r['decoder']:r for r in (case['raw'], case['decoded'])}, calibration=None,
                directory=clean_path.parent, trial_key=None, read_only_archive=True)
    return records or viewer_demo_catalog()


@lru_cache(maxsize=1)
def viewer_demo_catalog():
    """Provide reproducible simulated replays when the checkout has no run archives."""
    from pipeline import benchmark

    records = {}
    for rounds in (3, 5, 7):
        for index, basis in enumerate(('x', 'z')):
            circuit = generated_memory(distance=3, rounds=rounds, noise=.01, basis=basis)
            measurements = circuit.compile_sampler(seed=42+2*rounds+index).sample(128)
            identifier = f'sim-demo-{basis}-{rounds}'
            records[identifier] = dict(
                id=identifier, name=f'Stim demo · d3 · {basis.upper()} · {rounds} rounds',
                source='simulation', series='local-demo', noise=.01, basis=basis, distance=3,
                rounds=rounds, shots=len(measurements), job_id=None, backend='Stim',
                circuit=circuit, measurements=measurements, calibration=None,
                results={decoder: benchmark(circuit, measurements, decoder)
                         for decoder in ('none', 'pymatching', 'pymatching-correlated')})
    return records


def viewer_geometry(circuit):
    """Describe code coordinates and check type without claiming physical IBM placement."""
    coords = circuit.get_final_qubit_coordinates()
    ancillas, xchecks, measurements, links = set(), set(), [], set()
    before_first_measure = True
    for op in circuit.without_noise().flattened():
        targets = [t.value for t in op.targets_copy() if t.is_qubit_target]
        if op.name in {'MR','MRX','MRY'}:
            ancillas.update(targets)
        if op.name == 'H' and before_first_measure:
            xchecks.update(targets)
        if op.name in {'M','MX','MY','MR','MRX','MRY'}:
            measurements.extend(targets)
            before_first_measure = False
        if op.name == 'CX':
            links.update(tuple(sorted(pair)) for pair in zip(targets[::2],targets[1::2]))
    nodes = [{'id': q, 'x': xy[0], 'y': xy[1] if len(xy)>1 else 0,
              'kind': ('X' if q in xchecks else 'Z') if q in ancillas else 'data'} for q,xy in coords.items()]
    return {'nodes': nodes, 'links': sorted(links), 'measurement_qubits': measurements,
            'detector_coordinates': circuit.get_detector_coordinates()}


def pauli_trace(circuit, qubit, pauli, inject_step=1):
    """Propagate a specified Pauli through ideal Clifford layers, not through observed hardware faults.

    Binary X/Z components track Clifford conjugation. Measurements record sign
    changes, and resets erase the ancilla frame before reuse. Global phases are
    irrelevant. The result is a counterfactual model, not a hardware reconstruction.
    """
    if pauli not in {'X','Y','Z'} or qubit not in circuit.get_final_qubit_coordinates():
        raise ValueError('Select a valid qubit and X, Y, or Z')
    groups, current = [], []
    for op in circuit.without_noise().flattened():
        if op.name == 'TICK':
            if current:
                groups.append(current)
                current = []
        else:
            current.append(op)
    if current:
        groups.append(current)
    if not 0 <= inject_step < len(groups):
        raise ValueError('Injection layer is outside the circuit')
    x, z = np.zeros(circuit.num_qubits,dtype=bool), np.zeros(circuit.num_qubits,dtype=bool)
    flips, frames, completed_rounds = [], [], 0
    for step, operations in enumerate(groups):
        if step == inject_step:
            x[qubit] ^= pauli in 'XY'
            z[qubit] ^= pauli in 'YZ'
        counts = {}
        transfers = []
        measured = []
        for op in operations:
            name = op.name
            counts[name] = counts.get(name,0)+1
            qs = [t.value for t in op.targets_copy() if t.is_qubit_target]
            if name in {'QUBIT_COORDS','SHIFT_COORDS','DETECTOR','OBSERVABLE_INCLUDE'}:
                continue
            if name in {'R','RX','RY'}:
                x[qs], z[qs] = False, False
            elif name == 'H':
                old = x[qs].copy(); x[qs] = z[qs]; z[qs] = old
            elif name in {'S','S_DAG'}:
                z[qs] ^= x[qs]
            elif name in {'X','Y','Z'}:
                pass  # Conjugation by a Pauli changes only an irrelevant global phase.
            elif name in {'CX','CZ','CY','SWAP'}:
                if name == 'CY':
                    raise ValueError('CY propagation is not implemented in the sandbox')
                for a,b in zip(qs[::2],qs[1::2]):
                    # Show copied Pauli components, including copies that cancel an existing term.
                    if name == 'CX':
                        if x[a]: transfers.append({'source':a,'target':b,'pauli':'X'})
                        if z[b]: transfers.append({'source':b,'target':a,'pauli':'Z'})
                    elif name == 'CZ':
                        if x[a]: transfers.append({'source':a,'target':b,'pauli':'Z'})
                        if x[b]: transfers.append({'source':b,'target':a,'pauli':'Z'})
                    if name == 'CX': x[b] ^= x[a]; z[a] ^= z[b]
                    elif name == 'CZ': z[a] ^= x[b]; z[b] ^= x[a]
                    else: x[a],x[b] = x[b],x[a]; z[a],z[b] = z[b],z[a]
            elif name in {'M','MX','MY','MR','MRX','MRY'}:
                for q in qs:
                    bit = z[q] if name.endswith('X') else (x[q]^z[q] if name.endswith('Y') else x[q])
                    flips.append(bool(bit)); measured.append({'qubit': q, 'flip': int(bit)})
                    if name.startswith('MR'): x[q] = z[q] = False
                if name.startswith('MR'): completed_rounds += 1
            else:
                raise ValueError(f'Unsupported sandbox instruction {name}')
        active = {int(q): ('Y' if x[q] and z[q] else 'X' if x[q] else 'Z')
                  for q in np.flatnonzero(x|z)}
        label = ('Prepare' if step == 0 else 'Measure / reset' if measured else
                 'Entangle' if 'CX' in counts else 'Basis / idle')
        frames.append({'step': step, 'label': label, 'round': completed_rounds,
                       'active': active, 'measurements': measured,
                       'transfers': transfers, 'measurements_so_far': len(flips),
                       'injected': step == inject_step,
                       'gates': {n: sum(len(o.targets_copy())//2 for o in operations if o.name==n)
                                 if n in {'CX','CZ'} else sum(len(o.targets_copy()) for o in operations if o.name==n)
                                 for n in counts if n in {'CX','CZ','H','M','MR','R','RX'}}})
    dets, obs = circuit.compile_m2d_converter(skip_reference_sample=True).convert(
        measurements=np.array([flips],dtype=bool), separate_observables=True)
    # A detector becomes available only after all its referenced readouts exist.
    # This marks the model's detection boundary, rather than leaking future events into earlier layers.
    availability, measured_count = [], 0
    for op in circuit.flattened():
        if op.name in {'M','MX','MY','MR','MRX','MRY'}:
            measured_count += len(op.targets_copy())
        elif op.name == 'DETECTOR':
            availability.append(max((measured_count+t.value+1 for t in op.targets_copy()
                                     if t.is_measurement_record_target), default=0))
    previous_count = 0
    for frame in frames:
        frame['new_detectors'] = [i for i in np.flatnonzero(dets[0]).tolist()
                                 if previous_count < availability[i] <= frame['measurements_so_far']]
        previous_count = frame['measurements_so_far']
    return {'frames': frames, 'fired_detectors': np.flatnonzero(dets[0]).tolist(),
            'injection': {'qubit':qubit,'pauli':pauli,'step':inject_step},
            'logical_flip': obs[0].astype(int).tolist(),
            'provenance': 'Known counterfactual Pauli in the ideal source circuit; not observed IBM faults'}


def final_recovery_model(circuit):
    """Build a spatial representative frame for supported CSS memory readout.

    The full-history DEM predicts logical flips, not physical locations. This
    auxiliary unit-weight spatial matching chooses a final-readout representative;
    a logical string then selects the class predicted by the full-history decoder.
    It is neither a unique fault estimate nor the DEM's physical fault trajectory.
    """
    flat = circuit.flattened()
    count, final_start, qubits, basis = 0, None, None, None
    for op in flat:
        if op.name in {'M','MX','MY','MR','MRX','MRY'}:
            if op.name in {'M','MX'}:
                final_start, qubits, basis = count, [t.value for t in op.targets_copy()], op.name
            count += len(op.targets_copy())
    if final_start is None or final_start+len(qubits) != circuit.num_measurements or circuit.num_observables != 1:
        raise ValueError('Recovery display supports one-observable CSS memory with terminal M or MX readout')
    n, count, rows, check_coordinates = len(qubits), 0, [], []
    logical = np.zeros(n, dtype=np.uint8)
    for op in flat:
        if op.name in {'M','MX','MY','MR','MRX','MRY'}:
            count += len(op.targets_copy())
        elif op.name in {'DETECTOR','OBSERVABLE_INCLUDE'}:
            indices = [count+t.value for t in op.targets_copy() if t.is_measurement_record_target]
            row = np.zeros(n,dtype=np.uint8)
            for index in indices:
                if index >= final_start:
                    row[index-final_start] ^= 1
            if op.name == 'DETECTOR' and row.any():
                rows.append(row)
                check_coordinates.append(op.gate_args_copy()[:2])
            elif op.name == 'OBSERVABLE_INCLUDE':
                if any(index < final_start for index in indices):
                    raise ValueError('Logical observable is not confined to final data readout')
                logical ^= row
    if not rows or not logical.any():
        raise ValueError('No final CSS checks and logical readout were found')
    matrix = np.array(rows,dtype=np.uint8)
    if np.any(matrix.sum(axis=0)>2):
        raise ValueError('Final checks are not a graphlike spatial matching problem')
    # A straight logical string preserves stabilizers and toggles the logical class.
    coords = circuit.get_final_qubit_coordinates()
    strings = []
    for axis in [0,1]:
        for value in sorted({coords[q][axis] for q in qubits}):
            candidate = np.array([coords[q][axis]==value for q in qubits],dtype=np.uint8)
            if not np.any((matrix@candidate)%2) and int(logical@candidate)%2:
                strings.append(candidate)
    if not strings:
        raise ValueError('No supported straight CSS logical string exists')
    graph = pymatching.Matching(matrix)
    graph.ensure_num_fault_ids(n)
    # Reference parities, rather than all-zero data bits, define ideal code space.
    reference = circuit.without_noise().compile_sampler(seed=42).sample(1)[0,final_start:].astype(np.uint8)
    return {'matrix':matrix,'logical':logical,'logical_string':min(strings,key=lambda v:int(v.sum())),
            'graph':graph,'reference':reference,'qubits':qubits,'start':final_start,
            'pauli':'X' if basis=='M' else 'Z','check_coordinates':check_coordinates}


def predicted_final_recovery(model, measurements, prediction):
    """Return a labeled virtual readout adjustment consistent with the predicted logical class."""
    before = np.asarray(measurements[model['start']:],dtype=np.uint8)
    delta = before ^ model['reference']
    syndrome = (model['matrix']@delta)%2
    correction = model['graph'].decode(syndrome).astype(np.uint8)
    # Spatial matching alone can choose a different class from the full-history DEM.
    # Preserve the existing decoder's prediction by changing the representative's class.
    class_adjusted = int(model['logical']@correction)%2 != int(prediction[0])
    if class_adjusted:
        correction ^= model['logical_string']
    after = before ^ correction
    remaining = (model['matrix']@(after^model['reference']))%2
    assert not remaining.any()
    assert int(model['logical']@correction)%2 == int(prediction[0])
    return {'available':True,'pauli':model['pauli'],'class_adjusted':class_adjusted,
            'method':'Unit-weight final-check matching representative, aligned to the full-history predicted logical class',
            'corrections':{str(q):model['pauli'] for q,v in zip(model['qubits'],correction) if v},
            'data':[{'qubit':q,'measured':int(a),'flip':int(f),'predicted_after':int(b)}
                    for q,a,f,b in zip(model['qubits'],before,correction,after)],
            'final_checks_before':int(syndrome.sum()),'final_checks_after':int(remaining.sum()),
            'num_final_checks':len(syndrome),'logical_before':int(model['logical']@delta)%2,
            'logical_after':int(model['logical']@(after^model['reference']))%2,
            'provenance':'Predicted representative final Pauli frame; offline readout adjustment only. '
                         'Not measured faults, a unique recovery, or hardware-applied pulses. '
                         'Final check satisfaction is by construction and does not prove logical success.'}


def pauli_frame_map(qubits, x, z):
    """Serialize a simulated Pauli frame; this is known model truth, not hardware inference."""
    return {str(q):('Y' if a and b else 'X' if a else 'Z')
            for q,a,b in zip(qubits,x,z) if a or b}


def logical_frame_bits(model, frame):
    """Score one or more logical operators; a torus has two encoded qubits."""
    return ((np.atleast_2d(model['logical'])@frame)%2).astype(int).tolist()


def qec_grid(layout='rotated', distance=7):
    """Build real CSS check matrices and their plaquette geometry for the selected lattice."""
    if layout not in {'rotated','unrotated','toric'} or not 3<=distance<=9:
        raise ValueError('Choose rotated, unrotated, or toric with size 3–9')
    if layout!='toric':
        circuits = {b:stim.Circuit.generated(f'surface_code:{layout}_memory_{b}',distance=distance,rounds=1) for b in ['z','x']}
        models = {b:final_recovery_model(c) for b,c in circuits.items()}
        geometry = viewer_geometry(circuits['z'])
        positions = {n['id']:(n['x'],n['y']) for n in geometry['nodes']}
        checks = {(n['x'],n['y']):n for n in geometry['nodes'] if n['kind']!='data'}
        plaquettes = []
        for basis in ['x','z']:
            model = models[basis]
            for row,xy in zip(model['matrix'],model['check_coordinates']):
                support = [q for q,bit in zip(model['qubits'],row) if bit]
                points = [list(positions[q]) for q in support]
                # Weight-two boundary checks are half plaquettes, drawn as triangular caps.
                if len(points)==2: points.append(list(xy))
                center=np.mean(points,axis=0)
                points.sort(key=lambda p:float(np.arctan2(p[1]-center[1],p[0]-center[0])))
                plaquettes.append({'qubit':checks[tuple(xy)]['id'],'basis':basis.upper(),
                                    'support':support,'vertices':points,'weight':len(support)})
        geometry['plaquettes'] = plaquettes
        geometry['logical_qubits'] = 1
        geometry['period'] = None
        geometry['name'] = 'Rotated planar surface code' if layout=='rotated' else 'Unrotated planar surface code'
        return models,geometry
    # Edge-qubit toric code: X checks on vertices, Z checks on faces, both directions periodic.
    size=distance;n=2*size*size
    h=lambda x,y:2*((y%size)*size+x%size)
    v=lambda x,y:h(x,y)+1
    hx,hz=np.zeros((size*size,n),dtype=np.uint8),np.zeros((size*size,n),dtype=np.uint8)
    nodes,links,plaquettes=[],[],[]
    for y in range(size):
        for x in range(size):
            nodes.extend([{'id':h(x,y),'x':2*x+1,'y':2*y,'kind':'data'},
                          {'id':v(x,y),'x':2*x,'y':2*y+1,'kind':'data'}])
            row=y*size+x
            for basis,matrix,q,xy,support in [
                ('X',hx,n+2*row,[2*x,2*y],[h(x,y),h(x-1,y),v(x,y),v(x,y-1)]),
                ('Z',hz,n+2*row+1,[2*x+1,2*y+1],[h(x,y),v(x+1,y),h(x,y+1),v(x,y)])]:
                matrix[row,support]=1
                nodes.append({'id':q,'x':xy[0],'y':xy[1],'kind':basis})
                links.extend([q,data] for data in support)
                plaquettes.append({'qubit':q,'basis':basis,'support':support,'weight':4,
                    'vertices':[[xy[0]-1,xy[1]],[xy[0],xy[1]-1],[xy[0]+1,xy[1]],[xy[0],xy[1]+1]]})
    logical_z,logical_x=np.zeros((2,n),dtype=np.uint8),np.zeros((2,n),dtype=np.uint8)
    logical_z[0,[h(x,0) for x in range(size)]]=1
    logical_z[1,[v(0,y) for y in range(size)]]=1
    logical_x[0,[h(0,y) for y in range(size)]]=1
    logical_x[1,[v(x,0) for x in range(size)]]=1
    models={}
    for key,matrix,logical,basis in [('z',hz,logical_z,'Z'),('x',hx,logical_x,'X')]:
        graph=pymatching.Matching(matrix);graph.ensure_num_fault_ids(n)
        models[key]={'matrix':matrix,'logical':logical,'graph':graph,'qubits':list(range(n)),
                     'check_coordinates':[[p['x'],p['y']] for p in nodes if p['kind']==basis]}
    geometry={'nodes':nodes,'links':links,'plaquettes':plaquettes,'logical_qubits':2,
              'period':2*size,'name':'Toric code · periodic lattice'}
    return models,geometry


def qec_cycle(x, z, noise_x, noise_z, z_model, x_model):
    """Apply one causal, ideal-syndrome CSS recovery cycle using only current check bits.

    Separate X/Z matching ignores depolarizing correlations. Decoder inputs are
    syndromes only; simulated truth is used exclusively for display and scoring.
    Recovery is applied to the simulated Pauli frame before the next noise round.
    """
    before_x, before_z = x^noise_x, z^noise_z
    z_checks = (z_model['matrix']@before_x)%2
    x_checks = (x_model['matrix']@before_z)%2
    correction_x = z_model['graph'].decode(z_checks).astype(np.uint8)
    correction_z = x_model['graph'].decode(x_checks).astype(np.uint8)
    after_x, after_z = before_x^correction_x, before_z^correction_z
    remaining = int(((z_model['matrix']@after_x)%2).sum()+((x_model['matrix']@after_z)%2).sum())
    logical = logical_frame_bits(z_model,after_x)+logical_frame_bits(x_model,after_z)
    return {'before_x':before_x,'before_z':before_z,'z_checks':z_checks,'x_checks':x_checks,
            'correction_x':correction_x,'correction_z':correction_z,'after_x':after_x,'after_z':after_z,
            'remaining_checks':remaining,'logical':logical}


def simulate_qec(noise=0.01, rounds=7, shots=100, seed=42, distance=7, layout='rotated'):
    """Run a bounded reproducible data-noise surface-code simulation with recovery every round.

    This separate pedagogical model has perfect stabilizer measurements and
    instantaneous perfect Pauli recovery. It is not a replay of circuit-level
    Stim samples or IBM shots, nor a model of controller latency or ancilla noise.
    """
    if not 0<=noise<=0.2 or not 1<=rounds<=15 or not 1<=shots<=500 or rounds*shots>5000 or not 0<=seed<2**32:
        raise ValueError('Use p=0–20%, 1–15 rounds, 1–500 shots, at most 5000 shot-rounds, and a uint32 seed')
    models,geometry = qec_grid(layout,distance)
    zm, xm = models['z'], models['x']
    if zm['qubits'] != xm['qubits']:
        raise ValueError('CSS data-qubit order differs between bases')
    coord_to_id = {(n['x'],n['y']):n['id'] for n in geometry['nodes']}
    rng = np.random.default_rng(seed)
    samples, failures, uncorrected_failures, injections = [], np.zeros(rounds,dtype=int), np.zeros(rounds,dtype=int), 0
    for _ in range(shots):
        x, z = np.zeros(len(zm['qubits']),dtype=np.uint8), np.zeros(len(zm['qubits']),dtype=np.uint8)
        uncorrected_x, uncorrected_z = x.copy(), z.copy()
        history = []
        for r in range(rounds):
            hit, kind = rng.random(len(x))<noise, rng.integers(1,4,size=len(x))
            nx, nz = (hit & (kind!=3)).astype(np.uint8), (hit & (kind!=1)).astype(np.uint8)
            injections += int(hit.sum())
            cycle = qec_cycle(x,z,nx,nz,zm,xm)
            uncorrected_x ^= nx; uncorrected_z ^= nz
            uncorrected_logical = logical_frame_bits(zm,uncorrected_x)+logical_frame_bits(xm,uncorrected_z)
            checks = [{'qubit':coord_to_id[tuple(xy)],'basis':basis.upper(),'bit':int(bit)}
                      for model,basis,values in [(zm,'z',cycle['z_checks']),(xm,'x',cycle['x_checks'])]
                      for xy,bit in zip(model['check_coordinates'],values)]
            history.append({'round':r+1,'noise':pauli_frame_map(zm['qubits'],nx,nz),
                'before':pauli_frame_map(zm['qubits'],cycle['before_x'],cycle['before_z']),
                'correction':pauli_frame_map(zm['qubits'],cycle['correction_x'],cycle['correction_z']),
                'after':pauli_frame_map(zm['qubits'],cycle['after_x'],cycle['after_z']),
                'checks':checks,'remaining_checks':cycle['remaining_checks'],
                'logical':cycle['logical'],'uncorrected_logical':uncorrected_logical})
            failures[r] += bool(any(cycle['logical']))
            uncorrected_failures[r] += bool(any(uncorrected_logical))
            x, z = cycle['after_x'], cycle['after_z']
        samples.append(history)
    return {'geometry':geometry,'samples':samples,'parameters':{'noise':noise,'rounds':rounds,'shots':shots,'seed':seed,'distance':distance,'layout':layout},
            'summary':{'failures_by_round':failures.tolist(),'uncorrected_failures_by_round':uncorrected_failures.tolist(),
                       'injected_paulis':injections},
            'provenance':'New in-memory simulation: independent data depolarizing noise between rounds; '
                         'ideal checks and instantaneous ideal recovery. Separate X/Z spatial PyMatching uses only current syndromes. '
                         'Known Pauli truth is available for scoring, not to the decoder. No IBM jobs or circuit-level replay.'}


def active_memory_context(distance=7):
    """Prepare an encoded CSS memory and a steady extraction schedule for causal 3D playback."""
    circuits = {b:generated_memory(distance=distance,rounds=3,basis=b,noise=0) for b in ['z','x']}
    models = {b:final_recovery_model(c) for b,c in circuits.items()}
    zm, xm = models['z'], models['x']
    qubits = zm['qubits']
    # Prepare the +1 eigenstate of all checks and logical Z, rather than assuming
    # first-round random projection outcomes are deterministic check violations.
    stabilizers = []
    for matrix,basis in [(xm['matrix'],'X'),(zm['matrix'],'Z')]:
        for row in matrix:
            stabilizers.append(stim.PauliString(''.join(basis if bit else 'I' for bit in row)))
    stabilizers.append(stim.PauliString(''.join('Z' if bit else 'I' for bit in zm['logical'])))
    encoded = stim.Circuit()
    for q,xy in circuits['z'].get_final_qubit_coordinates().items():
        encoded.append('QUBIT_COORDS',[q],xy)
    encoded.append('R',sorted(circuits['z'].get_final_qubit_coordinates()))
    prep = stim.Tableau.from_stabilizers(stabilizers).to_circuit()
    for op in prep:
        encoded.append(op.name,[qubits[t.value] for t in op.targets_copy()],op.gate_args_copy())
    encoded.append('TICK')
    groups,group = [],[]
    for op in circuits['z'].flattened():
        if op.name=='TICK':
            if group: groups.append(group); group=[]
        elif op.name not in {'QUBIT_COORDS','DETECTOR','OBSERVABLE_INCLUDE','SHIFT_COORDS'}:
            group.append(op)
    if group: groups.append(group)
    measures = [i for i,g in enumerate(groups) if any(op.name=='MR' for op in g)]
    extraction = groups[measures[0]+1:measures[1]+1]
    return {'source':circuits['z'],'geometry':viewer_geometry(circuits['z']),
            'models':models,'encoded':encoded,'extraction':extraction}


def active_memory_shot(batch, index):
    """Animate a known frame through Clifford gates and actually apply each causal recovery.

    The circuit includes sampled faults and shot-specific recovery gates. Its
    deterministic check outcomes are verified independently in tests against Stim.
    This is an ideal-check memory laboratory embedded in a TQEC logical volume,
    not a claim of active recovery in the separately compiled noisy CNOT circuit.
    """
    base,ctx = batch['active'],batch['context']
    if not 0<=index<len(base['samples']):
        raise ValueError('Active-memory shot is outside this batch')
    history = base['samples'][index]
    size = ctx['source'].num_qubits
    qubits = list(range(size))
    x,z = np.zeros(size,dtype=np.uint8),np.zeros(size,dtype=np.uint8)
    frames,expected_checks,faults = [],[],[]
    circuit = ctx['encoded'].copy()
    def frame(r,stage,label,checks=None,correction=None,transfers=None,logical=None):
        """Snapshot the simulated error frame without exposing future recovery decisions."""
        frames.append({'round':r,'stage':stage,'label':label,'active':pauli_frame_map(qubits,x,z),
                       'checks':checks or [],'correction':correction or {},'transfers':transfers or [],
                       'logical':logical,'noise':history[r-1]['noise']})
    for cycle in history:
        r = cycle['round']
        for key,pauli in cycle['noise'].items():
            q = int(key); x[q]^=int(pauli in 'XY'); z[q]^=int(pauli in 'YZ')
            circuit.append(pauli,[q]);faults.append({'qubit':q,'pauli':pauli,'round':r,'tick':len(frames),'source':'between-round data noise'})
        circuit.append('TICK')
        frame(r,'noise','New data faults')
        for operations in ctx['extraction']:
            transfers,readouts,counts = [],[],{}
            for op in operations:
                qs = [t.value for t in op.targets_copy()]
                counts[op.name] = counts.get(op.name,0)+len(qs)//(2 if op.name in {'CX','CZ'} else 1)
                circuit.append(op)
                if op.name=='H':
                    old=x[qs].copy();x[qs]=z[qs];z[qs]=old
                elif op.name in {'CX','CZ'}:
                    for a,b in zip(qs[::2],qs[1::2]):
                        if op.name=='CX':
                            if x[a]: transfers.append({'source':a,'target':b,'pauli':'X'})
                            if z[b]: transfers.append({'source':b,'target':a,'pauli':'Z'})
                            x[b]^=x[a];z[a]^=z[b]
                        else:
                            if x[a]: transfers.append({'source':a,'target':b,'pauli':'Z'})
                            if x[b]: transfers.append({'source':b,'target':a,'pauli':'Z'})
                            z[a]^=x[b];z[b]^=x[a]
                elif op.name=='MR':
                    for q in qs:
                        readouts.append({'qubit':q,'bit':int(x[q])})
                        expected_checks.append(int(x[q]));x[q]=z[q]=0
                else:
                    raise ValueError(f'Unsupported active extraction operation {op.name}')
            circuit.append('TICK')
            if readouts:
                measured = {v['qubit']:v['bit'] for v in readouts}
                assert measured=={v['qubit']:v['bit'] for v in cycle['checks']}
                frame(r,'syndrome','Measure and reset ancillas',checks=readouts)
            else:
                frame(r,'extract',' → '.join(f'{n} {gate}' for gate,n in counts.items()),transfers=transfers)
        frame(r,'before','Before recovery · decoder prediction',checks=cycle['checks'],correction=cycle['correction'])
        for key,pauli in cycle['correction'].items():
            q=int(key);x[q]^=int(pauli in 'XY');z[q]^=int(pauli in 'YZ');circuit.append(pauli,[q])
        circuit.append('TICK')
        assert pauli_frame_map(qubits,x,z)==cycle['after']
        frame(r,'after','After applied recovery',checks=[v|{'bit':0} for v in cycle['checks']],
              correction=cycle['correction'],logical=cycle['logical'])
    data = ctx['models']['z']['qubits']
    circuit.append('M',data)
    circuit.append('OBSERVABLE_INCLUDE',[stim.target_rec(i-len(data)) for i,bit in enumerate(ctx['models']['z']['logical']) if bit],[0])
    # Use source coordinates for the visual patch; the third dimension is correction-cycle time.
    geometry = ctx['geometry']
    xs,ys = [n['x'] for n in geometry['nodes']],[n['y'] for n in geometry['nodes']]
    for n in geometry['nodes']:
        n['normalized']=[(n['x']-min(xs))/max(1,max(xs)-min(xs)),(n['y']-min(ys))/max(1,max(ys)-min(ys))]
    return {'mode':'active','shot':index,'active_frames':frames,'geometry':geometry,'round_history':history,
            'expected_checks':expected_checks,'faults':faults,'nodes':[],'detected':[],'corrections':[],
            'before':history[-1]['uncorrected_logical'],'prediction':[],'after':history[-1]['logical'],
            'remaining_graph_syndrome':history[-1]['remaining_checks'],'num_ticks':len(frames)-1,
            'summary':{'shots':len(base['samples']),'before_failures':base['summary']['uncorrected_failures_by_round'][-1],
                       'after_failures':base['summary']['failures_by_round'][-1]},
            'parameters':batch['parameters'],'model':batch['model']['metadata'],'circuit':str(circuit),
            'circuit_svg':str(circuit.diagram('timeline-svg',tick=range(1,min(9,circuit.num_ticks)))),
            'resources':{'qubits':len(geometry['nodes']),'measurements':circuit.num_measurements,
                         'detectors':len(expected_checks),'observables':1},
            'provenance':'Causal active-memory laboratory: canonical Stim surface-code extraction gates, '
                         'between-round data depolarization, perfect check measurements and ideal Pauli recovery. '
                         'The decoder receives current measured check bits only. Known frames are simulation truth. '
                         'The selected-shot circuit includes explicit sampled faults and chosen recovery gates. '
                         'The physical patch is illustratively embedded inside TQEC’s logical memory block; '
                         'it is not the separately TQEC-compiled CNOT trajectory or a hardware experiment. '
                         'Displayed state is a Pauli error frame, not the full quantum state.'}


def build_tqec_model(name='cnot', closed=False):
    """Build and validate an actual TQEC gallery block graph without writing artifacts."""
    from importlib.metadata import version
    from tqec.gallery import memory, cnot, three_cnots
    from tqec import Basis
    factories = {'memory':memory,'cnot':cnot,'three_cnots':three_cnots}
    if name not in factories:
        raise ValueError('Select memory, cnot, or three_cnots')
    graph = factories[name](Basis.Z) if closed else factories[name]()
    graph.validate()
    surfaces = graph.find_correlation_surfaces()
    positions = {cube.position:i for i,cube in enumerate(graph.cubes)}
    metadata = {'model':name,'name':graph.name,'version':version('tqec'),'validated':True,'closed':closed,
        'cubes':[{'id':i,'position':list(c.position.as_tuple()),'kind':str(c.kind),
                  'label':c.label,'port':c.is_port} for i,c in enumerate(graph.cubes)],
        'pipes':[{'u':positions[p.u.position],'v':positions[p.v.position],'kind':str(p.kind),
                  'direction':p.kind.direction.name} for p in graph.pipes],
        'correlation_surfaces':len(surfaces),
        'provenance':'TQEC gallery BlockGraph, validated by graph.validate(); native COLLADA/Three.js rendering. '
                     'Logical spacetime blocks, not physical qubits, noise samples, or IBM measurements. '
                     'Correlation surfaces describe logical Pauli flow, not detected errors. '
                     'No physical distance, circuit compilation, or decoder benchmark is established by this diagram.'}
    return {'metadata':metadata,'graph':graph,'surfaces':surfaces}


def realize_stim_noise(circuit, rng):
    """Sample explicit physical Pauli/readout faults from supported TQEC uniform-noise instructions.

    This makes simulation truth observable without inferring it from syndromes.
    Measurement-result flips are applied to the returned readout, not to qubits.
    Record-controlled gates are rejected because postprocessing their bits would
    change subsequent gate semantics. The generated TQEC circuits have no feedback.
    """
    realized, events, readout_flips = stim.Circuit(), [], []
    tick, record = 0, 0
    noise_names = {'DEPOLARIZE1','DEPOLARIZE2','X_ERROR','Y_ERROR','Z_ERROR'}
    for op in circuit.flattened():
        targets, args = op.targets_copy(), op.gate_args_copy()
        if op.name in noise_names:
            width = 2 if op.name=='DEPOLARIZE2' else 1
            for start in range(0,len(targets),width):
                if rng.random() >= args[0]:
                    continue
                if width==2:
                    value = int(rng.integers(1,16))
                    paulis = ['IXYZ'[value//4],'IXYZ'[value%4]]
                else:
                    paulis = [str(rng.choice(['X','Y','Z'])) if op.name=='DEPOLARIZE1' else op.name[0]]
                for target,pauli in zip(targets[start:start+width],paulis):
                    if pauli!='I':
                        realized.append(pauli,[target.value])
                        events.append({'qubit':target.value,'tick':tick,'pauli':pauli,'source':op.name})
            continue
        if op.name in {'M','MX','MY','MR','MRX','MRY'}:
            for target in targets:
                if args and rng.random()<args[0]:
                    readout_flips.append(record)
                    events.append({'qubit':target.value,'tick':tick,'pauli':'readout','source':op.name,'record':record})
                record += 1
            realized.append(op.name,targets)
        else:
            if op.name not in {'DETECTOR','OBSERVABLE_INCLUDE'} and any(t.is_measurement_record_target for t in targets):
                raise ValueError('Explicit noise realization does not support record-controlled gates')
            if op.name.endswith('_ERROR') or op.name.startswith(('PAULI_CHANNEL','HERALDED','CORRELATED')):
                raise ValueError(f'Unsupported noise instruction {op.name}')
            realized.append(op)
        if op.name=='TICK':
            tick += 1
    return realized,events,readout_flips


def compile_tqec_circuit(name, k=3, database=None):
    """Compile Z-closed logical ports to a physical circuit using an in-memory detector database.

    TQEC 0.2 automatically starts worker processes when its database is empty.
    Scope its CPU-count hook to one during compilation for Windows/threaded-server
    compatibility. No library files are modified and no detector database is saved.
    """
    from unittest.mock import patch
    from tqec import compile_block_graph
    from tqec.compile.detectors.database import DetectorDatabase
    model = build_tqec_model(name,closed=True)
    with patch('tqec.compile.tree.tree.cpu_count',return_value=1):
        circuit = compile_block_graph(model['graph']).generate_stim_circuit(
            k=k,detector_database=database if database is not None else DetectorDatabase(),database_path=None)
    return {'model':model,'ideal':circuit}


def sample_tqec_circuit(circuit, shots=16, seed=42):
    """Sample and decode one compiled circuit; truth never enters the matching decoder."""
    rng = np.random.default_rng(seed)
    measurements, faults = [], []
    for _ in range(shots):
        realized, events, flips = realize_stim_noise(circuit,rng)
        bits = realized.compile_sampler(seed=int(rng.integers(0,2**63))).sample(1)[0]
        bits[flips] ^= True
        measurements.append(bits); faults.append(events)
    measurements = np.array(measurements,dtype=bool)
    detectors,observables = circuit.compile_m2d_converter().convert(measurements=measurements,separate_observables=True)
    matching = pymatching.Matching.from_detector_error_model(circuit.detector_error_model(decompose_errors=True))
    matching.ensure_num_fault_ids(circuit.num_observables)
    predictions = matching.decode_batch(detectors)
    return {'measurements':measurements,'faults':faults,'detectors':detectors,'observables':observables,
            'predictions':predictions,'matching':matching,
            'summary':{'shots':shots,'before_failures':int(np.any(observables,axis=1).sum()),
                       'after_failures':int(np.any(observables^predictions,axis=1).sum())}}


def tqec_simulation_shot(batch, index):
    """Serialize actual circuit samples and predicted graph recovery for a 3D spacetime projection."""
    if batch.get('mode')=='active':
        return active_memory_shot(batch,index)
    if not 0<=index<len(batch['samples']['faults']):
        raise ValueError('Simulation shot is outside this batch')
    circuit, sample = batch['circuit'], batch['samples']
    qubits = circuit.get_final_qubit_coordinates()
    coords = circuit.get_detector_coordinates()
    tick, detector_ticks = 0, []
    for op in circuit.flattened():
        if op.name=='TICK': tick += 1
        elif op.name=='DETECTOR': detector_ticks.append(tick)
    xs,ys = [v[0] for v in qubits.values()],[v[1] for v in qubits.values()]
    xmin,xmax,ymin,ymax = min(xs),max(xs),min(ys),max(ys)
    def project(x,y,t):
        """Normalize circuit coordinates; the native viewer projects onto nearby block surfaces."""
        return [(x-xmin)/max(1,xmax-xmin),(y-ymin)/max(1,ymax-ymin),t/max(1,circuit.num_ticks)]
    truth = [event | {'position':project(*qubits[event['qubit']][:2],event['tick'])}
             for event in sample['faults'][index]]
    nodes = [{'id':i,'tick':detector_ticks[i],'coordinate':coords[i],
              'position':project(coords[i][0],coords[i][1],detector_ticks[i])}
             for i in range(circuit.num_detectors)]
    detected = np.flatnonzero(sample['detectors'][index]).tolist()
    edges = sample['matching'].decode_to_edges_array(sample['detectors'][index]).tolist()
    parity = np.zeros(circuit.num_detectors,dtype=np.uint8)
    for a,b in edges:
        if a>=0: parity[a]^=1
        if b>=0: parity[b]^=1
    remaining = int(np.count_nonzero(parity^sample['detectors'][index]))
    return {'shot':index,'faults':truth,'nodes':nodes,'detected':detected,'corrections':edges,
            'before':sample['observables'][index].astype(int).tolist(),
            'prediction':sample['predictions'][index].astype(int).tolist(),
            'after':(sample['observables'][index]^sample['predictions'][index]).astype(int).tolist(),
            'remaining_graph_syndrome':remaining,'num_ticks':circuit.num_ticks,
            'summary':sample['summary'],'parameters':batch['parameters'],
            'model':batch['model']['metadata'],'circuit':str(circuit),
            'circuit_svg':str(circuit.without_noise().diagram('timeline-svg',tick=range(0,min(8,circuit.num_ticks)))),
            'resources':{'qubits':len(qubits),'detectors':circuit.num_detectors,'measurements':circuit.num_measurements,
                         'observables':circuit.num_observables},
            'provenance':'TQEC-compiled circuit with explicit sampled physical Pauli and readout faults. '
                         'PyMatching uses the full-shot syndrome only. Purple paths are predicted graph recovery, '
                         'not a unique physical Pauli string or in-round hardware feedback. '
                         '3D marker locations are normalized spacetime projections onto nearby block surfaces; '
                         'exact physical qubit/tick information is retained in the event table. '
                         'Decoded results apply a virtual logical frame; historical fault and detector records do not disappear.'}


def tqec_native_html(model, surface=-1, cutaway=False):
    """Embed TQEC's native interactive 3D scene, with pinned assets served from this local app."""
    if not -1<=surface<len(model['surfaces']):
        raise ValueError('Correlation surface index is outside this model')
    html = str(model['graph'].view_as_html(
        pop_faces_at_directions=('-Y',) if cutaway else (),
        show_correlation_surface=model['surfaces'][surface] if surface>=0 else None))
    # Preserve native geometry and orbit controls; only adapt asset locations and surrounding UI.
    assets = {'build/three.module.js':'three','examples/jsm/controls/OrbitControls.js':'orbit',
              'examples/jsm/loaders/ColladaLoader.js':'collada'}
    for path,key in assets.items():
        html = html.replace('https://unpkg.com/three@0.138.0/'+path,'/api/tqec/asset?name='+key)
    html = html.replace('background-color: white;','background-color: #f4f4f4; margin:0; font-family:Arial,sans-serif;')
    html = html.replace('#CBDFC6','#f4f4f4')
    html = html.replace('          0.1,\n', '          0.00001,\n')
    html = html.replace('new THREE.AxesHelper(2)', 'new THREE.AxesHelper(Math.max(...new THREE.Box3().setFromObject(collada.scene).getSize(new THREE.Vector3()).toArray())*1.2)')
    html = html.replace('new THREE.Vector3(0.3, 0.4, 1.8)', 'new THREE.Vector3(0.9, 0.7, 1.2)')
    html = html.replace('<a download="model.dae"','<a style="display:none" download="model.dae"')
    html = html.replace('<br />Mouse Wheel = Zoom. Left Drag = Orbit. Right Drag = Strafe.','')
    html = html.replace('calc(100vw - 32px)','100vw').replace('calc(100vh - 64px)','100vh')
    # Let the host report rendering success or a WebGL/module error without inspecting iframe internals.
    html = html.replace('renderScene(renderer, scene, camera, controls, container);',
                        'renderScene(renderer, scene, camera, controls, container);\n'
                        'window.parent.postMessage({type:"tqec-ready"},location.origin);',1)
    html = html.replace('console.error(ex);','console.error(ex); window.parent.postMessage({type:"tqec-error",message:String(ex)},location.origin);',1)
    html = html.replace('<head>','<head><script>window.addEventListener("error",e=>window.parent.postMessage({type:"tqec-error",message:e.message||"3D asset load failed"},location.origin));</script>',1)
    html = html.replace('scene.add(collada.scene);','scene.add(collada.scene);\ninstallTqecSimulation(scene,collada.scene);',1)
    html = html.replace('controls.addEventListener("change", render);',
                        'controls.addEventListener("change", render); scene.addEventListener("tqec-overlay-render", render);',1)
    html = html.replace('    init();',TQEC_SCENE_JS+'\n    init();',1)
    return html


def fetch_tqec_asset(name):
    """Fetch only the four fixed official Three.js modules required by TQEC's viewer."""
    from urllib.request import urlopen
    paths = {'three':'build/three.module.js','orbit':'examples/jsm/controls/OrbitControls.js',
             'collada':'examples/jsm/loaders/ColladaLoader.js','tga':'examples/jsm/loaders/TGALoader.js'}
    if name not in paths:
        raise ValueError('Unknown pinned TQEC viewer asset')
    with urlopen('https://unpkg.com/three@0.138.0/'+paths[name],timeout=30) as response:
        script = response.read(2000000).decode('utf-8')
    return script.replace('../loaders/TGALoader.js','/api/tqec/asset?name=tga')


SYCAMORE_ARCHIVE = Path(__file__).parent/'runs/sycamore-memory/google_qec3v5_experiment_data.zip'
SYCAMORE_PREDICTIONS = {
    'PyMatching': 'pymatching',
    'Correlated matching': 'correlated_matching',
    'Belief matching': 'belief_matching',
    'Tensor network': 'tensor_network_contraction',
}

LER_METHODS = {'none': 'Raw', 'pymatching': 'PyMatching', 'pymatching-correlated': 'Correlated matching'}


def fit_logical_error_per_round(points):
    """Fit log(1−2E) with a free intercept, excluding round one."""
    rows = sorted((rounds, rate) for rounds, rate in points if rounds > 1)
    if len({rounds for rounds, _ in rows}) < 3:
        return None
    if any(not 0 <= rate < 0.5 for _, rate in rows):
        return None
    rounds, error = np.array(rows).T
    fidelity = np.log1p(-2*error)
    slope, intercept = np.polyfit(rounds, fidelity, 1)
    spread = np.sum((fidelity-fidelity.mean())**2)
    if slope >= 0 or spread <= 0:
        return None
    residual = fidelity - (slope*rounds + intercept)
    return {'rate': float(-np.expm1(slope)/2), 'r_squared': float(1-np.sum(residual**2)/spread),
            'rounds': rounds.astype(int).tolist()}


def mean_ler_by_distance(groups):
    """Average independent basis/patch fits equally and expose fit coverage."""
    table = []
    for distance, basis_groups in sorted(groups.items()):
        fits = {basis: [fit_logical_error_per_round(points) for points in datasets]
                for basis, datasets in basis_groups.items()}
        available = [fit for dataset in fits.values() for fit in dataset if fit is not None]
        complete = len(available) == sum(map(len, fits.values()))
        both_bases = set(fits) == {'X', 'Z'}
        table.append({'distance': distance,
            'by_basis': {basis: float(np.mean([f['rate'] for f in dataset]))
                         if dataset and all(f is not None for f in dataset) else None
                         for basis, dataset in fits.items()},
            'mean': float(np.mean([f['rate'] for f in available])) if complete and both_bases else None,
            'fits': len(available), 'expected_fits': sum(map(len, fits.values())),
            'min_r_squared': min((f['r_squared'] for f in available), default=None)})
    return table


def archive_ler_table(cases, method):
    """Fit each Sycamore basis and patch before averaging by distance."""
    grouped = {}
    for case in cases:
        grouped.setdefault(case['distance'], {}).setdefault(case['basis'], {}).setdefault(case['patch'], []).append(
            (case['rounds'], case['results'][method]['rate']))
    return mean_ler_by_distance({distance: {basis:list(patches.values()) for basis, patches in bases.items()}
                                 for distance, bases in grouped.items()})


def local_ler_table(records, selected, decoder):
    """Use the selected sweep and shot count as one fixed comparison cohort."""
    grouped = {}
    candidates = (row for row in records.values()
                  if selected.get('series') is not None and row.get('series') == selected['series']
                  and row['source'] == selected['source'] and row['shots'] == selected['shots']
                  and row['noise'] == selected['noise']) if selected.get('series') else (selected,)
    for row in candidates:
        score = row['results'].get(decoder)
        if score is not None and row.get('distance'):
            grouped.setdefault(row['distance'], {}).setdefault(row['basis'].upper(), []).append(
                (row['rounds'], score['logical_error_per_shot']))
    return mean_ler_by_distance({distance: {basis:[points] for basis, points in bases.items()}
                                 for distance, bases in grouped.items()})


def sycamore_labels(archive, prefix, filename):
    """Read one binary logical observable per shot from the published text record."""
    rows = archive.read(f'{prefix}/{filename}').splitlines()
    if set(rows) - {b'0', b'1'}:
        raise ValueError(f'Invalid logical-bit labels in {filename}')
    return np.fromiter((row == b'1' for row in rows), dtype=bool, count=len(rows))


@lru_cache(maxsize=1)
def sycamore_summary():
    """Score the archive's published predictions on all surface-code configurations."""
    from compare_pymatching import wilson

    if not SYCAMORE_ARCHIVE.is_file():
        raise ValueError('Download the Sycamore ZIP into runs/sycamore-memory/ to enable archive comparisons.')
    configurations = []
    pattern = re.compile(r'surface_code_b([XZ])_d(\d+)_r(\d+)_center_(\d+)_(\d+)/properties.yml')
    bit_counts = np.array([byte.bit_count() for byte in range(256)], dtype=np.uint8)
    with ZipFile(SYCAMORE_ARCHIVE) as archive:
        for name in archive.namelist():
            match = pattern.fullmatch(name)
            if not match:
                continue
            basis, distance, rounds, row, column = match.groups()
            prefix = name.rsplit('/', 1)[0]
            circuit = stim.Circuit(archive.read(f'{prefix}/circuit_ideal.stim').decode())
            actual = sycamore_labels(archive, prefix, 'obs_flips_actual.01')
            shots = len(actual)
            packed = np.frombuffer(archive.read(f'{prefix}/detection_events.b8'), dtype=np.uint8)
            packed = packed.reshape(shots, (circuit.num_detectors+7)//8)
            # The last byte may include padding outside the detector count.
            counts = bit_counts[packed].sum(axis=1)
            remainder = circuit.num_detectors % 8
            if remainder:
                counts -= bit_counts[packed[:, -1] & (255 ^ ((1 << remainder)-1))]
            results = {}
            failure_masks = {'Raw': actual}
            for label, suffix in SYCAMORE_PREDICTIONS.items():
                prediction = sycamore_labels(archive, prefix, f'obs_flips_predicted_by_{suffix}.01')
                if prediction.shape != actual.shape:
                    raise ValueError(f'Prediction shot count differs in {prefix}')
                failure_masks[label] = prediction ^ actual
            for label, failures in failure_masks.items():
                count = int(failures.sum())
                results[label] = {'failures': count, 'rate': count/shots, 'interval': wilson(count, shots)}
            # Paired counts distinguish decoder gains from changes to the sampled shots.
            matching = failure_masks['PyMatching']
            tensor = failure_masks['Tensor network']
            blocks = [float(chunk.mean()/circuit.num_detectors) for chunk in np.array_split(counts, 50)]
            configurations.append({'id': prefix, 'basis': basis, 'distance': int(distance),
                'rounds': int(rounds), 'patch': f'd{distance} ({row}, {column})', 'shots': shots,
                'detectors': circuit.num_detectors, 'detector_fraction': float(counts.mean()/circuit.num_detectors),
                'detector_quantiles': np.quantile(counts, [0.1, 0.5, 0.9]).tolist(),
                'block_detector_fractions': blocks, 'results': results,
                'paired': {'tensor_only_correct': int((matching & ~tensor).sum()),
                           'matching_only_correct': int((tensor & ~matching).sum())}})
    configurations.sort(key=lambda case: (case['distance'], case['patch'], case['basis'], case['rounds']))
    return {'configurations': configurations, 'shots': sum(case['shots'] for case in configurations)}


def sycamore_shot(prefix, index):
    """Replay an archived shot and independently check its detector conversion using sweep bits."""
    case = next((case for case in sycamore_summary()['configurations'] if case['id'] == prefix), None)
    if case is None or not 0 <= index < case['shots']:
        raise ValueError('Select an existing Sycamore configuration and shot index')
    with ZipFile(SYCAMORE_ARCHIVE) as archive:
        circuit = stim.Circuit(archive.read(f'{prefix}/circuit_ideal.stim').decode())

        def read_row(name, width):
            """Read just one byte-aligned record and discard padding bits."""
            stride = (width+7)//8
            with archive.open(f'{prefix}/{name}') as stream:
                stream.seek(index*stride)
                packed = np.frombuffer(stream.read(stride), dtype=np.uint8)
            return np.unpackbits(packed, bitorder='little', count=width).astype(bool)

        measurement = read_row('measurements.b8', circuit.num_measurements)
        sweep = read_row('sweep.b8', circuit.num_sweep_bits)
        recorded = read_row('detection_events.b8', circuit.num_detectors)
        actual = bool(sycamore_labels(archive, prefix, 'obs_flips_actual.01')[index])
        converted, observables = circuit.compile_m2d_converter().convert(
            measurements=measurement[None], sweep_bits=sweep[None], separate_observables=True)
        if not np.array_equal(converted[0], recorded) or bool(observables[0, 0]) != actual:
            raise ValueError('The raw measurement replay disagrees with the published shot')
        predictions = {label: bool(sycamore_labels(archive, prefix,
            f'obs_flips_predicted_by_{suffix}.01')[index]) for label, suffix in SYCAMORE_PREDICTIONS.items()}
    coordinates = circuit.get_detector_coordinates()
    return {'index': index, 'observable_flip': actual, 'predictions': predictions,
        'events': [{'coordinate': coordinates[i], 'fired': bool(bit)} for i, bit in enumerate(recorded)]}


def serve_viewer(port=8765):
    """Serve the local, buildless circuit viewer from this file; no frontend files or new jobs."""
    from hardware_trial import hardware_calibration, encode_measurements, decode_measurements, single_qubit_calibration
    from pipeline import service, measurement_array
    metadata_path = LIBRARY_METADATA if LIBRARY_METADATA.is_file() else LIBRARY_METADATA.parent.parent/'viewer-settings.json'
    metadata = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
    state = {'records': viewer_catalog(), 'names': metadata.get('viewer_experiment_names', {})}
    lock = threading.RLock()
    token = secrets.token_urlsafe(24)
    compilation_lock = threading.Lock()

    def run_tqec_job(job, params):
        """Compile/sample off the HTTP thread, retaining all artifacts and results in memory."""
        try:
            if params.get('mode')=='active':
                job['progress'] = 'Preparing an encoded surface-code memory and causal recovery trajectories.'
                distance = 2*params['k']+1
                active = simulate_qec(params['noise'],params['rounds'],params['shots'],params['seed'],distance)
                context = active_memory_context(distance)
                job['batch'] = {'mode':'active','active':active,'context':context,'parameters':params,
                    'model':build_tqec_model('memory',closed=True),
                    'samples':{'faults':[[f for frame in history for f in frame['noise'].items()] for history in active['samples']]}}
                job.update(state='done',progress='Causal 3D recovery trajectories ready.')
                return
            from tqec import NoiseModel
            from tqec.compile.detectors.database import DetectorDatabase
            with compilation_lock:
                job['progress'] = 'Compiling the TQEC circuit; first compilation can take about a minute.'
                key = (params['model'],params['k'])
                cache = state.setdefault('tqec_compiled',{})
                if key not in cache:
                    database = state.setdefault('tqec_detector_database',DetectorDatabase())
                    cache[key] = compile_tqec_circuit(*key,database=database)
                compiled = cache[key]
            job['progress'] = 'Sampling explicit physical Pauli/readout faults and decoding the full-shot syndromes.'
            circuit = NoiseModel.uniform_depolarizing(params['noise']).noisy_circuit(compiled['ideal'])
            samples = sample_tqec_circuit(circuit,params['shots'],params['seed'])
            job['batch'] = {'circuit':circuit,'samples':samples,'model':compiled['model'],'parameters':params}
            job.update(state='done',progress='Simulation and decoding complete.')
        except Exception as exc:
            job.update(state='failed',progress=str(exc),error=f'{type(exc).__name__}: {exc}')

    def shot_count(record):
        return record['shots'] if 'shots' in record else len(record['measurements'])

    @lru_cache(maxsize=1)
    def packed_rows(run_id):
        """Keep only the most recently opened large shot matrix, in packed form."""
        return decode_measurements(state['records'][run_id]['packed_measurements'])

    def calibration_details(record):
        calibration = record.get('calibration') or {}
        # Older pulls already stored individual gate rows under other_gates.
        if 'single_qubit_gate_errors' not in calibration and 'other_gates' in calibration:
            return calibration | {'single_qubit_gate_errors': single_qubit_calibration(calibration['other_gates'])}
        return calibration

    def public(record):
        """Return display metadata only, excluding credentials and large raw arrays."""
        calibration = calibration_details(record)
        summary = {k:v for k,v in calibration.items() if k not in ('per_qubit','two_qubit_gates','other_gates')}
        return {k: record.get(k) for k in ['id','source','noise','rounds','basis','distance','started_at','job_id','backend','series']} | {
            'calibration': summary, 'has_calibration_details':bool(calibration), 'read_only_archive':record.get('read_only_archive',False),
            'name': state['names'].get(record['id'], record['name']), 'default_name': record['name'],
            'shots': shot_count(record), 'results': [{k: r[k] for k in
                ['decoder','failures','shots','logical_error_per_shot','wilson_95_interval','detector_event_fraction']}
                for r in record['results'].values()]}

    def shot(record, index, decoder):
        """Replay a measured shot and label matching paths as hypotheses, never fault truth."""
        if not 0 <= index < shot_count(record):
            raise ValueError('Shot index is outside this run')
        c = record['circuit']
        if '_converter' not in record:
            record['_converter'] = c.compile_m2d_converter()
            record['_geometry'] = viewer_geometry(c)
        if 'packed_measurements' in record:
            measurement = np.unpackbits(packed_rows(record['id'])[index],
                                        count=c.num_measurements, bitorder='little').astype(bool)
        else:
            measurement = record['measurements'][index]
        det, obs = record['_converter'].convert(measurements=measurement[None, :], separate_observables=True)
        det, obs = det[0], obs[0]
        correlated = decoder == 'correlated'
        graph_key = '_matching_'+decoder
        if graph_key not in record:
            graph = pymatching.Matching.from_detector_error_model(
                c.detector_error_model(decompose_errors=True), enable_correlations=correlated)
            graph.ensure_num_fault_ids(c.num_observables)
            record[graph_key] = graph
        graph = record[graph_key]
        pred = graph.decode(det,enable_correlations=correlated)
        edges = graph.decode_to_edges_array(det,enable_correlations=correlated)
        try:
            if '_recovery_model' not in record:
                record['_recovery_model'] = final_recovery_model(c)
            recovery = predicted_final_recovery(record['_recovery_model'],measurement,pred)
        except ValueError as exc:
            # Unsupported edited circuits retain measured replay without a fabricated frame.
            recovery = {'available':False,'reason':str(exc)}
        return {'geometry': record['_geometry'], 'measurements': measurement.astype(int).tolist(),
            'detectors': det.astype(int).tolist(), 'observable': obs.astype(int).tolist(),
            'prediction': pred.astype(int).tolist(), 'matching_edges': edges.tolist(), 'recovery':recovery,
            'matching_provenance': 'Offline full-shot model hypothesis; includes final-readout boundaries'}

    class Handler(BaseHTTPRequestHandler):
        """Expose only bounded local data and explicitly requested retrieval of existing jobs."""
        def log_message(self, *_):
            """Keep routine HTTP requests out of the terminal and filesystem."""
            return

        def reply(self, data, status=200, content_type='application/json'):
            """Send uncached responses; credentials are never serialized into this API."""
            payload = data.encode('utf-8') if isinstance(data,str) else json.dumps(data,default=str).encode('utf-8')
            self.send_response(status); self.send_header('Content-Type',content_type+'; charset=utf-8')
            self.send_header('Content-Length',str(len(payload))); self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff'); self.end_headers(); self.wfile.write(payload)

        def do_GET(self):
            """Read the catalog, measured shots, source text, or idealized Pauli propagation."""
            try:
                route = urlparse(self.path); query = parse_qs(route.query)
                if route.path == '/':
                    return self.reply(VIEWER_HTML.replace('__TOKEN__',token),content_type='text/html')
                if route.path == '/ibm-archive':
                    from ibm_archive import ARCHIVE_HTML
                    return self.reply(ARCHIVE_HTML, content_type='text/html')
                if route.path == '/api/ibm-archive':
                    from ibm_archive import catalog, load_register
                    if 'job' not in query:
                        return self.reply({'jobs': catalog()})
                    bits = load_register(query['job'][0], int(query.get('pub', ['0'])[0]),
                                         query.get('register', [None])[0])
                    # Select one parameter setting and cap the preview; the disk archive retains all shots.
                    index = tuple(json.loads(query.get('index', ['[]'])[0]))
                    if len(index) != len(bits.shape):
                        raise ValueError('Provide one index per sweep dimension')
                    selected = bits[index] if index else bits
                    return self.reply({'bitstrings': selected.slice_shots(range(min(20, selected.num_shots))).get_bitstrings(),
                                       'shots': selected.num_shots, 'num_bits': selected.num_bits})
                if route.path == '/api/ibm-d5-export':
                    root = OUTPUT_DIR
                    if query.get('format', ['json'])[0] == 'csv-gzip':
                        path = root/'d5-observed-shot-records.csv.gz'
                        if not path.is_file():
                            return self.reply({'error':'The complete observed-shot export is not ready'},404)
                        payload = path.read_bytes()
                        self.send_response(200)
                        self.send_header('Content-Type','application/gzip')
                        self.send_header('Content-Disposition','attachment; filename="d5-observed-shot-records.csv.gz"')
                        self.send_header('Content-Length',str(len(payload)))
                        self.send_header('X-Content-Type-Options','nosniff')
                        self.end_headers()
                        return self.wfile.write(payload)
                    return self.reply(json.loads((root/'d5-observed-shot-index.json').read_text()))
                if route.path == '/api/ibm-d5-observed':
                    if 'experiment' not in query:
                        return self.reply(observed_catalog())
                    export = query.get('format', ['json'])[0] == 'csv'
                    data = observed_shot(query['experiment'][0], int(query.get('shot', ['0'])[0]), export=export)
                    return self.reply(data, content_type='text/csv' if export else 'application/json')
                if route.path == '/api/ibm-d3-mapping':
                    return self.reply(json.loads(Path(__file__).with_name('d3_mapping.json').read_text()))
                if route.path == '/api/ibm-noise':
                    return self.reply(noise_evidence())
                if route.path == '/api/ibm-routing':
                    return self.reply(routing_evidence())
                if route.path == '/api/ibm-hardware':
                    return self.reply(hardware_snapshot())
                if route.path == '/api/action-token':
                    # Same-origin browser requests can refresh the token after a server restart.
                    if self.headers.get('Host') != f'127.0.0.1:{port}':
                        return self.reply({'error':'Local origin required'},403)
                    return self.reply({'token':token})
                if route.path == '/sycamore':
                    return self.reply(SYCAMORE_HTML, content_type='text/html')
                if route.path == '/api/sycamore':
                    return self.reply(sycamore_summary())
                if route.path == '/api/sycamore/shot':
                    return self.reply(sycamore_shot(query['case'][0], int(query.get('shot', ['0'])[0])))
                with lock:
                    if route.path == '/api/tqec/job':
                        job = state.setdefault('tqec_jobs',{})[query.get('id',[''])[0]]
                        response = {k:job[k] for k in ['id','state','progress']}
                        if job['state']=='failed': response['error'] = job['error']
                        if job['state']=='done':
                            batch = job['batch']
                            index = int(query.get('shot',['-1'])[0])
                            if index==-1:
                                index = next((i for i,events in enumerate(batch['samples']['faults']) if events),0)
                            response['result'] = tqec_simulation_shot(batch,index)
                        return self.reply(response)
                    if route.path == '/api/tqec/asset':
                        name = query.get('name',[''])[0]
                        cache = state.setdefault('tqec_assets',{})
                        if name not in cache:
                            cache[name] = fetch_tqec_asset(name)
                        return self.reply(cache[name],content_type='application/javascript')
                    if route.path in {'/api/tqec','/api/tqec/view'}:
                        if route.path=='/api/tqec/view' and 'job' in query:
                            batch = state['tqec_jobs'][query['job'][0]]['batch']
                            return self.reply(tqec_native_html(batch['model'],int(query.get('surface',['-1'])[0]),
                                                              query.get('cutaway',['0'])[0]=='1'),content_type='text/html')
                        name = query.get('model',['cnot'])[0]
                        cache = state.setdefault('tqec_models',{})
                        if name not in cache:
                            cache[name] = build_tqec_model(name)
                        model = cache[name]
                        if route.path == '/api/tqec':
                            return self.reply(model['metadata'])
                        return self.reply(tqec_native_html(model,int(query.get('surface',['-1'])[0]),
                                                          query.get('cutaway',['0'])[0]=='1'),content_type='text/html')
                    if route.path == '/api/qec':
                        params = (float(query.get('noise',['0.01'])[0]),int(query.get('rounds',['7'])[0]),
                                  int(query.get('shots',['100'])[0]),int(query.get('seed',['42'])[0]),
                                  int(query.get('distance',['7'])[0]),query.get('layout',['rotated'])[0])
                        cache = state.setdefault('qec_batches',{})
                        if params not in cache:
                            batch = simulate_qec(*params)
                            if len(cache)>=2:
                                cache.pop(next(iter(cache)))
                            cache[params] = batch
                        batch = cache[params]
                        selected = int(query.get('shot',['0'])[0])
                        if selected == -1:
                            # Start the visual lesson with the first nonempty sample; score every shot.
                            selected = next((i for i,history in enumerate(batch['samples'])
                                             if any(frame['noise'] for frame in history)),0)
                        if not 0<=selected<len(batch['samples']):
                            raise ValueError('QEC shot index is outside the batch')
                        return self.reply({k:v for k,v in batch.items() if k!='samples'} | {'shot':selected,'frames':batch['samples'][selected]})
                    if route.path == '/api/runs':
                        state['records'] = viewer_catalog()
                        return self.reply({'runs': [public(r) for r in state['records'].values()]})
                    record = state['records'][query.get('run',[''])[0]]
                    if route.path == '/api/shot':
                        return self.reply(shot(record,int(query.get('shot',['0'])[0]),query.get('decoder',['ordinary'])[0]))
                    if route.path == '/api/circuit':
                        return self.reply({'circuit': str(record['circuit'])})
                    if route.path == '/api/calibration':
                        return self.reply(calibration_details(record))
                    if route.path == '/api/ler':
                        method = query.get('decoder', ['pymatching'])[0]
                        return self.reply({'local': local_ler_table(state['records'], record, method),
                                           'sycamore': archive_ler_table(
                                               sycamore_summary()['configurations'], LER_METHODS[method])})
                    if route.path == '/api/trace':
                        return self.reply(pauli_trace(record['circuit'],int(query['qubit'][0]),query['pauli'][0],int(query.get('step',['1'])[0])))
                self.reply({'error':'Unknown route'},404)
            except Exception as exc:
                self.reply({'error': f'{type(exc).__name__}: {exc}'},400)

        def do_POST(self):
            """Protect local actions against cross-origin requests; never submit QPU jobs."""
            if self.headers.get('Origin') != f'http://127.0.0.1:{port}':
                return self.reply({'error':'Local origin required'},403)
            if self.headers.get('X-Local-Token') != token:
                return self.reply({'error':'The viewer action token expired. Refresh the page and try again.',
                                   'code':'stale_viewer_token'},403)
            try:
                size = int(self.headers.get('Content-Length','0'))
                if size > 250000:
                    raise ValueError('Request is too large')
                body = json.loads(self.rfile.read(size))
                if self.path == '/api/rename':
                    record = state['records'][body['run']]
                    name = body['name'].strip()
                    if record['id'] == 'custom' or len(name) > 100 or any(ord(c) < 32 for c in name):
                        raise ValueError('Use up to 100 printable characters for a saved experiment')
                    with lock:
                        document = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
                        names = document.setdefault('viewer_experiment_names', {})
                        if name:
                            names[record['id']] = name
                        else:
                            names.pop(record['id'], None)
                        # Replace the metadata atomically so a refresh never sees partial JSON.
                        metadata_path.parent.mkdir(parents=True, exist_ok=True)
                        with NamedTemporaryFile(mode='w', encoding='utf-8', dir=metadata_path.parent,
                                                delete=False) as temp:
                            temp_path = Path(temp.name)
                            try:
                                json.dump(document, temp, indent=2, ensure_ascii=True)
                            except Exception:
                                temp.close()
                                temp_path.unlink(missing_ok=True)
                                raise
                        try:
                            temp_path.replace(metadata_path)
                        finally:
                            temp_path.unlink(missing_ok=True)
                        state['names'] = names
                    return self.reply({'run':public(record)})
                if self.path == '/api/tqec/run':
                    params = {'model':str(body.get('model','memory')),'k':int(body.get('k',3)),
                              'noise':float(body.get('noise',0.01)),'shots':int(body.get('shots',16)),
                              'seed':int(body.get('seed',42)),'mode':str(body.get('mode','offline')),
                              'rounds':int(body.get('rounds',7))}
                    if params['model'] not in {'memory','cnot','three_cnots'} or params['k'] not in {1,2,3} or not 0<=params['noise']<=.05 or not 1<=params['shots']<=64 or not 0<=params['seed']<2**32:
                        raise ValueError('Use a supported model, k=1–3, p=0–5%, 1–64 shots and a uint32 seed')
                    if params['mode'] not in {'active','offline'} or not 1<=params['rounds']<=15:
                        raise ValueError('Use active or offline mode and 1–15 active rounds')
                    if params['mode']=='active' and params['model']!='memory':
                        raise ValueError('Causal active playback currently supports the memory model; CNOT models use offline circuit decoding')
                    jobs = state.setdefault('tqec_jobs',{})
                    if any(j['state']=='running' for j in jobs.values()):
                        raise ValueError('A TQEC simulation is already running; wait for its progress to finish')
                    if len(jobs)>=3: jobs.pop(next(iter(jobs)))
                    identifier = secrets.token_urlsafe(10)
                    job = {'id':identifier,'state':'running','progress':'Starting TQEC compilation.'}
                    jobs[identifier] = job
                    threading.Thread(target=run_tqec_job,args=(job,params),daemon=True).start()
                    return self.reply({'id':identifier,'state':'running'})
                if self.path == '/api/preview':
                    c = stim.Circuit(body['circuit'])
                    if c.num_qubits>256 or c.num_ticks>2000 or c.num_measurements>10000:
                        raise ValueError('Preview supports at most 256 labels, 2000 ticks, and 10000 measurements')
                    c.detector_error_model(decompose_errors=True)
                    state['records']['custom'] = {'id':'custom','name':'Local edited preview','source':'simulation',
                        'noise':None,'rounds':max(1,sum(o.name=='MR' for o in c.flattened())), 'basis':'custom',
                        'backend':'Stim ideal preview','circuit':c,'measurements':c.without_noise().compile_sampler(seed=42).sample(1),
                        'results':{},'calibration':None}
                    return self.reply({'run':public(state['records']['custom'])})
                if self.path != '/api/pull':
                    return self.reply({'error':'Unknown route'},404)
                record = state['records'][body['run']]
                if record['source'] != 'hardware':
                    raise ValueError('Select a hardware run to pull')
                if record.get('read_only_archive'):
                    raise ValueError('This archive is read-only; use its dedicated collection script to refresh the saved job.')
                directory = record['directory']
                manifest = json.loads((directory/'manifest.json').read_text())
                try:
                    job = service(manifest['instance'], prefer_saved=True).job(record['job_id'])
                    result = job.result()[record.get('pub_index', 0)]
                except Exception as exc:
                    # Runtime errors can contain account details. Classify them before returning to the page.
                    message = str(exc).lower()
                    if any(key in message for key in ('invalid api token', 'invalid api key', 'unauthorized',
                                                       '401', 'invalid_grant', 'no account')):
                        return self.reply({'error':'IBM rejected the account credential. Save a valid IBM Cloud API key in Qiskit Runtime, then retry.',
                                           'code':'ibm_authentication'},401)
                    return self.reply({'error':f'IBM job retrieval failed ({type(exc).__name__}). Check that the saved account can access this job and instance.',
                                       'code':'ibm_job_retrieval'},502)
                m = measurement_array(result.data.meas.get_bitstrings(),record['circuit'].num_measurements)
                if len(m) != len(record['measurements']):
                    raise ValueError('Retrieved shot count differs from the saved run')
                calibration = hardware_calibration(job)
                # Keep the earlier snapshot if IBM no longer supplies fresh job-time properties.
                if calibration.get('unavailable') and (record.get('calibration') or {}).get('per_qubit'):
                    calibration = record['calibration']
                if 'pub_index' in record:
                    pilot = manifest['memory_pilots'][record['trial_key']]
                    pilot['calibration'] = calibration
                    pilot['cases'][record['pub_index']]['measurements'] = encode_measurements(m)
                elif record['trial_key'] is None:
                    # Refresh the existing raw file; do not create an alternate artifact.
                    np.save(directory/'measurements.npy',m)
                    manifest['calibration'] = calibration
                else:
                    trial = manifest['additional_experiments'][record['trial_key']]
                    trial.update(measurements=encode_measurements(m),calibration=calibration)
                write_json(directory/'manifest.json',manifest)
                with lock:
                    state['records'] = viewer_catalog()
                status = 'Hardware data pulled. Job-time calibration is unavailable.' if calibration.get('unavailable') else 'Hardware data and calibration loaded'
                self.reply({'status':status,'calibration':calibration})
            except Exception as exc:
                self.reply({'error': f'{type(exc).__name__}: {exc}'},400)

    server = ThreadingHTTPServer(('127.0.0.1',port),Handler)
    print(f'QEC Observatory: http://127.0.0.1:{port}',flush=True)
    server.serve_forever()


def main():
    """Compare separate shot-count trials while requiring identical circuits and execution settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serve', action='store_true', help='Open the local circuit viewer; no new files')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--small',default='runs/ibm-surface-d7-10shots')
    parser.add_argument('--large',default='runs/ibm-surface-d7-100shots')
    parser.add_argument('--out',default='runs/ibm-surface-d7-10-vs-100')
    args = parser.parse_args()
    if args.serve:
        serve_viewer(args.port)
        return
    small,large = read_run(Path(args.small)),read_run(Path(args.large))
    # Sampling uncertainty is comparable only when circuit and execution options match.
    for key in ['backend','circuit_sha256','isa_sha256','sampler_options']:
        if small['manifest'][key] != large['manifest'][key]:
            raise ValueError(f'Trials differ in {key}; cannot label this a controlled circuit comparison')
    ns,nl = small['manifest']['shots'],large['manifest']['shots']
    if ns >= nl:
        parser.error('Small trial must have fewer shots than the large trial')
    rows = []
    for decoder in small['results']:
        a,b = small['results'][decoder],large['results'][decoder]
        # Exact finite-population distribution for randomly selecting ns shots
        # from the observed nl-shot dataset. This is NOT a population-error CI.
        subset = hypergeom.ppf([0.025,0.5,0.975],nl,b['failures'],ns)/ns
        rows.append({'decoder':decoder,'small_shots':ns,'small_failures':a['failures'],
            'small_rate':a['logical_error_per_shot'],'small_wilson_95':a['wilson_95_interval'],
            'large_shots':nl,'large_failures':b['failures'],
            'large_rate':b['logical_error_per_shot'],'large_wilson_95':b['wilson_95_interval'],
            'observed_rate_difference_large_minus_small':b['logical_error_per_shot']-a['logical_error_per_shot'],
            'small_subset_rate_quantiles_from_large_dataset':dict(zip(['p2.5','p50','p97.5'],subset.tolist()))})
    # Preserve original records; separate job times still allow hardware drift.
    report = {'small_run':small,'large_run':large,'comparison':rows,
        'notes':['Identical saved compiled circuit, backend, source circuit, and Sampler options.',
            'Separate hardware executions at different times; calibration and noise may drift.',
            'More shots improve precision of estimated rates; they do not correct more errors within a shot.',
            'Decoder weights remain the assumed Stim model, without fitting routed hardware noise.',
            'Exact subset quantiles describe resampling the observed large dataset, not a confidence interval for true hardware error.',
            'No new QPU executions were made by this comparison script.']}
    out = Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/'comparison.json',report)
    lines = [f'# {ns} versus {nl} shots: same IBM circuit','',
        f"Backend: `{small['manifest']['backend']}`. Same distance-7 source patch, seven rounds, logical-Z memory, depth {small['manifest']['isa_depth']}, {small['manifest']['isa_operations']['cz']} CZ gates.", '',
        f"- {ns}-shot job: `{small['manifest']['job_id']}`",
        f"- {nl}-shot job: `{large['manifest']['job_id']}`", '',
        f'| Decoder | {ns} shots | 95% Wilson interval | {nl} shots | 95% Wilson interval |',
        '|---|---:|---|---:|---|']
    for row in rows:
        a,b = row['small_wilson_95'],row['large_wilson_95']
        lines.append(f"| {row['decoder']} | {row['small_failures']}/{ns} ({100*row['small_rate']:.1f}%) | {100*a[0]:.1f}%–{100*a[1]:.1f}% | {row['large_failures']}/{nl} ({100*row['large_rate']:.1f}%) | {100*b[0]:.1f}%–{100*b[1]:.1f}% |")
    lines += ['', '## Detector activity and QPU usage','']
    for run in [small,large]:
        n=run['manifest']['shots']
        lines.append(f"- {n} shots: {run['detector_events']}/{run['detector_opportunities']} detector events ({100*run['detector_events']/run['detector_opportunities']:.2f}%); {run['shots_with_detector_events']}/{n} shots with events; reported QPU usage {run['status']['metrics']['usage'].get('quantum_seconds')} seconds.")
    lines += ['', '## How much can a small sample vary?', '',
        f'For uniformly random {ns}-shot subsets of the observed {nl}-shot dataset, the central 95% failure-rate ranges are:','']
    for row in rows:
        q=row['small_subset_rate_quantiles_from_large_dataset']
        lines.append(f"- {row['decoder']}: {100*q['p2.5']:.0f}%–{100*q['p97.5']:.0f}%.")
    lines += ['', *['- '+note for note in report['notes']], '',
        'Generic routing does not establish preserved circuit-level distance. Decoding was offline, with no decoder-directed data recovery during either shot sequence.']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(rows,indent=2))


# The native scene adapter uses true sampled circuit faults and predicted matching edges.
# Projection is deliberately labeled approximate; the event table retains exact circuit locations.
TQEC_SCENE_JS = r'''
function installTqecSimulation(scene,root){
  root.updateMatrixWorld(true);
  const bounds=new THREE.Box3().setFromObject(root),faceBoxes=[],materials=[];
  root.traverse(node=>{if(node.isMesh&&!node.name.endsWith('correlation_surface')){faceBoxes.push(new THREE.Box3().setFromObject(node));node.material=node.material.clone();materials.push(node.material)}});
  const group=new THREE.Group();group.renderOrder=1000;scene.add(group);
  let data=null,config={},selected=-1;
  // COLLADA Z-up is rotated by the native loader to Three.js Y-up: time maps to Y.
  function project(p){const clamp=v=>Math.max(0,Math.min(1,v));const actual=new THREE.Vector3(THREE.MathUtils.lerp(bounds.min.x,bounds.max.x,clamp(p[0])),THREE.MathUtils.lerp(bounds.min.y,bounds.max.y,clamp(p[2])),THREE.MathUtils.lerp(bounds.max.z,bounds.min.z,clamp(p[1])));let closest=actual,best=Infinity;for(const box of faceBoxes){const point=box.clampPoint(actual,new THREE.Vector3()),d=point.distanceToSquared(actual);if(d<best){best=d;closest=point}}return closest}
  const colors={X:0xda1e28,Y:0x198038,Z:0x0f62fe,readout:0xff832b};
  function points(entries,color,size,opacity=1){if(!entries.length)return;const geometry=new THREE.BufferGeometry().setFromPoints(entries);const material=new THREE.PointsMaterial({color,size,sizeAttenuation:false,transparent:true,opacity,depthTest:false});const cloud=new THREE.Points(geometry,material);cloud.renderOrder=1001;group.add(cloud)}
  // The active model embeds a physical patch inside one logical memory volume; no face projection.
  const labelTextures=new Map(),unit=Math.max(...bounds.getSize(new THREE.Vector3()).toArray());
  function label(text,color,position,wide=false){const key=text+color;let texture=labelTextures.get(key);if(!texture){const canvas=document.createElement('canvas');canvas.width=256;canvas.height=128;const c=canvas.getContext('2d');c.fillStyle='#ffffffee';c.fillRect(0,0,256,128);c.fillStyle='#'+color.toString(16).padStart(6,'0');c.font='bold 90px Arial';c.textAlign='center';c.textBaseline='middle';c.fillText(text,128,68);texture=new THREE.CanvasTexture(canvas);labelTextures.set(key,texture)}const sprite=new THREE.Sprite(new THREE.SpriteMaterial({map:texture,depthTest:false,transparent:true}));sprite.position.copy(position);sprite.scale.set(unit*(wide?.13:.085),unit*.045,1);sprite.renderOrder=1004;group.add(sprite)}
  function renderActive(){const index=Math.max(0,Math.min(data.active_frames.length-1,Number(config.tick)||0)),frame=data.active_frames[index],nodes=new Map(data.geometry.nodes.map(n=>[n.id,n])),fraction=(index+.5)/data.active_frames.length;const pos=n=>new THREE.Vector3(THREE.MathUtils.lerp(bounds.min.x,bounds.max.x,.08+.84*n.normalized[0]),THREE.MathUtils.lerp(bounds.min.y,bounds.max.y,.05+.90*fraction),THREE.MathUtils.lerp(bounds.max.z,bounds.min.z,.08+.84*n.normalized[1]));for(const material of materials){material.transparent=true;material.opacity=Number(config.opacity||.18);material.depthWrite=false;material.needsUpdate=true}points(data.geometry.nodes.map(pos),0x8d8d8d,4,.7);const links=[];for(const[a,b]of data.geometry.links){if(nodes.has(a)&&nodes.has(b))links.push(pos(nodes.get(a)),pos(nodes.get(b)))}if(links.length){const line=new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(links),new THREE.LineBasicMaterial({color:0x8d8d8d,depthTest:false,transparent:true,opacity:.25}));group.add(line)}let faults=0,detectors=0,corrections=0;if(config.truth!==false){for(const [key,kind]of Object.entries(frame.active)){const n=nodes.get(Number(key));if(!n)continue;const p=pos(n);points([p],colors[kind],12);label(kind,colors[kind],p.clone().add(new THREE.Vector3(0,unit*.032,0)));faults++}}for(const check of frame.checks){if(check.bit&&nodes.has(check.qubit)){points([pos(nodes.get(check.qubit))],0xf1c21b,18);detectors++}}if(config.prediction!==false){for(const[key,kind]of Object.entries(frame.correction)){const n=nodes.get(Number(key));if(!n)continue;const p=pos(n);points([p],0x8a3ffc,6);label('P:'+kind,0x6929c4,p.clone().add(new THREE.Vector3(0,-unit*.04,0)),true);corrections++}}if(config.truth!==false){for(const edge of frame.transfers){const a=nodes.get(edge.source),b=nodes.get(edge.target);if(!a||!b)continue;const start=pos(a),end=pos(b),delta=end.clone().sub(start),length=delta.length();if(!length)continue;const direction=delta.normalize(),head=unit*.035;const line=new THREE.Line(new THREE.BufferGeometry().setFromPoints([start,end]),new THREE.LineBasicMaterial({color:colors[edge.pauli],depthTest:false}));group.add(line);const cone=new THREE.Mesh(new THREE.ConeGeometry(unit*.012,head,8),new THREE.MeshBasicMaterial({color:colors[edge.pauli],depthTest:false}));cone.position.copy(end.clone().addScaledVector(direction,-head/2));cone.quaternion.setFromUnitVectors(new THREE.Vector3(0,1,0),direction);group.add(cone)}}if(config.focusQubit!==null&&config.focusQubit!==undefined&&nodes.has(Number(config.focusQubit)))points([pos(nodes.get(Number(config.focusQubit)))],0x161616,22,.5);window.parent.postMessage({type:'tqec-overlay',active:true,round:frame.round,stage:frame.stage,faults,detectors,corrections,tick:index},location.origin);scene.dispatchEvent({type:'tqec-overlay-render'})}
  function render(){for(const child of [...group.children]){child.traverse(n=>{n.geometry?.dispose();n.material?.dispose()});group.remove(child)}if(!data)return;if(data.active_frames)return renderActive();const phase=Number(config.phase||0),tick=Number(config.tick??data.num_ticks),nodes=new Map(data.nodes.map(n=>[n.id,n]));for(const material of materials){material.transparent=true;material.opacity=phase?Number(config.opacity||.35):1;material.depthWrite=phase===0;material.needsUpdate=true}let faults=0,detectors=0,corrections=0;if(phase>=1&&config.truth!==false){for(const kind of Object.keys(colors)){const entries=data.faults.filter(f=>f.pauli===kind&&f.tick<=tick);faults+=entries.length;points(entries.map(f=>project(f.position)),colors[kind],phase===4?7:12,phase===4?.35:1)}}if(phase>=2){const entries=data.detected.map(id=>nodes.get(id)).filter(n=>n.tick<=tick);detectors=entries.length;points(entries.map(n=>project(n.position)),0xf1c21b,phase===4?8:15,phase===4?.35:1)}if(phase>=3&&config.prediction!==false){const lines=[],ends=[];for(const[a,b]of data.corrections){const u=nodes.get(a),v=nodes.get(b);if(!u||u.tick>tick||(v&&v.tick>tick))continue;const p=project(u.position),q=v?project(v.position):p.clone().add(new THREE.Vector3(Math.max(bounds.max.x-bounds.min.x,.0001)*.06,0,0));lines.push(p,q);ends.push(p);corrections++}if(lines.length){const geometry=new THREE.BufferGeometry().setFromPoints(lines),material=new THREE.LineBasicMaterial({color:0x8a3ffc,depthTest:false,transparent:true,opacity:.95});const path=new THREE.LineSegments(geometry,material);path.renderOrder=1002;group.add(path)}points(ends,0x8a3ffc,8)}if(phase>=1&&selected>=0&&data.faults[selected])points([project(data.faults[selected].position)],0x161616,21);window.parent.postMessage({type:'tqec-overlay',faults,detectors,corrections,tick},location.origin);scene.dispatchEvent({type:'tqec-overlay-render'})}
  window.addEventListener('message',e=>{if(e.origin!==location.origin||e.source!==window.parent||e.data?.type!=='tqec-simulation')return;if(e.data.payload)data=e.data.payload;config=e.data.config||config;selected=e.data.selected??selected;render()});
}
'''

# The buildless interface is embedded here to respect the no-new-files workflow.
# All shot data comes from the bounded local API; the official IBM Plex fonts are embedded locally with their license.
SYCAMORE_HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sycamore memory | QEC Observatory</title>
<style>
:root{font-family:Arial,sans-serif;color:#161616;background:#f4f4f4;line-height:1.5}
*{box-sizing:border-box}body{margin:0}header{background:#161616;color:white;padding:14px 24px}
header a{color:inherit;text-decoration:none}main{max-width:1200px;margin:auto;padding:28px 20px}
h1{font-size:clamp(26px,5vw,40px);font-weight:400;margin:0}h2{font-size:20px;margin:0 0 12px}p{margin:8px 0 14px}
a{color:#0043ce}.panel{background:white;border-top:2px solid #0f62fe;padding:18px;margin:18px 0}
.controls,.legend{display:flex;flex-wrap:wrap;align-items:end;gap:12px 18px}.legend{margin-top:8px;font-size:13px}
label{display:grid;gap:4px;font-size:13px}select,input,button{font:inherit;padding:8px;border:1px solid #8d8d8d;background:white;color:#161616}
button{background:#0f62fe;color:white;border-color:#0f62fe;cursor:pointer}input[type=number]{width:100px}
canvas{display:block;width:100%;height:260px}.grid{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:18px}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{border-bottom:1px solid #ddd;padding:7px;text-align:left}
.muted{color:#525252;font-size:13px}.error{color:#a2191f}.swatch{display:inline-block;width:12px;height:3px;vertical-align:middle;margin-right:5px}
@media(max-width:720px){.grid{grid-template-columns:1fr}.panel{padding:12px}main{padding:18px 12px}}
</style></head><body>
<header><a href="/">← QEC Observatory</a></header>
<main><h1>Sycamore memory experiments</h1>
<p id="status" role="status">Reading the local archive…</p>
<p class="muted">Google Quantum AI hardware data · <a href="https://zenodo.org/records/6804040">Zenodo record</a></p>
<div id="workspace" hidden>
  <section class="panel"><h2>Logical failures by storage duration</h2>
    <div class="controls"><label>Logical basis<select id="basis"><option>Z</option><option>X</option></select></label>
      <label>Scoring method<select id="decoder"></select></label></div>
    <canvas id="curve" role="img" aria-label="Logical failure percentage by syndrome round count, with a line for each patch"></canvas><div id="legend" class="legend"></div>
    <p class="muted">Each point is one configuration. Decoder curves score the predictions published with the archive.</p>
  </section>
  <div class="grid">
    <section class="panel"><h2>Configuration statistics</h2>
      <div class="controls"><label>Patch<select id="patch"></select></label><label>Syndrome rounds<select id="rounds"></select></label></div>
      <p id="detectorStats"></p><div id="scores"></div>
      <p class="muted">Wilson intervals describe binomial sampling uncertainty. Shot-order variation can affect precision.</p>
    </section>
    <section class="panel"><h2>Shot replay</h2>
      <div class="controls"><label>Shot index<input id="shot" type="number" min="0" value="0" step="1" max="49999"></label>
        <button id="load">Load shot</button><label>Detector boundary<select id="boundary"></select></label></div>
      <p id="shotStatus" role="status"></p>
      <canvas id="map" role="img" aria-label="Detector positions at the selected boundary, with fired detectors in magenta"></canvas>
      <p class="muted">Magenta marks a fired detector. Each detector compares a parity with its expected value.</p>
    </section>
  </div>
</div></main>
<script>
const element = id => document.getElementById(id);
const colors = ['#0f62fe','#8a3ffc','#007d79','#9f1853','#8a3800'];
let cases = [], activeShot, requestNumber = 0;
const percent = value => (100 * value).toFixed(2) + '%';

async function getJson(url) {
  const response = await fetch(url);
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || 'Could not load the archive');
  return body;
}

function options(id, values) {
  const select = element(id);
  const previous = select.value;
  select.replaceChildren(...values.map(value => new Option(value, value)));
  if (values.map(String).includes(previous)) select.value = previous;
}

function selectedCase() {
  return cases.find(row => row.basis === element('basis').value && row.patch === element('patch').value && row.rounds === Number(element('rounds').value));
}

// Scale the backing pixels for the display while keeping canvas coordinates in CSS pixels.
function canvasContext(id) {
  const canvas = element(id);
  const width = canvas.clientWidth, height = canvas.clientHeight;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  const ctx = canvas.getContext('2d');
  ctx.scale(ratio, ratio);
  ctx.font = '12px Arial';
  return {ctx, width, height};
}

function drawCurve() {
  const {ctx, width, height} = canvasContext('curve');
  const decoder = element('decoder').value;
  const visible = cases.filter(row => row.basis === element('basis').value);
  const patches = [...new Set(visible.map(row => row.patch))];
  const limit = Math.max(...visible.map(row => row.results[decoder].rate)) * 1.12 || 0.01;
  const x = round => 50 + (round-1)/24 * (width-66);
  const y = rate => 12 + (1-rate/limit) * (height-52);
  for (let step = 0; step <= 4; step++) {
    const rate = limit * step/4;
    ctx.strokeStyle = '#e0e0e0';
    ctx.beginPath(); ctx.moveTo(50,y(rate)); ctx.lineTo(width-16,y(rate)); ctx.stroke();
    ctx.fillStyle = '#525252'; ctx.fillText(percent(rate),0,y(rate)+4);
  }
  for (const round of [1,5,9,13,17,21,25]) ctx.fillText(round,x(round)-4,height-21);
  ctx.fillText('Syndrome rounds',Math.max(50,width/2-40),height-3);
  const legend = element('legend');
  legend.replaceChildren();
  patches.forEach((patch, index) => {
    const color = colors[index];
    const rows = visible.filter(row => row.patch === patch);
    ctx.strokeStyle = color;
    ctx.lineWidth = patch === element('patch').value ? 3 : 1.5;
    ctx.beginPath();
    rows.forEach((row, i) => {
      const position = [x(row.rounds), y(row.results[decoder].rate)];
      if (i) ctx.lineTo(...position); else ctx.moveTo(...position);
    });
    ctx.stroke();
    ctx.fillStyle = color;
    for (const row of rows) {
      ctx.beginPath(); ctx.arc(x(row.rounds),y(row.results[decoder].rate),3,0,2*Math.PI); ctx.fill();
    }
    const entry = document.createElement('span');
    const swatch = document.createElement('span');
    swatch.className = 'swatch'; swatch.style.backgroundColor = color;
    entry.append(swatch, patch); legend.append(entry);
  });
}

function showStatistics() {
  const row = selectedCase();
  const blocks = row.block_detector_fractions;
  element('detectorStats').textContent = `${percent(row.detector_fraction)} detector activity across ${row.shots.toLocaleString()} shots. Median ${row.detector_quantiles[1]} fired detectors per shot. Activity across 1,000-shot blocks ranged from ${percent(Math.min(...blocks))} to ${percent(Math.max(...blocks))}.`;
  const table = document.createElement('table');
  const heading = table.insertRow();
  for (const label of ['Method','Failures','Rate (95% CI)']) {
    const cell = document.createElement('th'); cell.textContent = label; heading.append(cell);
  }
  for (const [label, score] of Object.entries(row.results)) {
    const line = table.insertRow();
    for (const value of [label,score.failures.toLocaleString(),`${percent(score.rate)} (${score.interval.map(percent).join('–')})`]) line.insertCell().textContent = value;
  }
  element('scores').replaceChildren(table);
  element('shot').max = row.shots-1;
}

function drawShot() {
  const {ctx, width, height} = canvasContext('map');
  if (!activeShot) return;
  const boundary = Number(element('boundary').value);
  const all = activeShot.events;
  const xs = all.map(event => event.coordinate[0]);
  const ys = all.map(event => event.coordinate[1]);
  const x0 = Math.min(...xs), y0 = Math.min(...ys);
  const spanX = Math.max(...xs)-x0, spanY = Math.max(...ys)-y0;
  const step = Math.min((width-50)/(spanX || 1),(height-50)/(spanY || 1));
  const selected = all.filter(event => event.coordinate[2] === boundary);
  for (const event of selected) {
    const [x, y] = event.coordinate;
    ctx.beginPath();
    ctx.arc((width-spanX*step)/2+(x-x0)*step,(height+spanY*step)/2-(y-y0)*step,event.fired ? 9 : 5,0,2*Math.PI);
    ctx.fillStyle = event.fired ? '#9f1853' : '#c6c6c6';
    ctx.fill();
  }
  const prediction = activeShot.predictions[element('decoder').value] || false;
  element('shotStatus').textContent = `Shot ${activeShot.index} · ${selected.filter(event => event.fired).length}/${selected.length} detectors fired · logical flip ${Number(activeShot.observable_flip)} · ${prediction === activeShot.observable_flip ? 'correct' : 'failed'} under ${element('decoder').value}`;
}

async function loadShot() {
  // Ignore an earlier response if the user switches configuration during a read.
  const request = ++requestNumber;
  activeShot = undefined;
  drawShot();
  element('shotStatus').textContent = 'Loading shot…';
  const params = new URLSearchParams({case:selectedCase().id, shot:element('shot').value});
  try {
    const shot = await getJson('/api/sycamore/shot?' + params);
    if (request !== requestNumber) return;
    activeShot = shot;
    const boundaries = [...new Set(shot.events.map(event => event.coordinate[2]))].sort((a,b)=>a-b);
    options('boundary', boundaries);
    drawShot();
  } catch (error) {
    if (request === requestNumber) element('shotStatus').textContent = error.message;
  }
}

function updateCase() { drawCurve(); showStatistics(); loadShot(); }

async function start() {
  try {
    const data = await getJson('/api/sycamore');
    cases = data.configurations;
    element('status').textContent = `${data.shots.toLocaleString()} surface-code shots across ${cases.length} configurations and five patches.`;
    options('decoder',Object.keys(cases[0].results));
    options('patch',[...new Set(cases.map(row => row.patch))]);
    options('rounds',[...new Set(cases.map(row => row.rounds))]);
    element('decoder').value = 'Tensor network';
    element('patch').selectedIndex = element('patch').options.length-1;
    element('rounds').value = 25;
    element('workspace').hidden = false;
    for (const id of ['basis','patch','rounds']) element(id).onchange = updateCase;
    element('decoder').onchange = () => { drawCurve(); drawShot(); };
    element('load').onclick = loadShot;
    element('shot').onchange = loadShot;
    element('boundary').onchange = drawShot;
    window.addEventListener('resize', () => { drawCurve(); drawShot(); });
    updateCase();
  } catch (error) {
    element('status').textContent = error.message;
    element('status').className = 'error';
  }
}
start();
</script></body></html>'''


VIEWER_HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>QEC Observatory · Local circuit lab</title>
<style>
/* IBM Plex Sans, Copyright IBM Corp.; SIL Open Font License 1.1.
Copyright © 2017 IBM Corp. with Reserved Font Name "Plex"

This Font Software is licensed under the SIL Open Font License, Version 1.1.
This license is copied below, and is also available with a FAQ at:
http://scripts.sil.org/OFL

-----------------------------------------------------------
SIL OPEN FONT LICENSE Version 1.1 - 26 February 2007
-----------------------------------------------------------

PREAMBLE
The goals of the Open Font License (OFL) are to stimulate worldwide
development of collaborative font projects, to support the font creation
efforts of academic and linguistic communities, and to provide a free and
open framework in which fonts may be shared and improved in partnership
with others.

The OFL allows the licensed fonts to be used, studied, modified and
redistributed freely as long as they are not sold by themselves. The
fonts, including any derivative works, can be bundled, embedded, 
redistributed and/or sold with any software provided that any reserved
names are not used by derivative works. The fonts and derivatives,
however, cannot be released under any other type of license. The
requirement for fonts to remain under this license does not apply
to any document created using the fonts or their derivatives.

DEFINITIONS
"Font Software" refers to the set of files released by the Copyright
Holder(s) under this license and clearly marked as such. This may
include source files, build scripts and documentation.

"Reserved Font Name" refers to any names specified as such after the
copyright statement(s).

"Original Version" refers to the collection of Font Software components as
distributed by the Copyright Holder(s).

"Modified Version" refers to any derivative made by adding to, deleting,
or substituting -- in part or in whole -- any of the components of the
Original Version, by changing formats or by porting the Font Software to a
new environment.

"Author" refers to any designer, engineer, programmer, technical
writer or other person who contributed to the Font Software.

PERMISSION & CONDITIONS
Permission is hereby granted, free of charge, to any person obtaining
a copy of the Font Software, to use, study, copy, merge, embed, modify,
redistribute, and sell modified and unmodified copies of the Font
Software, subject to the following conditions:

1) Neither the Font Software nor any of its individual components,
in Original or Modified Versions, may be sold by itself.

2) Original or Modified Versions of the Font Software may be bundled,
redistributed and/or sold with any software, provided that each copy
contains the above copyright notice and this license. These can be
included either as stand-alone text files, human-readable headers or
in the appropriate machine-readable metadata fields within text or
binary files as long as those fields can be easily viewed by the user.

3) No Modified Version of the Font Software may use the Reserved Font
Name(s) unless explicit written permission is granted by the corresponding
Copyright Holder. This restriction only applies to the primary font name as
presented to the users.

4) The name(s) of the Copyright Holder(s) or the Author(s) of the Font
Software shall not be used to promote, endorse or advertise any
Modified Version, except to acknowledge the contribution(s) of the
Copyright Holder(s) and the Author(s) or with their explicit written
permission.

5) The Font Software, modified or unmodified, in part or in whole,
must be distributed entirely under this license, and must not be
distributed under any other license. The requirement for fonts to
remain under this license does not apply to any document created
using the Font Software.

TERMINATION
This license becomes null and void if any of the above conditions are
not met.

DISCLAIMER
THE FONT SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO ANY WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT
OF COPYRIGHT, PATENT, TRADEMARK, OR OTHER RIGHT. IN NO EVENT SHALL THE
COPYRIGHT HOLDER BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
INCLUDING ANY GENERAL, SPECIAL, INDIRECT, INCIDENTAL, OR CONSEQUENTIAL
DAMAGES, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF THE USE OR INABILITY TO USE THE FONT SOFTWARE OR FROM
OTHER DEALINGS IN THE FONT SOFTWARE.
*/
@font-face{font-family:'IBM Plex Sans';font-style:normal;font-weight:400;font-display:swap;src:url(data:font/woff2;base64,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) format('woff2')}
@font-face{font-family:'IBM Plex Sans';font-style:normal;font-weight:600;font-display:swap;src:url(data:font/woff2;base64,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) format('woff2')}

/* IBM Carbon-inspired local research console. Colors encode evidence, not inferred fault type. */
:root{color-scheme:light;--bg:#f4f4f4;--panel:#fff;--line:#e0e0e0;--text:#161616;--muted:#525252;--teal:#0f62fe;--purple:#8a3ffc;--amber:#b28600;--red:#da1e28;--blue:#0f62fe}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.5 'IBM Plex Sans',Arial,sans-serif}button,select,input,textarea{font:inherit}button,select,input{min-height:40px;background:#f4f4f4;border:0;border-bottom:1px solid #8d8d8d;color:var(--text);border-radius:0;padding:8px 16px}button{cursor:pointer;border-bottom-color:transparent}button:hover{background:#e8e8e8}button:focus-visible,select:focus-visible,input:focus-visible,textarea:focus-visible{outline:2px solid #0f62fe;outline-offset:-2px}button.primary{background:#0f62fe;color:#fff;padding-right:32px;font-weight:400}button.primary:hover{background:#0353e9}button:disabled{opacity:.4;cursor:wait}a{color:#0f62fe}header{min-height:48px;border-bottom:1px solid #393939;display:flex;align-items:center;justify-content:space-between;padding:0 24px;background:#161616;color:#f4f4f4;gap:16px}.brand{display:flex;align-items:center;gap:16px}.logo{width:24px;height:24px;display:grid;place-items:center;font-size:24px;color:#78a9ff}.brand strong{font-size:16px;font-weight:600;letter-spacing:.1px}.brand .eyebrow{display:none}.eyebrow{font-size:11px;letter-spacing:.4px;text-transform:uppercase;color:var(--muted)}header .muted{color:#c6c6c6}header button{background:transparent;color:#f4f4f4;border-left:1px solid #393939;min-height:48px}header button:hover{background:#353535}.tag{font-size:11px;background:#393939;color:#c6c6c6;border-radius:0;padding:4px 8px;white-space:nowrap}.muted{color:var(--muted)}.workspace{display:grid;grid-template-columns:224px minmax(400px,1fr) 296px;gap:24px;padding:32px 24px 24px;max-width:1800px;margin:auto}.panel{border:1px solid var(--line);border-radius:0;background:var(--panel);overflow:hidden}.side{padding:16px 0;background:#fff;align-self:start}.side h3{font-size:12px;font-weight:600;color:#525252;margin:24px 16px 8px}.side>.eyebrow{padding:0 8px}.run{display:block;text-align:left;width:100%;min-height:64px;border:0;border-left:3px solid transparent;background:transparent;border-radius:0;padding:12px 16px;margin:0;font-size:12px}.run.active{border-left-color:#0f62fe;background:#edf5ff;color:#0043ce}.run small{display:block;color:#525252;margin-top:4px}.side-scroll{max-height:720px;overflow:auto}.center{min-width:0}.title{display:flex;justify-content:space-between;align-items:flex-start;gap:16px;margin:0 0 24px}h1{font-size:32px;line-height:1.25;font-weight:400;letter-spacing:0;margin:8px 0}p{margin:0}.title .muted{font-size:14px}.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:1px;margin-bottom:24px;background:var(--line);border:1px solid var(--line)}.kpi{padding:16px;border:0}.kpi b{display:block;font-size:28px;font-weight:400;margin-top:8px;font-variant-numeric:tabular-nums}.kpi small{font-size:12px;color:#525252}.modebar{display:flex;gap:0;align-items:center;padding:0 16px;border-bottom:1px solid var(--line);flex-wrap:wrap}.modebar button{min-height:48px;padding:12px 16px;font-size:12px;background:transparent;border-bottom:2px solid transparent}.modebar button.active{border-color:#0f62fe;color:#0043ce;font-weight:600}.modebar .right{margin-left:auto;color:#0f62fe}.canvas-head{display:flex;justify-content:space-between;padding:24px 24px 8px;gap:16px}.canvas-head strong{font-size:14px;font-weight:600}.canvas-head .muted{font-size:12px}.legend{display:flex;gap:12px;font-size:11px;color:#525252;flex-wrap:wrap}.dot{display:inline-block;width:8px;height:8px;border-radius:0;margin-right:5px}.patch-wrap{position:relative;padding:8px 24px;background-color:#fff;background-image:radial-gradient(#e0e0e0 .7px,transparent .7px);background-size:16px 16px}#patch{width:100%;height:428px;display:block}#patch .node{cursor:pointer}#patch .node:hover{filter:brightness(.92)}.controls{padding:16px 24px;border-top:1px solid var(--line);display:flex;gap:8px;align-items:center;flex-wrap:wrap}.controls input[type=range]{padding:0;accent-color:#0f62fe;flex:1;min-width:120px;background:transparent;border:0}.controls input[type=number]{width:76px}.controls label{font-size:12px;color:#525252}#stepLabel{min-width:110px;font-size:12px}.sandbox-controls{padding:16px 24px;display:flex;gap:8px;align-items:center;background:#f6f2ff;border-bottom:1px solid var(--line);flex-wrap:wrap}.sandbox-controls select{max-width:180px;font-size:12px}.sandbox-controls input{width:65px}.notice{padding:16px 24px;font-size:12px;color:#525252;border-top:1px solid var(--line);background:#f4f4f4}.notice b{color:#161616}.inspect{padding:24px;align-self:start}.inspect h2{font-size:16px;font-weight:600;margin:0 0 16px}.inspect h3{font-size:12px;font-weight:600;text-transform:none;color:#161616;margin:32px 0 12px}.kv{display:flex;justify-content:space-between;gap:8px;border-bottom:1px solid var(--line);padding:12px 0;font-size:12px;align-items:center}.kv span:first-child{color:#525252}.kv b{font-weight:600}.chip{padding:3px 8px;border-radius:0;font-size:11px;background:#e8daff;color:#6929c4}.chip.warn{color:#684e00;background:#f1c21b33}.chip.ok{color:#0043ce;background:#d0e2ff}.code{font:11px/1.7 Consolas,monospace;word-break:break-all;background:#f4f4f4;padding:16px;border:0;border-left:2px solid #c6c6c6;border-radius:0}.explain{font-size:12px;color:#525252;line-height:1.6}.ribbon{margin-top:24px;padding:24px}.ribbon h2{font-size:14px;font-weight:600;margin:0 0 8px}.ribbon .muted{font-size:12px}#history{width:100%;height:128px;display:block;margin-top:16px}.bench{padding:24px;margin-top:24px}.bench h2{font-size:16px;font-weight:600;margin:0 0 16px}table{width:100%;border-collapse:collapse;font-size:12px}th,td{text-align:left;padding:12px 8px;border-bottom:1px solid var(--line)}th{color:#161616;background:#e0e0e0;font-size:12px;font-weight:600}tbody tr:nth-child(even){background:#f4f4f4}.bar{display:inline-block;height:4px;background:#0f62fe;margin-left:8px;vertical-align:middle}.app-footer{padding:0 24px 24px;color:#6f6f6f;font-size:11px}.hidden{display:none!important}.toast{position:fixed;bottom:24px;left:50%;transform:translateX(-50%);padding:16px 24px;background:#edf5ff;color:#161616;border:1px solid #d0e2ff;border-left:3px solid #0f62fe;border-radius:0;z-index:5;max-width:80vw;box-shadow:0 2px 6px #0003}.modal{position:fixed;inset:0;background:#16161699;display:grid;place-items:center;z-index:10}.modal-inner{width:min(900px,92vw);padding:24px}.modal textarea{width:100%;height:55vh;background:#f4f4f4;border:0;border-bottom:1px solid #8d8d8d;border-radius:0;color:#161616;padding:16px;font:12px/1.6 Consolas,monospace;margin:16px 0}.mobile-select{display:none}#hypothesis{accent-color:#8a3ffc;min-height:0}.reading-guide{padding:16px 24px;background:#edf5ff;border-top:1px solid #d0e2ff}.reading-guide strong{font-weight:600}.reading-guide p{font-size:12px;color:#393939;margin-top:8px}.reading-guide .evidence{display:flex;gap:16px;flex-wrap:wrap;margin-top:12px;font-size:11px}.evidence span{border-left:3px solid #0f62fe;padding-left:8px}.evidence span:nth-child(2){border-color:#b28600}.evidence span:nth-child(3){border-color:#8a3ffc}
@media(max-width:1250px){.workspace{grid-template-columns:184px minmax(350px,1fr) 256px;padding:24px 16px;gap:16px}.inspect{padding:16px}#patch{height:390px}.kpi{padding:12px}.kpi b{font-size:24px}}@media(max-width:1000px){.workspace{grid-template-columns:minmax(350px,1fr) 256px}.side{display:none}.mobile-select{display:block;max-width:300px;margin-bottom:8px}.title{flex-wrap:wrap}}@media(max-width:700px){header{padding:0 16px}.workspace{display:block;padding:24px 16px}.inspect{margin-top:24px}.kpis{grid-template-columns:repeat(2,1fr)}#patch{height:360px}.header-links{display:none}.title h1{font-size:28px}.canvas-head{display:block}.legend{margin-top:12px}.canvas-head,.controls,.notice,.reading-guide,.ribbon,.bench{padding:16px}.modebar{padding:0 4px}.tag{display:none}.brand strong{font-size:14px}.logo{display:none}}
/* Persistent event evidence and Crumble-inspired, gate-by-gate Pauli flow. */
.detection-controls{padding:0 24px 16px;display:flex;gap:16px;align-items:center;flex-wrap:wrap;font-size:12px}.detection-controls input{min-height:0;accent-color:#0f62fe}#detectorHistory{width:100%;height:144px;display:block;margin-top:16px}.flow-legend{font-size:12px;color:#525252;padding:0 24px 12px}.flow-legend b{margin-right:12px}#patch .event-ring{fill:none;stroke:#b28600;stroke-width:3}#patch .flow-arrow{stroke-width:4;opacity:.9}.propagation-note{margin-top:12px;font-size:12px;color:#525252}@media(max-width:700px){.detection-controls,.flow-legend{padding-left:16px;padding-right:16px}}
/* A final recovery frame is a predicted readout representation, never a measured event. */
.recovery-panel{padding:24px;margin-top:24px;border-top:3px solid #8a3ffc}.recovery-panel h2{font-size:16px;margin:0 0 8px}.recovery-tools{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin:16px 0;font-size:12px}.recovery-tools input{min-height:0;accent-color:#8a3ffc}.recovery-table{max-height:232px;overflow:auto;margin-top:16px}.recovery-table th{position:sticky;top:0}.recovery-table tr.predicted-change{background:#f6f2ff}.recovery-label{color:#6929c4;font-size:12px;margin-top:12px}.recovery-summary{font-size:13px;line-height:1.8;background:#f6f2ff;padding:12px 16px}.recovery-readout{color:#6929c4}#patch .predicted-recovery{fill:none;stroke:#8a3ffc;stroke-width:2.5;stroke-dasharray:3 2}
/* QEC rounds are a separate causal simulation, not another mode of hardware replay. */
.app-tabs{display:flex;background:#fff;border-bottom:1px solid #e0e0e0;padding:0 24px}.app-tabs button{background:transparent;border-bottom:3px solid transparent;min-height:48px}.app-tabs button.active{border-color:#0f62fe;color:#0043ce;font-weight:600}.qec-workspace{max-width:1320px;margin:auto;padding:32px 24px}.qec-config{display:flex;gap:16px;flex-wrap:wrap;padding:24px;align-items:end}.qec-config label{display:flex;flex-direction:column;gap:8px;font-size:12px}.qec-config input{width:100px}.qec-grid{display:grid;grid-template-columns:minmax(400px,1fr) 320px;gap:24px;margin-top:24px}.qec-phases{display:flex;flex-wrap:wrap;gap:0;border-bottom:1px solid #e0e0e0}.qec-phases button{background:#fff;border-bottom:3px solid transparent;font-size:12px}.qec-phases button.active{border-color:#0f62fe;color:#0043ce}.qec-body{padding:24px}.qec-body h2{font-size:20px;font-weight:400;margin:0 0 12px}.qec-banner{background:#edf5ff;border-left:3px solid #0f62fe;padding:16px;margin-bottom:16px;font-size:13px}.qec-banner.failure{background:#fff1f1;border-color:#da1e28}.qec-banner.success{background:#defbe6;border-color:#198038}#qecPatch{width:100%;height:440px;display:block;background-image:radial-gradient(#e0e0e0 .7px,transparent .7px);background-size:16px 16px}.qec-legend{display:flex;gap:12px;flex-wrap:wrap;font-size:12px;color:#525252}.qec-explain{font-size:13px;line-height:1.65}.qec-table{overflow:auto;margin-top:24px;padding:24px}.qec-table table{min-width:720px}.qec-table tbody tr{cursor:pointer}.qec-table tbody tr.current{background:#edf5ff}.qec-controls{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin-top:16px}.qec-controls input[type=range]{flex:1;min-width:150px;accent-color:#0f62fe}.qec-toggles{display:flex;gap:16px;flex-wrap:wrap;font-size:12px;margin-top:16px}.qec-toggles input{min-height:0;accent-color:#8a3ffc}.qec-score{padding:24px}.qec-score h2{font-size:16px;margin:0 0 16px}.qec-score .code{white-space:pre-line}.qec-note{margin-top:24px;font-size:12px;color:#525252;line-height:1.7}@media(max-width:900px){.qec-grid{grid-template-columns:1fr}.qec-workspace{padding:24px 16px}.qec-config,.qec-body,.qec-score,.qec-table{padding:16px}#qecPatch{height:360px}.app-tabs{padding:0 16px}}
/* TQEC logical spacetime has separate provenance from hardware and noisy QEC samples. */
.tqec-workspace{max-width:1500px;margin:auto;padding:32px 24px}.tqec-layout{display:grid;grid-template-columns:minmax(400px,1fr) 304px;gap:24px;margin-top:24px}.tqec-toolbar{display:flex;gap:16px;align-items:end;flex-wrap:wrap;padding:24px}.tqec-toolbar label{display:flex;flex-direction:column;gap:8px;font-size:12px}.tqec-toolbar input[type=checkbox]{min-height:0}.tqec-viewer{width:100%;height:620px;border:0;display:block;background:#f4f4f4}.tqec-frame-head{display:flex;gap:16px;align-items:center;justify-content:space-between;padding:16px 24px;border-bottom:1px solid #e0e0e0}.tqec-status{font-size:12px;color:#525252}.tqec-inventory{max-height:340px;overflow:auto;margin-top:16px}.tqec-inventory tr.active{background:#edf5ff}.tqec-legend{display:flex;gap:16px;flex-wrap:wrap;font-size:12px;padding:16px 24px;border-top:1px solid #e0e0e0}.tqec-legend b{font-weight:600}.tqec-explainer{padding:24px}.tqec-explainer h2{font-size:16px;margin:0 0 16px}.tqec-explainer h3{font-size:14px;margin:24px 0 8px}.tqec-explainer p{font-size:13px;color:#525252;line-height:1.65}.tqec-details{white-space:pre-line;margin-top:16px}.tqec-footnote{margin-top:24px;font-size:12px;line-height:1.7;color:#525252}@media(max-width:900px){.tqec-layout{grid-template-columns:1fr}.tqec-workspace{padding:24px 16px}.tqec-toolbar,.tqec-explainer{padding:16px}.tqec-viewer{height:480px}}
/* Sampled circuit truth and inferred graph recovery have separate labels and controls. */
.tqec-sim-panel{padding:24px;margin-top:24px}.tqec-sim-panel h2{font-size:16px;margin:0 0 16px}.tqec-sim-config{display:flex;gap:12px;align-items:end;flex-wrap:wrap}.tqec-sim-config label{display:flex;flex-direction:column;gap:6px;font-size:12px}.tqec-sim-config input{width:92px}.tqec-sim-config select{max-width:200px}.tqec-sim-controls{display:flex;gap:12px;flex-wrap:wrap;align-items:center;margin:16px 0;font-size:12px}.tqec-sim-controls input[type=checkbox]{min-height:0}.tqec-sim-controls input[type=range]{min-width:150px;accent-color:#0f62fe;flex:1}.tqec-sim-result{padding:16px;background:#edf5ff;font-size:13px;line-height:1.7;margin-top:16px}.tqec-sim-result.failure{background:#fff1f1}.tqec-faults{max-height:250px;overflow:auto;margin-top:16px}.tqec-faults tr{cursor:pointer}.tqec-faults tr.active{background:#edf5ff}.tqec-circuit-svg{max-height:300px;overflow:auto;background:#fff;border:1px solid #e0e0e0;margin-top:16px}.tqec-circuit-text{display:block;width:100%;height:200px;margin-top:16px;background:#f4f4f4;color:#161616;border:0;padding:16px;font:11px/1.5 Consolas,monospace}.tqec-sim-phase{max-width:220px}
</style></head><body>
<header><div class="brand"><div class="logo">⌘</div><div><strong>QEC Observatory</strong><div class="eyebrow">Quantum research workspace</div></div></div><div style="display:flex;gap:12px;align-items:center"><span class="header-links muted" style="font-size:12px">Distance 7 · Rotated surface code</span><span class="tag">Local research</span><button id="refresh">↻ Refresh runs</button></div></header>
<nav class="app-tabs" aria-label="Workspace"><button id="experimentTab" class="active" aria-selected="true">Experiment replay</button><button id="qecTab" aria-selected="false">QEC rounds</button><button id="tqecTab" aria-selected="false">TQEC · 3D</button><button id="ibmTab" aria-selected="false">IBM hardware</button><a href="/sycamore" style="padding:14px 16px;color:#0043ce">Sycamore archive</a><a href="/ibm-archive" style="padding:14px 16px;color:#0043ce">Local IBM data</a></nav>
<main id="tqecWorkspace" class="tqec-workspace hidden"><div class="title"><div><div class="eyebrow">TQEC · LOGICAL SPACETIME · NATIVE 3D VIEWER</div><h1>Explore the topology.</h1><p class="muted">Cubes, pipes and logical correlation surfaces in three dimensions.</p></div><span id="tqecVersion" class="chip">TQEC loading</span></div><div class="panel tqec-toolbar"><label>Logical computation<select id="tqecModel"><option value="cnot">Logical CNOT</option><option value="memory" selected>Logical Z memory</option><option value="three_cnots">Three compressed CNOTs</option></select></label><label>Correlation surface<select id="tqecSurface"><option value="-1">None · block geometry</option></select></label><label style="display:block"><input id="tqecCutaway" type="checkbox"> Cut away −Y faces</label><button id="tqecReset">Reset 3D view</button></div><section class="panel tqec-sim-panel"><h2>Propagate faults · recover each round</h2><p class="explain" id="tqecModeNote">Active mode is an ideal-check memory laboratory using canonical surface-code extraction gates inside a TQEC logical memory volume. Colored letters show the simulated Pauli error frame, not the full quantum state.</p><div class="tqec-sim-config"><label>Simulation mode<select id="tqecRunMode"><option value="active" selected>Causal 3D memory · ideal checks</option><option value="offline">TQEC compiled circuit · offline decode</option></select></label><label>Active rounds<input id="tqecRoundCount" type="number" min="1" max="15" value="7"></label><label>Scale k · nominal distance<select id="tqecScale"><option value="1">k=1 · nominal d=3</option><option value="2">k=2 · nominal d=5</option><option value="3" selected>k=3 · nominal d=7</option></select></label><label><span id="tqecNoiseLabel">Data noise per round p (%)</span><input id="tqecNoise" type="number" min="0" max="5" step="0.1" value="1"></label><label>Shots<input id="tqecShots" type="number" min="1" max="64" value="16"></label><label>Seed<input id="tqecSeed" type="number" min="0" max="4294967295" value="42"></label><button id="tqecRun" class="primary">Run 3D correction rounds</button><label>Shot<input id="tqecShot" type="number" min="0" value="0"></label><button id="tqecNextShot">Next simulated shot</button></div><p id="tqecSimProgress" class="qec-note" role="status">Compile the selected model to show its physical circuit and noisy shot on the 3D objects. Logical ports are closed in Z for simulation.</p><div class="tqec-sim-controls"><label id="tqecOfflinePhaseLabel">3D layer <select id="tqecPhase" class="tqec-sim-phase"><option value="0">Circuit geometry</option><option value="1" selected>Sampled physical faults</option><option value="2">Detector events</option><option value="3">Predicted graph recovery</option><option value="4">Decoded outcome · virtual frame</option></select></label><label><input id="tqecTruth" type="checkbox" checked> Sampled fault truth</label><label><input id="tqecPrediction" type="checkbox" checked> Predicted recovery</label><label>Block opacity <input id="tqecOpacity" type="range" min="10" max="100" value="15"></label></div><div id="tqecActiveControls" class="tqec-sim-controls"><button id="tqecPrevLayer">‹ Previous layer</button><button id="tqecNextLayer">Next layer ›</button><button id="tqecBefore">Before recovery</button><button id="tqecAfter">After recovery</button><button id="tqecNextRound">Next round →</button><strong id="tqecActiveTitle"></strong></div><div class="tqec-sim-controls"><button id="tqecSimPlay">Play circuit time</button><span id="tqecTickLabel">No compiled circuit</span><input id="tqecTick" type="range" min="0" max="1" value="1" aria-label="TQEC circuit tick"></div><p id="tqecOverlayStatus" class="explain">Fault markers and predicted paths appear on the 3D block surfaces after simulation.</p><div id="tqecSimResult" class="tqec-sim-result hidden"></div><p class="qec-note" id="tqecOfflineNote">Fault colors: red X, blue Z, green Y, orange readout flip. Amber marks detector events; purple paths are predicted matching-graph recovery. Marker placement is a normalized spacetime projection onto nearby block faces, not a certified physical-qubit-to-block map. Exact sampled qubits and ticks are listed below. Decoding uses the entire shot, including future readouts; it is not active per-round feedback.</p></section><div class="tqec-layout"><section class="panel"><div class="tqec-frame-head"><strong id="tqecModelTitle">Logical CNOT</strong><span class="tqec-status" id="tqecStatus" role="status">Select the tab to load TQEC.</span></div><iframe id="tqecFrame" class="tqec-viewer" title="TQEC native interactive 3D spacetime model" sandbox="allow-scripts allow-same-origin"></iframe><div class="tqec-legend"><span><b style="color:#da1e28">Red:</b> X boundary</span><span><b style="color:#0f62fe">Blue:</b> Z boundary</span><span>Wheel: zoom · left drag: orbit · right drag: pan</span></div></section><aside class="panel tqec-explainer"><h2>Actual TQEC model</h2><div class="kv"><span>Library validation</span><span id="tqecValidation">—</span></div><div class="kv"><span>Solid logical blocks</span><b id="tqecBlocks">—</b></div><div class="kv"><span>Logical ports</span><b id="tqecPorts">—</b></div><div class="kv"><span>Connecting pipes</span><b id="tqecPipes">—</b></div><div class="kv"><span>Correlation surfaces</span><b id="tqecSurfaces">—</b></div><h3>How to read the volume</h3><p>X and Y are spatial directions. Z is the time direction in the block graph; the viewer's axis colors identify geometric axes, not Pauli types. Each solid block represents a logical operation region. Pipes join compatible boundaries, and ports are logical inputs or outputs.</p><h3>Surfaces are logical flow</h3><p>Select a correlation surface to show a supported logical Pauli flow. Cut away faces to see inside the structure. These surfaces are not sampled physical errors, syndrome events or decoder corrections.</p><h3>Selected block record</h3><div class="code tqec-details" id="tqecDetails">Select a row below to inspect its library coordinates.</div></aside></div><section class="panel tqec-sim-panel hidden" id="tqecCircuitPanel"><h2>TQEC-generated physical circuit</h2><p id="tqecCircuitInfo" class="explain"></p><div id="tqecCircuitSvg" class="tqec-circuit-svg"></div><p class="qec-note">The diagram shows the first eight TICK layers without stochastic-noise annotations for readability. The complete noisy Stim circuit follows.</p><textarea id="tqecCircuitText" class="tqec-circuit-text" readonly aria-label="Compiled noisy TQEC Stim circuit"></textarea></section><section class="panel tqec-sim-panel hidden" id="tqecActiveTimeline"><h2>Applied recovery, round by round</h2><p class="explain">Click a row for its after-recovery frame. An unchanged logical class can include harmless stabilizer-equivalent residual Paulis. Ideal checks can all be satisfied even when a logical error survives.</p><table><thead><tr><th>Round</th><th>Before · data Paulis</th><th>Fired checks</th><th>Predicted updates</th><th>After · data Paulis</th><th>Residual logical class</th></tr></thead><tbody id="tqecActiveRows"></tbody></table></section><section class="panel tqec-sim-panel hidden" id="tqecFaultPanel"><h2>Sampled physical faults · known simulation truth</h2><p class="explain">Click a fault to focus its projected 3D location. Entries are sampled noise instructions, not errors inferred by the decoder. Two-qubit depolarizing faults may produce two Pauli entries.</p><div class="tqec-faults"><table><thead><tr><th>Tick</th><th>Physical qubit</th><th>Fault</th><th>Noise instruction</th></tr></thead><tbody id="tqecFaultRows"></tbody></table></div><p id="tqecSimulationProvenance" class="qec-note"></p></section><section class="panel tqec-explainer" style="margin-top:24px"><h2>Block and port inventory</h2><p>These entries come directly from the validated TQEC BlockGraph. Kind letters specify the boundary bases along X, Y and Z.</p><div class="tqec-inventory"><table><thead><tr><th>ID</th><th>Kind</th><th>Block coordinate (x,y,time)</th><th>Logical port label</th></tr></thead><tbody id="tqecInventory"></tbody></table></div></section><p id="tqecProvenance" class="tqec-footnote"></p><p class="tqec-footnote">This tab can compile the logical graph and run fresh circuit-noise simulations. The scale is nominal; it does not certify preserved circuit distance. Existing IBM shots are not mapped onto these objects and no hardware jobs are submitted. The native renderer uses pinned Three.js 0.138.0 modules fetched once per server process and cached in memory by the local app. <a href="https://tqec.github.io/tqec/user_guide/build_computation.html" target="_blank" rel="noopener noreferrer">TQEC documentation ↗</a></p></main>
<main id="qecWorkspace" class="qec-workspace hidden"><div class="title"><div><div class="eyebrow" id="qecGridBadge">SIMULATION · CAUSAL RECOVERY · ROTATED PLANAR</div><h1>Watch correction happen.</h1><p class="muted">Noise → check measurements → decoder prediction → recovery, every round.</p></div></div><div class="panel qec-config"><label>QEC grid<select id="qecLayout" aria-label="QEC grid"><option value="rotated">Rotated planar surface code</option><option value="unrotated">Unrotated planar surface code</option><option value="toric">Torus · periodic toric code</option></select></label><label><span id="qecSizeLabel">Distance d</span><input id="qecSize" type="number" min="3" max="9" value="7"></label><label>Data noise p (%)<input id="qecNoise" type="number" min="0" max="20" step="0.1" value="1"></label><label>Rounds<input id="qecRounds" type="number" min="1" max="15" value="7"></label><label>Simulated shots<input id="qecShots" type="number" min="1" max="500" value="100"></label><label>Random seed<input id="qecSeed" type="number" min="0" max="4294967295" value="42"></label><button id="qecRun" class="primary">Run QEC simulation</button><label>Inspect shot (0-based)<input id="qecShot" type="number" min="0" value="0"></label><button id="qecNextShot">Next shot →</button></div><p class="qec-note">New in-memory samples: p is the total probability of a data-qubit Pauli per round, split equally among X/Y/Z. Stabilizer measurements and recovery are ideal; no gate, ancilla, readout or latency noise is modeled here. This does not modify or re-decode stored hardware/Stim experiments. A new batch opens its first shot and round with injected faults; all shots, including clean ones, enter the benchmark.</p><p id="qecGridInfo" class="qec-note"></p><div class="qec-grid"><section class="panel"><div class="qec-phases" aria-label="Correction stage"><button data-qec-phase="0">1 · Noise</button><button data-qec-phase="1">2 · Syndrome</button><button data-qec-phase="2">3 · Decoder</button><button data-qec-phase="3">4 · Corrected</button></div><div class="qec-body"><h2 id="qecStageTitle">Loading QEC rounds</h2><div id="qecBanner" class="qec-banner" role="status"></div><div class="qec-legend"><span><b style="color:#da1e28">X = red</b> · <b style="color:#198038">Y = green</b> · <b style="color:#0f62fe">Z = blue</b></span><span>Red/blue faces = X/Z checks; Y labels = Pauli errors</span><span style="color:#b28600">Amber !: ideal check = 1</span><span style="color:#6929c4">Purple P: predicted recovery</span></div><svg id="qecPatch" viewBox="0 0 620 450" role="img" aria-label="Simulated surface-code error frame, syndromes, and per-round predicted corrections"></svg><div class="qec-controls"><button id="qecPrevious" aria-label="Previous QEC stage">‹</button><button id="qecPlay">Play correction rounds</button><input id="qecStep" type="range" min="0" max="27" value="0" aria-label="QEC round and stage"><button id="qecNext" aria-label="Next QEC stage">›</button></div><div class="qec-toggles"><label><input id="qecCouplings" type="checkbox"> Show check couplings</label><label><input id="qecTruth" type="checkbox" checked> Show known simulated error frame</label><label><input id="qecPrediction" type="checkbox" checked> Show predicted correction</label></div><p class="qec-note" id="qecStageExplanation"></p></div></section><aside class="panel qec-score"><h2>Current correction round</h2><div class="kv"><span>New injected faults</span><b id="qecFaultCount">—</b></div><div class="kv"><span>Fired ideal checks</span><b id="qecCheckCount">—</b></div><div class="kv"><span>Predicted Pauli updates</span><b id="qecCorrectionCount">—</b></div><div class="kv"><span>Checks after recovery</span><b id="qecRemaining">—</b></div><div class="kv"><span id="qecLogicalLabel">Residual logical class (X,Z)</span><b id="qecLogical">—</b></div><p class="qec-note">Counts reveal each stage as it becomes available. The decoder receives current syndrome bits only; it never receives the known fault locations or future rounds. Separate X/Z PyMatching can propose Y where its two components overlap.</p><h2 style="margin-top:24px">Selected qubit / check</h2><div class="code" id="qecSelection">Click a node to inspect truth and prediction separately.</div><h2 style="margin-top:24px">What counts as correction?</h2><p class="qec-explain">The predicted Pauli is XORed into the simulated error frame before the next round. A residual stabilizer is harmless even if Pauli letters remain. A logical error can survive with every check satisfied; the simulator tracks that truth separately.</p></aside></div><section class="panel qec-table"><h2 style="font-size:16px;margin-top:0">Round-by-round comparison</h2><p class="explain">Selected-shot history and batch logical failures. The no-recovery branch counts logical-observable flips under the exact same injected fault stream. Zero observed QEC failures does not establish zero true failure probability. Click a row to inspect its corrected stage.</p><table><thead><tr><th>Round</th><th>New faults</th><th>Fired checks</th><th>Recovery updates</th><th>Remaining checks</th><th>Shot logical class</th><th>Batch failures · QEC</th><th>No-recovery observable flips</th></tr></thead><tbody id="qecTimeline"></tbody></table></section><p id="qecProvenance" class="qec-note"></p></main>
<main id="experimentWorkspace" class="workspace"><aside class="panel side"><div class="eyebrow" style="margin:4px 8px">Experiment library</div><style>.side-scroll summary{cursor:pointer;padding:10px 8px;color:#393939;font-weight:600}.side-scroll details{border-top:1px solid #e0e0e0}.rename-run{width:100%;text-align:left;margin:6px 0}.run time,.run .run-time{display:block;font-size:11px;color:#525252}</style><button type="button" id="renameRun" class="rename-run" disabled>Rename selected experiment</button><div class="side-scroll"><details id="hardwareGroup" open><summary id="hardwareLabel">IBM hardware</summary><div id="hardwareRuns"></div></details><details id="simGroup"><summary id="simLabel">Stim simulations</summary><div id="simRuns"></div></details></div><div class="explain" style="margin:17px 8px 4px">Hardware syndromes are observations. Matching paths are hypotheses. Sandbox Paulis are deliberately specified model faults.</div></aside>
<section class="center"><div class="title"><div><div class="eyebrow" id="provenance">Loading stored experiments</div><h1>Syndrome explorer</h1><p class="muted" id="subtitle">Explore a shot, inspect its checks, and test how a Pauli spreads.</p></div><div><select id="runSelect" class="mobile-select" aria-label="Experiment"></select><button id="pull" class="primary">↓ Pull hardware data</button></div></div>
<div class="kpis"><div class="panel kpi"><small>Qubits in code patch</small><b id="qubits">97</b></div><div class="panel kpi"><small>Shots in this run</small><b id="shots">—</b></div><div class="panel kpi"><small>Detector event rate</small><b id="eventRate">—</b></div><div class="panel kpi"><small>Model prior · not native noise</small><b id="noise">—</b></div></div>
<style>
.comparison-tabs{margin-bottom:14px}.comparison-panel{padding:20px;min-width:0}
.comparison-controls{display:flex;gap:12px;flex-wrap:wrap;margin:12px 0}
.comparison-controls label{display:grid;gap:4px}
.comparison-chart{display:block;width:100%;height:244px}
.comparison-table{overflow-x:auto;margin-top:12px}
</style>
<div class="panel modebar comparison-tabs" role="tablist" aria-label="Experiment views">
<button type="button" class="active" id="shotViewTab" role="tab" aria-controls="shotView" aria-selected="true">Shot replay</button>
<button type="button" id="comparisonTab" role="tab" aria-controls="comparisonView" aria-selected="false">Sycamore comparison</button>
</div>
<div class="panel comparison-panel hidden" id="comparisonView" role="tabpanel" aria-labelledby="comparisonTab">
<h2>Sycamore comparison</h2>
<p id="comparisonStatus" class="muted" role="status"></p>
<div id="comparisonContent" class="hidden">
<div class="comparison-controls">
<label>Sycamore patch<select id="comparisonPatch"></select></label>
<label>Scoring method<select id="comparisonDecoder"></select></label>
</div>
<h3>Logical failure probability per shot</h3>
<canvas id="comparisonFailure" class="comparison-chart" role="img" aria-label="Logical failure probability by syndrome rounds, with 95 percent Wilson intervals"></canvas>
<h3>Detector event fraction</h3>
<canvas id="comparisonDetectors" class="comparison-chart" role="img" aria-label="Fraction of detector opportunities with an event by syndrome rounds"></canvas>
<div class="comparison-table">
<table><thead><tr><th>Series</th><th>Rounds</th><th>Shots</th><th>Logical failures</th><th>95% interval</th><th>Detector events</th></tr></thead><tbody id="comparisonRows"></tbody></table>
</div>
<h3>Mean logical error per round by code distance</h3>
<p class="muted">Fits use log(1 − 2 × logical failure probability) versus rounds, with a free intercept and round 1 excluded. Means equally weight the X and Z fits and, for Sycamore, each patch. A dash indicates a fit or mean is unavailable.</p>
<div class="comparison-table">
<table><thead><tr><th>Source</th><th>Distance</th><th>X LER</th><th>Z LER</th><th>Mean LER</th><th>Valid fits</th><th>Lowest R²</th></tr></thead><tbody id="comparisonLerRows"></tbody></table>
</div>
<p class="muted" id="comparisonLerStatus" role="status"></p>
<p class="muted">Detector event fractions average over each circuit’s detector opportunities, including boundary detectors. The two sources can have different layouts and cycle times.</p>
<p><a href="/sycamore">Open Sycamore archive</a></p>
</div></div>
<div id="shotView" role="tabpanel" aria-labelledby="shotViewTab">
<div class="panel"><div class="modebar"><button id="replayMode" class="active">◉ Measured / sampled replay</button><button id="sandboxMode">◇ Pauli sandbox</button><button class="right" id="edit">Edit Stim</button></div>
<div id="sandboxControls" class="sandbox-controls hidden"><label>Inject</label><select id="pauli" aria-label="Injected Pauli"><option>X</option><option>Y</option><option>Z</option></select><label>on data qubit</label><select id="injectQubit" aria-label="Injection qubit"></select><label>before layer</label><input id="injectStep" type="number" min="1" value="1" aria-label="Injection layer"><button id="traceButton">Trace propagation</button></div>
<div class="canvas-head"><div><strong id="canvasTitle">Code-coordinate view</strong><div class="muted" id="canvasNote">Not the routed physical IBM layout</div></div><div class="legend"><span><i class="dot" style="background:var(--purple)"></i>X check</span><span><i class="dot" style="background:#007d79"></i>Z check</span><span><i class="dot" style="background:var(--amber)"></i>Detector event</span><span style="color:#6929c4">┄ Matching hypothesis</span></div></div>
<div class="flow-legend hidden" id="flowLegend"><b style="color:#da1e28">X</b><b style="color:#0f62fe">Z</b><b style="color:#198038">Y</b>Letters = propagated Pauli · arrows = components copied by this layer · triangle = injection</div><div class="patch-wrap"><svg id="patch" viewBox="0 0 620 450" role="img" aria-label="Surface-code patch, check measurements, and selected matching hypotheses"></svg></div>
<div class="controls"><button id="play" aria-label="Play rounds">▶</button><span id="stepLabel">Round 1 / 7</span><input type="range" id="round" min="0" max="7" value="0" aria-label="Round or propagation layer"><label for="shot">Shot</label><button id="previous" aria-label="Previous shot">‹</button><input type="number" id="shot" min="0" value="0"><button id="next" aria-label="Next shot">›</button></div>
<div class="detection-controls"><button id="nextEvent">Next detection →</button><label><input type="checkbox" id="pauseEvents" checked> Pause playback on detection</label><a href="https://algassert.com/crumble" target="_blank" rel="noopener noreferrer">Crumble online ↗</a></div><div class="reading-guide"><strong id="roundHeading">Reading this round</strong><p id="roundExplanation">Loading shot observations.</p><div class="evidence"><span>Digits 0/1: measured outcomes</span><span>Amber: parity-check event</span><span>Purple dashes: decoder hypothesis</span></div></div>
<div class="notice hidden" id="sandboxNotice">The sandbox propagates a deliberately injected Pauli through ideal source gates.</div></div>
<div class="panel ribbon"><div style="display:flex;justify-content:space-between;gap:10px"><div><h2 id="ribbonTitle">Ancilla measurement history</h2><span class="muted">48 columns = check ancillas · rows = extraction rounds · blue = measured 1</span></div><span class="chip" id="historyCount">336 recorded syndrome bits</span></div><canvas id="history" aria-label="Ancilla outcomes by round"></canvas></div>
<div class="panel ribbon"><h2>Detector-event history</h2><span class="muted">Amber = parity violation · gray = no event · blue outline = displayed boundary · F = final data boundary</span><canvas id="detectorHistory" aria-label="Detector events across extraction boundaries"></canvas><p class="propagation-note">Hardware events are derived from recorded measurements. Sandbox events are the predicted response to a specified ideal-model fault.</p></div><section id="recoveryPanel" class="panel recovery-panel"><h2>Predicted final data recovery · offline</h2><p class="explain">A representative Pauli frame consistent with the full-history decoder's logical prediction. Locations are chosen by auxiliary unit-weight final-check matching, with a logical-string adjustment when necessary. They are not unique inferred physical faults.</p><div class="recovery-tools"><label><input type="checkbox" id="recoveryOverlay"> Show predicted data corrections</label><label>Data readout view <select id="recoveryView" aria-label="Data readout view"><option value="before">Before · measured</option><option value="after">After · predicted virtual adjustment</option></select></label><button id="compareRecovery">Compare at final readout</button></div><div class="recovery-summary" id="recoverySummary">Loading prediction.</div><p class="recovery-label">Purple dashed circles + X/Z badges = predicted representative recovery. Amber ! badges remain detector events.</p><p class="explain" id="recoveryProvenance" style="margin-top:12px"></p><div class="recovery-table"><table><thead><tr><th>Data qubit</th><th>Before · measured</th><th>Predicted Pauli</th><th>After · virtual</th></tr></thead><tbody id="recoveryRows"></tbody></table></div></section><div class="panel bench"><h2>Decoder comparison <span class="muted" style="font-size:11px;font-weight:400">· same stored shots · offline</span></h2><table><thead><tr><th>Decoder</th><th>Failures</th><th>Logical error</th><th>95% interval</th></tr></thead><tbody id="benchmark"></tbody></table><p class="explain" style="margin-top:10px">Full-shot decoding includes final-readout boundary checks. This is not a real-time feedback loop.</p></div></div></section>
<aside class="panel inspect"><h2>Shot inspector</h2><div class="kv"><span>Source</span><span id="sourceBadge" class="chip">—</span></div><div class="kv"><span>Decoder</span><select id="decoder" style="padding:4px;font-size:11px"><option value="ordinary">Ordinary matching</option><option value="correlated">Correlated matching</option></select></div><div class="kv"><span>Detector events</span><b id="detCount">—</b></div><div class="kv"><span>Observed logical flip</span><b id="observed">—</b></div><div class="kv"><span>Predicted logical flip</span><b id="predicted">—</b></div><div class="kv"><span>Decode outcome</span><span id="outcome" class="chip">—</span></div><label style="display:block;font-size:12px;margin-top:12px"><input type="checkbox" id="hypothesis"> Show decoder hypothesis</label><p class="explain" style="margin-top:7px">Purple dashes connect detector vertices selected by the decoder, projected onto this patch. Overlapping times and boundary endpoints can be hidden. These are not measured error trajectories.</p>
<h3>Selected check / qubit</h3><div id="selection" class="code">Click a node to inspect its record.</div>
<h3>Hardware characterization</h3><div class="kv"><span>T₁ median</span><span id="t1">Not pulled</span></div><div class="kv"><span>T₂ median</span><span id="t2">Not pulled</span></div><div class="kv"><span>Readout error</span><span id="readout">Not pulled</span></div><div class="kv"><span>1-qubit X median error</span><span id="gateErrorX">Not pulled</span></div><div class="kv"><span>1-qubit SX median error</span><span id="gateErrorSX">Not pulled</span></div><div class="kv"><span>2-qubit gate error</span><span id="gateError">Not pulled</span></div><p class="explain" id="calibrationNote" style="margin-top:8px">Provider calibration estimates at job execution; not faults observed in this shot.</p><a id="calibrationDetails" download="ibm-calibration.json" hidden>Download IBM metrics (JSON)</a>
<h3>Fault identifiability</h3><div class="kv"><span>X / Y / Z rates</span><span class="chip warn">Not identifiable</span></div><div class="kv"><span>Leakage / reset faults</span><span class="chip warn">Not identified</span></div><p class="explain" style="margin-top:8px">A syndrome can have many compatible causes. Separate characterization circuits are needed to estimate additional noise channels. Random quantum outcomes are not themselves errors.</p><h3>IBM workload</h3><div class="code" id="job">Local simulation</div></aside></main>
<footer class="app-footer">Local-only research viewer · Source-code coordinates shown · No QPU jobs are submitted from this interface · Stored experiments retain their provenance</footer>
<div id="toast" class="toast hidden" role="status"></div>
<div id="modal" class="modal hidden"><div class="panel modal-inner"><div style="display:flex;justify-content:space-between"><div><strong style="font-size:19px">Stim circuit</strong><p class="explain">Edit and preview in memory. This does not change saved hardware circuits or submit a job.</p></div><button id="closeModal">Close</button></div><textarea id="circuitText" aria-label="Stim circuit source" spellcheck="false"></textarea><button id="preview" class="primary">Preview locally</button></div></div>
<script>
'use strict';
// UI state is local. The server supplies measured records and clearly labeled models.
const $=id=>document.getElementById(id), token='__TOKEN__';
let runs=[],run=null,shotData=null,mode='replay',trace=null,playing=null,selected=null,requestId=0;
let comparisonOpen = false;
let archiveRequest;
let archiveCases;
let comparisonKey;
let lerRequest;
const comparisonMethods = [
    ['pymatching', 'PyMatching'], ['pymatching-correlated', 'Correlated matching'], ['none', 'Raw']
];
const comparisonPercent = value => (100 * value).toFixed(2) + '%';

function selectExperimentView(compare) {
    comparisonOpen = compare;
    stop();
    for (const [tab, panel, active] of [
        ['shotViewTab', 'shotView', !compare], ['comparisonTab', 'comparisonView', compare]
    ]) {
        $(tab).classList.toggle('active', active);
        $(tab).setAttribute('aria-selected', String(active));
        $(panel).classList.toggle('hidden', !active);
    }
    if (compare) void updateComparison();
    else if (shotData) { render(); drawHistory(); }
}

async function updateComparison() {
    if (!run || !comparisonOpen) return;
    const selectedRun = run;
    const status = $('comparisonStatus');
    const content = $('comparisonContent');
    if (!selectedRun.distance || !selectedRun.results.length || !['x', 'z'].includes(selectedRun.basis)) {
        content.classList.add('hidden');
        status.textContent = 'Select a saved surface-code memory experiment with benchmark results.';
        return;
    }
    if (!archiveCases) {
        content.classList.add('hidden');
        status.textContent = 'Loading the Sycamore archive…';
        try {
            archiveRequest ??= api('/api/sycamore');
            archiveCases = (await archiveRequest).configurations;
        } catch (error) {
            archiveRequest = undefined;
            if (run === selectedRun && comparisonOpen) status.textContent = error.message;
            return;
        }
    }
    if (run !== selectedRun || !comparisonOpen) return;

    const basis = run.basis.toUpperCase();
    const references = archiveCases.filter(row => row.basis === basis);
    const patchSelect = $('comparisonPatch');
    const decoderSelect = $('comparisonDecoder');
    const key = basis + ':' + run.distance;
    const previousPatch = comparisonKey === key ? patchSelect.value : '';
    const defaultPatch = references.reduce((best, row) =>
        Math.abs(row.distance - run.distance) < Math.abs(best.distance - run.distance) ? row : best);
    patchSelect.replaceChildren(...[...new Set(references.map(row => row.patch))]
        .map(patch => new Option(patch, patch)));
    patchSelect.value = previousPatch || defaultPatch.patch;
    comparisonKey = key;
    const previousDecoder = decoderSelect.value;
    const methods = comparisonMethods.filter(([id]) => run.results.some(score => score.decoder === id));
    decoderSelect.replaceChildren(...methods.map(([id, label]) => new Option(label, id)));
    if (methods.some(([id]) => id === previousDecoder)) decoderSelect.value = previousDecoder;

    // Only combine points from the same sweep at fixed basis, distance, shot count and model.
    const cohort = run.series ? runs.filter(row =>
        row.series === run.series && row.source === run.source && row.distance === run.distance &&
        row.basis === run.basis && row.shots === run.shots && row.noise === run.noise) : [run];
    const method = methods.find(([id]) => id === decoderSelect.value);
    const local = cohort.flatMap(row => {
        const score = row.results.find(item => item.decoder === method[0]);
        return score ? [{rounds: row.rounds, shots: row.shots, failures: score.failures,
            rate: score.logical_error_per_shot, interval: score.wilson_95_interval,
            detectorFraction: score.detector_event_fraction, selected: row.id === run.id}] : [];
    }).sort((a, b) => a.rounds - b.rounds);
    const archived = references.filter(row => row.patch === patchSelect.value)
        .map(row => ({rounds: row.rounds, shots: row.shots, detectorFraction: row.detector_fraction,
            ...row.results[method[1]]}));
    const sharedRounds = local.filter(point => archived.some(row => row.rounds === point.rounds))
        .map(point => point.rounds);
    const localLabel = (run.source === 'hardware' ? 'IBM ' + run.backend : 'Stim') + ' · d' + run.distance;
    const googleLabel = 'Sycamore · ' + patchSelect.value;
    const distanceNote = archived.length && Number(patchSelect.value.match(/^d(\d+)/)[1]) !== run.distance
        ? ' The reference uses a different code distance.' : '';
    status.textContent = run.name + ' · ' + basis + ' memory. Shared round counts: ' +
        (sharedRounds.join(', ') || 'none') + '.' + distanceNote;
    content.classList.remove('hidden');
    const series = [
        {label: localLabel, color: '#0f62fe', points: local},
        {label: googleLabel, color: '#8a3ffc', points: archived}
    ];
    drawComparison('comparisonFailure', series, 'rate');
    drawComparison('comparisonDetectors', series, 'detectorFraction');
    const rows = series.flatMap(({label, points}) => points.map(point => {
        const tr = document.createElement('tr');
        const values = [label + (point.selected ? ' · selected' : ''), point.rounds, point.shots.toLocaleString(),
            point.failures.toLocaleString() + ' (' + comparisonPercent(point.rate) + ')',
            point.interval.map(comparisonPercent).join(' – '), comparisonPercent(point.detectorFraction)];
        for (const value of values) {
            const cell = document.createElement('td');
            cell.textContent = value;
            tr.append(cell);
        }
        return tr;
    }));
    $('comparisonRows').replaceChildren(...rows);
    void renderComparisonLer(run, method[0]);
}

async function renderComparisonLer(selectedRun, decoder) {
    const key = selectedRun.id + ':' + decoder;
    const body = $('comparisonLerRows');
    const status = $('comparisonLerStatus');
    if (lerRequest?.key !== key) {
        body.replaceChildren();
        status.textContent = 'Fitting logical error per round…';
        lerRequest = {key, promise: api('/api/ler?run=' + encodeURIComponent(selectedRun.id) +
            '&decoder=' + encodeURIComponent(decoder))};
    }
    const request = lerRequest;
    try {
        const data = await request.promise;
        if (lerRequest !== request || run !== selectedRun || !comparisonOpen) return;
        const format = value => value == null ? '—' : comparisonPercent(value);
        const source = selectedRun.source === 'hardware' ? 'IBM ' + selectedRun.backend : 'Stim';
        const rows = [[source, data.local], ['Sycamore · all patches', data.sycamore]]
            .flatMap(([label, items]) => items.map(item => {
                const tr = document.createElement('tr');
                for (const value of [label, item.distance, format(item.by_basis.X), format(item.by_basis.Z),
                    format(item.mean), item.fits + '/' + item.expected_fits, item.min_r_squared?.toFixed(3) ?? '—']) {
                    const td = document.createElement('td');
                    td.textContent = value;
                    tr.append(td);
                }
                return tr;
            }));
        body.replaceChildren(...rows);
        const unavailable = data.local.some(item => item.mean == null);
        status.textContent = unavailable
            ? 'A distance mean requires both bases and at least three usable durations per fit. Fits require positive logical fidelity across those durations.'
            : '';
    } catch (error) {
        if (lerRequest === request && run === selectedRun) {
            lerRequest = undefined;
            status.textContent = error.message;
        }
    }
}

function drawComparison(id, series, metric) {
    const canvas = $(id);
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (!width || !height) return;
    const ratio = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    const ctx = canvas.getContext('2d');
    ctx.scale(ratio, ratio);
    ctx.font = '11px IBM Plex Sans, sans-serif';
    const points = series.flatMap(item => item.points);
    const maxRound = Math.max(25, ...points.map(point => point.rounds));
    const peak = Math.max(...points.map(point => metric === 'rate' ? point.interval[1] : point[metric]));
    const ceiling = Math.min(1, Math.max(.05, Math.ceil(peak / .05) * .05));
    const x = round => 54 + (round - 1) / (maxRound - 1) * (width - 70);
    const y = rate => 14 + (1 - rate / ceiling) * (height - 86);
    for (let tick = 0; tick <= 4; tick++) {
        const rate = ceiling * tick / 4;
        ctx.strokeStyle = '#e0e0e0';
        ctx.beginPath();
        ctx.moveTo(x(1), y(rate)); ctx.lineTo(x(maxRound), y(rate)); ctx.stroke();
        ctx.fillStyle = '#525252';
        ctx.fillText((rate * 100).toFixed(1) + '%', 0, y(rate) + 4);
    }
    const roundTicks = [1, 5, 10, 15, 20, maxRound];
    for (const round of roundTicks) ctx.fillText(round, x(round) - 4, height - 53);
    ctx.fillText('Syndrome rounds', Math.max(54, width / 2 - 35), height - 37);
    series.forEach(({label, color, points: rows}, index) => {
        ctx.strokeStyle = color;
        ctx.fillStyle = color;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        rows.forEach((point, i) => {
            const px = x(point.rounds), py = y(point[metric]);
            if (i === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
        });
        ctx.stroke();
        for (const point of rows) {
            const px = x(point.rounds);
            if (metric === 'rate') {
                const top = y(point.interval[1]), bottom = y(point.interval[0]);
                ctx.beginPath();
                ctx.moveTo(px - 3, top); ctx.lineTo(px + 3, top);
                ctx.moveTo(px, top); ctx.lineTo(px, bottom);
                ctx.moveTo(px - 3, bottom); ctx.lineTo(px + 3, bottom); ctx.stroke();
            }
            ctx.beginPath();
            ctx.arc(px, y(point[metric]), point.selected ? 5 : 3, 0, Math.PI * 2);
            ctx.fill();
        }
        ctx.fillText(label, 54, height - 20 + index * 15);
    });
}

$('shotViewTab').onclick = () => selectExperimentView(false);
$('comparisonTab').onclick = () => selectExperimentView(true);
$('comparisonPatch').onchange = $('comparisonDecoder').onchange = updateComparison;
window.addEventListener('resize', () => { if (comparisonOpen) void updateComparison(); });
const colors={X:'#da1e28',Z:'#0f62fe',Y:'#198038',data:'#8d8d8d'};
const pct=x=>`${(100*x).toFixed(1)}%`;
function notify(message){$('toast').textContent=message;$('toast').classList.remove('hidden');clearTimeout(notify.timer);notify.timer=setTimeout(()=>$('toast').classList.add('hidden'),6500)}
async function api(url,body,actionToken=token,retry=true){
  const options=body?{method:'POST',headers:{'Content-Type':'application/json','X-Local-Token':actionToken},body:JSON.stringify(body)}:{};
  const response=await fetch(url,options);
  const data=await response.json();
  // Retry only when the server rejected the request before running the action.
  if(body && retry && data.code==='stale_viewer_token'){
    const refreshed=await api('/api/action-token');
    return api(url,body,refreshed.token,false);
  }
  if(!response.ok)throw Error(data.error||response.statusText);
  return data;
}
function stop(){if(playing)clearInterval(playing);playing=null;$('play').textContent='▶'}
async function catalog(preferred){try{const data=await api('/api/runs');runs=data.runs;renderLibrary();const chosen=runs.find(r=>r.id===(preferred||run?.id))||runs.find(r=>r.id==='hw-p010-1000')||runs.find(r=>r.id==='hw-shots1000')||runs[0];await choose(chosen.id)}catch(e){notify(e.message)}}
// Build controls with text nodes so names are always treated as plain text.
function renderLibrary(){$('hardwareLabel').textContent='IBM hardware · '+runs.filter(r=>r.source==='hardware').length;$('simLabel').textContent='Stim simulations · '+runs.filter(r=>r.source==='simulation').length;for(const target of ['hardwareRuns','simRuns'])$(target).replaceChildren();$('runSelect').replaceChildren();for(const item of runs){const button=document.createElement('button');button.className='run'+(run?.id===item.id?' active':'');button.dataset.run=item.id;const title=document.createElement('span');title.textContent=item.name;const small=document.createElement('small');small.textContent=`${item.shots.toLocaleString()} shots · ${item.rounds} rounds · ${item.basis.toUpperCase()} memory`;const when=document.createElement(item.started_at?'time':'small');when.className='run-time';if(item.started_at){when.dateTime=item.started_at;when.textContent=new Date(item.started_at).toLocaleString()}else{when.textContent='Run time unavailable'}button.append(title,small,when);button.onclick=()=>choose(item.id);$(item.source==='hardware'?'hardwareRuns':'simRuns').append(button);const option=document.createElement('option');option.value=item.id;option.textContent=item.name;$('runSelect').append(option)}}
async function choose(id){stop();run=runs.find(r=>r.id===id);if(!run)return;$('renameRun').disabled=run.id==='custom';selected=null;trace=null;$('shot').value=0;$('shot').max=run.shots-1;$('round').value=0;$('round').max=run.rounds;$('runSelect').value=id;document.querySelectorAll('.run').forEach(e=>e.classList.toggle('active',e.dataset.run===id));$('shots').textContent=run.shots.toLocaleString();$('noise').textContent=run.noise===null?'—':pct(run.noise);$('provenance').textContent=run.source==='hardware'?`IBM HARDWARE · ${run.backend}`:'STIM SIMULATION · KNOWN MODEL';$('sourceBadge').textContent=run.source==='hardware'?'Measured hardware':'Simulated outcomes';$('sourceBadge').className='chip '+(run.source==='hardware'?'ok':'');$('pull').disabled=run.source!=='hardware'||run.read_only_archive;$('job').textContent=run.job_id||'Local simulation; no IBM job';$('subtitle').textContent=`${run.basis.toUpperCase()} memory · ${run.rounds} rounds · ${run.source==='hardware'?'real hardware measurements':'simulated records'}`;const ordinary=run.results.find(r=>r.decoder==='pymatching');$('eventRate').textContent=ordinary?pct(ordinary.detector_event_fraction):'—';renderBench();renderCalibration();if(comparisonOpen)void updateComparison();await loadShot();if(mode==='sandbox')await loadTrace()}
function renderBench(){const body=$('benchmark');body.replaceChildren();const names={none:'Uncorrected',pymatching:'Ordinary matching','pymatching-correlated':'Correlated matching'};for(const row of run.results){const tr=document.createElement('tr');for(const value of [names[row.decoder]||row.decoder,`${row.failures} / ${row.shots}`,pct(row.logical_error_per_shot),row.wilson_95_interval.map(pct).join(' – ')]){const td=document.createElement('td');td.textContent=value;tr.append(td)}body.append(tr)}}
function renderCalibration(){const c=run.calibration||{};const usage=c.job_metrics?.usage?.quantum_seconds;for(const [id,gate] of [['gateErrorX','x'],['gateErrorSX','sx']]){const estimate=c.single_qubit_gate_errors?.[gate];$(id).textContent=estimate?`${(100*estimate.median_error).toFixed(3)}%`:(run.source==='hardware'?'Unavailable':'Not applicable');}const link=$('calibrationDetails');link.hidden=!run.has_calibration_details;link.href='/api/calibration?run='+encodeURIComponent(run.id);for(const [id,key,kind]of[['t1','median_t1_us','time'],['t2','median_t2_us','time'],['readout','median_readout_error','rate'],['gateError','median_two_qubit_error','rate']])$(id).textContent=c[key]===undefined||c[key]===null?(run.source==='hardware'?'Not pulled':'Not applicable'):(kind==='time'?`${c[key].toFixed(1)} µs`:pct(c[key]));$('calibrationNote').textContent=c.unavailable|| (c.last_update?`Provider calibration: ${c.last_update}. Medians across backend qubits; not per-shot measurements.${usage!=null?` QPU usage: ${usage} s.`:''}`:'Pull hardware data to retrieve job-execution calibration. No X/Y/Z fault ground truth is available.')}
async function loadShot(){const ticket=++requestId;try{const n=Math.max(0,Math.min(run.shots-1,Number($('shot').value)||0));$('shot').value=n;const data=await api(`/api/shot?run=${encodeURIComponent(run.id)}&shot=${n}&decoder=${$('decoder').value}`);if(ticket!==requestId)return;shotData=data;$('qubits').textContent=data.geometry.nodes.length;$('detCount').textContent=`${data.detectors.reduce((a,b)=>a+b,0)} / ${data.detectors.length}`;$('observed').textContent=data.observable.join(', ');$('predicted').textContent=data.prediction.join(', ');const ok=JSON.stringify(data.observable)===JSON.stringify(data.prediction);$('outcome').textContent=ok?'Logical match':'Logical failure';$('outcome').className='chip '+(ok?'ok':'warn');populateQubits();render();drawHistory()}catch(e){notify(e.message)}}
function populateQubits(){const old=$('injectQubit').value;$('injectQubit').replaceChildren();const nodes=shotData.geometry.nodes.filter(n=>n.kind==='data');for(const n of nodes){const o=document.createElement('option');o.value=n.id;o.textContent=`q${n.id} · (${n.x},${n.y})`;$('injectQubit').append(o)}$('injectQubit').value=nodes.some(n=>String(n.id)===old)?old:String(nodes[Math.floor(nodes.length/2)]?.id)}
function svgElement(tag,attributes,text){const e=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const[k,v]of Object.entries(attributes))e.setAttribute(k,v);if(text!==undefined)e.textContent=text;return e}
// Keep measured-shot statistics separate from the deliberately injected model.
function inspector(){if(mode==='sandbox'&&trace){$('sourceBadge').textContent='Known model injection';$('sourceBadge').className='chip warn';$('detCount').textContent=trace.fired_detectors.length+' modeled';$('observed').textContent='Not measured';$('predicted').textContent=trace.logical_flip.join(', ');$('outcome').textContent='Ideal model only';$('outcome').className='chip'}else if(shotData){$('sourceBadge').textContent=run.source==='hardware'?'Measured hardware':'Simulated outcomes';$('detCount').textContent=shotData.detectors.reduce((a,b)=>a+b,0)+' / '+shotData.detectors.length;$('observed').textContent=shotData.observable.join(', ');$('predicted').textContent=shotData.prediction.join(', ');const ok=JSON.stringify(shotData.observable)===JSON.stringify(shotData.prediction);$('outcome').textContent=ok?'Logical match':'Logical failure';$('outcome').className='chip '+(ok?'ok':'warn')}const model=mode==='sandbox';$('ribbonTitle').textContent=model?'Modeled measurement-flip history':'Ancilla measurement history';$('ribbonTitle').nextElementSibling.textContent=model?'Ideal counterfactual · blue = a readout sign changed by the specified Pauli':'48 columns = check ancillas · rows = extraction rounds · blue = measured 1'}
// Round guidance describes evidence at the visible boundary; decoder statistics remain full-shot.
function roundGuide(round){if(mode==='sandbox'){$('roundHeading').textContent='Known Pauli model';$('roundExplanation').textContent='Letters X/Y/Z are the deliberately injected ideal-model Pauli frame. They are not hardware measurements.';return}const dataCount=shotData.geometry.nodes.filter(n=>n.kind==='data').length;const checkCount=shotData.geometry.nodes.length-dataCount;const count=shotData.detectors.reduce((sum,bit,i)=>sum+(bit&&Math.round(shotData.geometry.detector_coordinates[i]?.[2]||0)===round?1:0),0);$('roundHeading').textContent=round===run.rounds?'Final data readout':`Round ${round+1} of ${run.rounds} · ${checkCount} ancilla readouts`;$('roundExplanation').textContent=(round===run.rounds?`Digits now show the ${dataCount} final data readouts. Boundary detectors compare these data parities with the last compatible syndrome.`:round===0?'Each square shows a measured ancilla bit after coupling to its neighboring data qubits. Only checks with a deterministic preparation boundary form initial detectors; a raw 1 alone is not an error.':'Each square shows the new measured ancilla bit, after the previous measurement/reset and another set of entangling gates. Interior detectors compare the same check across adjacent rounds, normally using XOR.')+` ${count} detector events occur at this boundary in this shot. The decoder uses the complete ${run.rounds}-round record and final readout, even while you view one round.`}
// The before/after table retains measured bits; only the virtual view applies the predicted frame.
function renderRecovery(){const recovery=shotData?.recovery;$('recoveryPanel').classList.toggle('hidden',mode==='sandbox');$('recoveryOverlay').disabled=!recovery?.available;$('recoveryView').disabled=!recovery?.available;$('compareRecovery').disabled=!recovery?.available;$('recoveryRows').replaceChildren();if(!recovery?.available){$('recoverySummary').textContent='Predicted data recovery unavailable for this circuit.';$('recoveryProvenance').textContent=recovery?.reason||'No prediction available.';return}const count=Object.keys(recovery.corrections).length;$('recoverySummary').textContent=`${count} predicted ${recovery.pauli} frame updates · Logical flip: ${recovery.logical_before} measured → ${recovery.logical_after} after virtual recovery (${recovery.logical_after?'logical failure':'logical match'}). Final spatial-check violations: ${recovery.final_checks_before}/${recovery.num_final_checks} → ${recovery.final_checks_after}/${recovery.num_final_checks} (satisfied by construction; not evidence of logical success).`;$('recoveryProvenance').textContent=recovery.provenance+ (recovery.class_adjusted?' A logical string was added to align the spatial representative with the full-history logical prediction.':'')+' Only the readout-sensitive component is displayed; complementary phase errors are not determined. Existing detector measurements are unchanged.';for(const row of recovery.data){const tr=document.createElement('tr');if(row.flip)tr.className='predicted-change';for(const value of ['q'+row.qubit,row.measured,row.flip?'Predicted '+recovery.pauli:'I · no frame update',row.predicted_after]){const td=document.createElement('td');td.textContent=value;tr.append(td)}$('recoveryRows').append(tr)}}
// Detector coordinates identify check locations; events remain separate from fault hypotheses.
function visibleDetectors(stage=Number($('round').value)){if(!shotData)return [];if(mode==='sandbox')return trace?.frames[Math.min(stage,trace.frames.length-1)]?.new_detectors||[];return shotData.detectors.flatMap((bit,i)=>bit&&Math.round(shotData.geometry.detector_coordinates[i]?.[2]||0)===stage?[i]:[])}
// Reproduce the space-time event pattern without coloring raw measurement ones as errors.
function drawDetectionHistory(){if(!shotData)return;const canvas=$('detectorHistory'),ratio=devicePixelRatio||1,w=canvas.clientWidth,h=144;canvas.width=w*ratio;canvas.height=h*ratio;const ctx=canvas.getContext('2d');ctx.scale(ratio,ratio);const checks=shotData.geometry.nodes.filter(n=>n.kind!=='data'),cw=(w-30)/checks.length,rh=128/(run.rounds+1),fired=new Set(mode==='sandbox'?(trace?.fired_detectors||[]):shotData.detectors.flatMap((v,i)=>v?[i]:[]));for(let r=0;r<=run.rounds;r++){ctx.fillStyle='#525252';ctx.font='10px IBM Plex Sans';ctx.fillText(r===run.rounds?'F':`R${r+1}`,0,12+r*rh);for(let a=0;a<checks.length;a++){ctx.fillStyle='#e0e0e0';ctx.fillRect(30+a*cw,3+r*rh,Math.max(1,cw-2),Math.max(2,rh-3))}}for(const id of fired){const xy=shotData.geometry.detector_coordinates[id];const a=checks.findIndex(n=>n.x===xy?.[0]&&n.y===xy?.[1]),r=Math.round(xy?.[2]||0);if(a>=0){ctx.fillStyle='#b28600';ctx.fillRect(30+a*cw,3+r*rh,Math.max(1,cw-2),Math.max(2,rh-3))}}if(mode==='replay'){ctx.strokeStyle='#0f62fe';ctx.lineWidth=2;ctx.strokeRect(29,2+Number($('round').value)*rh,w-30,rh-1)}}
function render(){if(!shotData)return;inspector();renderRecovery();roundGuide(Number($('round').value));const detectorIds=visibleDetectors();$('flowLegend').classList.toggle('hidden',mode!=='sandbox');drawDetectionHistory();const svg=$('patch');svg.replaceChildren();const defs=svgElement('defs',{});for(const [key,color] of Object.entries(colors)){const marker=svgElement('marker',{id:'arrow'+key,viewBox:'0 0 10 10',refX:9,refY:5,markerWidth:4,markerHeight:4,orient:'auto'});marker.append(svgElement('path',{d:'M 0 0 L 10 5 L 0 10 z',fill:color}));defs.append(marker)}svg.append(defs);const geometry=shotData.geometry,round=Number($('round').value);const xs=geometry.nodes.map(n=>n.x),ys=geometry.nodes.map(n=>n.y),dx=Math.max(...xs)-Math.min(...xs)||1,dy=Math.max(...ys)-Math.min(...ys)||1,scale=Math.min(490/dx,352/dy),ox=(620-dx*scale)/2,oy=(450-dy*scale)/2;const pos=n=>[ox+(n.x-Math.min(...xs))*scale,oy+(n.y-Math.min(...ys))*scale];const nodes=new Map(geometry.nodes.map(n=>[n.id,n]));for(const[a,b]of geometry.links){const p=nodes.get(a),q=nodes.get(b);if(p&&q){const[x1,y1]=pos(p),[x2,y2]=pos(q);svg.append(svgElement('line',{x1,y1,x2,y2,stroke:'#c6c6c6','stroke-width':1,opacity:.6}))}}
let events=new Set(),raw={},active={};if(mode==='replay'){for(let i=0;i<shotData.detectors.length;i++){const coord=geometry.detector_coordinates[i];if(shotData.detectors[i]&&coord&&Math.round(coord[2]||0)===round){const n=geometry.nodes.find(n=>n.x===coord[0]&&n.y===coord[1]);if(n)events.add(n.id)}}const ancCount=geometry.nodes.filter(n=>n.kind!=='data').length;if(round<run.rounds){for(let i=round*ancCount;i<(round+1)*ancCount;i++)raw[geometry.measurement_qubits[i]]=shotData.measurements[i]}else{for(let i=ancCount*run.rounds;i<shotData.measurements.length;i++)raw[geometry.measurement_qubits[i]]=shotData.measurements[i]}
if($('hypothesis').checked){for(const[a,b]of shotData.matching_edges){const p=geometry.detector_coordinates[a],q=geometry.detector_coordinates[b];if(!p||!q||!(Math.round(p[2]||0)===round||Math.round(q[2]||0)===round))continue;const[x1,y1]=pos({x:p[0],y:p[1]}),[x2,y2]=pos({x:q[0],y:q[1]});svg.append(svgElement('line',{x1,y1,x2,y2,stroke:'#8a3ffc','stroke-width':3,'stroke-dasharray':'5 4',opacity:.85}))}}$('stepLabel').textContent=round===run.rounds?'Final readout':`Round ${round+1} / ${run.rounds}`;
}else if(trace){const frame=trace.frames[Math.min(round,trace.frames.length-1)];active=frame.active;for(const id of detectorIds){const coord=geometry.detector_coordinates[id];const n=geometry.nodes.find(n=>n.x===coord?.[0]&&n.y===coord?.[1]);if(n)events.add(n.id)}for(const edge of frame.transfers||[]){const a=nodes.get(edge.source),b=nodes.get(edge.target);if(!a||!b)continue;const [x1,y1]=pos(a),[x2,y2]=pos(b),distance=Math.hypot(x2-x1,y2-y1)||1,ux=(x2-x1)/distance,uy=(y2-y1)/distance;svg.append(svgElement('line',{x1:x1+12*ux,y1:y1+12*uy,x2:x2-14*ux,y2:y2-14*uy,stroke:colors[edge.pauli],class:'flow-arrow','marker-end':`url(#arrow${edge.pauli})`}))}if(frame.injected){const n=nodes.get(trace.injection.qubit);if(n){const [x,y]=pos(n);svg.append(svgElement('path',{d:`M ${x} ${y-29} l -7 11 h 14 z`,fill:colors[trace.injection.pauli]}))}}for(const m of frame.measurements)raw[m.qubit]=m.flip;$('stepLabel').textContent=`Layer ${round} / ${trace.frames.length-1}`;$('canvasTitle').textContent=`${frame.label} · ${Object.entries(frame.gates).map(([k,v])=>`${v} ${k}`).join(' · ')}`}
for(const n of geometry.nodes){const[x,y]=pos(n),isData=n.kind==='data',recovery=shotData.recovery,atFinal=mode==='replay'&&round===run.rounds&&recovery?.available,adjusted=atFinal&&$('recoveryView').value==='after',recoveryRow=atFinal?recovery.data.find(row=>row.qubit===n.id):null,displayBit=adjusted&&recoveryRow?recoveryRow.predicted_after:raw[n.id],predictedPauli=atFinal&&$('recoveryOverlay').checked?recovery.corrections[n.id]:null,fault=active[n.id],fill=fault?colors[fault]:(events.has(n.id)?'#f1c21b':isData?'#ffffff':n.kind==='X'?'#e8daff':'#9ef0f0'),stroke=selected===n.id?'#0f62fe':fault?colors[fault]:events.has(n.id)?'#8e6a00':colors[n.kind];const group=svgElement('g',{class:'node',tabindex:0,role:'button','aria-label':`Qubit ${n.id}, ${n.kind}${events.has(n.id)?', detector event':''}`});if(events.has(n.id)){group.append(svgElement('circle',{cx:x,cy:y,r:16,class:'event-ring'}));group.append(svgElement('circle',{cx:x+13,cy:y-13,r:7,fill:'#b28600'}));group.append(svgElement('text',{x:x+13,y:y-10,'text-anchor':'middle',fill:'#fff','font-size':10,'font-weight':700},'!'))}group.append(svgElement(isData?'circle':'rect',isData?{cx:x,cy:y,r:10,fill,stroke,'stroke-width':1.6}:{x:x-10,y:y-10,width:20,height:20,rx:0,fill,stroke,'stroke-width':1.6}));if(predictedPauli){group.append(svgElement('circle',{cx:x,cy:y,r:15,class:'predicted-recovery'}));group.append(svgElement('rect',{x:x-7,y:y-24,width:14,height:12,fill:'#8a3ffc'}));group.append(svgElement('text',{x,y:y-15,'text-anchor':'middle',fill:'#fff','font-size':10,'font-weight':700},predictedPauli))}if(fault||displayBit!==undefined)group.append(svgElement('text',{x,y:y+4,'text-anchor':'middle',fill:fault?'#fff':'#161616','font-size':10,'font-weight':700},fault||String(displayBit)));group.onclick=()=>{selected=n.id;showSelection(n,raw[n.id],events.has(n.id),fault);render()};group.onkeydown=e=>{if(e.key==='Enter')group.onclick()};svg.append(group)}if(mode==='replay'){$('canvasTitle').textContent=Number($('round').value)===run.rounds&&$('recoveryView').value==='after'?'Final data · predicted virtual recovery':'Code-coordinate view';$('canvasNote').textContent=Number($('round').value)===run.rounds?'Final-readout comparison · no hardware correction pulses':'Not the routed physical IBM layout';}$('historyCount').textContent=`${run.rounds*geometry.nodes.filter(n=>n.kind!=='data').length} syndrome bits`;if(selected!==null)showSelection(nodes.get(selected),raw[selected],events.has(selected),active[selected])}
function showSelection(node,bit,event,fault){if(!node)return;const details=[`q${node.id} · ${node.kind==='data'?'data qubit':node.kind+' stabilizer ancilla'}`,`Code coordinate (${node.x}, ${node.y})`];if(mode==='replay'){details.push(bit===undefined?'No direct readout at this stage':`Recorded measurement: ${bit}`,event?'Detector event at this boundary':'No fired detector shown at this boundary','Actual Pauli fault: not identifiable');const recovery=shotData.recovery;if(node.kind==='data'&&recovery?.available){const row=recovery.data.find(r=>r.qubit===node.id);if(row)details.push(`Final measured bit: ${row.measured}`,`Predicted representative frame: ${recovery.corrections[node.id]||'I'}`,`Predicted virtual final bit: ${row.predicted_after}`)}}else details.push(`Modeled Pauli frame: ${fault||'I'}`,bit===undefined?'No measurement in this layer':`Modeled readout flip: ${bit}`);$('selection').textContent=details.join('\n');$('selection').style.whiteSpace='pre-line'}
function drawHistory(){if(!shotData)return;const canvas=$('history'),ratio=devicePixelRatio||1,w=canvas.clientWidth,h=128;canvas.width=w*ratio;canvas.height=h*ratio;const c=canvas.getContext('2d');c.scale(ratio,ratio);const ancCount=shotData.geometry.nodes.filter(n=>n.kind!=='data').length,left=30,top=4,cw=(w-left)/ancCount,rh=112/run.rounds;for(let r=0;r<run.rounds;r++){c.fillStyle='#525252';c.font='10px IBM Plex Sans, sans-serif';c.fillText(`R${r+1}`,0,top+r*rh+rh*.65);for(let a=0;a<ancCount;a++){const modelBits=mode==='sandbox'&&trace?trace.frames.flatMap(f=>f.measurements.map(m=>m.flip)):null;const bit=modelBits?modelBits[r*ancCount+a]:shotData.measurements[r*ancCount+a];c.fillStyle=bit?'#0f62fe':'#e0e0e0';c.fillRect(left+a*cw,top+r*rh,Math.max(1,cw-2),Math.max(2,rh-3))}}}
async function setMode(next){stop();mode=next;$('replayMode').classList.toggle('active',next==='replay');$('sandboxMode').classList.toggle('active',next==='sandbox');$('sandboxControls').classList.toggle('hidden',next!=='sandbox');$('round').value=0;$('round').max=run.rounds;$('sandboxNotice').classList.toggle('hidden',next!=='sandbox');if(next==='sandbox')await loadTrace();else{render();drawHistory()}}
async function loadTrace(){try{trace=await api(`/api/trace?run=${encodeURIComponent(run.id)}&qubit=${$('injectQubit').value}&pauli=${$('pauli').value}&step=${$('injectStep').value}`);$('round').max=trace.frames.length-1;$('round').value=Math.min(Number($('round').value),trace.frames.length-1);$('injectStep').max=trace.frames.length-1;render();drawHistory();notify(`Ideal trace: ${trace.fired_detectors.length} detection events; logical response ${trace.logical_flip.join(', ')}`)}catch(e){notify(e.message)}}
// Recovery controls always select final readout, avoiding the appearance of in-round feedback.
function compareFinalRecovery(){stop();if(mode!=='replay')return;$('round').value=run.rounds;render()}
$('recoveryOverlay').onchange=compareFinalRecovery;$('recoveryView').onchange=compareFinalRecovery;$('compareRecovery').onclick=compareFinalRecovery;
$('nextEvent').onclick=()=>{stop();const current=Number($('round').value),max=Number($('round').max);let next=current+1;while(next<=max&&!visibleDetectors(next).length)next++;if(next>max){notify('No later detection events in this shot or model trace.');return}$('round').value=next;render()};$('refresh').onclick=()=>catalog();$('runSelect').onchange=e=>choose(e.target.value);$('shot').onchange=loadShot;$('decoder').onchange=loadShot;$('previous').onclick=()=>{$('shot').value=Math.max(0,Number($('shot').value)-1);loadShot()};$('next').onclick=()=>{$('shot').value=Math.min(run.shots-1,Number($('shot').value)+1);loadShot()};$('round').oninput=render;$('hypothesis').onchange=render;$('replayMode').onclick=()=>setMode('replay');$('sandboxMode').onclick=()=>setMode('sandbox');$('traceButton').onclick=loadTrace;$('play').onclick=()=>{if(playing)return stop();$('play').textContent='Ⅱ';playing=setInterval(()=>{const slider=$('round');if(Number(slider.value)>=Number(slider.max)){stop();return}slider.value=Number(slider.value)+1;render();if($('pauseEvents').checked&&visibleDetectors().length)stop()},900)};
// QEC batches contain fresh simulated truth. Rendering never feeds truth to the matching decoder.
let qecData=null,qecPlaying=null,qecTicket=0,qecSelected=null,qecParams=null;
const qecStages=['Noise injected','Syndrome extracted','Decoder predicts recovery','Correction applied'];
function stopQec(){if(qecPlaying)clearInterval(qecPlaying);qecPlaying=null;$('qecPlay').textContent='Play correction rounds'}
// Workspace selection stops playback and keeps topology, simulated truth, and measured replay separate.
function selectWorkspace(name){stop();stopQec();stopTqecTime();for(const key of ['experiment','qec','tqec','ibm']){const active=key===name;$(key+'Workspace').classList.toggle('hidden',!active);$(key+'Tab').classList.toggle('active',active);$(key+'Tab').setAttribute('aria-selected',String(active))}document.querySelector('.header-links').textContent=name==='tqec'?'Logical spacetime · TQEC':'Distance 7 · Rotated surface code'}
async function openWorkspace(qec){selectWorkspace(qec?'qec':'experiment');if(qec&&!qecData)await loadQec(true);else if(qec)renderQec()}
// Changing a shot reuses the seed/parameters of the displayed batch, not unsubmitted form edits.
async function loadQec(newBatch=false){const ticket=++qecTicket;stopQec();$('qecRun').disabled=true;try{const params=newBatch||!qecParams?{layout:$('qecLayout').value,distance:Number($('qecSize').value),noise:Number($('qecNoise').value)/100,rounds:Number($('qecRounds').value),shots:Number($('qecShots').value),seed:Number($('qecSeed').value)}:qecParams;const shot=newBatch?-1:Math.max(0,Math.min(params.shots-1,Number($('qecShot').value)||0));const query=new URLSearchParams({...params,shot});const data=await api('/api/qec?'+query);if(ticket!==qecTicket)return;qecData=data;qecParams=data.parameters;qecSelected=null;$('qecShot').value=data.shot;$('qecShot').max=data.parameters.shots-1;$('qecStep').max=data.frames.length*4-1;$('qecStep').value=newBatch?Math.max(0,data.frames.findIndex(f=>Object.keys(f.noise).length))*4:0;$('qecProvenance').textContent=data.provenance;renderQec()}catch(e){notify(e.message)}finally{if(ticket===qecTicket)$('qecRun').disabled=false}}
// Noise, current syndrome, prediction, and corrected truth are disclosed in causal order.
// Plaquettes and their support geometry come from the same check matrices used by matching.
function renderQec(){
 if(!qecData)return;
 const step=Number($('qecStep').value),round=Math.floor(step/4),phase=step%4,f=qecData.frames[round],g=qecData.geometry;
 const frame=phase===3?f.after:f.before,truth=$('qecTruth').checked,predictions=$('qecPrediction').checked&&phase>=2,checks=new Map(f.checks.map(c=>[c.qubit,c]));
 const checkCount=g.nodes.filter(n=>n.kind!=='data').length,dataCount=g.nodes.length-checkCount,toric=Boolean(g.period),basisColor={X:'#da1e28',Z:'#0f62fe'};
 $('qecSizeLabel').textContent=toric?'Torus size L':'Distance d';
 $('qecGridBadge').textContent=`SIMULATION · CAUSAL RECOVERY · ${g.name.toUpperCase()}`;
 $('qecGridInfo').textContent=`${g.name} · ${toric?'L':'d'}=${qecData.parameters.distance} · ${dataCount} data qubits · ${checkCount/2} X checks + ${checkCount/2} Z checks · ${g.logical_qubits} logical qubit${g.logical_qubits===1?'':'s'}. `+(toric?'Unwrapped torus: left/right and top/bottom edges are identified. Seam copies with the same qubit ID are one physical qubit, not extra qubits.':'Colored bulk plaquettes and partial boundary plaquettes show the stabilizer supports.');
 if(!$('qecWorkspace').classList.contains('hidden'))document.querySelector('.header-links').textContent=g.name+` · ${toric?'L':'d'}=${qecData.parameters.distance}`;
 $('qecLogicalLabel').textContent=toric?'Residual logical class (X₁,X₂,Z₁,Z₂)':'Residual logical class (X,Z)';
 $('qecStageTitle').textContent=`Round ${round+1} / ${qecData.frames.length} · ${qecStages[phase]}`;
 document.querySelectorAll('[data-qec-phase]').forEach(e=>{const active=Number(e.dataset.qecPhase)===phase;e.classList.toggle('active',active);e.setAttribute('aria-pressed',String(active))});
 const fired=f.checks.reduce((n,c)=>n+c.bit,0),logical=f.logical.some(Boolean);
 $('qecFaultCount').textContent=Object.keys(f.noise).length;$('qecCheckCount').textContent=phase>=1?fired+' / '+checkCount:'Not measured yet';
 $('qecCorrectionCount').textContent=phase>=2?Object.keys(f.correction).length:'Not decoded yet';$('qecRemaining').textContent=phase===3?f.remaining_checks+' / '+checkCount:'Not applied yet';$('qecLogical').textContent=phase===3?f.logical.join(', '):'Scored after recovery';
 const explanations=['Known random data Paulis are added to the previous residual frame. Triangles mark new faults; the decoder does not receive their locations.','Colored plaquettes show X (red) and Z (blue) check supports. Amber outlines and ! marks show ideal check outcomes equal to 1.','Separate X/Z matching uses the current ideal check bits. Purple P badges are predicted recovery, distinct from known red/green/blue Pauli errors.','Recovery has been applied before the next round. Residual stabilizers are harmless, while a logical error may remain with every check satisfied.'];
 $('qecStageExplanation').textContent=explanations[phase]+(toric?' Matching includes both periodic seams; noncontractible loops can affect either of the two logical qubits.':'');
 $('qecBanner').className='qec-banner'+(phase===3?(logical?' failure':' success'):'');
 $('qecBanner').textContent=phase===0?`${Object.keys(f.noise).length} new Pauli faults in this round.`:phase===1?`${fired} ideal check outcomes equal 1.`:phase===2?`${Object.keys(f.correction).length} predicted data-qubit recovery updates, not yet applied.`:logical?'Logical error remains despite satisfied stabilizer checks.':Object.keys(f.after).length?'Recovery restored the logical class; the residual frame is stabilizer-equivalent.':'Recovery leaves no residual Pauli frame.';
 const svg=$('qecPatch');svg.replaceChildren();
 const all=g.nodes.flatMap(n=>[[n.x,n.y]]).concat(g.plaquettes.flatMap(p=>p.vertices)),xs=all.map(p=>p[0]),ys=all.map(p=>p[1]);
 const minX=toric?0:Math.min(...xs),minY=toric?0:Math.min(...ys),dx=toric?g.period:Math.max(...xs)-minX,dy=toric?g.period:Math.max(...ys)-minY;
 const scale=Math.min(480/Math.max(1,dx),330/Math.max(1,dy)),ox=(620-dx*scale)/2,oy=(450-dy*scale)/2;
 // Fit the lattice itself on narrow screens while retaining room for seam labels.
 svg.setAttribute('viewBox',`${ox-38} ${oy-24} ${dx*scale+76} ${dy*scale+64}`);
 const pos=(x,y)=>[ox+(x-minX)*scale,oy+(y-minY)*scale],nodes=new Map(g.nodes.map(n=>[n.id,n]));
 const defs=svgElement('defs',{}),clip=svgElement('clipPath',{id:'qecPlaquetteClip'});clip.append(svgElement('rect',{x:ox-1,y:oy-1,width:dx*scale+2,height:dy*scale+2}));defs.append(clip);svg.append(defs);
 const faces=svgElement('g',toric?{'clip-path':'url(#qecPlaquetteClip)'}:{}),shifts=toric?[-g.period,0,g.period]:[0];
 // Translate and clip seam-crossing plaquettes rather than drawing long false diagonals.
 for(const p of g.plaquettes)for(const sx of shifts)for(const sy of shifts){
  const vertices=p.vertices.map(v=>[v[0]+sx,v[1]+sy]);
  if(toric&&(Math.max(...vertices.map(v=>v[0]))<0||Math.min(...vertices.map(v=>v[0]))>g.period||Math.max(...vertices.map(v=>v[1]))<0||Math.min(...vertices.map(v=>v[1]))>g.period))continue;
  const bit=phase>=1&&(phase===3?0:checks.get(p.qubit)?.bit),selected=qecSelected===p.qubit;
  const polygon=svgElement('polygon',{points:vertices.map(v=>pos(...v).join(',')).join(' '),fill:basisColor[p.basis],'fill-opacity':selected?.27:.14,stroke:bit?'#b28600':selected?'#161616':basisColor[p.basis],'stroke-opacity':bit||selected?1:.45,'stroke-width':bit?3:selected?2:1,class:'qec-plaquette','data-basis':p.basis,role:'button',tabindex:0,'aria-label':`${p.basis} plaquette q${p.qubit}, weight ${p.weight}${bit?', fired check':''}`});
  polygon.append(svgElement('title',{},`${p.basis} stabilizer q${p.qubit}: ${p.support.map(q=>'q'+q).join(', ')}${toric?' (periodic)':''}`));polygon.onclick=()=>{qecSelected=p.qubit;renderQec()};polygon.onkeydown=e=>{if(e.key==='Enter')polygon.onclick()};faces.append(polygon);
 }
 svg.append(faces);
 if($('qecCouplings').checked){const group=svgElement('g',toric?{'clip-path':'url(#qecPlaquetteClip)'}:{});for(const[a,b]of g.links){const p=nodes.get(a),q=nodes.get(b);if(!p||!q)continue;let qx=q.x,qy=q.y;if(toric){if(qx-p.x>g.period/2)qx-=g.period;if(qx-p.x<-g.period/2)qx+=g.period;if(qy-p.y>g.period/2)qy-=g.period;if(qy-p.y<-g.period/2)qy+=g.period}for(const sx of shifts)for(const sy of shifts){const[x1,y1]=pos(p.x+sx,p.y+sy),[x2,y2]=pos(qx+sx,qy+sy);group.append(svgElement('line',{x1,y1,x2,y2,stroke:'#8d8d8d','stroke-width':1,opacity:.4}))}}svg.append(group)}
 if(toric){svg.append(svgElement('rect',{x:ox,y:oy,width:dx*scale,height:dy*scale,fill:'none',stroke:'#525252','stroke-width':1.5,'stroke-dasharray':'5 3'}));svg.append(svgElement('text',{x:310,y:oy+dy*scale+25,'text-anchor':'middle',fill:'#525252','font-size':11},'← opposite edges identified →'));svg.append(svgElement('text',{x:ox-20,y:225,'text-anchor':'middle',fill:'#525252','font-size':11,transform:`rotate(-90 ${ox-20} 225)`},'← opposite edges identified →'))}
 for(const n of g.nodes){const copies=[[n.x,n.y]];if(toric){if(n.x===0)copies.push([g.period,n.y]);if(n.y===0)copies.push([n.x,g.period]);if(n.x===0&&n.y===0)copies.push([g.period,g.period])}for(const [nx,ny]of copies){
  const[x,y]=pos(nx,ny),data=n.kind==='data',pauli=truth?frame[n.id]:null,pred=predictions?f.correction[n.id]:null,bit=!data&&phase>=1?(phase===3?0:checks.get(n.id)?.bit):undefined;
  const group=svgElement('g',{role:'button',tabindex:0,'aria-label':`QEC qubit ${n.id}, ${n.kind}${nx!==n.x||ny!==n.y?', periodic copy':''}`});
  group.append(svgElement(data?'circle':'rect',data?{cx:x,cy:y,r:7.5,fill:pauli?colors[pauli]:'#fff',stroke:qecSelected===n.id?'#161616':'#6f6f6f','stroke-width':qecSelected===n.id?2.5:1}:{x:x-5.5,y:y-5.5,width:11,height:11,fill:bit?'#f1c21b':'#fff',stroke:basisColor[n.kind],'stroke-width':qecSelected===n.id?2.5:1.2}));
  if(pauli||bit!==undefined)group.append(svgElement('text',{x,y:y+3,'text-anchor':'middle',fill:pauli?'#fff':'#161616','font-size':data?9:8,'font-weight':600},pauli||String(bit)));
  if(bit)group.append(svgElement('text',{x:x+7,y:y-7,fill:'#8e6a00','font-size':12,'font-weight':700},'!'));
  if(phase===0&&truth&&f.noise[n.id])group.append(svgElement('path',{d:`M ${x} ${y-18} l -4 6 h 8 z`,fill:colors[f.noise[n.id]]}));
  if(pred)group.append(svgElement('text',{x,y:y-12,'text-anchor':'middle',fill:'#6929c4','font-size':9,'font-weight':600},'P:'+pred));
  group.onclick=()=>{qecSelected=n.id;renderQec()};group.onkeydown=e=>{if(e.key==='Enter')group.onclick()};svg.append(group);
 }}
 if(qecSelected!==null){const n=nodes.get(qecSelected);if(n){const data=n.kind==='data',p=g.plaquettes.find(p=>p.qubit===n.id);$('qecSelection').textContent=`q${n.id} · ${data?'data':n.kind+' plaquette check'}\n`+(data?`New known fault: ${truth?(f.noise[n.id]||'I'):'hidden'}\nFrame before: ${truth?(f.before[n.id]||'I'):'hidden'}\nPredicted recovery: ${phase>=2?(f.correction[n.id]||'I'):'not decoded'}\nResidual frame: ${phase===3?(truth?(f.after[n.id]||'I'):'hidden'):'not applied'}`:`Support: ${p?.support.map(q=>'q'+q).join(', ')}\nIdeal measured check: ${phase>=1?checks.get(n.id)?.bit:'not measured'}\nResidual check after recovery: ${phase===3?'0 (computed)':'not applied'}`)+(toric?'\nPeriodic seam copies share this same qubit ID.':'')}}else $('qecSelection').textContent='Click a colored plaquette or data qubit to inspect it.';
 const body=$('qecTimeline');body.replaceChildren();for(const[i,r]of qecData.frames.entries()){const tr=document.createElement('tr');if(i===round)tr.className='current';for(const value of [i+1,Object.keys(r.noise).length,r.checks.reduce((n,c)=>n+c.bit,0),Object.keys(r.correction).length,r.remaining_checks,r.logical.join(', '),`${qecData.summary.failures_by_round[i]} / ${qecData.parameters.shots}`,`${qecData.summary.uncorrected_failures_by_round[i]} / ${qecData.parameters.shots}`]){const td=document.createElement('td');td.textContent=value;tr.append(td)}tr.onclick=()=>{stopQec();$('qecStep').value=i*4+3;renderQec()};body.append(tr)}
}
// Remember a useful size independently for each topology; selecting a grid runs that model.
const qecGridSizes={rotated:7,unrotated:7,toric:3};let qecLastLayout='rotated';$('qecLayout').onchange=()=>{qecGridSizes[qecLastLayout]=Number($('qecSize').value);qecLastLayout=$('qecLayout').value;$('qecSize').value=qecGridSizes[qecLastLayout];qecSelected=null;loadQec(true)};$('qecSize').onchange=()=>{qecGridSizes[$('qecLayout').value]=Number($('qecSize').value);qecSelected=null;loadQec(true)};$('qecCouplings').onchange=renderQec;
$('qecTab').onclick=()=>openWorkspace(true);$('experimentTab').onclick=()=>openWorkspace(false);$('qecRun').onclick=()=>loadQec(true);$('qecShot').onchange=()=>loadQec();$('qecNextShot').onclick=()=>{if(!qecData)return;$('qecShot').value=(qecData.shot+1)%qecData.parameters.shots;loadQec()};$('qecStep').oninput=()=>{stopQec();renderQec()};$('qecTruth').onchange=renderQec;$('qecPrediction').onchange=renderQec;for(const e of document.querySelectorAll('[data-qec-phase]'))e.onclick=()=>{stopQec();$('qecStep').value=Math.floor(Number($('qecStep').value)/4)*4+Number(e.dataset.qecPhase);renderQec()};function advanceQec(delta){stopQec();$('qecStep').value=Math.max(0,Math.min(Number($('qecStep').max),Number($('qecStep').value)+delta));renderQec()}$('qecPrevious').onclick=()=>advanceQec(-1);$('qecNext').onclick=()=>advanceQec(1);$('qecPlay').onclick=()=>{if(qecPlaying)return stopQec();if(Number($('qecStep').value)>=Number($('qecStep').max))$('qecStep').value=0;$('qecPlay').textContent='Pause correction rounds';qecPlaying=setInterval(()=>{if(Number($('qecStep').value)>=Number($('qecStep').max)){stopQec();return}$('qecStep').value=Number($('qecStep').value)+1;renderQec()},1100)};window.addEventListener('resize',()=>{if(qecData&&!$('qecWorkspace').classList.contains('hidden'))renderQec()});
// TQEC supplies the geometry and native renderer; the host supplies controls and provenance only.
let tqecData=null,tqecTicket=0,tqecRequest=0;
async function loadTqec(){stopTqecTime();tqecSim=null;tqecJob=null;tqecPendingJob=null;$('tqecOverlayStatus').textContent='Compile this model to display its sampled faults and predicted recovery.';$('tqecCircuitPanel').classList.add('hidden');$('tqecFaultPanel').classList.add('hidden');$('tqecSimResult').classList.add('hidden');const ticket=++tqecTicket;$('tqecStatus').textContent='Loading and validating TQEC model…';try{const data=await api('/api/tqec?model='+encodeURIComponent($('tqecModel').value));if(ticket!==tqecTicket)return;tqecData=data;$('tqecVersion').textContent='TQEC '+data.version;$('tqecModelTitle').textContent=data.name;$('tqecValidation').textContent=data.validated?'Passed · TQEC':'Not validated';$('tqecBlocks').textContent=data.cubes.filter(c=>!c.port).length;$('tqecPorts').textContent=data.cubes.filter(c=>c.port).length;$('tqecPipes').textContent=data.pipes.length;$('tqecSurfaces').textContent=data.correlation_surfaces;$('tqecProvenance').textContent=data.provenance;$('tqecSurface').replaceChildren();for(let i=-1;i<data.correlation_surfaces;i++){const option=document.createElement('option');option.value=i;option.textContent=i<0?'None · block geometry':`Logical correlation surface ${i+1}`;$('tqecSurface').append(option)}const inventory=$('tqecInventory');inventory.replaceChildren();for(const cube of data.cubes){const tr=document.createElement('tr');tr.tabIndex=0;for(const value of [cube.id,cube.kind,cube.position.join(', '),cube.label||'—']){const td=document.createElement('td');td.textContent=value;tr.append(td)}const select=()=>{inventory.querySelectorAll('tr').forEach(row=>row.classList.toggle('active',row===tr));const neighbors=data.pipes.filter(p=>p.u===cube.id||p.v===cube.id).map(p=>`#${p.u===cube.id?p.v:p.u} (${p.kind})`);$('tqecDetails').textContent=`Block #${cube.id} · ${cube.kind}
Coordinate: (${cube.position.join(', ')})
${cube.port?'Logical port: '+cube.label:'Boundary bases along X/Y/Z: '+cube.kind}
Connected to: ${neighbors.join(', ')||'none'}`};tr.onclick=select;tr.onkeydown=e=>{if(e.key==='Enter')select()};inventory.append(tr)}$('tqecDetails').textContent='Select an inventory row to inspect its library coordinates.';updateTqecScene()}catch(e){$('tqecStatus').textContent='TQEC could not load: '+e.message;notify(e.message)}}
function updateTqecScene(){if(!tqecData)return;$('tqecStatus').textContent='Loading native 3D scene…';const params=new URLSearchParams({model:tqecData.model,surface:$('tqecSurface').value,cutaway:$('tqecCutaway').checked?'1':'0',view:++tqecRequest});if(tqecSim&&tqecJob)params.set('job',tqecJob);$('tqecFrame').src='/api/tqec/view?'+params}
$('tqecTab').onclick=async()=>{selectWorkspace('tqec');if(!tqecData)await loadTqec();if($('tqecRunMode').value==='active'&&!tqecSim&&!tqecPendingJob)await startTqecSimulation()};$('tqecModel').onchange=loadTqec;$('tqecSurface').onchange=updateTqecScene;$('tqecCutaway').onchange=updateTqecScene;$('tqecReset').onclick=updateTqecScene;window.addEventListener('message',e=>{if(e.origin!==location.origin||e.source!==$('tqecFrame').contentWindow)return;if(e.data?.type==='tqec-ready'){$('tqecStatus').textContent='3D ready · drag to orbit';sendTqecSimulation(true)}if(e.data?.type==='tqec-overlay')$('tqecOverlayStatus').textContent=e.data.active?`Round ${e.data.round} · ${e.data.stage}: ${e.data.faults} visible nontrivial frame terms · ${e.data.detectors} fired checks · ${e.data.corrections} recovery updates.`:`Visible at tick ${e.data.tick}: ${e.data.faults} sampled Pauli/readout entries · ${e.data.detectors} detector events · ${e.data.corrections} predicted graph edges.`;if(e.data?.type==='tqec-error')$('tqecStatus').textContent='3D viewer error: '+e.data.message});
// Long TQEC compilation runs off the HTTP thread; polling reports progress without blocking the UI.
let tqecSim=null,tqecJob=null,tqecPendingJob=null,tqecPoll=null,tqecTime=null,tqecFaultSelected=-1;
function stopTqecTime(){if(tqecTime)clearInterval(tqecTime);tqecTime=null;$('tqecSimPlay').textContent=tqecSim?.mode==='active'?'Play correction rounds':'Play circuit time'}
function sendTqecSimulation(full=false){if(!tqecSim)return;if(tqecSim.mode==='active')return sendActive3D(full);const tick=Number($('tqecTick').value);$('tqecTickLabel').textContent=`Tick ${tick} / ${tqecSim.num_ticks}`;const message={type:'tqec-simulation',selected:tqecFaultSelected,config:{phase:Number($('tqecPhase').value),tick,truth:$('tqecTruth').checked,prediction:$('tqecPrediction').checked,opacity:Number($('tqecOpacity').value)/100}};if(full)message.payload={faults:tqecSim.faults,nodes:tqecSim.nodes,detected:tqecSim.detected,corrections:tqecSim.corrections,num_ticks:tqecSim.num_ticks};$('tqecFrame').contentWindow.postMessage(message,location.origin)}
async function startTqecSimulation(){stopTqecTime();$('tqecRun').disabled=true;$('tqecRunMode').disabled=true;$('tqecModel').disabled=true;$('tqecSimProgress').textContent='Starting compilation…';try{const response=await api('/api/tqec/run',{model:$('tqecModel').value,k:Number($('tqecScale').value),noise:Number($('tqecNoise').value)/100,shots:Number($('tqecShots').value),seed:Number($('tqecSeed').value),mode:$('tqecRunMode').value,rounds:Number($('tqecRoundCount').value)});tqecPendingJob=response.id;pollTqecSimulation(-1,tqecPendingJob)}catch(e){$('tqecRun').disabled=false;$('tqecRunMode').disabled=false;$('tqecModel').disabled=$('tqecRunMode').value==='active';$('tqecSimProgress').textContent=e.message}}
async function pollTqecSimulation(shot=-1,jobId=tqecPendingJob||tqecJob){if(tqecPoll)clearTimeout(tqecPoll);try{const response=await api('/api/tqec/job?id='+encodeURIComponent(jobId)+'&shot='+shot);$('tqecSimProgress').textContent=response.progress;if(response.state==='running'){tqecPoll=setTimeout(()=>pollTqecSimulation(shot,jobId),1200);return}$('tqecRun').disabled=false;$('tqecRunMode').disabled=false;$('tqecModel').disabled=$('tqecRunMode').value==='active';if(response.state==='failed')throw Error(response.error);tqecJob=jobId;tqecPendingJob=null;showTqecSimulation(response.result)}catch(e){$('tqecRun').disabled=false;$('tqecRunMode').disabled=false;$('tqecModel').disabled=$('tqecRunMode').value==='active';tqecPendingJob=null;$('tqecSimProgress').textContent='Simulation failed: '+e.message;notify(e.message)}}
function showTqecSimulation(result){if(result.mode==='active')return showActive3D(result);$('tqecCircuitPanel').querySelector('h2').textContent='TQEC-generated physical circuit';$('tqecCircuitPanel').querySelector('p.qec-note').textContent='The diagram shows the first eight TICK layers without stochastic noise annotations; complete noisy Stim source follows.';$('tqecFaultPanel').querySelector('h2').textContent='Sampled physical faults · known simulation truth';$('tqecFaultPanel').querySelector('p').textContent='Click a fault to focus its projected 3D location. Entries are sampled noise instructions, not decoder inference.';['Tick','Physical qubit','Fault','Noise instruction'].forEach((name,i)=>$('tqecFaultPanel').querySelectorAll('thead th')[i].textContent=name);$('tqecActiveControls').classList.add('hidden');$('tqecActiveTimeline').classList.add('hidden');$('tqecPhase').disabled=false;const newModel=!tqecSim||tqecSim.parameters.model!==result.parameters.model||tqecSim.parameters.k!==result.parameters.k;tqecSim=result;tqecFaultSelected=-1;$('tqecShot').value=result.shot;$('tqecShot').max=result.summary.shots-1;$('tqecTick').max=result.num_ticks;$('tqecTick').value=result.num_ticks;$('tqecCircuitPanel').classList.remove('hidden');$('tqecFaultPanel').classList.remove('hidden');$('tqecCircuitText').value=result.circuit;$('tqecCircuitSvg').innerHTML=result.circuit_svg;$('tqecCircuitInfo').textContent=`TQEC-compiled ${result.parameters.model} · Z-closed ports · scale k=${result.parameters.k} (nominal d=${2*result.parameters.k+1}) · ${result.resources.qubits} participating qubits · ${result.resources.measurements} measurements · ${result.resources.detectors} detectors · ${result.num_ticks} ticks. Uniform circuit noise p=${100*result.parameters.noise}%.`;$('tqecSimResult').classList.remove('hidden');$('tqecSimResult').classList.toggle('failure',result.after.some(Boolean));$('tqecSimResult').textContent=`Shot ${result.shot}: ${result.faults.length} sampled fault entries; ${result.detected.length} fired detectors. Logical flips before: [${result.before.join(', ')}]. Decoder predicts: [${result.prediction.join(', ')}]. After virtual frame: [${result.after.join(', ')}] · ${result.after.some(Boolean)?'logical failure':'logical match'}. Batch: ${result.summary.before_failures}/${result.summary.shots} uncorrected failures → ${result.summary.after_failures}/${result.summary.shots} decoded failures. Graph syndrome remaining: ${result.remaining_graph_syndrome} (satisfied by matching construction, not proof of logical success).`;$('tqecSimulationProvenance').textContent=result.provenance;const rows=$('tqecFaultRows');rows.replaceChildren();for(const [i,event]of result.faults.entries()){const tr=document.createElement('tr');for(const value of [event.tick,'q'+event.qubit,event.pauli,event.source]){const td=document.createElement('td');td.textContent=value;tr.append(td)}tr.onclick=()=>{stopTqecTime();tqecFaultSelected=i;rows.querySelectorAll('tr').forEach(r=>r.classList.toggle('active',r===tr));$('tqecTick').value=event.tick;$('tqecPhase').value=1;sendTqecSimulation()};rows.append(tr)}if(newModel){const inventory=$('tqecInventory');inventory.replaceChildren();for(const cube of result.model.cubes){const tr=document.createElement('tr');for(const value of [cube.id,cube.kind,cube.position.join(', '),cube.label||'—']){const td=document.createElement('td');td.textContent=value;tr.append(td)}tr.onclick=()=>{$('tqecDetails').textContent=`Compiled block #${cube.id} · ${cube.kind}\nCoordinate (${cube.position.join(', ')})\nZ-closed simulation boundary: ${cube.label||'internal block'}`};inventory.append(tr)}$('tqecProvenance').textContent=result.provenance;$('tqecBlocks').textContent=result.model.cubes.filter(c=>!c.port).length;$('tqecPorts').textContent=0;$('tqecPipes').textContent=result.model.pipes.length;$('tqecSurfaces').textContent=result.model.correlation_surfaces;$('tqecValidation').textContent='Passed · Z-closed simulation';$('tqecSurface').replaceChildren();for(let i=-1;i<result.model.correlation_surfaces;i++){const option=document.createElement('option');option.value=i;option.textContent=i<0?'None · compiled geometry':`Logical correlation surface ${i+1}`;$('tqecSurface').append(option)}}$('tqecSimProgress').textContent='Simulation complete. Faults and predicted recovery can now be shown on the 3D objects.';updateTqecScene()}
$('tqecRun').onclick=startTqecSimulation;$('tqecShot').onchange=()=>{if(tqecSim)pollTqecSimulation(Math.max(0,Math.min(tqecSim.summary.shots-1,Number($('tqecShot').value)||0)))};$('tqecNextShot').onclick=()=>{if(tqecSim)pollTqecSimulation((tqecSim.shot+1)%tqecSim.summary.shots)};for(const id of ['tqecPhase','tqecTruth','tqecPrediction'])$(id).onchange=()=>sendTqecSimulation();$('tqecOpacity').oninput=()=>sendTqecSimulation();$('tqecTick').oninput=()=>{stopTqecTime();sendTqecSimulation()};$('tqecSimPlay').onclick=()=>{if(!tqecSim)return;if(tqecTime)return stopTqecTime();if(tqecSim.mode!=='active'||Number($('tqecTick').value)>=tqecSim.num_ticks)$('tqecTick').value=0;$('tqecSimPlay').textContent=tqecSim.mode==='active'?'Pause correction rounds':'Pause circuit time';sendTqecSimulation();tqecTime=setInterval(()=>{if(Number($('tqecTick').value)>=tqecSim.num_ticks)return stopTqecTime();$('tqecTick').value=Number($('tqecTick').value)+1;sendTqecSimulation()},tqecSim.mode==='active'?850:200)};

let tqecFocus=null;
function active3DFrame(){return tqecSim.active_frames[Math.max(0,Math.min(tqecSim.active_frames.length-1,Number($('tqecTick').value)||0))]}
function sendActive3D(full=false){const index=Number($('tqecTick').value),frame=active3DFrame();$('tqecTickLabel').textContent=`Round ${frame.round} / ${tqecSim.parameters.rounds} · layer ${index+1} / ${tqecSim.active_frames.length}`;$('tqecActiveTitle').textContent=frame.label;const message={type:'tqec-simulation',config:{tick:index,truth:$('tqecTruth').checked,prediction:$('tqecPrediction').checked,opacity:Number($('tqecOpacity').value)/100,focusQubit:tqecFocus}};if(full)message.payload={active_frames:tqecSim.active_frames,geometry:tqecSim.geometry,num_ticks:tqecSim.num_ticks};$('tqecFrame').contentWindow.postMessage(message,location.origin);renderActive3DState(frame)}
// State inspection separates known truth, the currently available decoder action and applied recovery.
function renderActive3DState(frame){const r=tqecSim.round_history[frame.round-1],after=frame.stage==='after',predicted=['before','after'].includes(frame.stage),fired=frame.checks.reduce((n,c)=>n+c.bit,0),logical=after&&frame.logical.some(Boolean);$('tqecSimResult').classList.toggle('failure',Boolean(logical));$('tqecSimResult').textContent=`Shot ${tqecSim.shot} · round ${frame.round}: ${frame.label}. Current known Pauli-frame support: ${Object.keys(frame.active).length} qubits. ${frame.checks.length?(after?'Residual-frame check violations: '+fired+' (computed, not a second readout).':'Measured ideal check bits equal 1: '+fired+'.'):'Check readout not yet available.'} ${predicted?Object.keys(frame.correction).length+' predicted recovery updates'+(after?' applied.':' not yet applied.'):'Recovery not decoded yet.'} ${after?'Residual logical class (X,Z): ['+frame.logical.join(', ')+'] · '+(logical?'logical failure despite satisfied checks.':Object.keys(frame.active).length?'stabilizer-equivalent residual frame.':'no residual Pauli frame.'):'Known truth is displayed for explanation; the decoder only receives this round’s check bits.'} Batch final round: ${tqecSim.summary.before_failures}/${tqecSim.summary.shots} no-recovery observable flips versus ${tqecSim.summary.after_failures}/${tqecSim.summary.shots} QEC logical failures.`;const heads=$('tqecFaultPanel').querySelectorAll('thead th');const names=['Qubit · current frame','Before recovery','Predicted recovery','After recovery'];heads.forEach((h,i)=>h.textContent=names[i]);const body=$('tqecFaultRows');body.replaceChildren();const affected=new Set([...Object.keys(frame.active),...Object.keys(r.before),...Object.keys(r.correction),...Object.keys(r.after)]);for(const node of tqecSim.geometry.nodes){if(!affected.has(String(node.id)))continue;const tr=document.createElement('tr');if(tqecFocus===node.id)tr.className='active';const truth=$('tqecTruth').checked;for(const value of ['q'+node.id+' · '+(truth?(frame.active[node.id]||'I'):'hidden'),truth?(r.before[node.id]||'I'):'hidden',predicted?(r.correction[node.id]||'I'):'not decoded',after?(truth?(r.after[node.id]||'I'):'hidden'):'not applied']){const td=document.createElement('td');td.textContent=value;tr.append(td)}tr.onclick=()=>{tqecFocus=node.id;sendActive3D()};body.append(tr)}if(!body.children.length){const tr=document.createElement('tr'),td=document.createElement('td');td.colSpan=4;td.textContent='No nontrivial Pauli frame or recovery in this round.';tr.append(td);body.append(tr)}document.querySelectorAll('#tqecActiveRows tr').forEach((tr,i)=>tr.classList.toggle('active',i===frame.round-1))}
function showActive3D(result){$('tqecCircuitPanel').querySelector('h2').textContent='Selected causal memory trajectory · circuit';$('tqecCircuitPanel').querySelector('p.qec-note').textContent='The excerpt begins after encoded-state preparation. The complete selected-shot circuit below contains explicit sampled faults and recovery gates chosen from the current round’s checks.';stopTqecTime();tqecSim=result;tqecFaultSelected=-1;tqecFocus=null;$('tqecShot').value=result.shot;$('tqecShot').max=result.summary.shots-1;$('tqecTick').max=result.num_ticks;const first=result.active_frames.findIndex(f=>f.stage==='noise'&&Object.keys(f.noise).length);$('tqecTick').value=Math.max(0,first);$('tqecActiveControls').classList.remove('hidden');$('tqecActiveTimeline').classList.remove('hidden');$('tqecPhase').disabled=true;$('tqecCircuitPanel').classList.remove('hidden');$('tqecFaultPanel').classList.remove('hidden');$('tqecFaultPanel').querySelector('h2').textContent='Current frame and before/after recovery';$('tqecFaultPanel').querySelector('p').textContent='I means no Pauli error component. Current letters are simulated truth; P labels on the 3D patch are predicted recovery operations. Click a row to highlight that qubit.';$('tqecCircuitText').value=result.circuit;$('tqecCircuitSvg').innerHTML=result.circuit_svg;$('tqecCircuitInfo').textContent=`Selected adaptive memory trajectory · ${result.resources.qubits} patch qubits · ${result.parameters.rounds} correction rounds · d=${2*result.parameters.k+1} canonical surface code · p=${100*result.parameters.noise}% total data depolarization per round · ideal checks and recovery. Explicit sampled faults and shot-specific recovery gates are inserted in this circuit. The excerpt begins after encoded-state preparation.`;$('tqecSimResult').classList.remove('hidden');$('tqecSimulationProvenance').textContent=result.provenance;$('tqecProvenance').textContent=result.provenance;$('tqecSimProgress').textContent='Causal round-by-round 3D memory ready. Use Next layer to see propagation, then Before / After recovery.';$('tqecSimPlay').textContent='Play correction rounds';const body=$('tqecActiveRows');body.replaceChildren();for(const r of result.round_history){const tr=document.createElement('tr');for(const value of [r.round,Object.keys(r.before).length,r.checks.reduce((n,c)=>n+c.bit,0),Object.keys(r.correction).length,Object.keys(r.after).length,r.logical.join(', ')]){const td=document.createElement('td');td.textContent=value;tr.append(td)}tr.onclick=()=>jumpActive3D('after',r.round);body.append(tr)}updateTqecScene()}
function jumpActive3D(stage,round=active3DFrame().round){if(tqecSim?.mode!=='active')return;stopTqecTime();const index=tqecSim.active_frames.findIndex(f=>f.round===round&&f.stage===stage);if(index>=0){$('tqecTick').value=index;sendActive3D()}}
function stepActive3D(delta){if(tqecSim?.mode!=='active')return;stopTqecTime();$('tqecTick').value=Math.max(0,Math.min(tqecSim.num_ticks,Number($('tqecTick').value)+delta));sendActive3D()}
async function syncTqecRunMode(reload=true){const active=$('tqecRunMode').value==='active';stopTqecTime();$('tqecModel').disabled=active;$('tqecRoundCount').disabled=!active;$('tqecOfflinePhaseLabel').classList.toggle('hidden',active);$('tqecOfflineNote').classList.toggle('hidden',active);$('tqecActiveControls').classList.toggle('hidden',!active);$('tqecNoiseLabel').textContent=active?'Data noise per round p (%)':'Circuit noise p (%)';$('tqecRun').textContent=active?'Run 3D correction rounds':'Compile & simulate';$('tqecModeNote').textContent=active?'Causal memory laboratory: canonical surface-code extraction gates inside a TQEC logical volume. Between-round data faults propagate through gates; current checks drive recovery, applied before the next round. Checks and recovery are ideal. Displayed state is a Pauli error frame.':'TQEC-compiled circuit-level noise. Decoder paths use the complete shot and change the virtual logical frame; this mode does not apply in-round recovery gates.';if(active)$('tqecModel').value='memory';if(reload)await loadTqec()}
$('tqecBefore').onclick=()=>jumpActive3D('before');$('tqecAfter').onclick=()=>jumpActive3D('after');$('tqecPrevLayer').onclick=()=>stepActive3D(-1);$('tqecNextLayer').onclick=()=>stepActive3D(1);$('tqecNextRound').onclick=()=>{if(tqecSim?.mode==='active')jumpActive3D('noise',Math.min(tqecSim.parameters.rounds,active3DFrame().round+1))};$('tqecRunMode').onchange=()=>syncTqecRunMode();syncTqecRunMode(false);
// A blank name restores the default; a cancelled prompt leaves the record unchanged.
$('renameRun').onclick=async()=>{if(!run)return;const id=run.id;const name=prompt('Experiment name (leave blank to restore the default)',run.name);if(name===null)return;try{const data=await api('/api/rename',{run:id,name});runs=runs.map(r=>r.id===id?data.run:r);if(run?.id===id)run=data.run;renderLibrary();if(run)$('runSelect').value=run.id;if(comparisonOpen)void updateComparison();notify('Experiment name saved')}catch(e){notify(e.message)}};
$('pull').onclick=async()=>{const id=run.id;$('pull').disabled=true;$('pull').textContent='Pulling…';try{const data=await api('/api/pull',{run:id});await catalog(id);notify(data.status)}catch(e){notify(e.message)}finally{$('pull').disabled=run?.source!=='hardware';$('pull').textContent='↓ Pull hardware data'}};
$('edit').onclick=async()=>{try{$('circuitText').value=(await api('/api/circuit?run='+encodeURIComponent(run.id))).circuit;$('modal').classList.remove('hidden')}catch(e){notify(e.message)}};$('closeModal').onclick=()=>$('modal').classList.add('hidden');$('preview').onclick=async()=>{try{const data=await api('/api/preview',{circuit:$('circuitText').value});runs.push(data.run);renderLibrary();$('modal').classList.add('hidden');await choose(data.run.id);notify('Edited circuit previewed locally; no files or hardware jobs changed.')}catch(e){notify(e.message)}};window.addEventListener('resize',()=>{drawHistory();render()});catalog();
</script></body></html>'''


# Add the offline hardware explorer to the existing local workspace.
D3_MAPPING_HTML = D5_HTML + D3_MAPPING_HTML
IBM_HTML = IBM_HTML.replace('<nav class="ibm-controls" aria-label="IBM evidence sections">', '<nav class="ibm-controls" aria-label="IBM evidence sections"><a href="#ibmD5Observed">Observed d5 shots</a>', 1)
IBM_HTML = IBM_HTML.replace('<nav class="ibm-controls" aria-label="IBM evidence sections">', '<nav class="ibm-controls" aria-label="IBM evidence sections"><a href="#ibmD3Mapping">Theoretical d3 mapping</a>', 1)
IBM_HTML = IBM_HTML.replace('<section class="panel ibm-card"><h2>Watch roles', D3_MAPPING_HTML + '<section class="panel ibm-card"><h2>Watch roles', 1)
IBM_HTML = IBM_HTML.replace('<section class="panel ibm-card"><h2>Watch roles', NOISE_HTML + '<section class="panel ibm-card" id="ibmLesson"><h2>Watch roles', 1)
VIEWER_HTML = VIEWER_HTML.replace('<main id="tqecWorkspace"', IBM_HTML + '<main id="tqecWorkspace"', 1)
VIEWER_HTML = VIEWER_HTML.replace('</body>', IBM_SCRIPT + NOISE_SCRIPT + D3_MAPPING_SCRIPT + D5_SCRIPT + '</body>', 1)

if __name__ == '__main__':
    main()

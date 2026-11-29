"""Crumble/Stim -> Qiskit -> measurements -> detectors -> decoder -> benchmarks."""
import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import time

import numpy as np
import pymatching
import stim


def generated_memory(code='surface', distance=7, rounds=7, noise=0.01, basis='z'):
    """Build a repetition or rotated surface-code memory circuit with explicit noise locations."""
    if code not in {'surface', 'repetition'} or basis not in {'x', 'z'}:
        raise ValueError('Unknown code or basis')
    if distance < 3 or rounds < 1 or not 0 <= noise < 1:
        raise ValueError('Use distance >= 3, rounds >= 1, and 0 <= noise < 1')
    if code == 'surface' and distance % 2 == 0:
        raise ValueError('Use an odd distance for the rotated surface code')
    if code == 'repetition' and basis != 'z':
        raise ValueError('The repetition example supports only Z-basis memory')
    task = f'surface_code:rotated_memory_{basis}' if code == 'surface' else 'repetition_code:memory'
    return stim.Circuit.generated(task, distance=distance, rounds=rounds,
        after_clifford_depolarization=noise, before_round_data_depolarization=noise,
        before_measure_flip_probability=noise, after_reset_flip_probability=noise)


def qubit_mapping(circuit):
    # Stim lattice coordinates can use sparse integer labels; allocate only those labels.
    """Map sparse Stim labels to contiguous Qiskit wires without changing measurement order."""
    ids = sorted({t.value for op in circuit.without_noise().flattened()
                  for t in op.targets_copy() if t.is_qubit_target})
    return {q: index for index, q in enumerate(ids)}


def reused_surface_memory(rounds=9, noise=0.01, basis='z', *, reuse_seed=None,
                          cx_order=(0, 1, 2, 3)):
    """Serialize five weight-two boundary checks on neighboring check ancillas.

    Stim coordinates identify checks in DETECTOR annotations, even when the
    measurement that feeds a check comes from a shared ancilla wire.
    """
    source = generated_memory(distance=9, rounds=rounds, noise=noise, basis=basis)
    if tuple(cx_order) != (0, 1, 2, 3):
        if sorted(cx_order) != [0, 1, 2, 3]:
            raise ValueError('cx_order must permute the four extraction layers')
        operations = list(source.flattened())
        reordered = stim.Circuit()
        cursor = 0
        while cursor < len(operations):
            if operations[cursor].name != 'CX':
                reordered.append(operations[cursor])
                cursor += 1
                continue
            layers = []
            for _ in range(4):
                if operations[cursor].name != 'CX':
                    raise ValueError('Expected four extraction layers')
                layer = [operations[cursor]]
                cursor += 1
                while operations[cursor].name in {'DEPOLARIZE2', 'TICK'}:
                    layer.append(operations[cursor])
                    cursor += 1
                layers.append(layer)
            for index in cx_order:
                for op in layers[index]:
                    reordered.append(op)
        # A layer permutation can change the measured checks. Reject schedules
        # that introduce nondeterministic detectors before assigning shared wires.
        reordered.detector_error_model(decompose_errors=True)
        source = reordered
    # Each boundary check uses a subset of its host's data neighbors. Sharing
    # therefore adds no edges to the abstract data-to-ancilla interaction graph.
    shared = {2: 21, 6: 25, 38: 40, 175: 156, 187: 168}
    if reuse_seed is not None:
        # Eligible boundary checks have a unique bulk host that already
        # touches both data qubits. Draw without replacement once per circuit.
        checks = next(op.targets_copy() for op in source.flattened() if op.name == 'MR')
        support = {target.value: set() for target in checks}
        for op in source.flattened():
            if op.name == 'MR':
                break
            if op.name == 'CX':
                wires = [target.value for target in op.targets_copy()]
                for a, b in zip(wires[::2], wires[1::2], strict=True):
                    check, data = (a, b) if a in support else (b, a)
                    support[check].add(data)
        eligible = {check: next(host for host, neighbors in support.items() if data < neighbors)
                    for check, data in support.items() if len(data) == 2}
        selected = np.random.default_rng(reuse_seed).choice(sorted(eligible), size=5, replace=False)
        shared = {int(check): eligible[check] for check in selected}
    result = stim.Circuit()
    measurement_indices = []
    measurement_count = 0
    deferred = []
    def append_measurement(name, original_targets, physical_targets, args):
        """Track the new absolute record index for each original measurement."""
        nonlocal measurement_count
        result.append(name, physical_targets, args)
        for old_index, new_index in zip(original_targets, range(
                measurement_count, measurement_count + len(physical_targets)), strict=True):
            measurement_indices[old_index] = new_index
        measurement_count += len(physical_targets)

    for op in source.flattened():
        name, args, targets = op.name, op.gate_args_copy(), op.targets_copy()
        if name in {'DETECTOR', 'OBSERVABLE_INCLUDE'}:
            remapped = [stim.target_rec(measurement_indices[len(measurement_indices) + t.value]
                                        - measurement_count) for t in targets]
            result.append(name, remapped, args)
            continue
        if name == 'TICK':
            result.append(name)
            continue
        qubits = [t.value for t in targets]
        if name in {'M', 'MX', 'MR'}:
            first_index = len(measurement_indices)
            measurement_indices.extend([-1] * len(qubits))
            records = dict(zip(qubits, range(first_index, len(measurement_indices)), strict=True))
            main = [q for q in qubits if q not in shared]
            append_measurement(name, [records[q] for q in main], main, args)
            if name == 'MR':
                # The primary MR resets each host before its second check.
                # Give that reset its own fault location. The source's normal
                # post-MR reset faults are emitted after the second MR.
                if noise:
                    result.append('X_ERROR', list(shared.values()), noise)
                for operation, wires, parameters in deferred:
                    if operation in {'H', 'CX'}:
                        result.append('TICK')
                    result.append(operation, wires, parameters)
                result.append('TICK')
                secondary = [q for q in qubits if q in shared]
                append_measurement(name, [records[q] for q in secondary],
                                   [shared[q] for q in secondary], args)
                deferred.clear()
            continue
        if name in {'CX', 'DEPOLARIZE2'}:
            width = 2
        else:
            width = 1
        main, second = [], []
        for index in range(0, len(qubits), width):
            group = qubits[index:index+width]
            if any(q in shared for q in group):
                second.extend(shared.get(q, q) for q in group)
            else:
                main.extend(group)
        if main:
            result.append(name, main, args)
        # Drop retired wires from initial preparation and coordinate metadata.
        # A pre-MR flip belongs to the second check; an initial/post-MR flip
        # already exists for each host and must not be duplicated.
        if second and (name in {'H', 'CX', 'DEPOLARIZE1', 'DEPOLARIZE2'}
                       or (name == 'X_ERROR' and deferred)):
            deferred.append((name, second, args))
    if deferred or measurement_count != source.num_measurements:
        raise ValueError('Incomplete reused-ancilla extraction schedule')
    return result


def with_noise_probability(circuit, probability):
    """Replace generated scalar noise priors, preserving the ideal gate sequence."""
    if not 0 <= probability < 1:
        raise ValueError('Noise probability must be in [0, 1)')
    result = stim.Circuit()
    scalar_noise = {'X_ERROR', 'Y_ERROR', 'Z_ERROR', 'DEPOLARIZE1', 'DEPOLARIZE2'}
    for op in circuit.flattened():
        args = [probability] if op.name in scalar_noise else op.gate_args_copy()
        result.append(op.name, op.targets_copy(), args)
    if result.without_noise() != circuit.without_noise().flattened():
        raise ValueError('Noise change unexpectedly altered the ideal circuit')
    return result


def load(path):
    """Read a circuit and reject missing observables, missing detectors, or invalid detector parities."""
    circuit = stim.Circuit.from_file(str(path))
    if not circuit.num_detectors or not circuit.num_observables:
        raise ValueError('Circuit must contain DETECTOR and OBSERVABLE_INCLUDE annotations.')
    circuit.detector_error_model(decompose_errors=True)
    return circuit


def to_qiskit(circuit):
    """Preserve every measurement in its own classical bit, in Stim record order.

    Noise belongs to the decoder model and is removed for hardware execution.
    Unsupported gates fail closed; this is deliberately not a general converter.
    """
    from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
    mapping = qubit_mapping(circuit)
    qc = QuantumCircuit(QuantumRegister(len(mapping), 'q'),
                        ClassicalRegister(circuit.num_measurements, 'meas'))
    qc.metadata = {'stim_to_qiskit_qubits': mapping}
    measurement = 0
    # These annotations define classical analysis and geometry, not hardware gates.
    annotations = {'QUBIT_COORDS', 'SHIFT_COORDS', 'DETECTOR', 'OBSERVABLE_INCLUDE'}
    single = {'H': 'h', 'X': 'x', 'Y': 'y', 'Z': 'z', 'S': 's', 'S_DAG': 'sdg'}
    pairs = {'CX': 'cx', 'CY': 'cy', 'CZ': 'cz', 'SWAP': 'swap'}
    for op in circuit.without_noise().flattened():
        name, targets = op.name, op.targets_copy()
        if name in annotations:
            continue
        # Preserve circuit layer boundaries; a barrier is not a duration estimate.
        if name == 'TICK':
            qc.barrier()
            continue
        if any(not t.is_qubit_target or t.is_inverted_result_target for t in targets):
            raise ValueError(f'Unsupported target (feedback, Pauli product, or inversion): {op}')
        qs = [mapping[t.value] for t in targets]
        if name in single:
            for q in qs:
                getattr(qc, single[name])(q)
        elif name in pairs:
            for a, b in zip(qs[::2], qs[1::2]):
                getattr(qc, pairs[name])(a, b)
        # Reset to zero, then rotate into the requested preparation basis.
        elif name in {'R', 'RX', 'RY'}:
            for q in qs:
                qc.reset(q)
                if name == 'RX':
                    qc.h(q)
                elif name == 'RY':
                    qc.h(q)
                    qc.s(q)
        # Rotate X/Y readout into Z; allocate a fresh bit for every measurement.
        elif name in {'M', 'MX', 'MY', 'MR', 'MRX', 'MRY'}:
            axis = name[-1] if name[-1] in 'XY' else 'Z'
            for q in qs:
                if axis == 'Y':
                    qc.sdg(q)
                if axis != 'Z':
                    qc.h(q)
                qc.measure(q, measurement)
                measurement += 1
                if name.startswith('MR'):
                    qc.reset(q)
                # Restore the measured eigenstate, or prepare +X/+Y after reset.
                if axis != 'Z':
                    qc.h(q)
                if axis == 'Y':
                    qc.s(q)
        else:
            raise ValueError(f'Unsupported Stim instruction: {op}')
    if measurement != circuit.num_measurements:
        raise ValueError('Measurement count mismatch')
    return qc


def measurement_array(bitstrings, width):
    # Qiskit prints highest classical bit first; Stim uses chronological order.
    """Convert per-shot Qiskit bitstrings into chronological Stim measurement columns."""
    rows = list(bitstrings)
    if not rows or any(len(s) != width or set(s) - {'0', '1'} for s in rows):
        raise ValueError('Invalid per-shot measurement strings')
    return np.array([[int(b) for b in s[::-1]] for s in rows], dtype=np.bool_)


def benchmark(circuit, measurements, decoder='pymatching'):
    """Score logical predictions on fixed shot records; report CPU timing and binomial uncertainty."""
    if decoder not in {'pymatching', 'pymatching-correlated', 'none'}:
        raise ValueError('Unknown decoder')
    if measurements.ndim != 2 or measurements.shape[1] != circuit.num_measurements:
        raise ValueError('Measurement shape does not match Stim circuit')
    # Detection events are decoder inputs; observable flips are held-out scoring labels.
    dets, obs = circuit.compile_m2d_converter().convert(
        measurements=measurements, separate_observables=True)
    start = time.perf_counter()
    # Correlated matching must be enabled at both graph construction and decoding.
    correlated = decoder == 'pymatching-correlated'
    matching = pymatching.Matching.from_detector_error_model(
        circuit.detector_error_model(decompose_errors=True),
        enable_correlations=correlated) if decoder != 'none' else None
    if matching is not None:
        matching.ensure_num_fault_ids(circuit.num_observables)
    build_seconds = time.perf_counter() - start
    start = time.perf_counter()
    prediction = matching.decode_batch(dets, enable_correlations=correlated) if matching is not None else np.zeros_like(obs)
    elapsed = time.perf_counter() - start
    failures = int(np.count_nonzero(np.any(prediction != obs, axis=1)))
    n = len(obs)
    rate = failures / n
    # A zero observed failure rate still has a nonzero Wilson upper bound.
    z = 1.959963984540054
    center = (rate + z*z/(2*n))/(1+z*z/n)
    half = z*math.sqrt(rate*(1-rate)/n + z*z/(4*n*n))/(1+z*z/n)
    return {
        'decoder': decoder, 'shots': n, 'failures': failures,
        'logical_error_per_shot': rate, 'wilson_95_interval': [center-half, center+half],
        'raw_observable_error_per_shot': float(np.mean(np.any(obs, axis=1))),
        'detector_event_fraction': float(dets.mean()),
        'decoder_build_seconds': build_seconds, 'decode_seconds': elapsed,
        'decode_shots_per_second': n / elapsed if elapsed else None,
        'num_qubits': len(qubit_mapping(circuit)), 'stim_index_span': circuit.num_qubits,
        'num_detectors': circuit.num_detectors,
        'num_measurements': circuit.num_measurements,
    }


def write_json(path, obj):
    """Write a readable JSON snapshot, including provider metadata that may contain custom objects."""
    Path(path).write_text(json.dumps(obj, indent=2, default=str) + '\n', encoding='utf-8')


def versions():
    """Record package versions so hardware and simulation results can be reproduced."""
    return {p: importlib.metadata.version(p) for p in
            ['stim', 'pymatching', 'numpy', 'qiskit', 'qiskit-aer', 'qiskit-ibm-runtime']}


def service(instance, *, prefer_saved=False):
    """Connect using the chosen instance and local credentials without writing tokens to artifacts."""
    import os
    from qiskit_ibm_runtime import QiskitRuntimeService
    if prefer_saved:
        # Select the saved account by name so Qiskit cannot resolve a stale shell token instead.
        saved = QiskitRuntimeService.saved_accounts(default=True, channel='ibm_quantum_platform')
        if saved:
            name = next(iter(saved))
            return QiskitRuntimeService(name=name, instance=instance)
    # Require an explicit Open Plan instance; never silently pick a paid instance.
    token = os.environ.get('QISKIT_IBM_TOKEN')
    return QiskitRuntimeService(channel='ibm_quantum_platform', instance=instance,
                               **({'token': token} if token else {}))


def main():
    """Dispatch circuit generation, local simulation, preparation, submission, or result collection."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    gen = sub.add_parser('example')
    gen.add_argument('--out', default='surface-d7-z.stim')
    gen.add_argument('--code', choices=['surface', 'repetition'], default='surface')
    gen.add_argument('--basis', choices=['x', 'z'], default='z')
    gen.add_argument('--distance', type=int, default=7)
    gen.add_argument('--rounds', type=int, default=7)
    gen.add_argument('--noise', type=float, default=0.01)
    gen.add_argument('--reuse-ancillas', action='store_true',
                     help='Use the 156-wire distance-9 rotated surface-code schedule')
    gen.add_argument('--reuse-seed', type=int, help='Choose five boundary checks reproducibly')
    gen.add_argument('--cx-order', type=int, nargs=4, choices=range(4),
                     help='Permute the four extraction layers for the reused-ancilla circuit')
    for name in ['local', 'prepare', 'submit']:
        p = sub.add_parser(name)
        p.add_argument('circuit')
        p.add_argument('--out', required=True)
        if name != 'prepare':
            p.add_argument('--shots', type=int, default=256 if name == 'submit' else 10000)
        if name == 'local':
            p.add_argument('--engine', choices=['stim', 'aer'], default='stim')
            p.add_argument('--seed', type=int, default=42)
            p.add_argument('--decoder', choices=['pymatching', 'pymatching-correlated', 'none'], default='pymatching')
        if name == 'submit':
            p.add_argument('--instance', required=True, help='Your free Open Plan instance CRN')
            p.add_argument('--backend', required=True)
    collect = sub.add_parser('collect')
    collect.add_argument('run_dir')
    collect.add_argument('--decoder', choices=['pymatching', 'pymatching-correlated', 'none'], default='pymatching')
    args = parser.parse_args()
    if args.command == 'example':
        try:
            if args.reuse_ancillas:
                if args.code != 'surface' or args.distance != 9:
                    raise ValueError('--reuse-ancillas requires surface code at distance 9')
                c = reused_surface_memory(args.rounds, args.noise, args.basis,
                                          reuse_seed=args.reuse_seed,
                                          cx_order=args.cx_order or (0, 1, 2, 3))
            else:
                if args.reuse_seed is not None or args.cx_order is not None:
                    raise ValueError('--reuse-seed and --cx-order require --reuse-ancillas')
                c = generated_memory(args.code, args.distance, args.rounds, args.noise, args.basis)
        except ValueError as exc:
            parser.error(str(exc))
        c.to_file(args.out)
        return
    # Retrieve an existing job; this branch never submits extra hardware executions.
    if args.command == 'collect':
        out = Path(args.run_dir)
        manifest = json.loads((out/'manifest.json').read_text())
        c = load(out/'circuit.stim')
        if hashlib.sha256(str(c).encode()).hexdigest() != manifest['circuit_sha256']:
            raise ValueError('Circuit changed since submission')
        job = service(manifest['instance']).job(manifest['job_id'])
        result = job.result()[0]
        m = measurement_array(result.data.meas.get_bitstrings(), c.num_measurements)
        np.save(out/'measurements.npy', m)
        report = benchmark(c, m, args.decoder)
        report.update(source='ibm', job_id=manifest['job_id'], metadata=result.metadata,
                      versions=versions())
        write_json(out/f'benchmark-{args.decoder}.json', report)
        print(json.dumps(report, indent=2, default=str))
        return
    if getattr(args, 'shots', 1) <= 0:
        parser.error('shots must be positive')
    c = load(args.circuit)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    c.to_file(str(out/'circuit.stim'))
    manifest = {'circuit_sha256': hashlib.sha256(str(c).encode()).hexdigest(),
                'versions': versions(), 'command': vars(args)}
    # Stim samples the specified noise; Aer checks the ideal translated circuit.
    if args.command == 'local':
        if args.engine == 'stim':
            m = c.compile_sampler(seed=args.seed).sample(args.shots)
        else:
            from qiskit import transpile
            from qiskit_aer import AerSimulator
            sim = AerSimulator(method='stabilizer')
            qc = transpile(to_qiskit(c), sim, seed_transpiler=args.seed)
            result = sim.run(qc, shots=args.shots, memory=True,
                             seed_simulator=args.seed).result()
            m = measurement_array(result.get_memory(), c.num_measurements)
        np.save(out/'measurements.npy', m)
        report = benchmark(c, m, args.decoder)
        report.update(source=args.engine, noise='Stim model' if args.engine == 'stim' else 'ideal',
                      seed=args.seed, versions=versions())
        write_json(out/'benchmark.json', report)
        write_json(out/'manifest.json', manifest)
        print(json.dumps(report, indent=2))
        return
    qc = to_qiskit(c)
    manifest['stim_to_qiskit_qubits'] = qc.metadata['stim_to_qiskit_qubits']
    from qiskit import qpy
    with (out/'circuit.qpy').open('wb') as f:
        qpy.dump(qc, f)
    (out/'circuit.txt').write_text(str(qc.draw(output='text')), encoding='utf-8')
    # Only this branch sends a new QPU workload and consumes account capacity.
    if args.command == 'submit':
        from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
        from qiskit_ibm_runtime import SamplerV2
        svc = service(args.instance)
        backend = svc.backend(args.backend)
        isa = generate_preset_pass_manager(backend=backend, optimization_level=1,
                                          seed_transpiler=42).run(qc)
        with (out/'isa.qpy').open('wb') as f:
            qpy.dump(isa, f)
        manifest.update(instance=args.instance, backend=backend.name,
                        isa_depth=isa.depth(), isa_operations=dict(isa.count_ops()),
                        layout=str(isa.layout))
        write_json(out/'manifest.json', manifest)
        job = SamplerV2(mode=backend).run([isa], shots=args.shots)
        manifest['job_id'] = job.job_id()
        print('Submitted job:', job.job_id())
    write_json(out/'manifest.json', manifest)


if __name__ == '__main__':
    main()

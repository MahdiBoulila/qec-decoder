"""Calibration-aware memory baselines, extraction tests, and routing provenance."""
import argparse
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
from qiskit import QuantumCircuit, qpy, transpile
from qiskit.converters import dag_to_circuit
from qiskit.transpiler import AnalysisPass, CouplingMap, PassManager
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'output'
sys.path.insert(0, str(ROOT / 'qec-pipeline' if (ROOT / 'qec-pipeline').is_dir() else ROOT))
from pipeline import generated_memory, reused_surface_memory, to_qiskit, qubit_mapping
from d9_fault_audit import audit
from pipeline import benchmark, measurement_array

PROFILE_PATH = Path(os.environ.get('QEC_CALIBRATION_PROFILE', OUT / 'ibm_marrakesh-calibration.json'))
PROFILE = json.loads(PROFILE_PATH.read_text())
COUPLING = CouplingMap(PROFILE['coupling_edges'])
BASIS = ['cz', 'sx', 'x', 'rz', 'reset', 'measure']


def save(path, value):
    """Persist each completed condition so a long study can resume."""
    path.write_text(json.dumps(value, indent=2, default=lambda item: int(item)))


def calibration_layout(source, initial, *, avoid_bad):
    """Minimize calibrated path cost and readout cost by seeded placement swaps."""
    graph = nx.Graph()
    graph.add_nodes_from(range(156))
    errors = {tuple(item['qubits']): item['error'] for item in PROFILE['instructions']['cz']}
    sx = {item['qubits'][0]: item['error'] for item in PROFILE['instructions']['sx']}
    bad = {q['index'] for q in PROFILE['qubits']
           if not q['t1_s'] or not q['t2_s'] or q['readout_error'] > .08 or sx[q['index']] > .01}
    for a, b in PROFILE['coupling_edges']:
        error = errors[(a, b)]
        if avoid_bad and (a in bad or b in bad or error > .04):
            continue
        graph.add_edge(a, b, weight=.003-math.log(max(1e-6, 1-error)))
    if avoid_bad:
        allowed = sorted(max(nx.connected_components(graph), key=len))
        graph = graph.subgraph(allowed).copy()
    else:
        allowed = list(range(156))
    qc = to_qiskit(source)
    n = qc.num_qubits
    if len(allowed) < n:
        raise ValueError('Too few connected calibrated sites')
    readouts = np.zeros(n)
    interactions = Counter()
    for item in qc.data:
        wires = [qc.find_bit(q).index for q in item.qubits]
        if item.operation.name == 'cx':
            interactions[tuple(sorted(wires))] += 1
        if item.operation.name == 'measure':
            readouts[wires[0]] += 1
    pairs = np.array(list(interactions))
    weights = np.array(list(interactions.values()))
    distances = np.full((156, 156), 1e6)
    for a, row in nx.all_pairs_dijkstra_path_length(graph, weight='weight'):
        for b, value in row.items():
            distances[a, b] = value
    node_cost = np.array([-math.log(max(1e-6, 1-q['readout_error'])) for q in PROFILE['qubits']])
    placement = list(initial)
    free = [q for q in allowed if q not in placement]
    for index, q in enumerate(placement):
        if q not in allowed:
            placement[index] = free.pop(0)
    placement = np.array(placement + [q for q in allowed if q not in placement], dtype=int)

    def cost(candidate):
        return float(np.dot(weights, distances[candidate[pairs[:, 0]], candidate[pairs[:, 1]]])
                     + np.dot(readouts, node_cost[candidate[:n]]))

    rng = np.random.default_rng(20261122)
    score = cost(placement)
    best, best_score = placement.copy(), score
    for iteration in range(24000):
        a = int(rng.integers(n))
        b = int(rng.integers(len(placement)))
        candidate = placement.copy()
        candidate[a], candidate[b] = candidate[b], candidate[a]
        proposed = cost(candidate)
        temperature = .08 * (1-iteration/24000)**2 + .00001
        if proposed < score or rng.random() < math.exp(min(0, (score-proposed)/temperature)):
            placement, score = candidate, proposed
            if score < best_score:
                best, best_score = placement.copy(), score
    route_map = CouplingMap([list(edge) for edge in graph.edges] +
                            [list(reversed(edge)) for edge in graph.edges])
    return best[:n].tolist(), route_map, dict(cost=best_score, excluded_sites=sorted(set(range(156))-set(allowed)),
                                             calibration_date=PROFILE['calibrated_at'])


def compile_memory(source, layout, coupling):
    """Compile exactly to native Cliffords on the chosen physical subgraph."""
    isa = transpile(to_qiskit(source), coupling_map=coupling, basis_gates=BASIS,
                    initial_layout=layout, optimization_level=2, seed_transpiler=42)
    for item in isa.data:
        if item.operation.name == 'cz':
            a, b = [isa.find_bit(q).index for q in item.qubits]
            assert COUPLING.distance(a, b) == 1
    return isa


def prepare_controls(distance, template, layout):
    """Prepare physical initialization/readout controls on the chosen data sites."""
    data = sorted({t.value for op in template if op.name == 'M' for t in op.targets_copy()})
    mapping = qubit_mapping(template)
    physical_data = [layout[mapping[q]] for q in data]
    for control_basis in 'xz':
        control = QuantumCircuit(156, len(data))
        control.reset(physical_data)
        if control_basis == 'x':
            control.h(physical_data)
        # Keep preparation and readout rotations as distinct operations.
        control.barrier(physical_data)
        if control_basis == 'x':
            control.h(physical_data)
        control.measure(physical_data, range(len(data)))
        control = transpile(control, basis_gates=BASIS, optimization_level=1)
        with (OUT / f'clean-memory-d{distance}-{control_basis}-spam-control.qpy').open('wb') as handle:
            qpy.dump(control, handle)
    return physical_data


def baselines():
    """Prepare matched one-, two-, three-, five-, and seven-round X/Z circuits."""
    path = OUT / 'ibm-clean-memory-baselines.json'
    document = json.loads(path.read_text()) if path.exists() else {'status': 'prepared_locally', 'cases': []}
    document['calibration_profile'] = str(PROFILE_PATH.relative_to(ROOT))
    document['calibration_date'] = PROFILE['calibrated_at']
    for distance in (3, 5):
        template = generated_memory(distance=distance, rounds=7, basis='z', noise=.005)
        default = transpile(to_qiskit(template), coupling_map=COUPLING, basis_gates=BASIS,
                            optimization_level=2, seed_transpiler=42)
        initial = default.layout.initial_index_layout(filter_ancillas=True)
        layout, restricted, calibration = calibration_layout(template, initial, avoid_bad=True)
        # Calibration filtering can create long routes. Compare actual compiled
        # gate counts against free SABRE placements on the same clean subgraph.
        proposals = [(layout, 42, compile_memory(template, layout, restricted))]
        for trial_seed in (0, 1, 2, 3, 5, 7, 13, 19, 23, 42):
            trial = transpile(to_qiskit(template), coupling_map=restricted, basis_gates=BASIS,
                              optimization_level=2, seed_transpiler=trial_seed)
            trial_layout = trial.layout.initial_index_layout(filter_ancillas=True)
            proposals.append((trial_layout, trial_seed, trial))
        layout, routing_seed, selected = min(proposals, key=lambda entry:
                                            (entry[2].count_ops().get('cz', 0), entry[2].depth()))
        calibration['annealed_candidate_cost'] = calibration.pop('cost')
        calibration['routing_seed'] = routing_seed
        calibration['placement_trials_cz'] = [entry[2].count_ops().get('cz', 0) for entry in proposals]
        document[f'd{distance}_layout'] = dict(initial_layout=layout, **calibration)
        print('baseline layout', distance, calibration, flush=True)
        document[f'd{distance}_layout']['physical_data_for_controls'] = prepare_controls(distance, template, layout)
        for basis in 'xz':
            for rounds in (1, 2, 3, 5, 7):
                key = f'd{distance}-{basis}-r{rounds}'
                if any(row['id'] == key and row.get('placement_layout') == layout
                       and row.get('calibration_date') == PROFILE['calibrated_at']
                       for row in document['cases']):
                    continue
                source = generated_memory(distance=distance, rounds=rounds, basis=basis, noise=.005)
                isa = transpile(to_qiskit(source), coupling_map=restricted, basis_gates=BASIS,
                                initial_layout=layout, optimization_level=2, seed_transpiler=routing_seed)
                report = audit(key, basis, source, isa, detailed=False)
                report.update(id=key, distance=distance, rounds=rounds, source_circuit=str(source),
                              placement_search=True,
                              placement_layout=layout,
                              calibration_date=PROFILE['calibrated_at'],
                              source_distance=len(source.shortest_graphlike_error()),
                              source_cx=to_qiskit(source).count_ops().get('cx', 0))
                artifact = OUT / f'clean-memory-{key}.qpy'
                with artifact.open('wb') as handle:
                    qpy.dump(isa, handle)
                report['isa_file'] = artifact.name
                document['cases'] = [row for row in document['cases'] if row['id'] != key]
                document['cases'].append(report)
                save(path, document)


def candidates():
    """Test new shared-ancilla choices and nonstandard extraction layer orders."""
    path = OUT / 'd9-calibration-extraction-results.json'
    document = json.loads(path.read_text()) if path.exists() else {'cases': []}
    plans = [(14, (0, 1, 2, 3)), (15, (3, 2, 1, 0)), (16, (0, 2, 1, 3))]
    with (OUT / 'surface-d9-reuse-z-marrakesh-ranked.qpy').open('rb') as handle:
        previous = qpy.load(handle)[0].layout.initial_index_layout(filter_ancillas=True)
    for seed, order in plans:
        for basis in 'xz':
            key = f'reuse{seed}-{basis}-order'+''.join(map(str, order))
            if any(row['id'] == key for row in document['cases']):
                continue
            try:
                source = reused_surface_memory(reuse_seed=seed, basis=basis, cx_order=order)
                source.detector_error_model(decompose_errors=True)
            except ValueError as error:
                document['cases'].append(dict(id=key, rejected=str(error)[:250]))
                save(path, document)
                print(key, 'rejected invalid extraction', flush=True)
                continue
            layout, coupling, calibration = calibration_layout(source, previous, avoid_bad=False)
            isa = compile_memory(source, layout, coupling)
            report = audit(key, basis, source, isa, detailed=False)
            report.update(id=key, reuse_seed=seed, cx_order=order,
                          source_distance=len(source.shortest_graphlike_error()),
                          initial_layout=layout, calibration=calibration)
            with (OUT / f'd9-calibrated-{key}.qpy').open('wb') as handle:
                qpy.dump(isa, handle)
            document['cases'].append(report)
            save(path, document)


class CaptureRouting(AnalysisPass):
    """Snapshot SWAPs before native synthesis obscures their state permutations."""
    def run(self, dag):
        self.circuit = dag_to_circuit(dag)


def provenance():
    """Translate routed gates separately to keep each native pulse attributable."""
    document = []
    for basis in 'xz':
        source = reused_surface_memory(reuse_seed=2, basis=basis)
        with (OUT / f'surface-d9-reuse-{basis}-marrakesh-ranked.qpy').open('rb') as handle:
            layout = qpy.load(handle)[0].layout.initial_index_layout(filter_ancillas=True)
        snapshot = CaptureRouting()
        manager = generate_preset_pass_manager(coupling_map=COUPLING, basis_gates=BASIS,
                                              initial_layout=layout, optimization_level=2,
                                              seed_transpiler=42)
        manager.post_routing = PassManager([snapshot])
        manager.run(to_qiskit(source))
        routed = snapshot.circuit
        native = routed.copy_empty_like()
        identities = sorted(qubit_mapping(source))
        owner = {physical: identities[virtual] for virtual, physical in enumerate(layout)}
        data = {t.value for op in source if op.name in ('M', 'MX') for t in op.targets_copy()}
        cache, contexts, swaps = {}, [], []
        for index, item in enumerate(routed.data):
            name = item.operation.name
            wires = [routed.find_bit(q).index for q in item.qubits]
            context = dict(routed_index=index, gate=name, physical_qubits=wires,
                           source_states=[owner.get(q) for q in wires],
                           source_roles=['data' if owner.get(q) in data else 'ancilla' for q in wires])
            if name in ('measure', 'reset', 'barrier'):
                native.append(item.operation, wires, [routed.find_bit(c).index for c in item.clbits])
                contexts.append(context)
            else:
                key = (name, tuple(float(value) for value in item.operation.params))
                if key not in cache:
                    local = QuantumCircuit(len(wires))
                    local.append(item.operation, list(range(len(wires))))
                    cache[key] = transpile(local, basis_gates=['cz', 'sx', 'x', 'rz'], optimization_level=0)
                for gate in cache[key].data:
                    local_wires = [cache[key].find_bit(q).index for q in gate.qubits]
                    native.append(gate.operation, [wires[q] for q in local_wires])
                    contexts.append(context)
            if name == 'swap':
                swaps.append(context)
                a, b = wires
                owner[a], owner[b] = owner[b], owner[a]
        assert len(native.data) == len(contexts)
        report = audit('instrumented', basis, source, native, detailed=True)
        for fault in report['faults']:
            fault['routing_context'] = contexts[fault['native']['isa_index']]
        report['swap_count'] = len(swaps)
        report['data_data_swaps'] = sum(row['source_roles'] == ['data', 'data'] for row in swaps)
        report['state_movements'] = swaps
        document.append(report)
        with (OUT / f'd9-instrumented-{basis}.qpy').open('wb') as handle:
            qpy.dump(native, handle)
        save(OUT / 'd9-routing-provenance.json', document)
        print('provenance', basis, [(row['routing_context']['gate'], row['routing_context']['source_roles'])
                                    for row in report['faults']], flush=True)


def shuttle():
    """Test routing every check by moving its ancilla and restoring the placement."""
    graph = nx.Graph()
    for item in PROFILE['instructions']['cz']:
        a, b = item['qubits']
        graph.add_edge(a, b, weight=.003-math.log(max(1e-6, 1-item['error'])))
    reports = []
    for basis in 'xz':
        source = reused_surface_memory(reuse_seed=2, basis=basis)
        qc = to_qiskit(source)
        with (OUT / f'surface-d9-reuse-{basis}-marrakesh-ranked.qpy').open('rb') as handle:
            layout = qpy.load(handle)[0].layout.initial_index_layout(filter_ancillas=True)
        wire_map = qubit_mapping(source)
        ancillas = {wire_map[t.value] for op in source if op.name == 'MR' for t in op.targets_copy()}
        native = QuantumCircuit(156, source.num_measurements)
        cache, contexts = {}, []

        def emit(name, physical, params, context):
            """Expand each gate separately to retain its routing role."""
            key = (name, tuple(float(value) for value in params))
            if key not in cache:
                local = QuantumCircuit(len(physical))
                getattr(local, name)(*params, *range(len(physical)))
                cache[key] = transpile(local, basis_gates=['cz', 'sx', 'x', 'rz'], optimization_level=0)
            for gate in cache[key].data:
                wires = [physical[cache[key].find_bit(q).index] for q in gate.qubits]
                native.append(gate.operation, wires)
                contexts.append(context)

        swap_count = 0
        for index, item in enumerate(qc.data):
            name = item.operation.name
            virtual = [qc.find_bit(q).index for q in item.qubits]
            physical = [layout[q] for q in virtual]
            context = dict(source_index=index, gate=name, source_wires=virtual)
            if name in ('measure', 'reset', 'barrier'):
                native.append(item.operation, physical, [qc.find_bit(c).index for c in item.clbits])
                contexts.append(context)
            elif name == 'cx':
                ancilla = 0 if virtual[0] in ancillas else 1
                path = nx.shortest_path(graph, physical[ancilla], physical[1-ancilla], weight='weight')
                swaps = list(zip(path[:-2], path[1:-1]))
                # The transported state is always the extraction ancilla, so
                # these SWAPs never exchange two data states with each other.
                for a, b in swaps:
                    emit('swap', [a, b], [], dict(**context, role='ancilla_transport'))
                interaction = [path[-2], path[-1]] if ancilla == 0 else [path[-1], path[-2]]
                emit('cx', interaction, [], dict(**context, role='check_interaction'))
                for a, b in reversed(swaps):
                    emit('swap', [a, b], [], dict(**context, role='ancilla_return'))
                swap_count += 2*len(swaps)
            else:
                emit(name, physical, item.operation.params, context)
        report = audit('ancilla-shuttle', basis, source, native, detailed=False)
        for fault in report['faults']:
            fault['routing_context'] = contexts[fault['native']['isa_index']]
        report.update(swap_count=swap_count, data_data_swaps=0)
        reports.append(report)
        with (OUT / f'd9-ancilla-shuttle-{basis}.qpy').open('wb') as handle:
            qpy.dump(native, handle)
        save(OUT / 'd9-ancilla-shuttle-results.json', reports)


def hardware():
    """Submit one bounded Open Plan pilot, or retrieve that same job on later calls."""
    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
    from hardware_trial import encode_measurements
    import stim

    service = QiskitRuntimeService()
    instances = [instance for instance in service.instances() if instance['plan'] == 'open']
    if not instances:
        raise ValueError('An Open Plan instance is required')
    service = QiskitRuntimeService(instance=instances[0]['crn'])
    backend = service.backend('ibm_marrakesh')
    path = OUT / 'ibm-clean-memory-hardware.json'
    if not path.exists():
        usage = service.usage()
        if usage['usage_remaining_seconds'] < 30:
            raise ValueError('The pilot requires at least 30 available QPU seconds')
        prepared = json.loads((OUT / 'ibm-clean-memory-baselines.json').read_text())
        if len(prepared['cases']) != 20 or any(
                row.get('calibration_date') != prepared['calibration_date']
                or row.get('ideal_aer_shots_verified') != 16 for row in prepared['cases']):
            raise ValueError('All 20 current-calibration circuits require ideal Aer validation')
        cases = [dict(id=row['id'], kind='memory', isa_file=row['isa_file'],
                      source_circuit=row['source_circuit'], distance=row['distance'],
                      basis=row['basis'], rounds=row['rounds']) for row in prepared['cases']]
        for distance in (3, 5):
            for basis in 'xz':
                cases.append(dict(id=f'd{distance}-{basis}-spam-control', kind='control',
                                  isa_file=f'clean-memory-d{distance}-{basis}-spam-control.qpy',
                                  distance=distance, basis=basis))
        order = np.random.default_rng(20261122).permutation(len(cases))
        cases = [cases[i] for i in order]
        circuits = []
        properties = backend.properties(refresh=True)
        for case in cases:
            with (OUT / case['isa_file']).open('rb') as handle:
                circuit = qpy.load(handle)[0]
            for item in circuit.data:
                name = item.operation.name
                wires = tuple(circuit.find_bit(q).index for q in item.qubits)
                if name != 'barrier':
                    if not backend.target.instruction_supported(operation_name=name, qargs=wires):
                        raise ValueError(f'Unsupported {name} on {wires}')
                if name == 'measure' and properties.readout_error(wires[0]) > .08:
                    raise ValueError('Readout calibration changed; replan before submission')
                if name == 'sx' and properties.gate_error('sx', wires[0]) > .01:
                    raise ValueError('Single-qubit calibration changed; replan before submission')
                if name == 'cz' and properties.gate_error('cz', wires) > .04:
                    raise ValueError('Two-qubit calibration changed; replan before submission')
            circuits.append(circuit)
        options = dict(max_execution_time=30, execution={'init_qubits': True},
                       twirling={'enable_gates': False, 'enable_measure': False},
                       environment={'job_tags': ['qec-clean-memory-20261122']})
        document = dict(status='submission_started', shots_per_case=1000, cases=cases,
                        backend=backend.name, sampler_options=options,
                        calibration_date=str(properties.last_update_date))
        save(path, document)
        job = SamplerV2(mode=backend, options=options).run([(circuit, None, 1000) for circuit in circuits])
        document.update(status='submitted', job_id=job.job_id())
        save(path, document)
        print('Submitted clean memory pilot', job.job_id(), '24,000 shots, maximum 30 QPU seconds', flush=True)
        return
    document = json.loads(path.read_text())
    if 'job_id' not in document:
        raise ValueError('Submission outcome uncertain; find the tagged job before any retry')
    job = service.job(document['job_id'])
    status = str(job.status())
    print('Pilot', job.job_id(), status, flush=True)
    if status not in ('DONE', 'JobStatus.DONE'):
        return
    results = job.result()
    for case, publication in zip(document['cases'], results, strict=True):
        register = next(iter(publication.data.keys()))
        bitstrings = getattr(publication.data, register).get_bitstrings()
        width = len(bitstrings[0])
        bits = measurement_array(bitstrings, width)
        assert len(bits) == 1000
        case['measurements'] = encode_measurements(bits)
        if case['kind'] == 'memory':
            source = stim.Circuit(case['source_circuit'])
            case['decoded'] = benchmark(source, bits)
            case['raw'] = benchmark(source, bits, 'none')
            print(case['id'], 'decoded', case['decoded']['failures'], 'raw', case['raw']['failures'], flush=True)
        else:
            case['per_qubit_wrong_fraction'] = bits.mean(axis=0).tolist()
            case['mean_wrong_fraction'] = float(bits.mean())
    metrics = job.metrics()
    document.update(status='DONE', metrics={key:metrics[key] for key in ('usage', 'timestamps') if key in metrics})
    save(path, document)


def validate():
    """Independently validate the current baseline pack in ideal Qiskit Aer."""
    from qiskit_aer import AerSimulator
    import stim

    path = OUT / 'ibm-clean-memory-baselines.json'
    document = json.loads(path.read_text())
    simulator = AerSimulator(method='stabilizer')
    calibration = {name: {tuple(row['qubits']): row for row in rows}
                   for name, rows in PROFILE['instructions'].items()}
    for case in document['cases']:
        assert case['calibration_date'] == PROFILE['calibrated_at']
        with (OUT / case['isa_file']).open('rb') as handle:
            isa = qpy.load(handle)[0]
        source = stim.Circuit(case['source_circuit'])
        result = simulator.run(transpile(isa, simulator, optimization_level=0),
                               shots=16, memory=True, seed_simulator=42).result()
        bits = measurement_array(result.get_memory(), source.num_measurements)
        detectors, logical = source.compile_m2d_converter().convert(
            measurements=bits, separate_observables=True)
        assert not detectors.any() and not logical.any()
        clocks = np.zeros(isa.num_qubits)
        for item in isa.data:
            wires = tuple(isa.find_bit(q).index for q in item.qubits)
            start = max(clocks[q] for q in wires)
            if item.operation.name == 'barrier':
                duration = 0.
            else:
                options = calibration[item.operation.name]
                duration = (options.get(wires) or options[tuple(reversed(wires))])['duration_s']
            for q in wires:
                clocks[q] = start + duration
        case.update(ideal_aer_shots_verified=16, estimated_asap_duration_s=float(max(clocks)))
    for distance in (3, 5):
        for basis in 'xz':
            with (OUT / f'clean-memory-d{distance}-{basis}-spam-control.qpy').open('rb') as handle:
                circuit = qpy.load(handle)[0]
            counts = simulator.run(transpile(circuit, simulator, optimization_level=0),
                                   shots=16).result().get_counts()
            assert counts == {'0'*(distance*distance): 16}
    save(path, document)
    print('Verified 20 memory circuits and four controls in Aer', flush=True)


def report():
    """Fit duration series from completed IBM shots and draw their uncertainties."""
    from scipy.optimize import minimize_scalar, brentq
    from scipy.special import xlogy
    from scipy.stats import chi2
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    path = OUT / 'ibm-clean-memory-hardware.json'
    document = json.loads(path.read_text())
    if document['status'] != 'DONE':
        raise ValueError('The existing hardware job must finish before fitting')

    def fit(rounds, failures, shots):
        """Profile the SPAM amplitude under a binomial parity-decay model."""
        def nll(probability):
            probability = np.clip(probability, 1e-12, 1-1e-12)
            return float(-np.sum(xlogy(failures, probability)+xlogy(shots-failures, 1-probability)))

        def profile(rate):
            decay = (1-2*rate)**rounds
            result = minimize_scalar(lambda amplitude: nll((1-amplitude*decay)/2),
                                     bounds=(0, 1), method='bounded')
            return min((result.fun, result.x), (nll((1-decay)/2), 1.), (nll(.5), 0.))

        grid = np.linspace(0, .5, 81)
        index = int(np.argmin([profile(rate)[0] for rate in grid]))
        result = minimize_scalar(lambda rate: profile(rate)[0],
                                 bounds=(grid[max(0, index-1)], grid[min(80, index+1)]),
                                 method='bounded')
        best, rate = min((result.fun, result.x), (profile(0)[0], 0.), (profile(.5)[0], .5))
        amplitude = profile(rate)[1]
        def endpoint(boundary):
            def difference(candidate):
                return 2*(profile(candidate)[0]-best)-chi2.ppf(.95, 1)
            return boundary if difference(boundary) <= 0 else brentq(difference, min(rate, boundary), max(rate, boundary))
        low, high = endpoint(0.), endpoint(.5)
        deviance = max(0., 2*(best-nll(failures/shots)))
        # Flag model failures and boundary estimates before presenting an LER.
        gof_p = float(chi2.sf(deviance, len(rounds)-2))
        boundary_amplitude = bool(amplitude > .999 or amplitude < .001)
        return dict(rate=rate, amplitude=amplitude, nominal_95_interval=[low, high],
                    deviance=deviance, approximate_gof_p=gof_p,
                    boundary_amplitude=boundary_amplitude,
                    interpretation=('poor_fit_do_not_interpret_as_stationary_LER' if gof_p < .05
                                    else 'boundary_fit_SPAM_not_resolved' if boundary_amplitude
                                    else 'model_conditional_estimate'),
                    model='P(r)=(1-A*(1-2e)**r)/2; durations include round one')

    fits = []
    figure, axes = plt.subplots(2, 2, figsize=(10.5, 7), sharex=True, sharey=True, layout='constrained')
    for (distance, basis), axis in zip(((3, 'x'), (3, 'z'), (5, 'x'), (5, 'z')), axes.flat):
        cases = sorted([case for case in document['cases'] if case['kind'] == 'memory'
                        and case['distance'] == distance and case['basis'] == basis], key=lambda case:case['rounds'])
        rounds = np.array([case['rounds'] for case in cases])
        for metric, color, label in (('raw', '#79858e', 'Raw'), ('decoded', '#24618d', 'PyMatching')):
            failures = np.array([case[metric]['failures'] for case in cases])
            shots = np.array([case[metric]['shots'] for case in cases])
            rates = failures/shots
            intervals = np.array([case[metric]['wilson_95_interval'] for case in cases])
            axis.errorbar(rounds, 100*rates, yerr=100*np.array([rates-intervals[:, 0], intervals[:, 1]-rates]),
                          fmt='o-' if metric == 'decoded' else '^:', color=color, label=label, capsize=3)
            fitted = fit(rounds, failures, shots)
            fits.append(dict(distance=distance, basis=basis, metric=metric, **fitted))
            if metric == 'decoded':
                grid = np.linspace(1, 7, 150)
                axis.plot(grid, 50*(1-fitted['amplitude']*(1-2*fitted['rate'])**grid), '--', color='#ac620f')
                # These hardware series reject stationary decay; label the fit diagnostically.
                warning = 'poor fit; LER unreliable' if fitted['approximate_gof_p'] < .05 else 'SPAM boundary fit'
                text_x = .25 if distance == 3 and basis == 'z' else .04
                axis.text(text_x, .05, f'Diagnostic e = {100*fitted["rate"]:.1f}% / round\n{warning}',
                          transform=axis.transAxes, fontsize=8, color='#824900')
        axis.set_title(f'd{distance} · {basis.upper()} memory', loc='left')
        axis.set_xticks([1, 2, 3, 5, 7])
        axis.axhline(50, color='.6', lw=.8)
        axis.grid(axis='y', alpha=.2)
    axes[0, 0].legend(frameon=False)
    figure.suptitle('IBM Marrakesh · short-duration hardware memory pilot\n1,000 shots per point · Wilson 95% intervals · dashed curves: parity-decay fits')
    figure.supxlabel('Syndrome rounds')
    figure.supylabel('Logical failures per shot (%)')
    figure.savefig(ROOT / 'experiments_data/ibm-short-memory-hardware-results.png', dpi=180)
    document['duration_fits'] = fits
    save(path, document)
    for row in fits:
        if row['metric'] == 'decoded':
            print(row, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=['baselines', 'candidates', 'provenance', 'shuttle', 'hardware', 'validate', 'report'])
    arguments = parser.parse_args()
    {'baselines': baselines, 'candidates': candidates, 'provenance': provenance,
     'shuttle': shuttle, 'hardware': hardware, 'validate': validate, 'report': report}[arguments.task]()

"""Rebuild offline evidence and verify instrumented routing against saved native QPY."""
import hashlib
import json
from pathlib import Path
from project_paths import PROJECT_ROOT

ROOT = PROJECT_ROOT
OUT = ROOT / 'output'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stream(circuit):
    return [dict(gate=i.operation.name,
                 qubits=[circuit.find_bit(q).index for q in i.qubits],
                 clbits=[circuit.find_bit(c).index for c in i.clbits],
                 params=[str(p) for p in i.operation.params]) for i in circuit.data]


def build_routing():
    import networkx as nx
    import qiskit
    import stim
    from qiskit import qpy
    from qiskit.converters import dag_to_circuit
    from qiskit.transpiler import AnalysisPass, CouplingMap, PassManager, generate_preset_pass_manager
    from pipeline import to_qiskit, qubit_mapping, measurement_array
    from qiskit_aer import AerSimulator

    baseline = json.loads((OUT / 'ibm-clean-memory-baselines.json').read_text())
    submitted = json.loads((OUT / 'ibm-clean-memory-hardware.json').read_text())
    case = next(c for c in baseline['cases'] if c['id'] == 'd3-z-r1')
    job_case = next(c for c in submitted['cases'] if c['id'] == case['id'])
    assert case['isa_file'] == job_case['isa_file'] and case['source_circuit'] == job_case['source_circuit']
    profile_path = ROOT / baseline['calibration_profile']
    profile = json.loads(profile_path.read_text())
    errors = {tuple(i['qubits']): i['error'] for i in profile['instructions']['cz']}
    sx = {i['qubits'][0]: i['error'] for i in profile['instructions']['sx']}
    bad = {q['index'] for q in profile['qubits'] if not q['t1_s'] or not q['t2_s'] or q['readout_error'] > .08 or sx[q['index']] > .01}
    graph = nx.Graph()
    graph.add_nodes_from(range(156))
    for a, b in profile['coupling_edges']:
        if a not in bad and b not in bad and errors[a, b] <= .04:
            graph.add_edge(a, b)
    allowed = sorted(max(nx.connected_components(graph), key=len))
    assert sorted(set(range(156)) - set(allowed)) == baseline['d3_layout']['excluded_sites']
    graph = graph.subgraph(allowed).copy()
    coupling = CouplingMap([list(e) for e in graph.edges] + [list(reversed(e)) for e in graph.edges])
    source = stim.Circuit(case['source_circuit'])
    qc = to_qiskit(source)
    class Capture(AnalysisPass):
        def run(self, dag):
            self.circuit = dag_to_circuit(dag)
    capture = Capture()
    seed = baseline['d3_layout']['routing_seed']
    pm = generate_preset_pass_manager(coupling_map=coupling,
        basis_gates=['cz', 'sx', 'x', 'rz', 'reset', 'measure'],
        initial_layout=case['placement_layout'], optimization_level=2, seed_transpiler=seed)
    pm.post_routing = PassManager([capture])
    passes = []
    rebuilt = pm.run(qc, callback=lambda **kw: passes.append(kw['pass_'].name()))
    artifact = OUT / case['isa_file']
    with artifact.open('rb') as f:
        saved = qpy.load(f)[0]
    exact = stream(rebuilt) == stream(saved) and str(rebuilt.global_phase) == str(saved.global_phase)
    identities = sorted(qubit_mapping(source))
    data = {t.value for op in source.flattened() if op.name in ('M', 'MX') for t in op.targets_copy() if t.is_qubit_target}
    xchecks = {t.value for op in source.flattened() if op.name == 'H' for t in op.targets_copy() if t.is_qubit_target}
    owner = {p: identities[v] for v, p in enumerate(case['placement_layout'])}
    initial = dict(owner)
    events = []
    for index, event in enumerate(stream(capture.circuit)):
        wires = event['qubits']
        states = [owner.get(p) for p in wires]
        events.append(dict(index=index, **event, source_states=states))
        if event['gate'] == 'swap':
            a, b = wires
            owner[a], owner[b] = owner.get(b), owner.get(a)
    final = {p:q for p,q in owner.items() if q is not None}
    expected_final = saved.layout.final_index_layout(filter_ancillas=True)
    final_matches = all(final.get(p) == identities[v] for v,p in enumerate(expected_final))
    comparison = []
    for level in (1, 2):
        level_passes = []
        if level == 2:
            compiled, routed, level_passes = rebuilt, capture.circuit, passes
        else:
            level_capture = Capture()
            level_pm = generate_preset_pass_manager(coupling_map=coupling,
                basis_gates=['cz','sx','x','rz','reset','measure'],
                initial_layout=case['placement_layout'],optimization_level=level,seed_transpiler=seed)
            level_pm.post_routing = PassManager([level_capture])
            compiled = level_pm.run(qc,callback=lambda **kw:level_passes.append(kw['pass_'].name()))
            routed = level_capture.circuit
        simulated = AerSimulator(method='stabilizer').run(compiled,shots=16,memory=True,seed_simulator=42).result()
        bits = measurement_array(simulated.get_memory(),source.num_measurements)
        detectors,observables = source.compile_m2d_converter().convert(measurements=bits,separate_observables=True)
        assert not detectors.any() and not observables.any(), 'Ideal compiled memory failed validation'
        comparison.append(dict(level=level,native_ops=dict(compiled.count_ops()),depth=compiled.depth(),
            routing_swaps=routed.count_ops().get('swap',0),ideal_validation_shots=16,
            executed_passes=level_passes))
    result = dict(case=case['id'], job_id=submitted['job_id'], backend=submitted['backend'],
        artifact=str(artifact.relative_to(ROOT)), artifact_sha256=digest(artifact),
        source_sha256=hashlib.sha256(case['source_circuit'].encode()).hexdigest(),
        calibration_profile=str(profile_path.relative_to(ROOT)), calibration_sha256=digest(profile_path),
        qiskit_version=qiskit.__version__, optimization_level=2, seed_transpiler=seed,
        native_stream_matches=exact, final_layout_matches=final_matches,
        status='verified_reconstruction' if exact and final_matches else 'unverified_reconstruction',
        hardware_edges=sorted({tuple(sorted(e)) for e in profile['coupling_edges']}),
        roles={q:'data' if q in data else 'X check' if q in xchecks else 'Z check' for q in identities},
        initial_owner=initial, final_owner=final,
        events=events if exact and final_matches else [], native_events=stream(saved),
        swap_count=sum(e['gate']=='swap' for e in events) if exact and final_matches else None,
        passes=passes, native_cz=saved.count_ops().get('cz',0),
        optimization_comparison=comparison,
        limitation='Instrumented compiler replay, not a historically recorded pass log. Native gate names, operands, parameters, classical destinations, global phase, and final layout match the saved QPY referenced by the job record. Routing-stage instruction order is not physical pulse timing. Native optimization can merge gates across routing operations; no one-to-one attribution of final native gates to SWAPs is asserted.')
    path = Path(__file__).with_name('marrakesh_routing.json')
    path.write_text(json.dumps(result,indent=2)+'\n')
    print(result['status'], 'native match',exact,'final layout match',final_matches,'SWAPs',result['swap_count'],flush=True)
    return result


if __name__ == '__main__':
    build_routing()

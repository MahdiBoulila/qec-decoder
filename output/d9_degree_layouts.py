"""Test degree-aware initial layouts against saved Marrakesh connectivity."""
import json
import os
import sys
from pathlib import Path

import numpy as np
from qiskit import qpy, transpile
from qiskit.transpiler import CouplingMap

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'qec-pipeline' if (ROOT / 'qec-pipeline').is_dir() else ROOT))
from pipeline import reused_surface_memory, to_qiskit, qubit_mapping
from d9_fault_audit import audit


def degree_layout(baseline, circuit, coupling, mode):
    """Promote selected ancillas to degree three, then improve interaction distances."""
    layout = np.array(baseline, dtype=int)
    degree = np.array([len(coupling.neighbors(q)) for q in range(156)])
    wire_map = qubit_mapping(circuit)
    ancillas = {wire_map[t.value] for op in circuit if op.name == 'MR' for t in op.targets_copy()}
    shared = {wire_map[q] for q in (25, 33, 35, 73, 149)}
    if mode == 'both':
        promoted, _ = degree_layout(baseline, circuit, coupling, 'shared-first')
        layout = np.array(promoted, dtype=int)
    preferred = shared if mode == 'shared-first' else ancillas
    qc = to_qiskit(circuit)
    adjacency = np.zeros((156, 156))
    for item in qc.data:
        if item.operation.name == 'cx':
            a, b = [qc.find_bit(q).index for q in item.qubits]
            adjacency[a, b] += 1
            adjacency[b, a] += 1
    distances = coupling.distance_matrix
    edges = np.array(np.nonzero(np.triu(adjacency))).T
    weights = np.array([adjacency[a, b] for a, b in edges])

    def cost(placement):
        return float(np.dot(weights, distances[placement[edges[:, 0]], placement[edges[:, 1]]]))

    # Forced promotions are chosen by the smallest change in the hop objective.
    while True:
        need = [a for a in preferred if degree[layout[a]] < 3]
        donors = [b for b in range(156) if b not in preferred and degree[layout[b]] == 3]
        if not need or not donors:
            break
        options = []
        for a in need:
            for b in donors:
                candidate = layout.copy()
                candidate[a], candidate[b] = candidate[b], candidate[a]
                options.append((cost(candidate), a, b))
        _, a, b = min(options)
        layout[a], layout[b] = layout[b], layout[a]
    minimum_high_degree = sum(degree[layout[a]] == 3 for a in preferred)
    best = cost(layout)
    rng = np.random.default_rng(20261122)
    for _ in range(12000):
        a, b = rng.choice(156, size=2, replace=False)
        candidate = layout.copy()
        candidate[a], candidate[b] = candidate[b], candidate[a]
        if sum(degree[candidate[q]] == 3 for q in preferred) < minimum_high_degree:
            continue
        if mode == 'both' and any(degree[candidate[q]] < 3 for q in shared):
            continue
        score = cost(candidate)
        if score < best:
            layout, best = candidate, score
    return layout.tolist(), dict(high_degree_ancillas=sum(degree[layout[q]] == 3 for q in ancillas),
                                high_degree_shared=sum(degree[layout[q]] == 3 for q in shared),
                                weighted_hop_cost=best)


if __name__ == '__main__':
    saved = json.loads((ROOT / 'output/ibm_marrakesh-calibration.json').read_text())
    coupling = CouplingMap(saved['coupling_edges'])
    results_path = ROOT / 'output/d9-degree-aware-results.json'
    reports = json.loads(results_path.read_text()) if results_path.exists() else []
    for mode in ('shared-first', 'ancilla-first', 'both'):
        if any(row['mode'] == mode for row in reports):
            continue
        source = reused_surface_memory(basis='z', reuse_seed=2)
        with (ROOT / 'output/surface-d9-reuse-z-marrakesh-ranked.qpy').open('rb') as handle:
            baseline = qpy.load(handle)[0].layout.initial_index_layout(filter_ancillas=True)
        layout, metrics = degree_layout(baseline, source, coupling, mode)
        print(mode, metrics, flush=True)
        result = dict(mode=mode, initial_layout=layout, **metrics)
        for basis in 'xz':
            source = reused_surface_memory(basis=basis, reuse_seed=2)
            artifact = ROOT / f'output/d9-{mode}-{basis}.qpy'
            if artifact.exists():
                with artifact.open('rb') as handle:
                    isa = qpy.load(handle)[0]
                assert isa.layout.initial_index_layout(filter_ancillas=True) == layout
            else:
                isa = transpile(to_qiskit(source), coupling_map=coupling,
                                basis_gates=['cz', 'sx', 'x', 'rz', 'reset', 'measure'],
                                initial_layout=layout, optimization_level=2,
                                seed_transpiler=42)
            for item in isa.data:
                if item.operation.name == 'cz':
                    a, b = [isa.find_bit(q).index for q in item.qubits]
                    assert coupling.distance(a, b) == 1
            with (ROOT / f'output/d9-{mode}-{basis}.qpy').open('wb') as handle:
                qpy.dump(isa, handle)
            result[basis] = audit(mode, basis, source, isa, detailed=False)
        reports.append(result)
        (ROOT / 'output/d9-degree-aware-results.json').write_text(
            json.dumps(reports, indent=2, default=lambda value: int(value)))

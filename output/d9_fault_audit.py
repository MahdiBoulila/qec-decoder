"""Reproduce routed Clifford fault witnesses using the saved Marrakesh graph."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import stim
from qiskit import qpy

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'qec-pipeline' if (ROOT / 'qec-pipeline').is_dir() else ROOT))
from pipeline import reused_surface_memory


def build_model(source, isa):
    """Keep source classical-bit identities while adding one-location Pauli faults."""
    circuit = stim.Circuit()
    records = {}
    locations = {}
    measurement_locations = {}
    for index, item in enumerate(isa.data):
        name = item.operation.name
        wires = [isa.find_bit(q).index for q in item.qubits]
        if name == 'barrier':
            continue
        if name == 'measure':
            measurement_locations[len(records)] = dict(isa_index=index, gate=name, qubits=wires)
            records[isa.find_bit(item.clbits[0]).index] = len(records)
            circuit.append('M', wires, .01)
        elif name == 'reset':
            circuit.append('R', wires)
            circuit.append('X_ERROR', wires, .01)
        elif name in ('cz', 'sx', 'x', 'id'):
            circuit.append({'cz': 'CZ', 'sx': 'SQRT_X', 'x': 'X', 'id': 'I'}[name], wires)
            circuit.append('DEPOLARIZE' + str(len(wires)), wires, .01)
        elif name == 'rz':
            turns = round(float(item.operation.params[0]) / (math.pi / 2))
            assert abs(float(item.operation.params[0]) - turns * math.pi / 2) < 1e-7
            gate = (None, 'S', 'Z', 'S_DAG')[turns % 4]
            if gate:
                circuit.append(gate, wires)
            continue
        else:
            raise ValueError(name)
        # Native operations separate successive noise instructions, except that
        # adjacent measurements can merge. Witnesses retain their target range.
        locations[len(circuit) - 1] = dict(isa_index=index, gate=name, qubits=wires)
    offset = 0
    for op in source.flattened():
        if op.name in ('M', 'MX', 'MR'):
            offset += len(op.targets_copy())
        if op.name in ('DETECTOR', 'OBSERVABLE_INCLUDE'):
            circuit.append(op.name, [stim.target_rec(records[offset+t.value]-len(records))
                                    for t in op.targets_copy()], op.gate_args_copy())
    detectors, logical = circuit.without_noise().compile_detector_sampler(seed=42).sample(
        16, separate_observables=True)
    assert not detectors.any() and not logical.any()
    locations['measurement_records'] = measurement_locations
    return circuit, locations, records


def audit(label, basis, source, isa, *, detailed=True):
    """Record an explicit graphlike witness and replay its combined Pauli frame."""
    model, locations, records = build_model(source, isa)
    witness = model.shortest_graphlike_error(canonicalize_circuit_errors=True)
    faults = []
    injections = {}
    measurement_flips = []
    for number, error in enumerate(witness, 1):
        location = error.circuit_error_locations[0]
        offset = location.stack_frames[0].instruction_offset
        paulis = [(item.gate_target.value,
                   'X' if item.gate_target.is_x_target else
                   'Y' if item.gate_target.is_y_target else 'Z')
                  for item in location.flipped_pauli_product]
        injections.setdefault(offset, []).extend(paulis)
        flipped_record = (location.flipped_measurement.record_index
                          if location.flipped_measurement is not None else None)
        if flipped_record is not None:
            measurement_flips.append(flipped_record)
        row = dict(number=number, stim_offset=offset, paulis=paulis,
                   measurement_record=flipped_record,
                   native=(locations['measurement_records'][flipped_record]
                           if flipped_record is not None else locations.get(offset)),
                   explanation=str(error))
        faults.append(row)
    result = replay(model, source, isa.num_qubits, records, injections, measurement_flips)
    assert not result['fired_detector_ids'] and any(result['logical_flips'])
    if detailed:
        for row in faults:
            single = replay(model, source, isa.num_qubits, records,
                            {row['stim_offset']: row['paulis']},
                            [] if row['measurement_record'] is None else [row['measurement_record']])
            for event in single['propagation_events']:
                event['native'] = locations.get(event['stim_offset'] + 1)
            row['individual_effect'] = single
    result.update(label=label, basis=basis, witness_size=len(witness), faults=faults,
                  cz=isa.count_ops().get('cz', 0), depth=isa.depth())
    print(label, basis, 'witness', len(witness), 'final data', result['flipped_final_data'], flush=True)
    for row in faults:
        print(row['number'], row['native'], row['paulis'], flush=True)
    return result


def replay(model, source, num_qubits, records, injections, measurement_flips=()):
    """Compute deterministic measurement changes from explicitly inserted faults."""
    # Replay the Pauli frame through the actual compiled circuit. Measurements
    # reveal X components, reset clears both components, and CZ spreads X to Z.
    xs = np.zeros(num_qubits, dtype=np.uint8)
    zs = xs.copy()
    flips = []
    frames = []
    propagation_events = []
    for offset, op in enumerate(model):
        qs = [t.value for t in op.targets_copy() if t.is_qubit_target]
        if op.name in ('R', 'M'):
            for q in qs:
                if op.name == 'M':
                    flips.append(int(xs[q]) ^ (len(flips) in measurement_flips))
                else:
                    xs[q] = zs[q] = 0
        elif op.name == 'CZ':
            for a, b in zip(qs[::2], qs[1::2]):
                before = [int(xs[a]), int(zs[a]), int(xs[b]), int(zs[b])]
                zs[a] ^= xs[b]
                zs[b] ^= xs[a]
                after = [int(xs[a]), int(zs[a]), int(xs[b]), int(zs[b])]
                if before != after and len(propagation_events) < 12:
                    propagation_events.append(dict(stim_offset=offset, qubits=[a, b],
                                                   before=before, after=after))
        elif op.name == 'SQRT_X':
            xs[qs] ^= zs[qs]
        elif op.name in ('S', 'S_DAG'):
            zs[qs] ^= xs[qs]
        if offset in injections:
            for q, pauli in injections[offset]:
                xs[q] ^= pauli in ('X', 'Y')
                zs[q] ^= pauli in ('Z', 'Y')
            frames.append(dict(after_stim_offset=offset,
                               active=[(q, 'Y' if xs[q] and zs[q] else 'X' if xs[q] else 'Z')
                                       for q in range(len(xs)) if xs[q] or zs[q]]))
    source_flips = np.array([flips[records[i]] for i in range(len(records))], dtype=np.bool_)
    offset = 0
    detector_flips, logical_flips = [], []
    for op in source.flattened():
        if op.name in ('M', 'MX', 'MR'):
            offset += len(op.targets_copy())
        if op.name in ('DETECTOR', 'OBSERVABLE_INCLUDE'):
            parity = sum(source_flips[offset+t.value] for t in op.targets_copy()) % 2
            (detector_flips if op.name == 'DETECTOR' else logical_flips).append(int(parity))
    data = sorted({t.value for op in source if op.name in ('M', 'MX') for t in op.targets_copy()})
    final_data = [q for q, flip in zip(data, source_flips[-len(data):]) if flip]
    result = dict(frames=frames, propagation_events=propagation_events,
                  flipped_measurements=np.flatnonzero(source_flips).tolist(),
                  flipped_final_data=final_data, fired_detectors=sum(detector_flips),
                  fired_detector_ids=np.flatnonzero(detector_flips).tolist(), logical_flips=logical_flips)
    return result


if __name__ == '__main__':
    results = []
    for basis in 'xz':
        source = reused_surface_memory(basis=basis, reuse_seed=2)
        with (ROOT / f'output/surface-d9-reuse-{basis}-marrakesh-ranked.qpy').open('rb') as handle:
            isa = qpy.load(handle)[0]
        results.append(audit('baseline', basis, source, isa))
    (ROOT / 'output/d9-five-fault-trace.json').write_text(json.dumps(results, indent=2))

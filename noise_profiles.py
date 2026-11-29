"""Read IBM calibration snapshots, compare matched components, and graph changes.

This module submits no circuits. Provider calibration scalars do not identify a
unique Pauli channel, leakage process, or per-shot error history.
"""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from zoneinfo import ZoneInfo

BACKENDS = ('ibm_marrakesh', 'ibm_fez', 'ibm_kingston')
METRICS = {
    't1_s': ('T1', 1e6, 'microseconds'),
    't2_s': ('T2', 1e6, 'microseconds'),
    'readout_error': ('Readout error', 100, '%'),
    'sx_error': ('SX error', 100, '%'),
    'x_error': ('X error', 100, '%'),
    'cz_error': ('CZ error', 100, '%'),
    'init_error': ('Provider init error', 100, '%'),
    'reset_error': ('Reset error', 100, '%'),
    'prob_meas0_prep1': ('P(measure 0 | prepare 1)', 100, '%'),
    'prob_meas1_prep0': ('P(measure 1 | prepare 0)', 100, '%'),
    'readout_length_s': ('Readout duration', 1e6, 'microseconds'),
    'sx_duration_s': ('SX duration', 1e9, 'nanoseconds'),
    'cz_duration_s': ('CZ duration', 1e9, 'nanoseconds'),
    'reset_duration_s': ('Reset duration', 1e6, 'microseconds'),
}
ERROR_METRICS = {key for key in METRICS if 'error' in key or key.startswith('prob_')}
TIME_UNITS = {'s': 1, 'ms': 1e-3, 'us': 1e-6, 'µs': 1e-6, 'ns': 1e-9, 'ps': 1e-12}
FREQUENCY_UNITS = {'Hz': 1, 'kHz': 1e3, 'MHz': 1e6, 'GHz': 1e9}


def finite(value):
    """Represent unavailable or non-finite measurements as null, never zero."""
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else None


def scaled(parameter, units=None):
    """Convert reported units explicitly; unknown units remain unavailable."""
    if not parameter or finite(parameter.get('value')) is None:
        return None
    if units is None:
        return finite(parameter['value'])
    factor = units.get(parameter.get('unit'))
    return None if factor is None else finite(parameter['value'] * factor)


def clean_json(value):
    """Serialize dates and non-finite provider fields without account information."""
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path, value):
    """Write standards-compliant JSON with a final newline."""
    path.write_text(json.dumps(clean_json(value), indent=2, allow_nan=False) + '\n', encoding='utf-8')


def digest(path):
    """Fingerprint exact snapshot bytes for reproducible comparisons."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize(raw, backend, num_qubits, retrieved_at, target_rows=(), edges=(), dt=None):
    """Normalize BackendProperties while preserving parameter timestamps and units."""
    qubits = []
    for index, parameters in enumerate(raw.get('qubits', [])):
        values = {p['name']: p for p in parameters}
        row = {'index': index}
        for key, source, units in (
                ('t1_s', 'T1', TIME_UNITS), ('t2_s', 'T2', TIME_UNITS),
                ('frequency_hz', 'frequency', FREQUENCY_UNITS),
                ('readout_length_s', 'readout_length', TIME_UNITS),
                ('readout_error', 'readout_error', None), ('init_error', 'init_error', None),
                ('prob_meas0_prep1', 'prob_meas0_prep1', None),
                ('prob_meas1_prep0', 'prob_meas1_prep0', None)):
            row[key] = scaled(values.get(source), units)
        row['updated_at'] = {p['name']: p.get('date') for p in parameters}
        qubits.append(row)
    instructions = defaultdict(list)
    for gate in raw.get('gates', []):
        values = {p['name']: p for p in gate.get('parameters', [])}
        instructions[gate['gate']].append({
            'qubits': gate['qubits'], 'error': scaled(values.get('gate_error')),
            'duration_s': scaled(values.get('gate_length'), TIME_UNITS),
            'error_source': 'BackendProperties', 'duration_source': 'BackendProperties',
            'updated_at': {p['name']: p.get('date') for p in gate.get('parameters', [])}})
    # Include reset/measure durations when only the current Target reports them.
    for entry in target_rows:
        existing = next((r for r in instructions[entry['name']] if r['qubits'] == entry['qubits']), None)
        if existing is None:
            instructions[entry['name']].append({
                'qubits': entry['qubits'], 'error': finite(entry.get('error')),
                'duration_s': finite(entry.get('duration_s')),
                'error_source': 'Target', 'duration_source': 'Target', 'updated_at': {}})
        elif existing['duration_s'] is None:
            existing.update(duration_s=finite(entry.get('duration_s')), duration_source='Target')
    return clean_json({
        'schema_version': 1, 'backend': backend, 'num_qubits': num_qubits,
        'calibrated_at': raw.get('last_update_date'), 'retrieved_at': retrieved_at,
        'dt_s': finite(dt), 'qubits': qubits, 'instructions': dict(instructions),
        'coupling_edges': [list(e) for e in sorted(set(tuple(e) for e in edges))],
        'source': 'Fresh IBM BackendProperties and current Target, read-only retrieval',
        'limitations': ['Reported error scalars do not uniquely determine X/Y/Z error probabilities.',
                       'Null means unreported; error equal to one is flagged as unusable/sentinel-like.',
                       'Comparisons describe two snapshots, not measured temporal drift or a causal effect.']})


def collect(output):
    """Read saved-account calibration metadata without submitting a QPU job."""
    from qiskit_ibm_runtime import QiskitRuntimeService
    now = datetime.now(timezone.utc)
    stamp = now.astimezone(ZoneInfo('America/New_York')).strftime('%Y%m%dT%H%M%S%z')
    destination = output / stamp
    destination.mkdir(parents=True, exist_ok=False)
    service = QiskitRuntimeService()
    opens = [i for i in service.instances() if i.get('plan') == 'open']
    if opens:
        service = QiskitRuntimeService(instance=opens[0]['crn'])
    entries = []
    for name in BACKENDS:
        backend = service.backend(name)
        properties = backend.properties(refresh=True)
        if properties is None:
            raise ValueError(f'No current properties returned for {name}')
        raw = clean_json(properties.to_dict())
        # This contains only hardware properties; never serialize service accounts.
        write_json(destination / f'{name}-raw.json', raw)
        target_rows = []
        for operation in backend.target.operation_names:
            for wires, values in backend.target[operation].items():
                if wires is not None and len(wires) <= 2:
                    target_rows.append({'name': operation, 'qubits': list(wires),
                                        'error': getattr(values, 'error', None),
                                        'duration_s': getattr(values, 'duration', None)})
        edges = backend.coupling_map.get_edges() if backend.coupling_map is not None else []
        current = normalize(raw, name, backend.num_qubits, datetime.now(timezone.utc).isoformat(),
                            target_rows, edges, backend.dt)
        status = backend.status()
        current['operational'] = status.operational
        current['default_rep_delay_s'] = finite(backend.default_rep_delay)
        snapshot = destination / f'{name}.json'
        write_json(snapshot, current)
        entries.append({'backend': name, 'file': snapshot.name, 'sha256': digest(snapshot),
                        'raw_file': f'{name}-raw.json', 'raw_sha256': digest(destination / f'{name}-raw.json')})
        print(name, 'calibrated', current['calibrated_at'], 'saved', snapshot.name, flush=True)
    write_json(destination / 'manifest.json', {'retrieved_at': now.isoformat(), 'snapshots': entries,
                                             'qpu_executions': 0, 'qpu_seconds': 0})
    return destination


def values(profile, metric):
    """Index comparable qubits or CZ links; collapse reverse CZ signatures once."""
    if metric in ('cz_error', 'cz_duration_s'):
        grouped = defaultdict(list)
        field = 'error' if metric.endswith('error') else 'duration_s'
        for row in profile['instructions'].get('cz', []):
            value = finite(row.get(field))
            if value is not None:
                grouped['-'.join(map(str, sorted(row['qubits'])))].append(value)
        # Maximum keeps any asymmetric reverse signatures conservative and explicit.
        return {key: max(v) for key, v in grouped.items()}
    if metric in ('sx_error', 'x_error', 'reset_error', 'sx_duration_s', 'reset_duration_s'):
        operation = metric.split('_')[0]
        field = 'error' if metric.endswith('error') else 'duration_s'
        return {str(r['qubits'][0]): finite(r.get(field))
                for r in profile['instructions'].get(operation, []) if len(r['qubits']) == 1}
    return {str(q['index']): finite(q.get(metric)) for q in profile['qubits']}


def usable(value, metric):
    """Exclude missing, nonphysical and sentinel-like entries from paired deltas."""
    if finite(value) is None:
        return False
    return 0 <= value < 1 if metric in ERROR_METRICS else value > 0


def stats(data, metric):
    """Report coverage and sentinel counts alongside the usable median."""
    valid = [v for v in data.values() if usable(v, metric)]
    return {'reported': sum(finite(v) is not None for v in data.values()),
            'usable': len(valid), 'missing': sum(v is None for v in data.values()),
            'flagged': sum(v is not None and not usable(v, metric) for v in data.values()),
            'median': median(valid) if valid else None,
            'min': min(valid) if valid else None, 'max': max(valid) if valid else None}


def compare(old, new):
    """Match physical component IDs, keeping added/removed and invalid entries visible."""
    result = {'backend': new['backend'], 'old_calibrated_at': old.get('calibrated_at'),
              'new_calibrated_at': new.get('calibrated_at'), 'metrics': {}}
    for metric in METRICS:
        before, after = values(old, metric), values(new, metric)
        common = sorted(before.keys() & after.keys(), key=lambda k: tuple(map(int, k.split('-'))))
        paired = [{'component': key, 'before': before[key], 'after': after[key],
                   'change': after[key] - before[key]}
                  for key in common if usable(before[key], metric) and usable(after[key], metric)]
        result['metrics'][metric] = {'before': stats(before, metric), 'after': stats(after, metric),
                                     'paired': paired, 'unpaired_or_flagged': len(common)-len(paired),
                                     'added': sorted(after.keys()-before.keys()),
                                     'removed': sorted(before.keys()-after.keys())}
    old_edges = {tuple(sorted(e)) for e in old.get('coupling_edges', [])}
    new_edges = {tuple(sorted(e)) for e in new.get('coupling_edges', [])}
    result['coupling'] = {'before': len(old_edges), 'after': len(new_edges),
                         'added': [list(e) for e in sorted(new_edges-old_edges)],
                         'removed': [list(e) for e in sorted(old_edges-new_edges)]}
    return result


def analyze(snapshot_dir, baseline_dir, figures_dir):
    """Compare every saved date and graph the most recent baseline for each backend."""
    current = {name: json.loads((snapshot_dir / f'{name}.json').read_text(encoding='utf-8')) for name in BACKENDS}
    historical, comparisons, primary = {}, [], {}
    for name in BACKENDS:
        files = sorted(baseline_dir.glob(f'{name}-calibration*.json'))
        if not files:
            raise ValueError(f'No saved calibration found for {name} in {baseline_dir}')
        # ISO timestamps use two historical formats; normalizing the separator is enough here.
        files.sort(key=lambda p: str(json.loads(p.read_text(encoding='utf-8')).get('calibrated_at', '')).replace(' ', 'T'))
        for saved in files:
            old = json.loads(saved.read_text(encoding='utf-8'))
            historical[str(saved)] = old
            row = compare(old, current[name])
            row.update(baseline_file=saved.name, baseline_sha256=digest(saved),
                       current_file=f'{name}.json', current_sha256=digest(snapshot_dir / f'{name}.json'),
                       baseline_source=old.get('source'))
            comparisons.append(row)
            primary[name] = row
    document = {'schema_version': 1, 'created_at': datetime.now(timezone.utc).isoformat(),
                'qpu_executions': 0, 'comparisons': comparisons,
                'primary_baselines': {name: primary[name]['baseline_file'] for name in BACKENDS},
                'policy': 'Paired deltas require usable values at both dates; reported error >=1 is flagged. '
                          'CZ reverse signatures collapse by physical pair using maximum. '
                          'Distribution medians use each snapshot usable cohort, not necessarily the paired cohort. '
                          'Saved November 22 Marrakesh reset duration retains the November 12 value.'}
    write_json(snapshot_dir / 'comparison.json', document)
    with (snapshot_dir / 'paired-changes.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=['backend', 'baseline', 'metric', 'component', 'before', 'after', 'change'])
        writer.writeheader()
        for row in comparisons:
            for metric, payload in row['metrics'].items():
                for pair in payload['paired']:
                    writer.writerow(dict(backend=row['backend'], baseline=row['baseline_file'], metric=metric, **pair))
    figures_dir.mkdir(parents=True, exist_ok=True)
    day = datetime.fromisoformat(current[BACKENDS[0]]['retrieved_at']).astimezone(ZoneInfo('America/New_York')).strftime('%Y%m%d')
    graph(primary, current, historical, figures_dir, day)
    report(primary, comparisons, current, figures_dir, day, snapshot_dir.name)
    print('Saved', len(comparisons), 'snapshot comparisons and figures for', day, flush=True)
    return document


def graph(primary, current, historical, folder, day):
    """Draw scientific figures with fixed units and explicit missing-data handling."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import TwoSlopeNorm
    plt.rcParams.update({'font.size': 10, 'axes.titlesize': 12, 'figure.titlesize': 16})
    names = [name.removeprefix('ibm_').title() for name in BACKENDS]
    prefix = f'ibm-noise-profile-{day}'

    def save(fig, suffix):
        """Keep every scientific figure in the requested experiments_data folder."""
        for extension in ('png', 'pdf'):
            fig.savefig(folder / f'{prefix}-{suffix}.{extension}', dpi=180, bbox_inches='tight')
        plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout='constrained')
    for metric, axis in zip(('t1_s', 't2_s', 'readout_error', 'sx_error', 'x_error', 'cz_error'), axes.flat):
        label, scale, unit = METRICS[metric]
        before = [primary[name]['metrics'][metric]['before']['median'] for name in BACKENDS]
        after = [primary[name]['metrics'][metric]['after']['median'] for name in BACKENDS]
        x = np.arange(3)
        axis.bar(x-.18, [np.nan if v is None else v*scale for v in before], .36, label='Saved', color='#8998a6')
        axis.bar(x+.18, [np.nan if v is None else v*scale for v in after], .36, label='Latest', color='#0f62fe')
        axis.set_xticks(x, names)
        axis.set_title(label, loc='left')
        axis.set_ylabel(unit)
        axis.grid(axis='y', alpha=.18)
    axes[0, 0].legend(frameon=False)
    # Derive dates from the snapshots so later refreshes cannot retain this run's date.
    before_dates = '; '.join(f'{label} {datetime.fromisoformat(primary[name]["old_calibrated_at"]).strftime("%b %d")}'
                             for label, name in zip(names, BACKENDS))
    after_dates = ', '.join(sorted({str(primary[name]['new_calibrated_at'])[:10] for name in BACKENDS}))
    fig.suptitle(f'IBM provider calibration medians: saved vs latest\nSaved: {before_dates}. Latest: {after_dates}')
    save(fig, 'overview')

    fig, axes = plt.subplots(3, 4, figsize=(16, 9), layout='constrained')
    for name, row_axes in zip(BACKENDS, axes):
        for metric, axis in zip(('t1_s', 't2_s', 'sx_error', 'cz_error'), row_axes):
            pairs = primary[name]['metrics'][metric]['paired']
            scale = METRICS[metric][1]
            x = range(len(pairs)) if metric.startswith('cz') else [int(r['component']) for r in pairs]
            axis.scatter(x, [r['change']*scale for r in pairs], s=9, color='#24618d', alpha=.8)
            axis.axhline(0, color='#8795a1', lw=.8)
            axis.set_title(f'{name.removeprefix("ibm_").title()} / {METRICS[metric][0]}', loc='left')
            axis.set_ylabel('Change (pp)' if metric in ERROR_METRICS else 'Change (microseconds)')
            axis.set_xlabel('Matched CZ link index' if metric.startswith('cz') else 'Physical qubit ID')
            axis.grid(alpha=.13)
    fig.suptitle('Matched-component changes: latest minus saved\nPositive coherence changes are longer T1/T2; positive error changes are worse. Invalid/sentinel pairs omitted.')
    save(fig, 'paired-changes')

    fig, axes = plt.subplots(3, 3, figsize=(14, 10), layout='constrained')
    for col, name in enumerate(BACKENDS):
        old = next(v for key, v in historical.items() if Path(key).name == primary[name]['baseline_file'])
        for row, metric in enumerate(('readout_error', 'sx_error', 'cz_error')):
            axis = axes[row, col]
            for profile, color, label in ((old, '#8998a6', 'Saved'), (current[name], '#0f62fe', 'Latest')):
                data = sorted(v*100 for v in values(profile, metric).values() if usable(v, metric))
                if data:
                    axis.step(data, np.arange(1, len(data)+1)/len(data), where='post', color=color, label=f'{label} (n={len(data)})')
            axis.set_title(f'{names[col]} / {METRICS[metric][0]}', loc='left')
            axis.set_xlabel('Reported error (%)')
            axis.set_ylabel('Cumulative fraction')
            axis.set_ylim(0, 1.02)
            axis.grid(alpha=.18)
            axis.legend(frameon=False, fontsize=8)
    fig.suptitle('Calibration error distributions\nMissing and error >=100% entries excluded here; comparison JSON reports all coverage and flagged counts.')
    save(fig, 'distributions')

    # These explicit positions describe the saved numbered 156-site coupling graph.
    pos = {20*r+c: (c, -2*r) for r in range(8) for c in range(16)}
    pos.update({20*r+16+k: (4*k+(3 if r % 2 == 0 else 1), -2*r-1) for r in range(7) for k in range(4)})
    fig, axes = plt.subplots(3, 3, figsize=(13, 13), layout='constrained')
    for col, metric in enumerate(('readout_error', 'sx_error', 't1_s')):
        scale = METRICS[metric][1]
        all_changes = [r['change']*scale for name in BACKENDS for r in primary[name]['metrics'][metric]['paired']]
        limit = max([abs(v) for v in all_changes]+[1e-9])
        for name, axis in zip(BACKENDS, axes[:, col]):
            for a, b in {tuple(sorted(e)) for e in current[name]['coupling_edges']}:
                axis.plot([pos[a][0], pos[b][0]], [pos[a][1], pos[b][1]], color='#d6dde3', lw=.6, zorder=0)
            changes = {int(r['component']): r['change']*scale for r in primary[name]['metrics'][metric]['paired']}
            # Gray crosses distinguish unavailable/flagged pairs from a zero change.
            missing = [q for q in range(current[name]['num_qubits']) if q not in changes]
            if missing:
                axis.scatter(*zip(*(pos[q] for q in missing)), marker='x', s=12, color='#8998a6')
            if changes:
                artist = axis.scatter(*zip(*(pos[q] for q in changes)), c=list(changes.values()), s=20,
                                      cmap='coolwarm', norm=TwoSlopeNorm(0, -limit, limit))
                fig.colorbar(artist, ax=axis, shrink=.65, label='Change (pp)' if metric in ERROR_METRICS else 'Change (microseconds)')
            axis.set_title(f'{name.removeprefix("ibm_").title()} / {METRICS[metric][0]}', loc='left')
            axis.set_aspect('equal')
            axis.axis('off')
    fig.suptitle('Where the matched qubit calibrations changed\nFixed change scale per metric across machines. Gray crosses: unavailable/flagged. See paired CSV for qubit IDs.')
    save(fig, 'qubit-maps')


def report(primary, comparisons, current, folder, day, snapshot_name):
    """Write a concise table and caveats next to the graphs."""
    lines = ['# IBM noise-profile comparison', '',
             'Read-only provider calibration retrieval. No circuits were submitted and no QPU time was consumed.', '',
             f'Snapshot set: `{snapshot_name}`. All values describe provider estimates, not observed fault labels.', '',
             '| Backend | Saved calibration | Latest calibration |', '|---|---|---|']
    for name in BACKENDS:
        lines.append(f'| {name} | {primary[name]["old_calibrated_at"]} | {primary[name]["new_calibrated_at"]} |')
    lines += ['', '## Usable calibration medians', '',
              '| Metric | Marrakesh saved / latest | Fez saved / latest | Kingston saved / latest |', '|---|---:|---:|---:|']
    for metric in ('t1_s', 't2_s', 'readout_error', 'sx_error', 'x_error', 'cz_error', 'init_error', 'reset_error', 'reset_duration_s'):
        label, scale, unit = METRICS[metric]
        cells = []
        for name in BACKENDS:
            row = primary[name]['metrics'][metric]
            cells.append(' / '.join('unreported' if row[side]['median'] is None else f'{row[side]["median"]*scale:.4g}' for side in ('before', 'after')))
        lines.append(f'| {label} ({unit}) | ' + ' | '.join(cells) + ' |')
    lines += ['', '## Coverage and connectivity', '']
    for name in BACKENDS:
        row = primary[name]
        flags = ', '.join(f'{metric}: {row["metrics"][metric]["before"]["flagged"]} -> {row["metrics"][metric]["after"]["flagged"]}' for metric in ('sx_error', 'cz_error'))
        lines.append(f'- {name}: CZ couplers {row["coupling"]["before"]} -> {row["coupling"]["after"]}; added {len(row["coupling"]["added"])} / removed {len(row["coupling"]["removed"])}. Flagged errors: {flags}.')
    lines += ['', '## Figures', '']
    for suffix in ('overview', 'paired-changes', 'distributions', 'qubit-maps'):
        lines.append(f'![{suffix}](ibm-noise-profile-{day}-{suffix}.png)\n')
    lines += ['## Interpretation limits', '',
              '- Per-snapshot medians use that snapshot\'s usable cohort; paired CSV deltas use the same component at both dates.',
              '- Error values >=1 and nonphysical durations/coherence are flagged and excluded from usable summaries, never silently converted to zero.',
              '- Null values remain unreported. Absence of reset error, leakage or crosstalk estimates does not imply those channels are zero.',
              '- CZ reverse signatures collapse to one physical pair using their maximum. The raw properties retain original gate records.',
              '- The November 22 Marrakesh profile retains older instruction signatures/reset timing. Its reset-duration comparison is therefore qualified.',
              '- Two snapshots show calibration changes, not a measured drift distribution or causal explanation of logical failures.',
              '- Scalar gate errors do not determine physical X/Y/Z rates. Validate a routed noise model against held-out detector correlations and logical outcomes.',
              '', f'All {len(comparisons)} historical comparisons, exact parameter timestamps, raw provider payloads, SHA-256 fingerprints and paired CSV are preserved with the snapshot set.']
    (folder / f'ibm-noise-profile-{day}-report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def main():
    """Collect fresh snapshots, or reproduce graphs offline from an existing set."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('calibrations'))
    parser.add_argument('--baseline-dir', type=Path, default=Path('calibrations/saved'))
    parser.add_argument('--figures-dir', type=Path, default=Path('experiments_data'))
    parser.add_argument('--snapshot-dir', type=Path, help='Analyze an existing snapshot set offline')
    args = parser.parse_args()
    directory = args.snapshot_dir if args.snapshot_dir else collect(args.output)
    analyze(directory, args.baseline_dir, args.figures_dir)
    print('Snapshot directory:', directory, flush=True)


if __name__ == '__main__':
    main()

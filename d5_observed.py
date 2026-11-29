"""Observed d5 hardware shots; detector evidence is not physical-fault identification."""
import base64
import csv
from functools import lru_cache
import io
import json
from pathlib import Path

import numpy as np
import pymatching
import stim
from project_paths import PROJECT_ROOT, RUNS_DIR

ROOT = PROJECT_ROOT
CLEAN = ROOT/'output/ibm-clean-memory-hardware.json'
MANIFEST = RUNS_DIR/'ibm-surface-d7-100shots/manifest.json'


@lru_cache(maxsize=1)
def _archives(clean_revision, manifest_revision):
    """An optional historical archive is not required to inspect bundled clean shots."""
    return (json.loads(CLEAN.read_text()) if CLEAN.is_file() else {'cases': []},
            json.loads(MANIFEST.read_text()) if MANIFEST.is_file() else {})


def revision(path):
    """Invalidate caches when an optional archive appears or changes."""
    return path.stat().st_mtime_ns if path.is_file() else None


def _cases():
    clean, manifest = _archives(revision(CLEAN), revision(MANIFEST))
    cases = {}
    for c in clean['cases']:
        if c['distance'] != 5 or 'measurements' not in c:
            continue
        identifier = 'clean/'+c['id']
        cases[identifier] = dict(id=identifier, study='Clean memory + SPAM controls', job_id=clean['job_id'],
            source='output/ibm-clean-memory-hardware.json', kind=c['kind'], basis=c['basis'],
            rounds=c.get('rounds'), variant=0, shots=clean['shots_per_case'], case=c)
    for name, study in manifest.get('ancilla_experiments', {}).items():
        if study.get('distance') != 5 or study.get('backend') != 'ibm_marrakesh':
            continue
        for i,c in enumerate(study['cases']):
            if 'measurements' not in c:
                continue
            identifier = name+'/'+str(i)
            cases[identifier] = dict(id=identifier, study=name, job_id=study['job_id'],
                source='qec-pipeline/runs/ibm-surface-d7-100shots/manifest.json',
                kind='memory',basis=c['basis'],rounds=c['rounds'],variant=c['variant'],shots=c['shots'],case=c)
    return cases, clean, manifest


def observed_catalog():
    cases,clean,manifest = _cases()
    groups = []
    for name in dict.fromkeys(v['study'] for v in cases.values()):
        group = [v for v in cases.values() if v['study']==name]
        groups.append(dict(study=name,job_id=group[0]['job_id'],conditions=len(group),shots=sum(v['shots'] for v in group)))
    summaries = []
    for c in clean['cases']:
        if c['distance']==5 and c['kind']=='memory':
            summaries.append(dict(study='Clean memory + SPAM controls',condition=c['id'],basis=c['basis'],
                rounds=c['rounds'],arm='Standard',raw=c['raw'],decoded=c['decoded']))
    for name,s in manifest.get('ancilla_experiments',{}).items():
        if s.get('distance')==5:
            for row in s.get('summary',[]):
                summaries.append(dict(study=name,condition=f"{row['basis']}-r{row['rounds']}",basis=row['basis'],
                    rounds=row['rounds'],arm='Randomized schedules pooled' if row['randomized'] else 'Standard',
                    raw=row['raw'],decoded=row['decoded']))
    return dict(backend='ibm_marrakesh',groups=groups,
        cases=[{k:v for k,v in row.items() if k!='case'} for row in cases.values()],summaries=summaries,
        physical_faults_identified=False,
        interpretation='Recorded bits are hardware observations. Detectors and logical parities are derived using the saved circuit. Decoder predictions are model-dependent inferences; they are not identified physical faults. A fired detector does not identify a unique faulty gate, qubit, or Pauli.')


@lru_cache(maxsize=2)
def _processed(identifier, checksum, clean_revision, manifest_revision):
    from hardware_trial import decode_measurements
    from qiskit import qpy
    cases,_,_ = _cases()
    entry=cases[identifier]
    c=entry['case']
    measurements=decode_measurements(c['measurements'])
    if measurements.ndim!=2 or len(measurements)!=entry['shots']:
        raise ValueError('Saved shot dimensions disagree with experiment metadata')
    if 'isa_qpy_base64' in c:
        compiled=qpy.load(io.BytesIO(base64.b64decode(c['isa_qpy_base64'])))[0]
    else:
        artifact=ROOT/'output'/c['isa_file']
        if artifact.parent!=ROOT/'output':
            raise ValueError('Invalid circuit artifact path')
        with artifact.open('rb') as f:
            compiled=qpy.load(f)[0]
    physical={compiled.find_bit(i.clbits[0]).index:compiled.find_bit(i.qubits[0]).index
              for i in compiled.data if i.operation.name=='measure'}
    if set(physical)!=set(range(measurements.shape[1])):
        raise ValueError('Cannot assign every classical measurement to a physical site')
    if entry['kind']=='control':
        return dict(entry=entry,measurements=measurements,physical=physical,
                    counts=measurements.sum(axis=1),detectors=None,observable=None,prediction=None,
                    measurement_meta=[dict(index=i,source_qubit=None,round='Final control readout') for i in range(measurements.shape[1])])
    model=stim.Circuit(c.get('model_circuit',c.get('source_circuit')))
    if model.num_measurements!=measurements.shape[1]:
        raise ValueError('Saved circuit and hardware measurement widths disagree')
    detectors,observable=model.compile_m2d_converter().convert(measurements=measurements,separate_observables=True)
    matching=pymatching.Matching.from_detector_error_model(model.detector_error_model(decompose_errors=True))
    matching.ensure_num_fault_ids(model.num_observables)
    prediction=np.asarray(matching.decode_batch(detectors),dtype=bool).reshape(observable.shape)
    meta=[]
    round_index=0
    for op in model.flattened():
        if op.name in ('MR','MRX','MRY','M','MX','MY'):
            label=round_index+1 if op.name.startswith('MR') else 'Final data readout'
            for target in op.targets_copy():
                if target.is_qubit_target:
                    meta.append(dict(index=len(meta),source_qubit=target.value,round=label))
            if op.name.startswith('MR'):
                round_index+=1
    if len(meta)!=measurements.shape[1]:
        raise ValueError('Unsupported source measurement metadata')
    return dict(entry=entry,model=model,measurements=measurements,physical=physical,detectors=detectors,
        observable=observable,prediction=prediction,counts=detectors.sum(axis=1),measurement_meta=meta,
        detector_coords=model.get_detector_coordinates())


def observed_shot(identifier,shot=0,export=False):
    cases,_,_=_cases()
    if identifier not in cases:
        raise ValueError('Unknown saved distance-5 condition')
    entry=cases[identifier]
    p=_processed(identifier,entry['case']['measurements']['sha256'],revision(CLEAN),revision(MANIFEST))
    if not 0<=shot<len(p['measurements']):
        raise ValueError('Shot index is outside the saved experiment')
    control=entry['kind']=='control'
    raw=None if control else np.any(p['observable'],axis=1)
    predicted=None if control else np.any(p['prediction'],axis=1)
    residual=None if control else np.any(p['observable'] ^ p['prediction'],axis=1)
    def row(i):
        return dict(shot=i,detector_events=None if control else int(p['counts'][i]),
            control_wrong_bits=int(p['counts'][i]) if control else None,
            raw_logical_flip=None if control else bool(raw[i]),
            predicted_logical_flip=None if control else bool(predicted[i]),
            decoded_logical_failure=None if control else bool(residual[i]))
    if export:
        out=io.StringIO(newline='');writer=csv.DictWriter(out,fieldnames=list(row(0)))
        writer.writeheader();writer.writerows(row(i) for i in range(len(p['measurements'])))
        return out.getvalue()
    fired=[] if control else [dict(detector=int(i),coordinates=p['detector_coords'].get(int(i),[])) for i in np.flatnonzero(p['detectors'][shot])]
    start=(shot//50)*50
    return dict(experiment={k:v for k,v in entry.items() if k!='case'},shot=shot,
        measurement_sha256=entry['case']['measurements']['sha256'],physical_faults_identified=False,
        selected=row(shot),fired_detectors=fired,
        measurements=[dict(**meta,physical_qubit=p['physical'][i],bit=int(p['measurements'][shot,i])) for i,meta in enumerate(p['measurement_meta'])],
        page=[row(i) for i in range(start,min(start+50,len(p['measurements'])))],
        batch=dict(shots=len(p['measurements']),shots_with_detector_events=None if control else int(np.count_nonzero(p['counts'])),
            detector_event_fraction=None if control else float(p['detectors'].mean()),
            raw_logical_failures=None if control else int(raw.sum()),
            decoded_logical_failures=None if control else int(residual.sum()),
            mean_control_wrong_bits=float(p['counts'].mean()) if control else None),
        inference='Offline ordinary PyMatching using the saved source-model noise prior. Predictions can be wrong. Physical fault locations, X/Y/Z identities, leakage and gate-by-gate trajectories are not identified.',
        control_note='Expected control output is all zero. A wrong bit is an observed control mismatch; its preparation, gate, reset or readout cause is not isolated.' if control else None)


D5_HTML=r'''
<section class="panel ibm-card" id="ibmD5Observed"><h2>Distance-5 IBM experiments · observed shots</h2><div class="ibm-lead"><strong>What we can observe:</strong> recorded measurement bits, detector parities and logical readout. <strong>What we cannot identify uniquely:</strong> the actual faulty gates, X/Y/Z faults, leakage events or quantum-state trajectory. Decoder predictions below are labeled as inferences.</div><p><a href="/api/ibm-d5-export?format=csv-gzip" download>Download all distance-5 shot records · compressed CSV</a> · <a href="/api/ibm-d5-export" target="_blank" rel="noopener noreferrer">Condition index and provenance · JSON</a></p><p id="d5Coverage" role="status">Loading saved distance-5 hardware experiments.</p><div class="ibm-controls"><label>Saved condition<select id="d5Experiment"></select></label><label>Shot index · starts at 0<input id="d5Shot" type="number" min="0" value="0" style="width:110px"></label><button id="d5Load">Inspect shot</button><button id="d5Next">Next shot</button><a id="d5Csv">Export this condition’s per-shot CSV</a></div><p id="d5ShotStatus" class="ibm-selected" aria-live="polite"></p><p id="d5Batch" class="ibm-note"></p><div class="ibm-grid"><div><h3>Derived detector events in this shot</h3><p>These are parity violations—not identified physical faults.</p><div class="ibm-scroll" style="max-height:310px"><table><thead><tr><th>Detector</th><th>Code coordinates / time</th></tr></thead><tbody id="d5Detectors"></tbody></table></div></div><div><h3>Recorded measurements in this shot</h3><p>Physical sites come from the saved compiled measurement operands. Source labels refer to the theoretical circuit.</p><div class="ibm-scroll" style="max-height:310px"><table><thead><tr><th>Bit index</th><th>Round / stage</th><th>Source qubit</th><th>Physical site</th><th>Recorded bit</th></tr></thead><tbody id="d5Measurements"></tbody></table></div></div></div><p id="d5Provenance" class="ibm-note"></p><details open><summary>Per-shot observations · 50-shot page containing the selected shot</summary><div class="ibm-scroll" style="max-height:330px"><table><thead><tr><th>Shot</th><th>Detector events</th><th>Control wrong bits</th><th>Observed logical flip</th><th>Decoder-predicted flip</th><th>Decoded logical failure</th></tr></thead><tbody id="d5Page"></tbody></table></div></details><details><summary>All distance-5 results · saved hardware summary</summary><p class="ibm-note">Clean-memory conditions and pooled ancilla-study arms are separate. Pooled randomized arms combine schedule variants, not extra independent shots. These are observed circuit outcomes and offline decoding results, not a gate-noise profile.</p><div class="ibm-scroll"><table><thead><tr><th>Study</th><th>Condition</th><th>Arm</th><th>Shots</th><th>Raw logical failures</th><th>Decoded failures</th><th>Detector-event fraction</th></tr></thead><tbody id="d5Summary"></tbody></table></div></details></section>
'''

D5_SCRIPT=r'''
<script>
(()=>{const el=id=>document.getElementById(id),pct=v=>v==null?'—':(100*v).toFixed(2)+'%',bit=v=>v==null?'—':Number(v),add=(body,values)=>{const tr=document.createElement('tr');for(const v of values){const td=document.createElement('td');td.textContent=v;tr.append(td)}body.append(tr);return tr};let loaded=false,ticket=0;
async function read(url){const response=await fetch(url);const data=await response.json();if(!response.ok)throw new Error(data.error||'Saved shots unavailable');return data}
async function inspect(){const current=++ticket;el('d5Load').disabled=true;el('d5ShotStatus').textContent='Reading stored measurements and deriving detector parities; decoding offline…';try{const id=el('d5Experiment').value,shot=Math.max(0,Number(el('d5Shot').value)||0),params=new URLSearchParams({experiment:id,shot}),data=await read('/api/ibm-d5-observed?'+params);if(current!==ticket)return;el('d5Shot').max=data.experiment.shots-1;el('d5Shot').value=data.shot;el('d5Csv').href='/api/ibm-d5-observed?'+new URLSearchParams({experiment:id,format:'csv'});el('d5Csv').download='d5-observed-shots.csv';const s=data.selected,b=data.batch;el('d5ShotStatus').textContent=`${data.experiment.study} · ${data.experiment.basis.toUpperCase()} · ${data.experiment.rounds??'control'} rounds · variant ${data.experiment.variant} · shot ${data.shot}. `+(data.experiment.kind==='control'?`Observed wrong control bits: ${s.control_wrong_bits}. ${data.control_note}`:`Derived detector events: ${s.detector_events}. Observed logical flip: ${bit(s.raw_logical_flip)}. Decoder-predicted flip: ${bit(s.predicted_logical_flip)}. Residual logical failure after decoding: ${bit(s.decoded_logical_failure)}.`);el('d5Batch').textContent=`Stored condition: ${b.shots.toLocaleString()} shots. `+(data.experiment.kind==='control'?`Mean wrong bits per shot: ${b.mean_control_wrong_bits.toFixed(3)}.`:`${b.shots_with_detector_events.toLocaleString()} shots have ≥1 detector event; detector-event fraction ${pct(b.detector_event_fraction)}. Raw logical failures: ${b.raw_logical_failures}; decoded logical failures: ${b.decoded_logical_failures}.`);for(const name of ['d5Detectors','d5Measurements','d5Page'])el(name).replaceChildren();for(const d of data.fired_detectors)add(el('d5Detectors'),['D'+d.detector,d.coordinates.join(', ')]);if(!data.fired_detectors.length)add(el('d5Detectors'),['—',data.experiment.kind==='control'?'No QEC detectors in a SPAM control':'No fired detectors; this does not establish that no physical faults occurred.']);for(const m of data.measurements)add(el('d5Measurements'),[m.index,m.round,m.source_qubit==null?'—':'s'+m.source_qubit,'p'+m.physical_qubit,m.bit]);for(const r of data.page){const tr=add(el('d5Page'),[r.shot,r.detector_events??'—',r.control_wrong_bits??'—',bit(r.raw_logical_flip),bit(r.predicted_logical_flip),bit(r.decoded_logical_failure)]);if(r.shot===data.shot)tr.style.background='#edf5ff';tr.onclick=()=>{el('d5Shot').value=r.shot;inspect()}}el('d5Provenance').textContent=`Job ${data.experiment.job_id} · source ${data.experiment.source} · saved measurements SHA-256 ${data.measurement_sha256}. ${data.inference}`}catch(e){if(current===ticket)el('d5ShotStatus').textContent=e.message}finally{if(current===ticket)el('d5Load').disabled=false}}
el('ibmTab').addEventListener('click',async()=>{if(loaded)return;loaded=true;try{const data=await read('/api/ibm-d5-observed');el('d5Coverage').textContent=data.groups.map(g=>`${g.study}: ${g.conditions} conditions / ${g.shots.toLocaleString()} recorded shots`).join(' · ');for(const g of data.groups){const group=document.createElement('optgroup');group.label=g.study;for(const c of data.cases.filter(c=>c.study===g.study)){const option=document.createElement('option');option.value=c.id;option.textContent=`${c.basis.toUpperCase()} · ${c.rounds??'SPAM control'} rounds · variant ${c.variant} · ${c.shots.toLocaleString()} shots`;group.append(option)}el('d5Experiment').append(group)}el('d5Experiment').value='clean/d5-z-r1';for(const s of data.summaries)add(el('d5Summary'),[s.study,s.condition,s.arm,s.decoded.shots,`${s.raw.failures} (${pct(s.raw.logical_error_per_shot)})`,`${s.decoded.failures} (${pct(s.decoded.logical_error_per_shot)})`,pct(s.decoded.detector_event_fraction)]);await inspect()}catch(e){loaded=false;el('d5Coverage').textContent=e.message}});el('d5Load').onclick=inspect;el('d5Experiment').onchange=()=>{el('d5Shot').value=0;inspect()};el('d5Next').onclick=()=>{el('d5Shot').value=Math.min(Number(el('d5Shot').max),Number(el('d5Shot').value)+1);inspect()};})();
</script>
'''

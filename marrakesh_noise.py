"""Read-only research index. Calibration estimates and hardware outcomes stay distinct."""
import hashlib
import json
import math
from pathlib import Path
from statistics import median
from project_paths import PROJECT_ROOT, RUNS_DIR

ROOT = PROJECT_ROOT


def load_json(path):
    return json.loads(path.read_text())


def routing_evidence():
    """Never display a verified replay against an artifact that has since changed."""
    trace = load_json(Path(__file__).with_name('marrakesh_routing.json'))
    for key, fingerprint in (('artifact','artifact_sha256'), ('calibration_profile','calibration_sha256')):
        path = ROOT / trace[key]
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != trace[fingerprint]:
            raise ValueError('Routing evidence is stale: rebuild with build_marrakesh_evidence.py')
    return trace


def summary(values):
    values = sorted(v for v in values if isinstance(v, (int, float)) and math.isfinite(v))
    return {'count': len(values), 'median': median(values) if values else None,
            'min': min(values) if values else None, 'max': max(values) if values else None}


def noise_evidence():
    profiles, artifacts, studies, missing = [], [], [], []
    out = ROOT / 'output'
    paths = [out / name for name in ('ibm_marrakesh-calibration.json', 'ibm_marrakesh-calibration-20261122.json',
                                    'ibm_fez-calibration.json', 'ibm_kingston-calibration.json')]
    # Read only normalized snapshots. Raw payloads and comparison reports are separate artifacts.
    paths.extend(sorted((out/'noise_profiles').glob('*/ibm_*.json')))
    paths = [path for path in paths if not path.name.endswith('-raw.json')]
    for path in paths:
        if not path.is_file():
            missing.append(str(path.relative_to(ROOT)))
            continue
        d = load_json(path)
        qubits = []
        single = {gate: {row['qubits'][0]: row for row in d['instructions'].get(gate, []) if len(row['qubits']) == 1} for gate in ('sx','x','reset','measure')}
        for q in d['qubits']:
            row = dict(q)
            for gate, values in single.items():
                row[gate+'_error'] = values.get(q['index'], {}).get('error')
                row[gate+'_duration_s'] = values.get(q['index'], {}).get('duration_s')
            qubits.append(row)
        # Reverse CZ signatures are preserved in raw profiles; show each physical pair once.
        cz = {}
        for row in d['instructions'].get('cz', []):
            key = tuple(sorted(row['qubits']))
            cz.setdefault(key, dict(row, qubits=list(key)))
        profiles.append(dict(id=str(path.relative_to(out)), backend=d.get('backend','ibm_marrakesh'),
            calibrated_at=d.get('calibrated_at'), retrieved_at=d.get('retrieved_at'),
            source=str(path.relative_to(ROOT)), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            qubits=qubits, cz=list(cz.values()),
            stats={k:summary(q.get(k) for q in qubits) for k in ('t1_s','t2_s','readout_error','init_error','sx_error')}))
    clean_path = out / 'ibm-clean-memory-hardware.json'
    baseline_path = out / 'ibm-clean-memory-baselines.json'
    baseline = load_json(baseline_path) if baseline_path.is_file() else {}
    clean = load_json(clean_path) if clean_path.is_file() else {}
    clean_rows = []
    for c in clean.get('cases', []):
        row = {k:v for k,v in c.items() if k not in ('measurements','source_circuit')}
        if c.get('kind') == 'control':
            sites = baseline.get('d'+str(c['distance'])+'_layout', {}).get('physical_data_for_controls', [])
            row['physical_readout'] = [{'physical_qubit':q,'wrong_fraction':v} for q,v in zip(sites,c.get('per_qubit_wrong_fraction',[]))]
        else:
            b = next((b for b in baseline.get('cases',[]) if b['id']==c['id']), {})
            row.update({k:b.get(k) for k in ('cz','depth','estimated_asap_duration_s','source_distance','witness_size')})
            row['replay_id'] = 'hw-clean-'+c['id']
        clean_rows.append(row)
    seen_jobs = set()
    manifests = []
    for path in sorted(RUNS_DIR.rglob('manifest.json')):
        d = load_json(path)
        if d.get('backend') != 'ibm_marrakesh':
            continue
        manifests.append(path)
        if d.get('backend') == 'ibm_marrakesh' and d.get('job_id') not in seen_jobs:
            seen_jobs.add(d.get('job_id'))
            studies.append(dict(name=path.parent.name, category='Legacy routed QEC', job_id=d.get('job_id'),
                status='Stored run', shots=d.get('shots'), source=str(path.relative_to(ROOT)), summary=[],
                calibration_date=(d.get('calibration') or {}).get('last_update')))
        for group, category in (('ancilla_experiments','Ancilla preparation'),('additional_experiments','Shot count / decoder prior'),('memory_pilots','Memory pilot')):
            for name, exp in d.get(group,{}).items():
                if exp.get('backend',d.get('backend')) != 'ibm_marrakesh' or exp.get('job_id') in seen_jobs:
                    continue
                seen_jobs.add(exp.get('job_id'))
                rows = exp.get('cases',[])
                studies.append(dict(name=name, category=category, job_id=exp.get('job_id'),status=exp.get('status','Stored'),
                    distance=exp.get('distance'), shots=sum(c.get('shots',0) for c in rows) if rows else exp.get('shots'),
                    circuits=len(rows), source=str(path.relative_to(ROOT)), summary=exp.get('summary',[]),
                    versions=exp.get('versions'), timestamps=(exp.get('job_metrics') or {}).get('timestamps',{}),
                    note='Summary rows pool schedule variants; do not count pooled rows as independent shots.'))
    if clean:
        studies.insert(0,dict(name='Clean memory + SPAM controls', category='Matched memory / controls',
            job_id=clean.get('job_id'), status=clean.get('status'), shots=clean.get('shots_per_case',0)*len(clean_rows),
            circuits=len(clean_rows), calibration_date=clean.get('calibration_date'),source=str(clean_path.relative_to(ROOT)),
            timestamps=clean.get('metrics',{}).get('timestamps',{}), summary=[]))
    # Retain execution-specific snapshots rather than silently replacing them with a later profile.
    for path in manifests:
        d = load_json(path)
        snapshots = [('base',d.get('calibration'))]
        for group in ('additional_experiments','memory_pilots','ancilla_experiments'):
            snapshots.extend((name,exp.get('calibration')) for name,exp in d.get(group,{}).items())
        for name,cal in snapshots:
            if not cal or not cal.get('per_qubit'):
                continue
            qubits = [dict(index=q['physical_qubit'],t1_s=q.get('t1_us')/1e6 if q.get('t1_us') is not None else None,
                t2_s=q.get('t2_us')/1e6 if q.get('t2_us') is not None else None,
                **{k:q.get(k) for k in ('readout_error','init_error','prob_meas0_prep1','prob_meas1_prep0')}) for q in cal['per_qubit']]
            for q in qubits:
                for gate in ('sx','x'):
                    entry=next((g for g in cal.get('other_gates',[]) if g['gate']==gate and g['qubits']==[q['index']]),{})
                    q[gate+'_error']=entry.get('error')
            pairs={}
            for g in cal.get('two_qubit_gates',[]):
                if g['gate']=='cz':
                    key=tuple(sorted(g['qubits']))
                    pairs.setdefault(key,dict(qubits=list(key),error=g.get('error'),duration_s=None))
            profiles.append(dict(id=str(path.relative_to(ROOT))+'#'+name, backend='ibm_marrakesh',
                calibrated_at=cal.get('last_update','Execution snapshot · date unavailable'),retrieved_at=cal.get('retrieved_utc'),
                source=str(path.relative_to(ROOT))+' · calibration '+name,sha256=hashlib.sha256(json.dumps(cal,sort_keys=True).encode()).hexdigest(),
                qubits=qubits,cz=list(pairs.values()),stats={k:summary(q.get(k) for q in qubits) for k in ('t1_s','t2_s','readout_error','init_error','sx_error')}))
    candidates = list(out.glob('*.json')) + list(out.glob('*.qpy')) + list((ROOT/'experiments_data').glob('*'))
    for path in sorted(candidates):
        name=path.name
        if name=='marrakesh-noise-profile-index.json':
            continue
        if not any(t in name for t in ('marrakesh','clean-memory','d9-','ibm-ancilla','ibm-short','ibm-logical','ibm-clean','d5-observed')):
            continue
        category = ('Observed shot evidence' if name.startswith('d5-observed') else 'Hardware outcomes' if name=='ibm-clean-memory-hardware.json' else
                    'Provider calibration' if 'calibration' in name and name.startswith('ibm') else
                    'Compiled circuit' if path.suffix=='.qpy' else
                    'Simulation / compiler study' if name.startswith('d9-') or name=='ibm-clean-memory-baselines.json' else
                    'Figure / topology evidence')
        artifacts.append(dict(path=str(path.relative_to(ROOT)),category=category,bytes=path.stat().st_size,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    for path in manifests:
        for artifact in sorted(path.parent.iterdir()):
            if artifact.is_file() and artifact.suffix in ('.json','.qpy','.stim','.npy'):
                artifacts.append(dict(path=str(artifact.relative_to(ROOT)),category='Hardware run archive',
                    bytes=artifact.stat().st_size,sha256=hashlib.sha256(artifact.read_bytes()).hexdigest()))
    return dict(backend='ibm_marrakesh', profiles=profiles, clean_cases=clean_rows,
        shots_per_clean_case=clean.get('shots_per_case'), clean_job_id=clean.get('job_id'), studies=studies,
        duration_fits=clean.get('duration_fits',[]), artifacts=artifacts,missing=missing,
        limitations=['Calibration error metrics do not uniquely identify a physical Pauli channel.',
            'SPAM controls combine preparation, gate, reset, and readout effects; they do not isolate reset infidelity.',
            'Memory logical failure and detector events depend on routing, code, decoder and circuit duration.',
            'Snapshot differences are descriptive; two dates do not establish a drift process.',
            'Leakage, crosstalk, coherent error, temporal correlations and idle channels need dedicated measurements.'],
        next_measurements=[dict(channel='Readout / SPAM',have='Directional assignment estimates and X/Z controls',need='Repeat |0〉 / |1〉 assignment matrices on selected sites; retain counts, timestamps and confidence intervals.'),
            dict(channel='Relaxation / dephasing',have='Provider T1/T2 snapshots',need='T1, Ramsey and echo delay sweeps with matched idle durations and repetitions.'),
            dict(channel='Single-qubit gates',have='Provider X/SX error and duration',need='Single-qubit randomized benchmarking and coherent-error probes.'),
            dict(channel='CZ / simultaneous operations',have='Per-link reported CZ error and duration',need='Two-qubit and simultaneous benchmarking to test spectator and crosstalk effects.'),
            dict(channel='Reset / leakage',have='Provider init estimates and ancilla-preparation comparisons',need='Repeated reset / conditional preparation tests and leakage-sensitive readout.'),
            dict(channel='QEC validation',have='Matched X/Z memories, controls and ancilla studies',need='Hold out circuits when fitting a model; compare detector rates, correlations and logical outcomes.')])


NOISE_HTML = r'''
<section class="panel ibm-card" id="ibmExactPanel"><h2>Submitted d3 Z-memory · recovered routing</h2>
<div class="ibm-lead"><strong>Question tested:</strong> Can a small surface-code patch preserve a logical Z value through one round of error checks on IBM Marrakesh? This is a quantum memory experiment, not an arbitrary computation. The circuit was run as one condition in a 24-condition hardware job.</div>
<div class="ibm-lead"><h3 style="margin-top:0">What happened on the hardware?</h3><p id="ibmExactOutcome">Loading the saved 1,000-shot condition.</p><p class="ibm-note">Decoding changes the interpretation of the recorded logical outcome. No decoder-directed recovery gates were applied during these hardware shots. The decoder used a source-model noise prior of 0.5%, not a fitted Marrakesh noise channel.</p></div>
<details><summary>What “verified_reconstruction” does—and does not—prove</summary><p>The original run saved the final native circuit as a QPY file, but did not record every compiler pass. We rebuilt its source circuit using the saved initial placement, calibration-filtered graph, optimization level 2 and routing seed 42, while capturing the circuit immediately after routing.</p><p><strong>Native instruction-stream match: true</strong> means the reconstructed final gate names, qubit operands, parameters, classical destinations and global phase match the saved native circuit. <strong>Final-layout match: true</strong> means the state permutation recovered from its SWAPs agrees with the final layout stored in that artifact.</p><p>Together these checks support displaying this compiler routing history for the saved submitted circuit. They do not measure the quantum states, locate real physical faults, certify a noise model, or expose IBM’s pulse-level execution history. Equivalent compiler histories can lead to the same final circuit.</p><p><strong>Qiskit 2.6.1</strong> is the local compiler version used for this verified replay. The job ID identifies the hardware batch; this panel selects its d3 Z-memory, one-round condition. The QPY filename identifies the saved native circuit. SHA-256 is a content fingerprint used to detect changes to that file.</p><pre id="ibmExactFingerprint"></pre></details><p id="ibmExactStatus" role="status">Open the tab to load the routing verification.</p><p id="ibmExactProof" class="ibm-note"></p>
<div class="ibm-controls"><label>Timeline <select id="ibmExactMode"><option value="routing">Verified routing-stage reconstruction</option><option value="native">Saved submitted native instructions</option></select></label><button id="ibmExactPrev">Previous instruction</button><button id="ibmExactNext">Next instruction</button><button id="ibmNextSwap">Next SWAP</button><input id="ibmExactStep" type="range" min="0" max="1" value="0" aria-label="Submitted circuit instruction"></div>
<div class="ibm-legend" aria-label="Routing role colors"><span style="color:#28658c"><strong>Blue:</strong> data state</span><span style="color:#b32437"><strong>Red:</strong> X-check state</span><span style="color:#16816d"><strong>Green:</strong> Z-check state</span><span><strong>White:</strong> unassigned site, or native view with roles hidden</span><span style="color:#8a3ffc"><strong>Purple:</strong> current gate operands</span></div><p><strong>Watch the colors move:</strong> after a complete SWAP, the two circuit-state labels and their role colors exchange physical locations. A data–data SWAP moves two distinct s-labels but both sites remain blue. CZ gates do not exchange colors.</p>
<svg id="ibmExactGraph" role="img" aria-label="Submitted circuit state roles and current gate"></svg>
<div class="ibm-scroll"><table><thead><tr><th>Visual mark</th><th>Meaning</th></tr></thead><tbody><tr><td>Vertex / circle</td><td>One physical superconducting qubit at a fixed chip location. Its fill shows which circuit role it currently carries in the routing view.</td></tr><tr><td>p6 above a vertex</td><td>Physical qubit number 6. This identifier stays at the same vertex throughout routing. Numbering does not encode the role or a |0〉/|1〉 outcome.</td></tr><tr><td>s17 inside a vertex</td><td>Source-circuit qubit/state label 17. It travels through SWAPs. Source labels can be sparse; s17 is not necessarily physical p17.</td></tr><tr><td>Gray edge / line</td><td>An available direct two-qubit hardware connection. The geometry is schematic; edge length is not gate time, error probability or physical distance.</td></tr><tr><td>Purple edge or outline</td><td>The operands of the currently selected instruction. A two-qubit operation highlights its link; a one-qubit gate highlights only its vertex. This is an operation highlight, not a new hardware connection or an error.</td></tr><tr><td>Instruction n / total</td><td>Progress through the selected circuit-stage ordering. This is not elapsed time; independent gates may execute in parallel.</td></tr><tr><td>Numbers on the graph above</td><td>In the separate aggregate hardware graph, edge numbers count CZ uses over the full round. The routing animation does not use those counts as a clock.</td></tr></tbody></table></div><p id="ibmExactInfo" class="ibm-selected" aria-live="polite"></p><p class="ibm-note">Slider 0 is the initial assignment. Step n shows the state labels after instruction n. A role exchange is applied only after a complete SWAP. The native view shows exact saved instructions but omits moving role colors because optimization merges gates across routing operations. Neither slider is a pulse-time schedule.</p><details><summary>Current assignment and verification record</summary><pre id="ibmExactOwners"></pre><p id="ibmExactLimit" class="ibm-note"></p></details><details><summary>Level 1 vs 2 on this same circuit and fixed placement</summary><p class="ibm-note">Both runs use the same filtered graph, native basis, initial placement and seed 42. These counts are computed locally; no hardware job is submitted.</p><div class="ibm-scroll"><table><thead><tr><th>Level</th><th>Routing-stage SWAPs</th><th>Final CZs</th><th>Depth</th><th>Ideal validation shots</th></tr></thead><tbody id="ibmOptCompareRows"></tbody></table></div><pre id="ibmPassList"></pre></details></section>
<section class="panel ibm-card" id="ibmNoisePanel"><div class="eyebrow">TODAY’S RESEARCH OBJECTIVE</div><h2>Build the Marrakesh noise profile</h2><p>Provider estimates, observed hardware outcomes, and model assumptions are separate evidence layers. Nothing here submits QPU work.</p><div class="ibm-controls"><button id="ibmEvidenceRefresh">Refresh evidence index</button><button id="ibmEvidenceExport">Export organized profile JSON</button><span id="ibmEvidenceStatus" role="status"></span></div>
<div class="ibm-controls"><label>Calibration snapshot <select id="ibmProfile"></select></label><label>Map metric <select id="ibmNoiseMetric"><option value="readout_error">Readout error</option><option value="t1_s">T1</option><option value="t2_s">T2</option><option value="sx_error">SX error</option><option value="init_error">Reported initialization error</option><option value="cz">CZ error on links</option></select></label><label><input id="ibmNoisePatch" type="checkbox"> Initial d3 patch only</label></div><p id="ibmNoiseStats" class="ibm-selected"></p><svg id="ibmNoiseGraph" role="img" aria-label="IBM provider calibration metric map"></svg><p id="ibmNoiseLegend" class="ibm-note"></p><p id="ibmProfileProvenance" class="ibm-note"></p>
<details><summary>Per-qubit calibration and differences from the other snapshot</summary><div class="ibm-scroll" style="max-height:360px"><table><thead><tr><th>Physical site</th><th>T1 µs</th><th>T2 µs</th><th>Readout %</th><th>P(0|1) %</th><th>P(1|0) %</th><th>Init %</th><th>SX %</th><th>Δ readout · percentage points</th></tr></thead><tbody id="ibmNoiseQubits"></tbody></table></div></details>
<details><summary>CZ calibration by physical link</summary><div class="ibm-scroll" style="max-height:360px"><table><thead><tr><th>Physical pair</th><th>Reported error %</th><th>Duration ns</th><th>Δ error · percentage points</th></tr></thead><tbody id="ibmNoiseCZ"></tbody></table></div></details>
<h2 style="margin-top:24px">Clean-memory hardware · 20 conditions + 4 controls</h2><p id="ibmCleanSummary" class="ibm-note"></p><div class="ibm-controls"><label>Distance <select id="ibmNoiseDistance"><option value="all">All</option><option value="3">d3</option><option value="5">d5</option></select></label><label>Basis <select id="ibmNoiseBasis"><option value="all">Both</option><option value="x">X</option><option value="z">Z</option></select></label></div><div class="ibm-scroll"><table><thead><tr><th>Condition</th><th>Shots</th><th>Raw failures</th><th>Decoded failures</th><th>Decoded 95% interval</th><th>Detector events</th><th>CZs</th><th>Estimated duration µs</th><th>Replay</th></tr></thead><tbody id="ibmCleanRows"></tbody></table></div>
<details><summary>SPAM controls · physical-site observations</summary><p class="ibm-note">Wrong-bit fractions are combined preparation/readout outcomes, not isolated reset or measurement probabilities. Each control has 1,000 shots; per-site observations from the same shot may be correlated.</p><div class="ibm-scroll"><table><thead><tr><th>Control</th><th>Physical site</th><th>Wrong-bit fraction %</th></tr></thead><tbody id="ibmControlRows"></tbody></table></div></details>
<details><summary>Round-dependent fit diagnostics</summary><p class="ibm-note">Rates below are model fits to memory outcomes, not physical gate error rates. Retain fit warnings; boundary amplitudes leave SPAM unresolved.</p><div class="ibm-scroll"><table><thead><tr><th>Distance / basis</th><th>Metric</th><th>Fitted rate</th><th>Fit p-value</th><th>Interpretation</th></tr></thead><tbody id="ibmFitRows"></tbody></table></div></details>
<h2 style="margin-top:24px">All stored Marrakesh hardware studies</h2><p class="ibm-note">Each job appears once. Ancilla summaries pool schedule variants within an arm; summary rows must not be added to circuit shot totals.</p><div class="ibm-scroll"><table><thead><tr><th>Study</th><th>Category</th><th>Status</th><th>Circuits</th><th>Total shots</th><th>Job</th><th>Source</th></tr></thead><tbody id="ibmStudyRows"></tbody></table></div><details><summary>Ancilla and pilot results · stored summaries</summary><div class="ibm-scroll"><table><thead><tr><th>Study</th><th>Basis / rounds</th><th>Arm</th><th>Shots</th><th>Raw failure %</th><th>Decoded failure %</th><th>95% interval</th></tr></thead><tbody id="ibmAncillaRows"></tbody></table></div></details>
<h2 style="margin-top:24px">What remains to measure</h2><div class="ibm-scroll"><table><thead><tr><th>Channel</th><th>Evidence available</th><th>Next characterization</th></tr></thead><tbody id="ibmPlanRows"></tbody></table></div><p id="ibmNoiseLimits" class="ibm-note"></p>
<details><summary>Research artifact inventory · source paths and fingerprints</summary><p class="ibm-note">Includes calibration, circuit QPYs, hardware results, simulations, compiler audits and figures in the research output folders. Duplicate release bundles, account settings and usage records are excluded. Paths are workspace-relative. Original files are preserved.</p><div class="ibm-scroll" style="max-height:400px"><table><thead><tr><th>Category</th><th>Path</th><th>Bytes</th><th>SHA-256</th></tr></thead><tbody id="ibmArtifactRows"></tbody></table></div></details></section>
'''

NOISE_SCRIPT = r'''
<script>
(() => {
const $n=id=>document.getElementById(id),ns='http://www.w3.org/2000/svg',mk=(tag,a={},text='')=>{const n=document.createElementNS(ns,tag);for(const[k,v]of Object.entries(a))n.setAttribute(k,v);n.textContent=text;return n};
const fmt=(v,scale=1,digits=3)=>v===null||v===undefined?'—':(v*scale).toFixed(digits), pct=v=>v===null||v===undefined?'—':fmt(v,100,2)+'%', td=(tr,text)=>{const cell=document.createElement('td');cell.textContent=text;tr.append(cell);return cell},row=(body,values)=>{const tr=document.createElement('tr');values.forEach(v=>td(tr,v));body.append(tr);return tr};
const pos=q=>{const b=Math.floor(q/40),r=q%40;return r<16?[r,b*4]:r<20?[3+4*(r-16),b*4+1]:r<36?[r-20,b*4+2]:[1+4*(r-36),b*4+3]};
const medianValue=values=>{const a=[...values].sort((x,y)=>x-y),n=a.length;return n%2?a[Math.floor(n/2)]:(a[n/2-1]+a[n/2])/2};
let trace=null,evidence=null;
const colors={data:'#28658c','X check':'#b32437','Z check':'#16816d'};
async function read(url){const r=await fetch(url);if(!r.ok)throw new Error((await r.json()).error||'Evidence unavailable');return r.json()}
function renderExact(){if(!trace)return;const native=$n('ibmExactMode').value==='native',events=native?trace.native_events:trace.events,step=Math.min(Number($n('ibmExactStep').value),events.length);$n('ibmExactStep').max=events.length;$n('ibmExactStep').value=step;$n('ibmNextSwap').disabled=native||!trace.native_stream_matches;const event=events[step-1],owner={...trace.initial_owner};if(!native)for(const e of events.slice(0,step)){if(e.gate==='swap'){const[a,b]=e.qubits;[owner[a],owner[b]]=[owner[b],owner[a]]}}
const nodes=[...new Set([...Object.keys(trace.initial_owner).map(Number),...events.flatMap(e=>e.qubits)])].sort((a,b)=>a-b),points=nodes.map(pos),xmin=Math.min(...points.map(p=>p[0])),ymin=Math.min(...points.map(p=>p[1])),xmax=Math.max(...points.map(p=>p[0])),ymax=Math.max(...points.map(p=>p[1])),p=q=>{const[x,y]=pos(q);return[55+110*(x-xmin),55+110*(y-ymin)]},svg=$n('ibmExactGraph');svg.replaceChildren();svg.setAttribute('viewBox',`0 0 ${110*(xmax-xmin)+110} ${110*(ymax-ymin)+125}`);
for(const edge of trace.hardware_edges){if(!edge.every(q=>nodes.includes(q)))continue;const[x1,y1]=p(edge[0]),[x2,y2]=p(edge[1]);svg.append(mk('line',{x1,y1,x2,y2,stroke:event?.qubits.length===2&&edge.every(q=>event.qubits.includes(q))?'#8a3ffc':'#bbc2cb','stroke-width':event?.qubits.length===2&&edge.every(q=>event.qubits.includes(q))?7:3}))}
for(const q of nodes){const[x,y]=p(q),state=owner[q],role=trace.roles[state],active=event?.qubits.includes(q);svg.append(mk('circle',{cx:x,cy:y,r:24,fill:native?'#fff':colors[role]||'#fff',stroke:active?'#8a3ffc':'#7b8794','stroke-width':active?5:2}));svg.append(mk('text',{x,y:y-33,'text-anchor':'middle','font-size':15},'p'+q));svg.append(mk('text',{x,y:y+5,'text-anchor':'middle','font-size':14,fill:native?'#161616':'#fff'},native?'p'+q:state===undefined||state===null?'free':'s'+state))}
$n('ibmExactInfo').textContent=`${native?'Native ISA':'Routing stage'} · ${step} / ${events.length}. `+(event?`${event.gate.toUpperCase()} on ${event.qubits.map(q=>'p'+q).join(', ')}${event.clbits.length?' → classical '+event.clbits.join(', '):''}. `:'Initial placement. ')+(native?'Role motion is not attributed to optimized native gates.':event?.gate==='swap'?'State labels have exchanged locations.':'Only SWAP changes the displayed role assignment.');if(!native&&event?.gate==='swap'){const[a,b]=event.qubits,[sa,sb]=event.source_states;$n('ibmExactInfo').textContent+=` Before: p${a} carried s${sa} (${trace.roles[sa]||'unassigned'}), p${b} carried s${sb} (${trace.roles[sb]||'unassigned'}). After: p${a} carries s${sb}, p${b} carries s${sa}; colors follow their roles.`;}$n('ibmExactOwners').textContent=native?'Use the verified routing view to follow circuit-state labels.':Object.entries(owner).filter(([p,s])=>s!==null&&s!==undefined).map(([p,s])=>`physical p${p}: source s${s} · ${trace.roles[s]}`).join('\n');$n('ibmExactPrev').disabled=step===0;$n('ibmExactNext').disabled=step===events.length}
async function loadExact(){try{trace=await read('/api/ibm-routing');$n('ibmExactStatus').textContent=`${trace.status} · ${trace.swap_count} SWAPs · ${trace.native_cz} final native CZs · Qiskit ${trace.qiskit_version}`;$n('ibmExactProof').textContent='Step through the verified routing-stage replay below, or switch to the exact saved native instruction sequence.';$n('ibmExactFingerprint').textContent=`Job: ${trace.job_id}\nArtifact: ${trace.artifact}\nArtifact SHA-256: ${trace.artifact_sha256}\nSource SHA-256: ${trace.source_sha256}\nNative instruction-stream match: ${trace.native_stream_matches}\nFinal-layout match: ${trace.final_layout_matches}`;$n('ibmExactLimit').textContent=trace.limitation;$n('ibmOptCompareRows').replaceChildren();for(const c of trace.optimization_comparison||[])row($n('ibmOptCompareRows'),[c.level,c.routing_swaps,c.native_ops.cz,c.depth,c.ideal_validation_shots]);$n('ibmPassList').textContent=(trace.optimization_comparison||[]).map(c=>'Level '+c.level+' executed passes:\n'+c.executed_passes.join(', ')).join('\n\n');if(trace.status!=='verified_reconstruction'){$n('ibmExactMode').value='native';$n('ibmExactMode').options[0].disabled=true}renderExact()}catch(e){$n('ibmExactStatus').textContent=e.message}}
function calibration(){if(!evidence?.profiles.length)return;const profile=evidence.profiles.find(p=>p.id===$n('ibmProfile').value)||evidence.profiles[0],other=evidence.profiles.filter(p=>p.id!==profile.id&&(p.backend||'ibm_marrakesh')===(profile.backend||'ibm_marrakesh')&&String(p.calibrated_at).replace(' ','T')<String(profile.calibrated_at).replace(' ','T')).sort((a,b)=>String(b.calibrated_at).replace(' ','T').localeCompare(String(a.calibrated_at).replace(' ','T')))[0],patch=$n('ibmNoisePatch').checked&&(profile.backend||'ibm_marrakesh')==='ibm_marrakesh',sites=new Set(Object.keys(trace?.initial_owner||{}).map(Number)),rows=profile.qubits.filter(q=>!patch||sites.has(q.index)),metric=$n('ibmNoiseMetric').value,cz=profile.cz.filter(e=>!patch||e.qubits.every(q=>sites.has(q))),values=(metric==='cz'?cz.map(e=>e.error):rows.map(q=>q[metric])).filter(v=>v!==null&&v!==undefined&&Number.isFinite(v)),lo=Math.min(...values),hi=Math.max(...values),color=v=>v===null||v===undefined?'#e0e0e0':`hsl(${(1-(v-lo)/(hi-lo||1))*230} 70% 45%)`,time=metric==='t1_s'||metric==='t2_s',format=v=>time?fmt(v,1e6,1)+' µs':pct(v);
$n('ibmNoisePatch').disabled=(profile.backend||'ibm_marrakesh')!=='ibm_marrakesh';$n('ibmNoiseStats').textContent=`${profile.backend||'ibm_marrakesh'} · ${profile.calibrated_at} · ${rows.length} sites / ${cz.length} links in view. ${metric}: ${values.length} reported values; median ${values.length?format(medianValue(values)):'unavailable'}; range ${values.length?format(lo)+' to '+format(hi):'unavailable'}. ${other?'Differences below are selected snapshot minus '+other.calibrated_at+'.':''}`;$n('ibmNoiseLegend').textContent=`Blue = lower numeric value; red = higher numeric value; gray = unavailable. ${time?'Larger T1/T2 means longer coherence.':'Larger reported error means worse calibration.'} Scale is recomputed for the selected snapshot and scope.`;$n('ibmProfileProvenance').textContent=`Source: ${profile.source} · SHA-256 ${profile.sha256} · retrieved: ${profile.retrieved_at||'not recorded'}. Dates are shown as stored, including their UTC offset.`;
const svg=$n('ibmNoiseGraph');svg.replaceChildren();const points=rows.map(q=>pos(q.index)),xmin=Math.min(...points.map(p=>p[0])),ymin=Math.min(...points.map(p=>p[1])),xmax=Math.max(...points.map(p=>p[0])),ymax=Math.max(...points.map(p=>p[1])),p=q=>{const[x,y]=pos(q);return[35+(x-xmin)*55,35+(y-ymin)*55]};svg.setAttribute('viewBox',`0 0 ${70+(xmax-xmin)*55} ${80+(ymax-ymin)*55}`);for(const e of cz){const[x1,y1]=p(e.qubits[0]),[x2,y2]=p(e.qubits[1]),line=mk('line',{x1,y1,x2,y2,stroke:metric==='cz'?color(e.error):'#c6c6c6','stroke-width':metric==='cz'?6:2});line.append(mk('title',{},`${e.qubits.join('–')}: CZ error ${pct(e.error)}, duration ${fmt(e.duration_s,1e9,1)} ns`));svg.append(line)}for(const q of rows){const[x,y]=p(q.index),c=mk('circle',{cx:x,cy:y,r:11,fill:metric==='cz'?'#fff':color(q[metric]),stroke:'#525252'});c.append(mk('title',{},`p${q.index}: ${metric==='cz'?'inspect a link':format(q[metric])}`));svg.append(c);svg.append(mk('text',{x,y:y-15,'text-anchor':'middle','font-size':13},q.index))}
$n('ibmNoiseQubits').replaceChildren();for(const q of rows){const old=other?.qubits.find(v=>v.index===q.index);row($n('ibmNoiseQubits'),['p'+q.index,fmt(q.t1_s,1e6,1),fmt(q.t2_s,1e6,1),fmt(q.readout_error,100),fmt(q.prob_meas0_prep1,100),fmt(q.prob_meas1_prep0,100),fmt(q.init_error,100),fmt(q.sx_error,100),old?.readout_error!=null&&q.readout_error!=null?fmt(q.readout_error-old.readout_error,100):'—'])}
$n('ibmNoiseCZ').replaceChildren();for(const e of cz){const old=other?.cz.find(v=>v.qubits.join(',')===e.qubits.join(','));row($n('ibmNoiseCZ'),[e.qubits.join('–'),fmt(e.error,100),fmt(e.duration_s,1e9,1),old?.error!=null&&e.error!=null?fmt(e.error-old.error,100):'—'])}}
function cleanRows(){if(!evidence)return;const dist=$n('ibmNoiseDistance').value,basis=$n('ibmNoiseBasis').value,selected=evidence.clean_cases.filter(c=>(dist==='all'||String(c.distance)===dist)&&(basis==='all'||c.basis===basis));$n('ibmCleanRows').replaceChildren();$n('ibmControlRows').replaceChildren();for(const c of selected){if(c.kind==='control'){for(const q of c.physical_readout)row($n('ibmControlRows'),[c.id,'p'+q.physical_qubit,fmt(q.wrong_fraction,100)]);continue}const d=c.decoded||{},raw=c.raw||{},interval=d.wilson_95_interval;const tr=row($n('ibmCleanRows'),[c.id,d.shots||evidence.shots_per_clean_case,`${raw.failures} (${pct(raw.logical_error_per_shot)})`,`${d.failures} (${pct(d.logical_error_per_shot)})`,interval?interval.map(pct).join(' – '):'—',pct(d.detector_event_fraction),c.cz??'—',fmt(c.estimated_asap_duration_s,1e6,2)]);const cell=td(tr,''),button=document.createElement('button');button.textContent='Replay shots';button.onclick=async()=>{selectWorkspace('experiment');selectExperimentView(false);await catalog();await choose(c.replay_id)};cell.append(button)}}
async function loadNoise(){try{evidence=await read('/api/ibm-noise');$n('ibmEvidenceStatus').textContent=`${evidence.profiles.length} calibration snapshots · ${evidence.studies.length} hardware jobs · ${evidence.artifacts.length} indexed artifacts${evidence.missing.length?' · missing: '+evidence.missing.join(', '):''}`;$n('ibmProfile').replaceChildren();for(const p of [...evidence.profiles].reverse()){const option=document.createElement('option');option.value=p.id;option.textContent=(p.backend||'ibm_marrakesh')+' · '+p.calibrated_at;$n('ibmProfile').append(option)}$n('ibmProfile').value=[...evidence.profiles].filter(p=>(p.backend||'ibm_marrakesh')==='ibm_marrakesh').sort((a,b)=>String(b.calibrated_at).replace(' ','T').localeCompare(String(a.calibrated_at).replace(' ','T')))[0]?.id||evidence.profiles[0]?.id;const selectedCase=evidence.clean_cases.find(c=>c.id==='d3-z-r1');if(selectedCase){const d=selectedCase.decoded,r=selectedCase.raw;$n('ibmExactOutcome').textContent=`In ${d.shots.toLocaleString()} shots, the uncorrected logical readout was wrong ${r.failures} times (${pct(r.logical_error_per_shot)}). After offline decoding, ${d.failures} logical failures remained (${pct(d.logical_error_per_shot)}; 95% Wilson interval ${d.wilson_95_interval.map(pct).join('–')}). The detector-event fraction was ${pct(d.detector_event_fraction)} across all detector opportunities. These are circuit-level outcomes, not individual gate error rates.`;}$n('ibmCleanSummary').textContent=`Job ${evidence.clean_job_id} · ${evidence.shots_per_clean_case} shots per condition. Outcomes are hardware observations; native cost and duration columns come from the saved compiler audit. Duration is an estimate, not a measured runtime.`;for(const id of ['ibmStudyRows','ibmAncillaRows','ibmFitRows','ibmPlanRows','ibmArtifactRows'])$n(id).replaceChildren();for(const s of evidence.studies){row($n('ibmStudyRows'),[s.name,s.category,s.status,s.circuits??'—',s.shots??'—',s.job_id||'—',s.source]);for(const c of s.summary||[]){const d=c.decoded||{},r=c.raw||{};row($n('ibmAncillaRows'),[s.name,`${c.basis} / ${c.rounds}`,c.randomized?'Randomized':'Standard',d.shots??'—',pct(r.logical_error_per_shot),pct(d.logical_error_per_shot),d.wilson_95_interval?.map(pct).join(' – ')||'—'])}}for(const f of evidence.duration_fits)row($n('ibmFitRows'),[`d${f.distance} / ${f.basis}`,f.metric,pct(f.rate),fmt(f.approximate_gof_p,1,5),f.interpretation]);for(const p of evidence.next_measurements)row($n('ibmPlanRows'),[p.channel,p.have,p.need]);for(const a of evidence.artifacts)row($n('ibmArtifactRows'),[a.category,a.path,a.bytes,a.sha256]);$n('ibmNoiseLimits').textContent=evidence.limitations.join(' ');calibration();cleanRows()}catch(e){$n('ibmEvidenceStatus').textContent=e.message}}
$n('ibmTab').addEventListener('click',async()=>{if(!trace)await loadExact();if(!evidence)await loadNoise()});$n('ibmExactMode').onchange=()=>{$n('ibmExactStep').value=0;renderExact()};$n('ibmExactStep').oninput=renderExact;$n('ibmExactPrev').onclick=()=>{$n('ibmExactStep').value=Math.max(0,Number($n('ibmExactStep').value)-1);renderExact()};$n('ibmExactNext').onclick=()=>{$n('ibmExactStep').value=Number($n('ibmExactStep').value)+1;renderExact()};$n('ibmNextSwap').onclick=()=>{const start=Number($n('ibmExactStep').value),next=trace.events.findIndex((e,i)=>i>=start&&e.gate==='swap');if(next<0){$n('ibmExactInfo').textContent='No later SWAP; use the slider to inspect remaining instructions.';return}$n('ibmExactStep').value=next+1;renderExact()};for(const id of ['ibmProfile','ibmNoiseMetric','ibmNoisePatch'])$n(id).onchange=calibration;for(const id of ['ibmNoiseDistance','ibmNoiseBasis'])$n(id).onchange=cleanRows;$n('ibmEvidenceRefresh').onclick=loadNoise;$n('ibmEvidenceExport').onclick=()=>{if(!evidence)return;const blob=new Blob([JSON.stringify(evidence,null,2)],{type:'application/json'}),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='ibm-organized-noise-evidence.json';a.click();URL.revokeObjectURL(url)};
})();
</script>
'''

METRIC_GUIDE_HTML = r'''
<details><summary>What each map metric measures—and its impact on QEC</summary><div class="ibm-scroll"><table><thead><tr><th>Metric</th><th>Meaning</th><th>Impact and interpretation</th></tr></thead><tbody>
<tr><td>Readout error · lower is better</td><td>Average wrong-bit assignment in calibration: approximately [P(measured 1 | prepared 0) + P(measured 0 | prepared 1)] / 2. Preparation imperfections can contribute.</td><td>Wrong ancilla bits can create false detector events or obscure real ones. Wrong final data bits can change the logical readout. A 2% value is about 2 wrong assignments per 100 balanced calibration trials, not a 2% logical error rate.</td></tr>
<tr><td>T1 · larger is better · µs</td><td>Energy-relaxation timescale: how long an excited |1〉 population survives before relaxing toward |0〉.</td><td>Gate and idle duration matter relative to T1. In a simple exponential model, excitation survival is exp(−t/T1). For T1 = 100 µs and t = 1 µs, decay probability is about 1%, conditional on starting in |1〉. Relaxation is not a pure symmetric X flip.</td></tr>
<tr><td>T2 · larger is better · µs</td><td>Coherence-decay timescale, including relaxation and dephasing. IBM reports this T2 from a Hahn-echo sequence.</td><td>Loss of phase coherence damages superpositions and encoded information. A simple model gives coherence amplitude exp(−t/T2), not that same number as a Pauli-error probability. Echo T2 is not automatically the unprotected idle or Ramsey T2* of the circuit. Do not add T1 and T2 errors independently; T2 already includes relaxation.</td></tr>
<tr><td>SX error · lower is better</td><td>Benchmark-derived error metric for the square-root-of-X gate, a single-qubit rotation. IBM’s one-qubit benchmarking assumes the same reported error for SX, X and ID.</td><td>Basis changes and SWAP decompositions use single-qubit rotations, so these operations add exposure to error. The scalar metric does not specify whether the noise is coherent, stochastic, X-, Y- or Z-like.</td></tr>
<tr><td>Reported initialization error · lower is better</td><td>Reported residual |1〉 population after the default repetition delay and initialization procedure, starting from an experiment that prepared |1〉.</td><td>Imperfect starting states bias preparation and subsequent checks. This is different from the measured P(1 | prepared 0), which also includes state discrimination. It is not a direct measurement of each mid-circuit reset’s failure probability. Gray means unavailable, not zero.</td></tr>
<tr><td>CZ error on links · lower is better</td><td>Benchmark-derived two-qubit error metric for a connected physical pair. CZ changes the phase of |11〉; it does not swap state locations.</td><td>Faults in check interactions and routing can affect both qubits and propagate through later gates. The reported scalar is not a unique correlated Pauli channel or a logical-failure probability. IBM’s isolated two-qubit benchmark can include a layer of single-qubit Clifford errors; do not blindly add those a second time in a model.</td></tr>
</tbody></table></div><p class="ibm-note">These are calibration estimates with measurement dates, not measured faults in a particular QEC shot. Error values use percent; T1/T2 use microseconds. The map colors encode numeric magnitude: red means worse for error metrics but longer coherence for T1/T2. <a href="https://quantum.cloud.ibm.com/docs/en/ibm-quantum-compute/qpu-information" target="_blank" rel="noopener noreferrer">IBM metric definitions</a> · <a href="https://quantum.cloud.ibm.com/docs/en/guides/calibration-jobs" target="_blank" rel="noopener noreferrer">Calibration versus benchmarking</a></p></details>
'''

PLACEMENT_GUIDE_HTML = r'''
<details><summary>Our compilation recipe: calibration-selected placement, filtered graph, and Target</summary><p><strong>Placement</strong> is the initial assignment of source circuit qubits to physical chip sites. “Calibration-selected” means our research script used reported quality to choose and compare assignments; it is not a special IBM optimization level.</p><p>The script excluded sites with missing or zero T1/T2, readout error above 8%, or reported SX error above 1%. It removed links with reported CZ error above 4%, then retained the largest connected component. For this saved profile, that excluded 25 of 156 sites, leaving a 131-site routing component. These are study thresholds, not IBM hardware-disable flags or universal quality recommendations.</p><p>This <strong>filtered coupling graph</strong> is a software restriction on the chip’s existing links. It does not physically disconnect or rewire the processor. Avoiding a noisy shortcut may force a longer route and more SWAPs.</p><p>Candidate placement search used calibrated path costs and readout costs, then compared actual compiled CZ counts and depth against seeded SABRE proposals. The chosen 17-site initial placement was held fixed across the d3 memory comparisons. Fixing it improves experimental comparability; it can sacrifice the best placement for a particular condition.</p><p>The final preset compilation received <code>coupling_map=restricted</code>, a native basis of CZ/SX/X/RZ plus reset/measure, the chosen <code>initial_layout</code>, optimization level 2, and seed 42. A coupling map tells Qiskit which pairs are allowed; a basis list tells it which gate names to use. Neither provides the complete per-operation calibration model.</p><p>A full <code>backend.target</code> can additionally describe supported instructions on particular qubits, durations, errors and timing constraints. Supplying a Target makes those data available to passes that use them; it does not guarantee every routing decision minimizes physical error or logical failure. In our saved recipe, calibration entered through explicit filtering and placement, not through a full Target supplied to the preset pass manager.</p></details>
<details><summary>How much does a SWAP cost?</summary><p>A SWAP exchanges two quantum states. The standard circuit uses three CNOTs. Translating an isolated SWAP into this CZ/SX basis with a translation-only pass gave <strong>3 CZ + 6 SX</strong> (up to global phase), verified by unitary equivalence. This is a reference decomposition, not the cost guaranteed for every optimized circuit.</p><p>On link p17–p27 in the saved November 22 profile, CZ duration is 68 ns and SX duration is 36 ns on both sites. The three CZs alone require 204 ns. For that isolated decomposition, parallelizing its single-qubit gates gives an idealized gate-time estimate of <strong>312 ns</strong>. This excludes scheduling alignment, surrounding gates, idle exposure, measurement/reset and control constraints. It is not a measured runtime or monetary price.</p><p>Each added operation introduces error exposure and delays other interactions. Qubits that wait can relax or dephase. Reported gate-error scalars do not uniquely determine a SWAP failure probability, so multiplying or adding them does not produce a validated channel. A SWAP also transports the existing error state; imperfect constituent gates can create and propagate additional faults.</p><p>For this experiment, the source has 24 CNOT check interactions, the recovered routing stage has 14 SWAPs, and the final native circuit has 66 CZs. The reference budget 24 + 3 × 14 = 66 matches the total: 2.75 times the two-qubit count of a directly connected 24-CZ implementation. This is count-based overhead accounting, not a one-to-one pulse attribution after optimization. SWAPs on disjoint sites can overlap, so 14 × 312 ns is not the circuit’s elapsed routing time.</p></details>
'''


NOISE_HTML = NOISE_HTML.replace('<div class="ibm-controls"><label>Calibration snapshot', METRIC_GUIDE_HTML + '<div class="ibm-controls"><label>Calibration snapshot', 1)
NOISE_HTML = NOISE_HTML.replace('<div class="ibm-controls"><label>Timeline', PLACEMENT_GUIDE_HTML + '<div class="ibm-controls"><label>Timeline', 1)

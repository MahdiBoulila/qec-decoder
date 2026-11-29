"""Export every saved d5 shot's observations and explicitly labeled decoder inferences."""
import csv
import gzip
import io
import json
from pathlib import Path

from d5_observed import ROOT, observed_catalog, observed_shot


def main():
    catalog=observed_catalog()
    target=ROOT/'output/d5-observed-shot-records.csv.gz'
    partial=target.with_suffix(target.suffix+'.partial')
    summaries=[]
    fields=['experiment','study','job_id','basis','rounds','variant','shot','detector_events',
            'control_wrong_bits','raw_logical_flip','predicted_logical_flip','decoded_logical_failure']
    total=0
    with gzip.open(partial,'wt',encoding='utf-8',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields)
        writer.writeheader()
        for i,c in enumerate(catalog['cases']):
            selected=observed_shot(c['id'],0)
            text=observed_shot(c['id'],0,export=True)
            for row in csv.DictReader(io.StringIO(text)):
                writer.writerow(dict(experiment=c['id'],study=c['study'],job_id=c['job_id'],
                    basis=c['basis'],rounds=c['rounds'],variant=c['variant'],**row))
                total+=1
            summaries.append(dict(**c,batch=selected['batch'],measurement_sha256=selected['measurement_sha256']))
            if (i+1)%12==0:
                print(f'Exported {i+1}/{len(catalog["cases"])} conditions; {total:,} shots',flush=True)
    assert total==sum(g['shots'] for g in catalog['groups'])
    # Validate independent recomputation against stored clean and pooled ancilla reports.
    for saved in catalog['summaries']:
        group=[s for s in summaries if s['study']==saved['study'] and s['basis']==saved['basis']
               and s['rounds']==saved['rounds'] and s['kind']=='memory'
               and bool(s['variant'])==(saved['arm']!='Standard')]
        assert sum(s['batch']['raw_logical_failures'] for s in group)==saved['raw']['failures']
        assert sum(s['batch']['decoded_logical_failures'] for s in group)==saved['decoded']['failures']
    partial.replace(target)
    index=dict(backend=catalog['backend'],physical_faults_identified=False,
        interpretation=catalog['interpretation'],shot_count=total,condition_count=len(summaries),
        csv=str(target.relative_to(ROOT)),groups=catalog['groups'],conditions=summaries,
        limitation='Observed logical flip and detector events are circuit-derived quantities. predicted_logical_flip and decoded_logical_failure use ordinary offline PyMatching with the saved source-model prior. They are not physical-fault labels. Control mismatches do not isolate their cause.')
    (ROOT/'output/d5-observed-shot-index.json').write_text(json.dumps(index,indent=2)+'\n')
    print(f'Complete: {total:,} observed shots; stored summary counts reproduced',flush=True)


if __name__=='__main__':
    main()

"""Verify evidence identity, routing permutations, and hardware-data accounting."""
import hashlib
import json
from pathlib import Path
import unittest

from marrakesh_noise import ROOT, noise_evidence


class MarrakeshEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (ROOT/'output/ibm-clean-memory-hardware.json').is_file():
            raise unittest.SkipTest('Research archives are not bundled in this checkout')
        cls.trace=json.loads(Path(__file__).with_name('marrakesh_routing.json').read_text())
        cls.evidence=noise_evidence()

    def test_saved_native_identity_and_final_permutation(self):
        t=self.trace
        self.assertEqual(t['status'],'verified_reconstruction')
        self.assertTrue(t['native_stream_matches'] and t['final_layout_matches'])
        self.assertEqual(hashlib.sha256((ROOT/t['artifact']).read_bytes()).hexdigest(),t['artifact_sha256'])
        owner={int(k):v for k,v in t['initial_owner'].items()}
        swaps=0
        links={tuple(e) for e in t['hardware_edges']}
        for e in t['events']:
            self.assertEqual([owner.get(p) for p in e['qubits']],e['source_states'])
            if e['gate']=='swap':
                a,b=e['qubits']
                self.assertIn(tuple(sorted((a,b))),links)
                owner[a],owner[b]=owner.get(b),owner.get(a)
                swaps+=1
        self.assertEqual(swaps,14)
        self.assertEqual({str(p):q for p,q in owner.items() if q is not None},t['final_owner'])
        self.assertEqual(sum(e['gate']=='cz' for e in t['native_events']),66)
        self.assertEqual(list(t['roles'].values()).count('data'),9)

    def test_hardware_counts_and_controls_are_separate(self):
        e=self.evidence
        memories=[c for c in e['clean_cases'] if c['kind']=='memory']
        controls=[c for c in e['clean_cases'] if c['kind']=='control']
        self.assertEqual(len(memories),20)
        self.assertEqual(len(controls),4)
        self.assertEqual(sum(c['decoded']['shots'] for c in memories),20000)
        case=next(c for c in memories if c['id']=='d3-z-r1')
        self.assertEqual((case['raw']['failures'],case['decoded']['failures']),(166,105))
        for c in controls:
            self.assertEqual(len(c['physical_readout']),c['distance']**2)
            self.assertEqual([q['wrong_fraction'] for q in c['physical_readout']],c['per_qubit_wrong_fraction'])
        jobs=[s['job_id'] for s in e['studies'] if s.get('job_id')]
        self.assertEqual(len(jobs),len(set(jobs)))

    def test_evidence_export_omits_credentials_and_raw_blobs(self):
        forbidden={'instance','token','api_key','isa_qpy_base64','measurements','source_circuit'}
        def walk(value):
            if isinstance(value,dict):
                self.assertFalse(forbidden.intersection(value))
                for v in value.values():walk(v)
            elif isinstance(value,list):
                for v in value:walk(v)
        walk(self.evidence)
        for p in self.evidence['profiles']:
            self.assertEqual(len(p['qubits']),156)
            self.assertEqual(len({tuple(c['qubits']) for c in p['cz']}),len(p['cz']))


if __name__=='__main__':
    unittest.main()

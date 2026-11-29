"""Verify units, missingness, sentinel handling and physical-component pairing."""
import unittest

from noise_profiles import compare, normalize, scaled, stats, values


class NoiseProfileTests(unittest.TestCase):
    """Keep calibration comparison tests independent of IBM credentials/network."""

    def profile(self, qubits, cz=()):
        """Build a minimal normalized profile with explicitly identified sites."""
        return {'backend': 'test', 'qubits': qubits, 'instructions': {'cz': list(cz)},
                'coupling_edges': [r['qubits'] for r in cz]}

    def test_explicit_units_and_unreported_values(self):
        self.assertEqual(scaled({'value': 250, 'unit': 'us'}, {'us': 1e-6}), .00025)
        self.assertIsNone(scaled({'value': 250, 'unit': 'unknown'}, {'us': 1e-6}))
        raw = {'last_update_date': '2026-11-28', 'qubits': [[
            {'name': 'T1', 'value': 100, 'unit': 'us', 'date': '2026-11-28'},
            {'name': 'readout_error', 'value': 0., 'unit': ''}]], 'gates': []}
        p = normalize(raw, 'test', 1, 'now')
        self.assertAlmostEqual(p['qubits'][0]['t1_s'], .0001)
        self.assertIsNone(p['qubits'][0]['t2_s'])
        self.assertEqual(p['qubits'][0]['readout_error'], 0)
        self.assertEqual(p['qubits'][0]['updated_at']['T1'], '2026-11-28')

    def test_match_ids_instead_of_list_positions(self):
        old = self.profile([{'index': 0, 't1_s': 10}, {'index': 1, 't1_s': 30}])
        new = self.profile([{'index': 1, 't1_s': 31}, {'index': 0, 't1_s': 12}])
        rows = compare(old, new)['metrics']['t1_s']['paired']
        self.assertEqual([(r['component'], r['change']) for r in rows], [('0', 2), ('1', 1)])

    def test_missing_and_sentinel_are_not_clean_errors(self):
        d = {'0': None, '1': 1., '2': .01, '3': 0.}
        result = stats(d, 'sx_error')
        self.assertEqual((result['missing'], result['flagged'], result['usable']), (1, 1, 2))
        self.assertEqual(result['median'], .005)
        a = self.profile([{'index': 0, 'readout_error': None}, {'index': 1, 'readout_error': 1}])
        b = self.profile([{'index': 0, 'readout_error': .02}, {'index': 1, 'readout_error': .03}])
        self.assertEqual(compare(a, b)['metrics']['readout_error']['paired'], [])

    def test_reverse_cz_signatures_collapse_by_pair(self):
        a = self.profile([], [{'qubits': [1, 0], 'error': .03}, {'qubits': [0, 1], 'error': .02}])
        b = self.profile([], [{'qubits': [0, 1], 'error': .01}, {'qubits': [1, 2], 'error': .02}])
        self.assertEqual(values(a, 'cz_error'), {'0-1': .03})
        result = compare(a, b)
        self.assertAlmostEqual(result['metrics']['cz_error']['paired'][0]['change'], -.02)
        self.assertEqual(result['metrics']['cz_error']['added'], ['1-2'])
        self.assertEqual(result['coupling']['before'], 1)
        self.assertEqual(result['coupling']['added'], [[1, 2]])


if __name__ == '__main__':
    unittest.main()

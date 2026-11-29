"""Check archive integrity and preserve IBM register, sweep and bit ordering."""
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from qiskit.primitives import BitArray
from ibm_archive import write_archive, load_register, catalog, safe_id, pull_job


class ArchiveTests(unittest.TestCase):
    def test_multiregister_sweep_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder:
            bits = BitArray.from_bool_array(np.random.default_rng(42).integers(0, 2, (2, 7, 13)).astype(bool), order='little')
            path = write_archive('test-job', [{'registers': {'a': bits, 'b': bits}}], root=folder)
            restored = load_register('test-job', register='a', root=folder)
            np.testing.assert_array_equal(bits.array, restored.array)
            self.assertEqual(restored.shape, (2,))
            self.assertEqual(restored[1].get_bitstrings(), bits[1].get_bitstrings())
            with self.assertRaises(ValueError):
                load_register('test-job', root=folder)
            self.assertEqual(catalog(folder)[0]['pubs'][0]['registers']['a']['num_shots'], 7)
            self.assertNotIn('data', catalog(folder)[0]['pubs'][0]['registers']['a'])
            # A second pull preserves the original bytes rather than overwriting history.
            before = path.read_bytes()
            write_archive('test-job', [], root=folder)
            self.assertEqual(path.read_bytes(), before)

    def test_corruption_and_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            bits = BitArray.from_samples(['001', '110'])
            path = write_archive('test', [{'registers': {'meas': bits}}], root=folder)
            doc = json.loads(path.read_text())
            doc['pubs'][0]['registers']['meas']['sha256'] = 'wrong'
            path.write_text(json.dumps(doc))
            with self.assertRaisesRegex(ValueError, 'checksum'):
                load_register('test', root=folder)
        for bad in ('../secret', 'a/b', 'a\\b', ''):
            with self.assertRaises(ValueError):
                safe_id(bad)

    def test_pending_jobs_do_not_fetch_results(self):
        class Job:
            def status(self):
                return 'QUEUED'
            def result(self):
                raise AssertionError('Should not block on pending work')
        class Service:
            def job(self, identifier):
                return Job()
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, 'completed'):
                pull_job(Service(), 'test', root=folder)
            self.assertFalse(list(Path(folder).iterdir()))


if __name__ == '__main__':
    unittest.main()

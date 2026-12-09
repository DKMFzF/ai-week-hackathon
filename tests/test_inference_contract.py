import json
import unittest

import numpy as np

from apps.service.inference import InferenceService
from docs.case02_reference import POSITIONS, forward_s, nominal_matrix


class InferenceContractTests(unittest.TestCase):
    def setUp(self):
        self.matrix = nominal_matrix()
        self.file = (b'# Hz S RI R 50\n'
                     b'12630000000 0.1 0.2 0.3 0.4 0.3 0.4 0.1 0.2\n'
                     b'12830000000 0.2 0.1 0.4 0.3 0.4 0.3 0.2 0.1\n')
        self.service = InferenceService(methods={
            'fixed': lambda f, s: (self.matrix, 6000.0, {'source': 'fixed'}),
            'alternative': lambda f, s: (self.matrix, 6200.0, {'source': 'alternative'}),
            'bad_q': lambda f, s: (self.matrix, -1.0, {}),
            'nan_q': lambda f, s: (self.matrix, float('nan'), {}),
            'bad_matrix': lambda f, s: (np.zeros((2, 2)), 6000.0, {}),
        })

    def test_file_result_is_json_and_reconstructed_on_original_grid(self):
        result = self.service.infer_bytes(self.file, method='fixed')
        self.assertEqual(result['status'], 'ok')
        self.assertIsNone(result['error'])
        self.assertEqual(result['validation']['confidence'], 'unknown')
        self.assertEqual(result['result']['frequencies_hz'], [12630000000.0, 12830000000.0])
        self.assertEqual(np.shape(result['result']['M']), (14, 14))
        self.assertEqual(np.shape(result['result']['s_reconstructed']['real']), (2, 2, 2))
        self.assertEqual(len(result['provenance']['input_sha256']), 64)
        json.dumps(result, allow_nan=False)

    def test_swapping_methods_preserves_contract(self):
        first = self.service.infer_bytes(self.file, method='fixed')
        second = self.service.infer_bytes(self.file, method='alternative')
        self.assertEqual(first.keys(), second.keys())
        self.assertEqual(first['result'].keys(), second['result'].keys())
        self.assertEqual(first['validation'].keys(), second['validation'].keys())
        self.assertEqual(first['status'], 'ok')
        self.assertEqual(second['status'], 'ok')
        self.assertNotEqual(first['result']['Q'], second['result']['Q'])

    def test_invalid_inputs_and_method_are_structured(self):
        for content, method, code in ((b'', 'fixed', 'invalid_input'),
                                      (b'not touchstone', 'fixed', 'invalid_input'),
                                      (self.file, 'missing', 'unsupported_method')):
            result = self.service.infer_bytes(content, method=method)
            self.assertEqual(result['status'], 'error')
            self.assertIsNone(result['result'])
            self.assertEqual(result['error']['code'], code)
            json.dumps(result, allow_nan=False)

    def test_invalid_method_output_is_not_accepted(self):
        for method in ('bad_q', 'nan_q', 'bad_matrix'):
            result = self.service.infer_bytes(self.file, method=method)
            self.assertEqual(result['status'], 'error')
            self.assertIsNone(result['result'])
            self.assertEqual(result['error']['code'], 'method_failed')

    def test_standalone_evolution_uses_no_checkpoint(self):
        frequencies = np.array([12.7e9, 12.73e9, 12.76e9])
        observed = forward_s(frequencies, self.matrix, 6000.0)
        center = np.array([self.matrix[i, j] for i, j in POSITIONS] + [np.log(6000.)])
        service = InferenceService(bounds=(center - 0.1, center + 0.1),
                                   method_options={'de_nominal': {'maxiter': 0, 'popsize': 1}})
        result = service.infer_arrays(frequencies, observed, method='de_nominal')
        self.assertEqual(result['status'], 'ok')
        self.assertIsNone(result['provenance']['model_sha256'])
        self.assertEqual(result['diagnostics']['method']['initialization'], 'nominal')
        self.assertLess(result['validation']['response_rmse'], 1e-10)
        json.dumps(result, allow_nan=False)

    def test_invalid_method_options_are_rejected(self):
        with self.assertRaises(ValueError):
            InferenceService(method_options={'cnn_trf': {'unsupported': 1}})


if __name__ == '__main__':
    unittest.main()

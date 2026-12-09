import unittest
from unittest.mock import patch

import numpy as np

from modules.extract_mq.module import load_passport, run


class ExtractMqValidationTests(unittest.TestCase):
    def setUp(self):
        self.inputs = {'s_params': {'f_hz': [12.7e9, 12.73e9],
                                    's': np.zeros((2, 2, 2), dtype=complex)},
                       'topology_id': 'case02_12', 'source': 'synthetic'}

    def test_mismatched_complex_components_are_rejected(self):
        self.inputs['s_params']['s'] = {'real': np.zeros((2, 2, 2)), 'imag': 0}
        response = run(self.inputs, {}, load_passport())
        self.assertEqual(response['error']['code'], 'invalid_input')
        self.assertIsNone(response['coupling_matrix'])

    def test_invalid_passport_range_is_not_accepted(self):
        passport = load_passport()
        passport['param_ranges'] = {'Q': [float('nan'), 10000]}
        fake = {'status': 'ok', 'method': {'name': 'cnn', 'version': '1.0'},
                'result': {'M': np.zeros((14, 14)).tolist(), 'Q': 6000}, 'error': None}
        with patch('modules.extract_mq.module.InferenceService') as service:
            service.return_value.infer_arrays.return_value = fake
            response = run(self.inputs, {'method': 'cnn'}, passport)
        self.assertEqual(response['error']['code'], 'invalid_input')
        self.assertIsNone(response['coupling_matrix'])

    def test_invalid_stability_config_is_structured(self):
        fake = {'status': 'ok', 'method': {'name': 'cnn', 'version': '1.0'},
                'result': {'M': np.zeros((14, 14)).tolist(), 'Q': 6000},
                'validation': {'response_rmse': 0}, 'error': None}
        with patch('modules.extract_mq.module.InferenceService') as service:
            service.return_value.infer_arrays.return_value = fake
            response = run(self.inputs, {'method': 'cnn', 'stability': 'invalid'}, load_passport())
        self.assertEqual(response['error']['code'], 'invalid_input')
        self.assertIsNone(response['coupling_matrix'])


if __name__ == '__main__':
    unittest.main()

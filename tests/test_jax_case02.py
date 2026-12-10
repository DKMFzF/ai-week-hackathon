"""Проверки физического слоя исследовательского JAX-метода."""

import importlib.util
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec('jax') and importlib.util.find_spec('flax'),
                     'JAX и Flax не установлены')
class JaxCase02Tests(unittest.TestCase):
    def test_jax_response_matches_reference_on_original_grid(self):
        import jax
        jax.config.update('jax_enable_x64', True)
        from docs.case02_reference import forward_s
        from modules.extract_mq.jax_case02 import physics

        f = np.linspace(12.627912e9, 12.832914e9, 51)
        z = np.linspace(-0.2, 0.2, 30)
        x, q = physics.z_to_params(z)
        reference = forward_s(f, physics.to_matrix(x), float(q))
        actual = np.asarray(physics.response(z, physics.omega(f)))
        np.testing.assert_allclose(actual, reference[:, [0, 1, 1], [0, 0, 1]], rtol=1e-8, atol=1e-8)

    def test_cnn_rejects_input_without_training_grid_coverage(self):
        from modules.extract_mq.jax_case02.adapter import extract

        with self.assertRaisesRegex(ValueError, 'не покрывает'):
            extract(np.array([12.7e9, 12.8e9]), np.zeros((2, 2, 2)),
                    method='jax_m1', checkpoint='unused.npz')

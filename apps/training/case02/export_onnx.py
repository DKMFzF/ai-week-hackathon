"""Экспорт CNN с денормировкой и проверкой совпадения с PyTorch."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from apps.training.case02.model import InverseCNN
from docs.case02_reference import POSITIONS


class ExportModel(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        self.model = InverseCNN()
        self.model.load_state_dict(checkpoint['state_dict'])
        self.register_buffer('mean', checkpoint['target_mean'])
        self.register_buffer('std', checkpoint['target_std'])
        basis = torch.zeros(29, 14, 14)
        for k, (i, j) in enumerate(POSITIONS):
            basis[k, i, j] = basis[k, j, i] = 1
        self.register_buffer('basis', basis)

    def forward(self, s_channels):
        values = self.model(s_channels) * self.std + self.mean
        matrix = torch.matmul(values[:, :29], self.basis.reshape(29, 196)).reshape(-1, 14, 14)
        return matrix, torch.exp(values[:, 29])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model = ExportModel(checkpoint).eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sample = torch.zeros(2, 6, 256, dtype=torch.float32)
    torch.onnx.export(model, (sample,), args.output, input_names=['s_channels'],
                      output_names=['M', 'Q'], opset_version=17, dynamo=False,
                      dynamic_axes={'s_channels': {0: 'batch'}, 'M': {0: 'batch'}, 'Q': {0: 'batch'}})
    onnx.checker.check_model(onnx.load(args.output))
    session = ort.InferenceSession(str(args.output), providers=['CPUExecutionProvider'])
    rng = np.random.default_rng(42)
    sample = rng.normal(size=(2, 6, 256)).astype(np.float32)
    with torch.no_grad():
        expected = model(torch.from_numpy(sample))
    actual = session.run(None, {'s_channels': sample})
    for name, actual_value, expected_value in zip(('M', 'Q'), actual, expected):
        np.testing.assert_allclose(actual_value, expected_value.numpy(), rtol=1e-4, atol=1e-5,
                                   err_msg=f'ONNX {name} не совпадает с PyTorch')
    metadata = {'checkpoint': str(args.checkpoint), 'onnx': str(args.output),
                'input': {'name': 's_channels', 'shape': ['batch', 6, 256], 'dtype': 'float32',
                          'channels': ['S11.real', 'S11.imag', 'S21.real', 'S21.imag', 'S22.real', 'S22.imag'],
                          'frequencies_hz': checkpoint['frequencies_hz']},
                'outputs': {'M': ['batch', 14, 14], 'Q': ['batch']},
                'note': 'Частотную интерполяцию и восстановление S выполняет вызывающий код.'}
    metadata_path = args.output.with_suffix('.json')
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(f'ONNX сохранён: {args.output}; метаданные: {metadata_path}; сравнение с PyTorch пройдено')


if __name__ == '__main__':
    main()

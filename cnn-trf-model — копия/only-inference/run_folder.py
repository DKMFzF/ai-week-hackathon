import argparse
import tempfile
from pathlib import Path
import numpy as np
import skrf as rf
import torch
from scipy.interpolate import CubicSpline

import case02_reference as ref
import inference as inf
from model import decode_parameters


def to_256_s2p(s2p_path: Path, tmp_dir: Path) -> Path:
    f_hz, s = ref.read_s2p(s2p_path)
    if len(f_hz) == inf.EXPECTED_FREQUENCIES:
        return s2p_path
    f_256 = np.linspace(f_hz[0], f_hz[-1], inf.EXPECTED_FREQUENCIES)
    s_256 = CubicSpline(f_hz, s, axis=0)(f_256)
    tmp_path = tmp_dir / s2p_path.name
    rf.Network(frequency=rf.Frequency.from_f(f_256, unit="hz"), s=s_256).write_touchstone(
        str(tmp_path.with_suffix(""))
    )
    return tmp_path


def process_one(s2p_file: Path, out_npz: Path, max_nfev: int, prior_weight: float) -> None:
    f_hz, _ = ref.read_s2p(s2p_file)

    with tempfile.TemporaryDirectory() as tmp:
        model_input_path = to_256_s2p(s2p_file, Path(tmp))
        x, f_256 = inf.prepare_s2p_input(model_input_path)
        model, y_mean, y_std = inf.load_model()

        with torch.inference_mode():
            pred_norm = model(x)

        opt = inf.refine_single(
            prediction_norm=pred_norm[0],
            x=x,
            f_hz=f_256,
            y_mean=y_mean,
            y_std=y_std,
            max_nfev=max_nfev,
            prior_weight=prior_weight,
        )

    params = np.asarray(opt["params"], dtype=np.float64)
    m, q = decode_parameters(params)
    ref.validate_parameters(m, q)
    s_pred = ref.forward_s(f_hz, m, q)
    m_vec = np.array([m[i, j] for i, j in ref.POSITIONS], dtype=np.float64)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        f_hz=f_hz,
        m=m,
        m_vec=m_vec,
        q=np.float64(q),
        s_pred=s_pred,
    )


def main():
    parser = argparse.ArgumentParser(description="Инференс всех .s2p файлов из папки в .npz")
    parser.add_argument("in_dir", type=Path, help="Папка с .s2p файлами")
    parser.add_argument("out_dir", type=Path, help="Папка для выходных .npz файлов")
    parser.add_argument("--max-nfev", type=int, default=100)
    parser.add_argument("--prior-weight", type=float, default=1e-4)
    args = parser.parse_args()

    files = sorted(p for p in args.in_dir.iterdir() if p.is_file() and p.suffix.lower() == ".s2p")
    for s2p_file in files:
        out_npz = args.out_dir / f"{s2p_file.stem}.npz"
        process_one(s2p_file, out_npz, args.max_nfev, args.prior_weight)


if __name__ == "__main__":
    main()
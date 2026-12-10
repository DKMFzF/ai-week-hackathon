"""Проверки разбора и валидации .s2p."""

from pathlib import Path

import pytest

from app.analysis import S2PError, parse_s2p, validate_s2p

FIXTURES = Path(__file__).parent / "fixtures"
SAMPLE = FIXTURES / "ku-12-channel-3.s2p"


def sample_data():
    return parse_s2p(SAMPLE.read_bytes())


def test_sample_parses_to_two_port_grid() -> None:
    data = sample_data()

    assert data.n_ports == 2
    assert data.n_points == 401
    assert data.frequencies_hz[0] == pytest.approx(12.60e9)
    assert data.frequencies_hz[-1] == pytest.approx(12.86e9)
    assert data.s.shape == (401, 2, 2)


def test_sample_passes_validation() -> None:
    data = sample_data()

    validate_s2p(data, f0_hz=12.73e9, bw_hz=36e6)


def test_validation_reports_band_not_covered() -> None:
    data = sample_data()

    with pytest.raises(S2PError) as error:
        validate_s2p(data, f0_hz=12.73e9, bw_hz=600e6)

    assert any("покрывает" in issue for issue in error.value.issues)


def test_validate_rejects_non_increasing_frequencies() -> None:
    data = sample_data()
    data.frequencies_hz[10] = data.frequencies_hz[9]

    with pytest.raises(S2PError) as error:
        validate_s2p(data, f0_hz=12.73e9, bw_hz=36e6)

    assert any("возрастать" in issue for issue in error.value.issues)


def test_parse_supports_ma_and_db_formats() -> None:
    ma = "# GHZ S MA R 50\n12.7 0.5 -90 0.25 0 0.25 0 0.5 -90\n12.8 0.5 0 0.5 0 0.5 0 0.5 0\n"
    db = "# GHZ S DB R 50\n12.7 -6.0206 -90 -12.0412 0 -12.0412 0 -6.0206 -90\n"
    db += "12.8 -6.0206 0 -6.0206 0 -6.0206 0 -6.0206 0\n"

    ma_data = parse_s2p(ma)
    db_data = parse_s2p(db)

    assert ma_data.data_format == "MA"
    assert abs(ma_data.s[0, 0, 0]) == pytest.approx(0.5)
    assert db_data.data_format == "DB"
    assert abs(db_data.s[0, 1, 0]) == pytest.approx(0.25, rel=1e-4)


def test_parse_rejects_incomplete_point() -> None:
    with pytest.raises(S2PError) as error:
        parse_s2p("# HZ S RI R 50\n1e9 0 0 1 0\n")

    assert any("меньше двух" in issue for issue in error.value.issues)


def test_parse_rejects_non_s_parameters() -> None:
    with pytest.raises(S2PError) as error:
        parse_s2p("# HZ Y RI R 50\n1e9 0 0 1 0 1 0 0 0\n2e9 0 0 1 0 1 0 0 0\n")

    assert any("S-параметры" in issue for issue in error.value.issues)


def test_parse_stops_at_noise_block() -> None:
    content = (
        "# HZ S RI R 50\n"
        "1e9 0 0 1 0 1 0 0 0\n"
        "2e9 0 0 1 0 1 0 0 0\n"
        "NOISE 1e9 0 0 0\n"
        "3e9 0 0 1 0 1 0 0 0\n"
    )

    data = parse_s2p(content)

    assert data.n_points == 2

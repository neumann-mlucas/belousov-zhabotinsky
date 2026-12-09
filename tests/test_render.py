import pytest

from belousov_zhabotinsky.functions import update_bz, update_ch, update_fn, update_gs
from belousov_zhabotinsky.render import parse_args


@pytest.mark.parametrize(
    ("flag", "update", "dim"),
    [
        ([], update_bz, 3),
        (["--cahn-hillard"], update_ch, 1),
        (["--fitzhugh-nagumo"], update_fn, 2),
        (["--gray-scott"], update_gs, 2),
    ],
)
def test_parse_args_selects_model(monkeypatch, flag, update, dim):
    monkeypatch.setattr("sys.argv", ["belousov-zhabotinsky", *flag])
    args = parse_args()
    assert args.update_grid is update
    assert args.dim == dim
    assert len(args.coefficients) == dim
    assert len(args.asciis) == 10
    assert all(1 <= c <= 7 for c in args.colors)


def test_gray_scott_forces_perturbation(monkeypatch):
    monkeypatch.setattr("sys.argv", ["belousov-zhabotinsky", "--gray-scott"])
    assert parse_args().add_perturbation


def test_custom_coefficients_override_defaults(monkeypatch):
    argv = ["belousov-zhabotinsky", "-coef", "0.5", "0.6", "0.7"]
    monkeypatch.setattr("sys.argv", argv)
    assert tuple(parse_args().coefficients) == (0.5, 0.6, 0.7)


def test_char_indices_match_int_truncation_and_list_wrap():
    import numpy as np

    from belousov_zhabotinsky.render import char_indices

    values = np.array([[0.0, 0.05, 0.99, 0.5, -0.05, -0.55, -0.99]])
    want = [list(range(10))[int(v * 10)] for v in values[0]]
    assert char_indices(values[np.newaxis]).tolist() == [want]

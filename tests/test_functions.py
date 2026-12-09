import numpy as np
import pytest

from belousov_zhabotinsky.functions import (
    add_perturbation,
    apply_convolution,
    apply_gaussian_laplacian,
    apply_laplacian,
    calc_bz,
    init_grid,
    rotate_grid,
    update_bz,
    update_ch,
    update_fn,
    update_gs,
    variable_coefficients,
)

SIZE = (3, 24, 32)


def test_init_grid_shape_and_range():
    grid = init_grid(SIZE, symmetry=1)
    assert grid.shape == SIZE
    assert grid.min() >= 0
    assert grid.max() <= 1


def test_rotate_grid_without_symmetry_is_identity():
    grid = np.random.default_rng(0).random((16, 16))
    np.testing.assert_allclose(rotate_grid(grid, 1), grid)


def test_convolution_keeps_uniform_grid():
    grid = np.full(SIZE, 0.3)
    np.testing.assert_allclose(apply_convolution(grid, SIZE), grid)


def test_laplacian_of_uniform_grid_is_zero():
    size = (2, 24, 32)
    grid = np.full(size, 0.3)
    np.testing.assert_allclose(apply_laplacian(grid, size), 0, atol=1e-12)


def test_bz_reaction_is_zero_at_equal_concentrations():
    grid = np.full(SIZE, 0.5)
    np.testing.assert_allclose(calc_bz(grid, SIZE), 0)


def test_add_perturbation_sets_center_block():
    grid = add_perturbation(np.ones(SIZE), SIZE)
    _, height, width = SIZE
    center = grid[:, height // 2, width // 2]
    np.testing.assert_allclose(center, [1 / 2, 1 / 3, 1 / 4])
    np.testing.assert_allclose(grid[:, 0, 0], 0.05)


def test_variable_coefficients_shape():
    coefficients = variable_coefficients((1.0, 1.0, 1.0), SIZE)
    assert coefficients.shape == SIZE
    np.testing.assert_allclose(coefficients[1:], 1.0)


@pytest.mark.parametrize(
    ("update", "dim", "coefficients", "low", "high"),
    [
        (update_bz, 3, (1.0, 1.0, 1.0), 0, 0.99),
        (update_ch, 1, (0.05,), -0.99, 0.99),
        (update_fn, 2, (-0.005, 10), 0, 0.99),
        (update_gs, 2, (0.0374, 0.0584), 0, 0.99),
    ],
)
def test_update_keeps_shape_and_bounds(update, dim, coefficients, low, high):
    size = (dim, 24, 32)
    grid = init_grid(size, symmetry=1)
    for _ in range(5):
        grid = update(grid, size, coefficients)
    assert grid.shape == size
    assert np.isfinite(grid).all()
    assert grid.min() >= low
    assert grid.max() <= high


@pytest.mark.parametrize("shape", [(24, 32), (60, 240), (7, 9)])
def test_gaussian_laplacian_matches_scipy(shape):
    from scipy.ndimage import gaussian_laplace

    size = (2, *shape)
    grid = np.random.default_rng(1).random(size)
    expected = np.stack(
        [
            c * gaussian_laplace(g, sigma=3, mode="wrap")
            for c, g in zip((1, 100), grid, strict=True)
        ]
    )
    np.testing.assert_allclose(
        apply_gaussian_laplacian(grid, size), expected, rtol=1e-9, atol=1e-12
    )


def test_convolution_matches_box_filter():
    from scipy.signal import convolve2d

    grid = np.random.default_rng(2).random(SIZE)
    box = np.ones((3, 3)) / 9
    expected = np.stack(
        [convolve2d(g, box, mode="same", boundary="wrap") for g in grid]
    )
    np.testing.assert_allclose(apply_convolution(grid, SIZE), expected, atol=1e-12)

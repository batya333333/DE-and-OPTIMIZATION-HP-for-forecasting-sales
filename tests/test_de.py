import numpy as np
import pytest

from de import differential_evolution
from search import run_search


def test_de_minimizes_a_continuous_function_with_exact_budget():
    seen = []

    def sphere(x):
        seen.append(x.copy())
        return np.sum(x ** 2)

    result = differential_evolution(
        sphere, [(-5, 5)] * 3, budget=503, population_size=12, seed=7
    )
    assert len(result.best_so_far) == len(seen) == 503
    assert (np.abs(seen) <= 5).all()
    assert np.all(np.diff(result.best_so_far) <= 0)
    assert result.fun < 0.01
    assert result.fun == result.best_so_far[-1]


def test_de_rejects_too_small_a_population():
    with pytest.raises(ValueError, match="population"):
        differential_evolution(sum, [(0, 1)], budget=10, population_size=3)


def test_search_methods_use_same_budget_and_decode_integer_parameters():
    space = {"example": {"min": 2, "max": 8, "scale": "int"}}

    def score(params):
        assert isinstance(params["example"], int)
        assert 2 <= params["example"] <= 8
        return [float(params["example"])]

    for method in ("DE", "Random"):
        params, trials = run_search(
            method, score, space, budget=11, seed=13, de_options={"population_size": 4}
        )
        assert len(trials) == 11
        assert params["example"] == trials["example"].min()
        assert trials["best_rmse"].is_monotonic_decreasing

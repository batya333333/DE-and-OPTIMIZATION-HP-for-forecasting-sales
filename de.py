from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DEResult:
    x: np.ndarray
    fun: float
    best_so_far: tuple[float, ...]


def differential_evolution(
    objective,
    bounds,
    *,
    budget,
    population_size=8,
    mutation=0.8,
    crossover=0.7,
    seed=42,
):
    """Minimize a continuous objective using DE/rand/1/bin."""
    bounds = np.asarray(bounds, dtype=float)
    if bounds.ndim != 2 or bounds.shape[1] != 2 or len(bounds) == 0:
        raise ValueError("Bounds must contain a (lower, upper) pair per dimension.")
    lower, upper = bounds.T
    if not np.isfinite(bounds).all() or np.any(lower >= upper):
        raise ValueError("Each finite lower bound must be below its upper bound.")
    if not 4 <= population_size <= budget:
        raise ValueError("Budget must cover an initial population of at least four.")
    if not 0 < mutation <= 2 or not 0 <= crossover <= 1:
        raise ValueError("Expected 0 < mutation <= 2 and 0 <= crossover <= 1.")

    rng = np.random.default_rng(seed)
    population = rng.uniform(lower, upper, size=(population_size, len(bounds)))
    scores = np.empty(population_size)
    history = []
    best_score = float("inf")
    for i, member in enumerate(population):
        scores[i] = float(objective(member))
        best_score = min(best_score, scores[i])
        history.append(best_score)

    indices = np.arange(population_size)
    while len(history) < budget:
        parents = population.copy()
        remaining = min(population_size, budget - len(history))
        for i in range(remaining):
            a, b, c = rng.choice(indices[indices != i], size=3, replace=False)
            donor = np.clip(parents[a] + mutation * (parents[b] - parents[c]), lower, upper)
            take_donor = rng.random(len(bounds)) < crossover
            take_donor[rng.integers(len(bounds))] = True
            trial = np.where(take_donor, donor, parents[i])
            trial_score = float(objective(trial))
            if trial_score <= scores[i]:
                population[i] = trial
                scores[i] = trial_score
            best_score = min(best_score, scores[i])
            history.append(best_score)

    best_index = scores.argmin()
    return DEResult(population[best_index].copy(), float(scores[best_index]), tuple(history))

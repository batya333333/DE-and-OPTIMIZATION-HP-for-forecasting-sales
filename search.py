import logging
import math

import numpy as np
import pandas as pd
from scipy.stats import uniform
from sklearn.model_selection import ParameterSampler

from de import differential_evolution


LOGGER = logging.getLogger(__name__)


def decode_params(vector, space):
    """Map a continuous unit vector onto the configured LightGBM parameters."""
    params = {}
    for value, (name, spec) in zip(vector, space.items(), strict=True):
        low, high = spec["min"], spec["max"]
        scale = spec["scale"]
        if scale == "log":
            params[name] = math.exp(math.log(low) + value * (math.log(high) - math.log(low)))
        elif scale == "int":
            params[name] = int(round(low + value * (high - low)))
        else:
            raise ValueError(f"Unknown parameter scale: {scale}")
    return params


def run_search(method, score, space, *, budget, seed, de_options):
    trials = []

    def objective(vector):
        params = decode_params(vector, space)
        fold_scores = score(params)
        cv_rmse = float(np.mean(fold_scores))
        best = min(cv_rmse, trials[-1]["best_rmse"]) if trials else cv_rmse
        trials.append({
            "method": method,
            "attempt": len(trials) + 1,
            "cv_rmse": cv_rmse,
            "best_rmse": best,
            **params,
            **{f"fold_{i}_rmse": value for i, value in enumerate(fold_scores, start=1)},
        })
        LOGGER.info("%s %d/%d | RMSE %.3f | best %.3f", method, len(trials), budget, cv_rmse, best)
        return cv_rmse

    if method == "DE":
        differential_evolution(objective, [(0, 1)] * len(space), budget=budget, seed=seed, **de_options)
    elif method == "Random":
        sampler = ParameterSampler({name: uniform() for name in space}, budget, random_state=seed)
        for sample in sampler:
            objective([sample[name] for name in space])
    else:
        raise ValueError(f"Unknown search method: {method}")

    best_trial = min(trials, key=lambda row: row["cv_rmse"])
    best_params = {name: best_trial[name] for name in space}
    return best_params, pd.DataFrame(trials)

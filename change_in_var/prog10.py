"""Historical entry point for variance change with unknown baseline parameters; see docs/legacy.md."""

from spc_detection._legacy_inputs import entry_point, historical_tuple, observation_row
from spc_detection._legacy_inputs import directional_grid, equal_grid_mixture
from spc_detection.research import detect_variance_invariant


def prog10(x, sigma, alpha1, beta1, alpha2, beta2, cutoff, low=0.01, high=1.0, step=0.01, *, decrease_low=1.1, decrease_high=40.1, decrease_step=0.1):
    """Return (first 1-based alarm or None, 0) for legacy callers."""
    up = directional_grid(alpha1, beta1, low, high, step, increase=True)
    down = directional_grid(
        alpha2, beta2, decrease_low, decrease_high, decrease_step, increase=False,
    )
    prior = equal_grid_mixture(up, down)
    result = detect_variance_invariant(
        observation_row(x), mean=None, sd=sigma, threshold=cutoff, precision_prior=prior,
    )
    return historical_tuple(result)


if __name__ == "__main__":
    entry_point()

"""Historical entry point for variance change with unknown baseline parameters; see docs/legacy.md."""

from spc_detection._legacy_inputs import entry_point, historical_tuple, observation_row
from spc_detection._legacy_inputs import directional_grid
from spc_detection.research import detect_variance_invariant


def prog08(x, sigma, alpha, beta, cutoff, low=0.01, high=1.0, step=0.01):
    """Return (first 1-based alarm or None, 0) for legacy callers."""
    prior = directional_grid(alpha, beta, low, high, step, increase=True)
    result = detect_variance_invariant(
        observation_row(x), mean=None, sd=sigma, threshold=cutoff, precision_prior=prior,
    )
    return historical_tuple(result)


if __name__ == "__main__":
    entry_point()

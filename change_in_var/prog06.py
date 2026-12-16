"""Historical entry point for variance change with unknown baseline parameters; see docs/legacy.md."""

from spc_detection._legacy_inputs import entry_point, historical_tuple, observation_row
from spc_detection._legacy_inputs import fixed_precision_prior
from spc_detection.research import detect_variance_invariant


def prog06(x, sigma, eta, cutoff):
    """Return (first 1-based alarm or None, 0) for legacy callers."""
    prior = fixed_precision_prior(eta)
    result = detect_variance_invariant(
        observation_row(x), mean=None, sd=sigma, threshold=cutoff, precision_prior=prior,
    )
    return historical_tuple(result)


if __name__ == "__main__":
    entry_point()

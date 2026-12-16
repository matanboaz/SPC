"""Historical entry point for variance change with unknown baseline parameters; see docs/legacy.md."""

from spc_detection._legacy_inputs import entry_point, historical_tuple, observation_row
from spc_detection._legacy_inputs import variance_pair_prior
from spc_detection.research import detect_variance_invariant


def prog07(x, sigma, eta1, eta2, cutoff):
    """Return (first 1-based alarm or None, 0) for legacy callers."""
    prior = variance_pair_prior(eta1, eta2)
    result = detect_variance_invariant(
        observation_row(x), mean=None, sd=sigma, threshold=cutoff, precision_prior=prior,
    )
    return historical_tuple(result)


if __name__ == "__main__":
    entry_point()

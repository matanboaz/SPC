"""Historical entry point for variance change with known baseline; see docs/legacy.md."""

from spc_detection._legacy_inputs import entry_point, historical_tuple, observation_row
from spc_detection.research import detect_variance_gamma


def prog05(x, mu, sigma, alpha1, beta1, alpha2, beta2, cutoff):
    """Return (first 1-based alarm or None, 0) for legacy callers."""
    result = detect_variance_gamma(
        observation_row(x), mean=mu, sd=sigma, threshold=cutoff,
        increase=(alpha1, beta1), decrease=(alpha2, beta2),
    )
    return historical_tuple(result)


if __name__ == "__main__":
    entry_point()

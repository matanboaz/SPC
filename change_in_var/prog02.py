"""Historical entry point for variance change with known baseline; see docs/legacy.md."""

from spc_detection._legacy_inputs import entry_point, historical_tuple, observation_row
from spc_detection.research import detect_variance_pair


def prog02(x, mu, sigma, eta1, eta2, cutoff):
    """Return (first 1-based alarm or None, 0) for legacy callers."""
    result = detect_variance_pair(
        observation_row(x), mean=mu, sd=sigma, threshold=cutoff,
        increase_sd_ratio=eta1, decrease_sd_ratio=eta2,
    )
    return historical_tuple(result)


if __name__ == "__main__":
    entry_point()

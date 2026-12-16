"""Historical entry point for a mean shift with unknown mean and SD."""

from spc_detection._legacy_inputs import entry_point, historical_tuple, observation_row
from spc_detection.research import detect_mean_location_scale


def prog13(x, cutoff, gamma, tau, lnpsi=None):
    """Return (alarm or None, 0); the obsolete lookup table is ignored."""
    result = detect_mean_location_scale(
        observation_row(x), gamma=gamma, tau=tau, threshold=cutoff, symmetric=False,
    )
    return historical_tuple(result)


if __name__ == "__main__":
    entry_point()

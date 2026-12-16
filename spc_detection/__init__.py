"""Two Gaussian change detectors based on the Shiryaev-Roberts statistic."""

from .detectors import DetectionResult, detect_mean_shift, detect_variance_shift

__all__ = ["DetectionResult", "detect_mean_shift", "detect_variance_shift"]

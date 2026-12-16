# SPC: Gaussian change detection

Two small Python implementations of the classical Shiryaev-Roberts (SR) procedure. Use them to monitor independent scalar observations for a specified change in the **mean** or **variance** of a normal distribution.

> **Scope:** This repository includes the two fixed-alternative detectors below and [reviewed original research methods](docs/legacy.md) for prior mixtures and models with unknown baseline parameters. The numbered scripts are retained as source-only wrappers.

## Run the demo

Requires Python 3.10 or newer. From the repository root, no installation or third-party libraries are needed:

```sh
python -m spc_detection
python -m spc_detection --trace > scores.csv
python -m unittest discover -s tests -v
```

Without optional dependencies, the test command runs the two core detectors and skips the research tests. To run the full suite, first run `python -m pip install -r requirements-research.txt`.

The demo uses seeded synthetic data. It compares streams that change at observation 41 with controls that do not change. The terminal output reports the first alarm, its delay after a known change, a false alarm, or no alarm. In the CSV, `change` and `alarm` mark individual observations; compare `log_score` with `log_threshold`. These are illustrative traces, **not** estimates of detection power or false-alarm rate. The demo threshold was chosen to show different outcomes, not calibrated for production use.

## Use the detectors

Run these examples from the repository root. This repository is reviewed from source and is not a published Python distribution.

```python
from spc_detection import detect_mean_shift, detect_variance_shift

mean_result = detect_mean_shift(
    [0.2, -0.3, 1.8, 2.5], mean=0, sd=1, shift=2, threshold=10,
)
variance_result = detect_variance_shift(
    [0.2, -0.3, 1.8, 2.5], mean=0, sd=1, sd_ratio=2, threshold=10,
)
```

- `mean` and `sd` are the known baseline mean and standard deviation. `shift` is a signed change in the mean, in observation units. For the variance detector, `sd_ratio` is the new standard deviation divided by the baseline standard deviation, **not** a variance ratio. A ratio of two means four times the variance.
- `result.alarm` is the **one-based** position of the first score at or above `threshold`. It is `None` when no observation triggers an alarm, including on empty input. An alarm is not an estimate of when the change began.
- `result.log_scores` contains the natural log of the score at every observation, even after the first alarm. A fresh call starts from zero. The scan takes linear time and stores a linear-size trace. These two detectors do not fit the parameters, reset after an alarm, or look for both directions in one call. The optional research methods include some two-direction models.

## Statistic and validation

For the original research methods, see [which likelihood formulas match Yakir (1998) and what differs](docs/methodology.md).

Let `f` be the baseline density and `g` the specified post-change density. The [classical SR recurrence](https://arxiv.org/html/0904.3370v5) starts with `R_0 = 0` and updates `R_t = (1 + R_{t-1}) × g(x_t)/f(x_t)`. Equivalently, `R_t` is the sum over potential change positions of the products of likelihood ratios from that position to `t`.

For `z = (x - mean) / sd`, the two log likelihood ratios are:

| Alternative | `log(g(x)/f(x))` |
| --- | --- |
| Known mean shift, `d = shift / sd` | `d * (z - d/2)` |
| Known scale ratio, `r = sd_ratio`, unchanged mean | `-log(r) + (1 - 1/r²) * z²/2` |

The implementation runs the recurrence in log space to avoid overflow of the raw SR statistic. Tests calculate ordinary normal densities independently, enumerate every candidate change position, and compare the resulting scores and first alarm. They also cover equality at the threshold, an alarm on the final sample, no alarm, and invalid inputs.

### Numeric limits

The detector uses finite Python floating-point inputs, positive baseline `sd` and `threshold`, nonzero `shift`, and a positive `sd_ratio` different from one. It preserves the mean midpoint residual before scaling and uses exact arithmetic for selected extreme intermediate calculations. The returned log scores and threshold comparison still use floating-point rounding. If a calculation produces a nonfinite log score, the detector raises `ValueError` rather than reporting an alarm or no alarm for that batch. Near a threshold, do not assume exact real-number equality.

## Benchmark on synthetic streams

```sh
python -m spc_detection.benchmark > benchmark.csv
```

The benchmark sweeps three thresholds on unchanged streams and on weaker and matched changes. It reports finite-horizon false alarms, post-change detection rates and detection delay. See the [setup, results and limits](docs/benchmark.md).

# Original research methods

The numbered scripts used Gaussian Shiryaev-Roberts (SR) statistics with different baseline assumptions and post-change alternatives. Names under `change_in_trend/` refer to changes in the mean, not to an estimated slope.

## Run the reviewed methods

Install the optional research dependencies from the repository root:

```sh
python -m pip install -r requirements-research.txt
python -m unittest discover -s tests -v
```

Use named functions with any one-dimensional iterable of numbers in observation order. Data loading stays outside the detector. For example, to read the `value` column of `samples.csv` without relying on the working directory of the old scripts:

```python
import csv
from pathlib import Path
from spc_detection.research import detect_mean_prior

path = Path.home() / "samples.csv"  # Replace with your file path.
with path.open(newline="", encoding="utf-8") as handle:
    observations = (float(row["value"]) for row in csv.DictReader(handle))
    result = detect_mean_prior(
        observations, mean=None, sd=1.0, gamma=0.6, tau=0.8,
        prior="positive-truncated", threshold=20.0,
    )
print(result.alarm)  # One-based first alarm, or None.
```

Each call returns the first inclusive threshold crossing and the natural log of each score, including after an alarm. A final-observation alarm is distinct from no alarm. These examples do not calibrate a threshold. The methods assume independent, normally distributed observations, and the specified pre-change parameters must be known or explicitly removed by the indicated invariance model. These are batch implementations, not fitted models or ongoing monitors.

## Map from original scripts to named functions

| Numbered scripts | Reviewed replacement | Baseline and alternative |
| --- | --- | --- |
| Mean `01–04` | `detect_mean_prior` | Known mean and SD. Normal or positive-truncated normal prior; optional equal mixture with its reflection. |
| Mean `05–06` | `detect_mean_unknown_baseline` | Unknown mean, known SD. One fixed shift or two symmetric shifts, in baseline SD units. |
| Mean `07–10` | `detect_mean_prior(mean=None, ...)` | Unknown mean, known SD. Location contrasts eliminate the baseline mean. |
| Mean `11–12` | `detect_mean_location_scale` | Unknown mean and SD; fixed standardized shift, or an equal mixture with its reflection. |
| Mean `13–14` | `detect_mean_location_scale(tau=..., ...)` | Unknown mean and SD; normal prior on standardized shift, or an equal mixture with its reflection. |
| Variance `01–02` | `detect_variance_shift`, `detect_variance_pair` | Known mean and SD. Specified post-change SD ratio, or equal mixture of two specified ratios. |
| Variance `03–05` | `detect_variance_gamma` | Known mean and SD. Continuous Gamma(shape, rate) prior on inverse variance ratio, conditioned below or above one. |
| Variance `06–10` | `detect_variance_invariant(mean=None, ...)` | Unknown mean, known SD. Location contrasts; fixed ratios or a discrete Gamma grid on precision. |
| Variance `11–15` | `detect_variance_invariant(sd=None, ...)` | Known mean, unknown SD. Use the direction of the centered sample, with fixed ratios or a discrete Gamma grid. |
| Variance `16–20` | `detect_variance_invariant(mean=None, sd=None, ...)` | Unknown mean and SD. Use the direction of the location contrasts, with fixed ratios or discrete Gamma grids. |

The updated numbered functions are compatibility wrappers for existing Python call sites. They accept a sequence or a single old-style pandas or NumPy row. They keep `(alarm, 0)` as their return shape because the second field was always zero, but now use `None` when there is no alarm. The old mains and their implicit CSV paths are retired; use the named functions. The numbered modules live only in the source checkout, and are not distributed as a wheel. Direct script execution is unsupported. From a checkout with the research dependencies installed, `python -m change_in_trend.prog01` shows the migration message rather than running a detector. Internal matrix helpers from those scripts are no longer an interface. For two-sided discrete Gamma priors, the two grids are configurable separately and each has half the total probability. The upper endpoint is excluded. A sampling grid is a discrete model, not the continuous conditional Gamma model.

### What was corrected

- **Stopping time:** the old epsilon-penalized minimum often selected the observation before the crossing, or the final observation when nothing crossed. The new rule returns the first score at or above the threshold.
- **Mean priors:** `prog03/04` counted prior precision twice. `prog04` also used the wrong prefix sums for the reflected direction and had a broken example. `prog01/02` put the normalizing denominator inside the exponent. The MATLAB version on the historical `prog1` branch confirms a conditional positive normal formula, even though the old comments say absolute normal. `positive-truncated` means a normal conditioned to be positive; `folded` means the absolute value of a normal, and is an explicit separate choice in the named API.
- **Variance priors:** `prog03/04` reversed the shape and argument of SciPy's incomplete gamma functions; the decrease path also normalized by the wrong tail. The replacements use the lower tail for precision below one and the upper tail for precision above one. The old grid methods had wrong function calls, array dimensions/indexes, or weighted without summing over the grid. The replacements evaluate each fixed alternative and sum with normalized weights.
- **Unknown baseline parameters:** methods that remove exactly one nuisance parameter use explicit location or scale invariance, rather than estimating a baseline from the series and treating that estimate as known. In variance `16–20`, the original central formula is the density of the direction of centered Gaussian contrasts. The implementations disagreed about which early candidate to override. The corrected model gives likelihood 1 to a whole-prefix scale change at all lengths and to every candidate at lengths one and two. The first two observations must differ, or the initial two-point direction is undefined.

### Location-scale reconstructions

When the baseline mean and SD are both unknown, the detector uses the direction of centered Gaussian contrasts. The formula is the same radial likelihood family as Yakir's examples and Appendix, but the paper assumes a separate pre-change learning sample. These repository functions do not have one and do not claim the paper's calibration or operating results. The first two observations must differ; an initial tie has no two-point contrast direction under this continuous model.

For mean `11–14`, the old `lnpsi` table approximated a chi-radius transform, with inconsistent arguments and discarded early likelihoods. The supported implementation uses a closed-form sign likelihood at observation two and a stable numerical integration of the chi-radius transform later. It evaluates the supplied shift instead of a fixed argument of one. The wrappers accept the old table argument for source compatibility but do not use it; the named API does not take a table. The unused helper was removed from the working tree; the original remains in Git history for comparison. To keep the numerical domain explicit for these mean models, `|gamma|` and `tau` are limited to 32 in standardized units, and the integral raises if it fails its error check.

## Mathematical checks and limits

See the [equation-by-equation paper trace](methodology.md) for which original models match published formulas, which are extensions, and why the learning-sample difference matters.

The [invariant SR definition](https://projecteuclid.org/journalArticle/Download?isResultClick=False&urlId=10.1214%2Faos%2F1024691095) sums candidate likelihood ratios and stops at the first inclusive crossing. A model with a prior integrates one fixed alternative for each candidate change position and then sums; averaging independent per-observation likelihood ratios would be a different model.

For a candidate change at 1-based position `k` and current sample `n`, let `m = n-k+1`. With known baseline mean, the mean-change log likelihood at a fixed standardized shift `d` is `d*S - m*d²/2`, where `S` is the sum of standardized observations from `k` to `n`. For unknown baseline mean, replace `S` by the suffix sum minus `(m/n)*total` and replace `m` by `m*(n-m)/n`. This projects the change step and observations onto contrasts orthogonal to the constant vector. The scale-invariant variance method instead compares the densities of the normalized observation direction, after subtracting the known mean. In a nonempty batch this requires the initial observation to differ from the known mean; an all-zero initial vector has no direction.

The test suite checks the full score sequences with independent reference calculations: Gaussian density products, direct quadrature over prior densities, Gaussian contrast densities and radial integration. Only the known-baseline, fixed-alternative models (and the pair of fixed variance alternatives) run in linear time. Prior and invariant scans enumerate candidate positions and take quadratic time, with extra work for each discrete prior point or radial integral. They are intended for research-sized inputs. Invariant variance scans accept precision (inverse variance) ratios in `[1e-12, 1e12]`. Discrete Gamma grids use the same bounds and require shape and rate in `[1e-12, 1e18]`; these numerical bounds do not apply to the separately implemented continuous conditioned priors. Invariant scans reject nonzero scaled values or contrasts too small for safely squaring, and reject when location centering makes distinct observations identical in floating point. These checks intentionally exclude some mathematically valid extreme inputs. These routines use floating-point comparisons; they reject nonfinite statistics and unrepresentable Gamma tail masses or posterior increments instead of issuing a misleading alarm. The numerical edge-case review and benchmark of the two core detectors do not extend to the research routines. No results on real-world data or operating guarantees are claimed.

- [SciPy lower incomplete gamma](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.gammainc.html) and [upper incomplete gamma](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.gammaincc.html) document the shape and argument order.
- [SciPy folded normal](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.foldnorm.html) documents the distribution of the absolute value of a normal variable.

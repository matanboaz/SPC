# SPC project context

Start with [README.md](README.md) for the two fixed Gaussian detectors and [docs/legacy.md](docs/legacy.md) for the original research methods and their limits. This is the original SPC repository, not the separate Python-package project.

- `spc_detection/detectors.py`: fixed-alternative implementation and common result type. Its demo and synthetic benchmark use only the standard library.
- `spc_detection/research.py`: original Gaussian prior and invariant methods with reviewed equations and explicit inputs. This module requires the dependencies in `requirements-research.txt`. `change_in_trend/` and `change_in_var/` hold the numbered source-only wrappers.
- `tests/`: independent reference calculations and edge cases. Run `python -m pip install -r requirements-research.txt`, then `python -m unittest discover -s tests -v`. For the core only, installation is not needed when run from the repo root.
- Keep detector code independent of data paths and file schemas. Pass data and model parameters to the API. Treat example thresholds as examples, not recommendations. Do not change the original treatment of a nuisance parameter without documenting the model and adding independent score tests.
- The old `lnpsi` approximation is historical; the supported location-scale methods use the radial Gaussian likelihood. No separate learning sample is assumed, and the research methods do not claim threshold calibration. The [methodology notes](docs/methodology.md) trace each family to the paper or an explicit extension.

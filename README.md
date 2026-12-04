# lqg-anec-framework

Research code for studying averaged null energy condition (ANEC) and quantum-inequality (QI) questions in a loop-quantum-gravity (LQG) setting. It combines polymer-quantisation corrections, an effective-field-theory (EFT) higher-curvature term, and a simplified warp-bubble comparison. It includes single-point analyses, parameter scans, and "platinum road" and ghost-EFT studies from earlier phases.

**Status: research prototype.** Outputs are model results under the stated assumptions (grid, parameter values, discrete-geometry model). They have not been validated against experiment. The earlier README described the framework as "validated" and mentioned "breakthrough" results; those labels referred to software tests and the author's runs, not to physical findings. The warp-bubble comparison is conceptual and does not establish feasibility of any warp configuration.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
# Single-point analysis with default parameters
python run_lqg_anec_analysis.py --analysis-type single

# Parameter scan, EFT analysis, warp-bubble comparison, or the full set
python run_lqg_anec_analysis.py --analysis-type scan
python run_lqg_anec_analysis.py --analysis-type eft
python run_lqg_anec_analysis.py --analysis-type warp --save-plots
python run_lqg_anec_analysis.py --analysis-type full
```

Other options include `--n-nodes` (default 64), `--alpha` (0.05), `--mu` (0.1), `--tau` (1.0) and `--field-amplitude` (1.0). Check the script for the full list.

Tests and validation:

```bash
python test_integration.py
python validate_pipeline.py
python -m pytest tests/
```

## Layout

| Area | Location | Notes |
|---|---|---|
| Main driver | `run_lqg_anec_analysis.py` | Command-line analysis runs |
| Source | `src/` | Model code |
| Warp-bubble optimiser | `warp_bubble_optimizer/` | Optimiser used for the warp-bubble comparison |
| Polymer and ghost-EFT studies | `non_abelian_*.py`, `automated_ghost_eft_scanner.py`, `platinum_road_*.py` | Exploratory studies from earlier phases |
| Results | `results/`, `results_final/`, `demo_results/`, `*.json`, `*.csv` | Outputs from earlier runs; re-run to reproduce |
| Docs | `docs/` and the top-level `*_SUMMARY.md` files | Historical status reports; treat their claims as unverified |

## Limitations

- Results depend on the polymer parameter μ, the EFT coefficients, the discretisation and the solver settings.
- "ANEC violation regions" are regions where the model's own integrals are negative. They are not evidence about physical stress-energy.
- Backreaction estimates for warp configurations are preliminary and simplified.
- The warp-bubble comparison is conceptual. It does not establish that any warp configuration is physically realisable.

## Licence

See [LICENSE](LICENSE).

# Macro-ABM: Agent-Based Macroeconomic Model for France

## Overview

This project implements an agent-based macroeconomic (ABM) simulation model for the French economy. It uses [BeforeIT.jl](https://github.com/bancaditalia/BeforeIT.jl), a high-performance framework for agent-based macroeconomics, to model complex economic interactions between firms, workers, and other economic agents.

The model can simulate:
- **Baseline scenarios**: Standard economic dynamics and calibrated baseline conditions
- **Shock scenarios**: Economic shocks and their propagation through the economy

## Getting Started

### Prerequisites
- Julia 1.10 or later
- The project dependencies are specified in `Project.toml` and `Manifest.toml`

### Installation

Clone this repository and instantiate the Julia project environment:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

### Running Simulations

**Run a baseline simulation:**
```bash
julia --project=. baseline_sim.jl
```

**Run a shock simulation:**
```bash
julia --project=. shock_sim.jl
```

**Run an example:**
```bash
julia --project=. run_example.jl
```

Results are saved to the `output/` and `shock_output/` directories as CSV files containing fiscal and full economic indicators.

## Calibration

The calibration framework is located in the `calibrator/` folder. It was cloned from [https://github.com/ViennaInstitute/CalibrateBeforeIT.jl](https://github.com/ViennaInstitute/CalibrateBeforeIT.jl) and adapted to:
- Fix minor configuration and compatibility (w/ modern Linux) errors
- Switch the data focus to the French economy

The calibration process uses Eurostat and Zenodo data sources and produces initial conditions and parameters for the model.

## Citation

If you use this project in your research, please cite the original BeforeIT framework:

```bibtex
@article{glielmo2025beforeit,
  title={BeforeIT.jl: High-Performance Agent-Based Macroeconomics Made Easy},
  author={Glielmo, Aldo and Devetak, Mitja and Meligrana, Adriano and Poledna, Sebastian},
  journal={arXiv preprint arXiv:2502.13267},
  year={2025}
}
```

## Disclaimer

This project was developed with assistance from AI tools (Gemini CLI). As the author has no prior experience with Julia, AI was utilized to help navigate the codebase and implement functionality. Additionally, this README was AI-generated to ensure compliance with standard README formatting conventions and best practices.

## License

See the LICENSE file for details.

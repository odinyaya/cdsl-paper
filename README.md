# CDSL: Construction Deviation Sensing Loop

Code repository for the paper "Construction Deviation Sensing Loop (CDSL): A Formal Framework for Automated Feedback from Robot Execution to BIM Model"

## Contents

### scripts/
- `cdsl_sensitivity_analysis.py` — Robustness analysis under 6 noise scenarios
- `public_ifc_validation.py` — Validation on publicly available IFC models (buildingSMART)
- `baseline_comparison.py` — Comparison with fixed-threshold, moving average, drift correction, and total station baselines

### ros2/
- `run_cdsl_experiment.py` — ROS2 Gazebo experiment for UR5e bricklaying simulation
- `README.md` — Setup instructions

## Usage

```bash
# Run sensitivity analysis
python3 scripts/cdsl_sensitivity_analysis.py

# Run baseline comparison
python3 scripts/baseline_comparison.py

# ROS2 experiment (requires Ubuntu 22.04 + ROS2 Humble + Gazebo)
cd ros2
bash README.md  # Follow setup instructions
```

## Data

The IFC models used for validation are from the buildingSMART Sample-Test-Files repository and the Open IFC Repository.

## Citation

```bibtex
@article{cdsl2026,
  title={Construction Deviation Sensing Loop (CDSL): A Formal Framework for Automated Feedback from Robot Execution to BIM Model},
  author={Yuan, Ao and others},
  journal={Automation in Construction},
  year={2026}
}
```

## License

MIT

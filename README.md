# UAVUncertain
The data and code for the article SDR-LSAC

This repository contains the official implementation of SDR-LSAC, a robust and adaptive deep reinforcement learning framework designed for unmanned aerial vehicle (UAV) trajectory tracking under severe wind gusts, variable payload, and execution/communication latencies

Key Features

1. Dual-Channel Decoupled Context Encoder: Explicitly isolates historical state and action trajectories to resolve systemic latency and partial observability in POMDPs.
2. Asymmetric Prioritized Experience Replay: Implements an asymmetric TD-error penalty mechanism to mitigate Q-value overestimation and catastrophic exploration crashes.
3. Curriculum-Driven Soft Decay: Automatically scales down historical priorities during curriculum transition to stabilize learning across escalating environmental difficulties.
4. High-Fidelity Evaluation: Integrates real-world OpenStreetMap road network constraints with dynamic aerodynamic models (blade flapping, wind-sail torques, and quad drag asymmetry).

System Configuration & Hardware
The codebase has been successfully developed, trained, and tested under the following environment:
Operating System: Windows 10/11 / Ubuntu 20.04 LTS
CPU: AMD Ryzen 7 5800H (8 Cores, 16 Threads)
GPU: NVIDIA GeForce RTX 3060 Laptop GPU (6GB VRAM)
Python Version: Python 3.7 (Stable environment)

Installation & Dependencies
To set up the workspace and install the required Python libraries, please execute the following command:
python -m pip install torch numpy scipy matplotlib seaborn pandas osmnx networkx gym stable-baselines3 scikit-learn

Core Dependency Breakdown:
torch: Deep learning backend used to implement the actor, critic, and context encoder networks.
numpy: Fast numerical calculations, matrix operations, and coordinate transformations.
scipy: Used for cubic B-spline path smoothing, Savitzky-Golay telemetry filtering, 2D wind field interpolation, and statistical hypothesis testing (Welch's t-test).
matplotlib & seaborn: Plotting the paper's core figures, including 2D spatial trajectories, attitude/delay dual-Y telemetry, split-violin plots, and 2D safety-boundary heatmaps.
pandas: Structured data processing for Seaborn multi-distribution metrics.
gym: Core base class for the custom-built high-fidelity drone dynamics simulator.
osmnx & networkx: Downloading, UTM-projecting, and shortest-path routing of the real-world Shanghai logistics map.

Project Structure
├── logs/                      # Training logs and raw tensor evaluation curves
├── models/                    # Pre-trained neural network weights (.h5 files)
├── .gitattributes             # Git attributes config
├── .gitignore                 # Git ignore config
├── BasicEnv70.py              # Custom UAV dynamics environment & POMDP wrapper
├── Map0.py                    # OpenStreetMap road network download & path routing
├── MetaSAC.py                 # SDR-LSAC training implementation
├── README.md                  # Project documentation (this file)
├── run_all_experiments.py     # Main script to run Monte-Carlo tests and OOD sweeps
└── Show_results.py            # Academic visualization script to generate figures and tables

## Running the revised implementation

From the parent directory of the UAVUncertain checkout, run the tests and train each configuration in a fresh directory.

```bash
python -m unittest UAVUncertain.test_revision
python -m UAVUncertain.run_all_experiments --run-dir runs/full --seed 10
python -m UAVUncertain.run_all_experiments --run-dir runs/no_clf --seed 10 --lam-clf 0
```

The revised training code uses a learned one-step tracking-error predictor to propagate the Lyapunov penalty to the actor. Its default penalty weight is 0.05 and the orthogonality weight is 0.01. This change requires fresh training and evaluation. The gradient test checks the update path only.

The weighted delivery score is (full deliveries + 0.7 × overshoots) / total episodes. An overshoot reaches the end of the path outside the 5 m target radius. Recovery is scored separately. The table reader checks per-episode scores against the recorded terminal statuses.

The default run trains the main model. The full legacy suite also requires the missing modules `Without_Couple`, `WihtoutPER` and `PERSAC`. Plotting requires separate experiment outputs for each named baseline. The revised code alone cannot regenerate all figures in the manuscript.

License
This project is licensed under the MIT License - see the LICENSE file for details.

## Manuscript corrections and figure labels

The page and figure numbers below refer to the revised manuscript.

| Location | As printed | Correction |
| --- | --- | --- |
| Abstract, p. 1 | SDR-LASC | **SDR-LSAC** |
| Figure 7(b), p. 13 | Priority Decay Factor Sensitivity | **Ablation analysis**. The plot compares the full model with five ablations. |
| Figure 8(b), p. 13 | Ablation analysis | **Priority decay factor sensitivity**. The horizontal axis is the AER momentum retention factor φ. |
| Figure 8 caption, p. 13 | Describes only action history depth | **Sensitivity to (a) action history depth and (b) the AER momentum retention factor.** |

The two panel captions were interchanged. The plots stay in their original positions.

**Verification assistance.** OpenAI ChatGPT (Codex) helped compare the manuscript text, figure labels and public code. The [NoFake self-check workflow](https://github.com/LagouSage/NoFake) assisted with screening the PDF and available numerical logs. These checks did not independently reproduce the experiments.

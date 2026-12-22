# ROADWISE

## Project Title
Uncertainty-Aware Motion Prediction and Safety-Constrained Decision-Making for Autonomous Vehicles in Dense Mixed Traffic.

## 1. Problem Statement

Autonomous vehicles operating in dense mixed traffic must interact with cars, motorcycles, buses, and trucks whose future movements are uncertain. A system relying on a single deterministic predicted trajectory may fail to account for alternative maneuvers and prediction error, while unguarded learned or heuristic planners lack independent safety verification.

## 2. Research Question

Can behavior-adaptive motion prediction combined with uncertainty-aware, heading-consistent trajectory planning and independent safety supervision improve risk awareness and safety verification in mixed-traffic scenarios?

## 3. Implemented System Scope (Research Prototype)

1. Mixed-traffic simulation via Webots R2027a + SUMO 1.29 (`roadwise_highway.wbt`) and 2D Pygame baseline/prototype (`main.py`, `simulation/roadwise_realtime.py`).
2. World-frame ego-state estimation (`perception/ego_estimator.py`) and radar target Kalman tracking (`perception/radar_tracker.py`).
3. Behavior-adaptive LSTM + Constant-Velocity trajectory prediction (`training/model.py`, `prediction/adaptive_predictor.py`, `prediction/adaptive_inference.py`).
4. Multi-hypothesis kinematic rollout and heuristic dispersion estimation (`prediction/multi_hypothesis.py`, `prediction/uncertainty.py`).
5. Heading-aware risk-aware action evaluation (`planning/risk_aware_planner.py`) and integrated traffic risk (`safety/integrated_risk.py`).
6. Independent constant-velocity safety supervision (`safety/supervisor.py`) integrated in **shadow mode** with structured CSV logging and delayed online evaluation (`simulation/webots/controllers/roadwise_controller/roadwise_controller.py`).
7. Quantitative offline and shadow-log evaluation (`evaluation/evaluate_adaptive_test.py`, `evaluation/analyze_shadow_logs.py`).

## 4. Not Implemented / Scope Boundaries

- Reinforcement-learning-based decision policy (left for future work).
- Closed-loop actuation by the risk-aware planner (controller remains strictly in shadow mode; baseline Webots distance-sensor/GPS-PID controller drives the vehicle).
- Calibrated probabilistic uncertainty and oriented bounding-box collision geometry.

## 5. Research Integrity

All offline test-set metrics and live Webots+SUMO shadow-mode telemetry reported in [README.md](../README.md) are directly measured from reproducible scripts and saved logs. Offline Argoverse 2 test results and live highway shadow-mode results are reported separately, including negative findings (such as urban-to-highway domain shift where CV outperforms the Argoverse-2-trained LSTM on steady straight-highway tracks).

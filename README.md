Autonomous Delivery Agent (Project 1)

Overview
This project implements an autonomous delivery agent that plans paths on a 2D grid with static obstacles, varying terrain costs, and optional dynamic moving obstacles. It includes multiple planners (BFS, Uniform Cost, A*, Hill Climbing, Simulated Annealing), dynamic replanning, a CLI, experiment runner, and visualization.

Setup
- Install Python 3.10+.
- Optional: create a virtual environment.
  - Windows PowerShell:
    - py -3 -m venv utr_env
    - .\utr_env\Scripts\python.exe -m pip install --upgrade pip
    - .\utr_env\Scripts\python.exe -m pip install -r requirements.txt
  - If ffmpeg is not on PATH, MP4 animations may fail. GIF saving uses pillow and will work without ffmpeg.

Quick start
- Create maps:
  - py -3 .\vanshika.py --create-maps
- Run experiments (and export CSV + plots):
  - py -3 .\vanshika.py --run-experiments --export-csv outputs\\results.csv --plot-results --output-dir outputs

Solve a single map
- A* Manhattan with path visualization:
  - py -3 .\vanshika.py --map small_map.json --algorithm a_star --heuristic manhattan --visualize-path --output-dir outputs
- Dynamic replanning + animation:
  - py -3 .\vanshika.py --map dynamic_map.json --algorithm a_star --dynamic --animate-dynamic --output-dir outputs

Deliverables covered
- Source code (Python) with CLI (see `vanshika.py`).
- Dynamic replanning proof-of-concept (logs and optional animation saved under `outputs`).
- Four test maps are generated: small, medium, large, dynamic (`*.json`).
- Visualization/plots saved to `outputs`.

Reproducibility
- Determinism: some local search operations are stochastic. For fully deterministic runs, you may set environment variable `PYTHONHASHSEED=0` and modify the code to seed `random` before runs.
- Hardware variance will affect timings; prefer comparing cost and nodes metrics.

Grid file format
JSON with fields: width, height, terrain_costs (2D array), obstacles (list of [x,y]), start [x,y], goal [x,y], and optional moving_obstacles with positions and period.

License
Educational use.



Project 1 Report: Autonomous Delivery Agent (max 6 pages)

1. Environment model
- Grid definition, terrain costs (>=1), static obstacles, moving obstacles (deterministic paths with period).
- State: (x, y, time). Actions: 4-connected moves.

2. Agent design
- Goal, performance measure (minimize total cost/time), constraints (fuel/time optional).
- Perception of dynamic obstacles and replanning strategy.

3. Algorithms and heuristics
- Uninformed: BFS, Uniform Cost (Dijkstra).
- Informed: A* with admissible heuristics (Manhattan, Euclidean).
- Local search for replanning: hill climbing with restarts, simulated annealing; discuss when used.

4. Experimental setup
- Maps: small, medium, large, dynamic (include brief description and figures).
- Metrics: path cost, nodes expanded, time. Hardware notes.

5. Results
- Tables summarizing metrics per map/algorithm (include exported CSV snapshots).
- Plots of cost, nodes, and time (figures from outputs/).

6. Analysis
- When each method performs better and why (terrain/obstacles/heuristic accuracy, search breadth, tie-breaking).
- Impact of dynamic obstacles and replanning frequency.

7. Conclusion
- Key takeaways, limitations, future work (e.g., diagonals, weighted A*, D* Lite, MDPs).

Appendix (optional)
- CLI commands used, parameter settings, seeds, version info.


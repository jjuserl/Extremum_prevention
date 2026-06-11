"""
Benchmark all algorithms on scenario1_random.
"""
import sys
import copy
import time
import json
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hcpp.map_grid import GridMap
from hcpp.sensor import SensorModel
from hcpp.hcpp_planner import HCPPPlanner
from hcpp.baselines import BSAPlanner, SP2EPlanner, EpsilonStarPlanner
from hcpp.scenarios import ScenarioGenerator
from hcpp.experiment import calculate_coverage_ratio

print("Starting benchmark...", flush=True)

# Generate scenario
print("Generating scenario...", flush=True)
grid_map, (sx, sy) = ScenarioGenerator.scenario1_random(100, 70, 8)
print(f"Map: {grid_map.width}x{grid_map.height}, start=({sx},{sy})", flush=True)

algorithms = {
    'HCPP': HCPPPlanner,
    'BSA': BSAPlanner,
    'SP2E': SP2EPlanner,
    'Epsilon*': EpsilonStarPlanner,
}

results = {}

for algo_name, PC in algorithms.items():
    print(f"\nRunning {algo_name}...", flush=True)
    grid_copy = copy.deepcopy(grid_map)
    s_copy = SensorModel(range_max=12.0)
    planner = PC(grid_copy, s_copy)
    planner.initialize(sx, sy)

    t0 = time.time()
    for i in range(6000):
        result = planner.step()
        if result is None:
            print(f"  {algo_name}: DONE at step {i}", flush=True)
            break
        if i % 1500 == 0 and i > 0:
            print(f"  {algo_name}: step {i}...", flush=True)

    elapsed = time.time() - t0
    if algo_name == 'HCPP':
        cov = calculate_coverage_ratio(grid_copy, planner.rx, planner.ry)
    else:
        cov = calculate_coverage_ratio(grid_copy, planner.robot_gx, planner.robot_gy)

    p_len = len(planner.path)
    ext = getattr(planner, 'local_extremum_count', getattr(planner, 'extremum_count', 0))
    comp_t = getattr(planner, 'computation_time', getattr(planner, 'comp_time', 0.0))

    print(f"  Result: cov={cov:.1%}, path={p_len}, ext={ext}, comp_t={comp_t:.1f}s, wall={elapsed:.1f}s", flush=True)

    results[algo_name] = {
        'coverage_ratio': cov, 'path_length': p_len,
        'local_extremums': ext, 'computation_time': comp_t,
        'wall_time': elapsed
    }

print("\n=== SUMMARY ===", flush=True)
for a, r in results.items():
    print(f"{a:12s}: cov={r['coverage_ratio']:.1%}, path={r['path_length']}, time={r['wall_time']:.1f}s", flush=True)

# Save
os.makedirs('results', exist_ok=True)
with open('results/benchmark.json', 'w') as f:
    json.dump(results, f, indent=2)
print("Results saved to results/benchmark.json", flush=True)
print("Done!", flush=True)

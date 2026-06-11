"""Test FS-STC on quick scenario1_random."""
import sys
import os
import copy
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hcpp.map_grid import GridMap
from hcpp.sensor import SensorModel
from hcpp.baselines import FSSTCPlanner
from hcpp.scenarios import ScenarioGenerator
from hcpp.experiment import calculate_coverage_ratio

print("Generating scenario...", flush=True)
grid_map, (sx, sy) = ScenarioGenerator.scenario1_random(100, 70, 8)
print(f"Map: {grid_map.width}x{grid_map.height}, start=({sx},{sy})", flush=True)

print("Running FS-STC...", flush=True)
grid_copy = copy.deepcopy(grid_map)
s_copy = SensorModel(range_max=12.0)
planner = FSSTCPlanner(grid_copy, s_copy)
planner.initialize(sx, sy)

t0 = time.time()
for i in range(6000):
    result = planner.step()
    if result is None:
        print(f"  FS-STC: DONE at step {i}", flush=True)
        break
    if i % 1500 == 0 and i > 0:
        print(f"  FS-STC: step {i}...", flush=True)

elapsed = time.time() - t0
cov = calculate_coverage_ratio(grid_copy, planner.robot_gx, planner.robot_gy)
p_len = len(planner.path)
ext = getattr(planner, 'extremum_count', 0)
comp_t = getattr(planner, 'computation_time', 0.0)
print(f"Result: cov={cov*100:.1f}%, path={p_len}, ext={ext}, comp_t={comp_t:.1f}s, total={elapsed:.1f}s", flush=True)

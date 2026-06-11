"""Detailed diagnostics on the quick scenario path."""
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

print("Running FS-STC...", flush=True)
grid_copy = copy.deepcopy(grid_map)
s_copy = SensorModel(range_max=12.0)
planner = FSSTCPlanner(grid_copy, s_copy)
planner.initialize(sx, sy)

t0 = time.time()
for i in range(6000):
    result = planner.step()
    if result is None:
        print(f"  DONE at step {i}", flush=True)
        break
elapsed = time.time() - t0

path = planner.path
print(f"Path length: {len(path)}", flush=True)

# Count turns and backtracks
turns = 0
backtracks = 0
prev_dir = None
prev_prev_dir = None
for i in range(1, len(path)):
    dx = path[i][0] - path[i-1][0]
    dy = path[i][1] - path[i-1][1]
    direction = (dx, dy)
    if prev_dir is not None:
        if direction != prev_dir:
            turns += 1
        if prev_prev_dir is not None:
            if direction == (-prev_dir[0], -prev_dir[1]):
                backtracks += 1
    prev_prev_dir = prev_dir
    prev_dir = direction

# Unique cells
unique = len(set(path))
free = 0
for x in range(grid_map.width):
    for y in range(grid_map.height):
        if grid_map.is_free(x, y):
            free += 1

cov = calculate_coverage_ratio(grid_copy, planner.robot_gx, planner.robot_gy)
print(f"Turns: {turns}, backtracks: {backtracks}", flush=True)
print(f"Unique cells: {unique}, free cells: {free}", flush=True)
print(f"Coverage ratio: {cov*100:.1f}%", flush=True)
print(f"Total time: {elapsed:.1f}s", flush=True)

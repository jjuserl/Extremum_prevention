"""调试: 检查 cell 38 及障碍物下方单元的状态"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from hcpp.scenarios import ScenarioGenerator
from hcpp.sensor import SensorModel
from hcpp.hcpp_planner import HCPPPlanner
from hcpp.map_grid import GridMap

def dump_all(planner, step):
    print(f"\n=== Step {step} - ALL CELLS (including completed) ===")
    for t in sorted(planner.cts, key=lambda x: (x.px, x.pd)):
        status = "DONE" if t.completed else "ACTIVE"
        print(f"  Cell {t.id:3d}: px={t.px:2d}, y=[{t.pd:2d},{t.pu:2d}], "
              f"adj={sorted(t.adj)} [{status}]")

def dump_map_obstacles(planner, x_range, y_range):
    print(f"\n=== Map obstacle status (x={x_range}, y={y_range}) ===")
    gm = planner.grid_map
    print("    ", end="")
    for x in x_range:
        print(f"{x:3d}", end="")
    print()
    for y in y_range:
        print(f"y={y:2d}:", end="")
        for x in x_range:
            c = gm.grid[y, x]
            if c == GridMap.OBSTACLE:
                ch = "X"
            elif c == GridMap.COVERED:
                ch = "."
            elif c == GridMap.FREE:
                ch = "F"
            else:
                ch = "?"
            print(f"{ch:>3s}", end="")
        print()

def run_debug():
    grid_map, (start_gx, start_gy) = ScenarioGenerator.scenario2_sparse()
    sensor = SensorModel(range_max=3.0, angle_resolution=2.0, fov=360.0)
    planner = HCPPPlanner(grid_map, sensor)
    planner.initialize(start_gx, start_gy)

    max_steps = 220
    for step in range(1, max_steps + 1):
        result = planner.step()
        if result is None:
            break

        if step == 200:
            print(f"\n=== Step {step} - Robot at ({planner.rx},{planner.ry}) ===")
            dump_all(planner, step)
            dump_map_obstacles(planner, range(0, 15), range(0, 15))

if __name__ == "__main__":
    run_debug()

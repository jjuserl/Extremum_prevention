"""调试脚本: 跟踪步骤200-210期间单元切换情况"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from hcpp.scenarios import ScenarioGenerator
from hcpp.sensor import SensorModel
from hcpp.hcpp_planner import HCPPPlanner
from hcpp.map_grid import GridMap

def dump_cells(planner, step):
    print(f"\n=== Step {step} CTS dump ===")
    active = [t for t in planner.cts if not t.completed]
    print(f"Active cells: {len(active)}, total: {len(planner.cts)}")
    for t in sorted(active, key=lambda x: (x.px, x.pd)):
        pxs = set()
        for nid in t.adj:
            nt = planner._get_task_by_id(nid)
            if nt and not nt.completed:
                pxs.add(nt.px)
        col_deg = len(pxs)
        brim = "BRIM" if col_deg <= 1 else "INTERNAL"
        print(f"  Cell {t.id:3d}: px={t.px:2d}, y=[{t.pd:2d},{t.pu:2d}], "
              f"adj={sorted(t.adj)}, col_deg={col_deg} [{brim}]")

def run_debug():
    grid_map, (start_gx, start_gy) = ScenarioGenerator.scenario2_sparse()
    sensor = SensorModel(range_max=3.0, angle_resolution=2.0, fov=360.0)
    planner = HCPPPlanner(grid_map, sensor)
    planner.initialize(start_gx, start_gy)

    print(f"Start position: ({start_gx}, {start_gy})")
    print(f"Map size: {grid_map.width}x{grid_map.height}")

    max_steps = 400
    prev_task = None
    for step in range(1, max_steps + 1):
        result = planner.step()
        if result is None:
            print(f"Done at step {step}")
            break

        curr_tid = None
        if planner._global_tour and planner._current_task_idx < len(planner._global_tour):
            curr_tid = planner._global_tour[planner._current_task_idx]

        # Track cell transitions in steps 180-220
        if 180 <= step <= 220:
            if curr_tid != prev_task:
                print(f"\nStep {step}: SWITCH from cell {prev_task} -> cell {curr_tid}")
                print(f"  Robot pos: ({planner.rx}, {planner.ry})")
                if planner._global_tour:
                    print(f"  Tour (next 10): {planner._global_tour[planner._current_task_idx:planner._current_task_idx+10]}")
                dump_cells(planner, step)
            prev_task = curr_tid

        # Print current task id for trace
        if step % 10 == 0 and 180 <= step <= 220:
            print(f"Step {step}: task={curr_tid}, pos=({planner.rx},{planner.ry}), "
                  f"local_path_len={len(planner._local_path) if planner._local_path else 0}, "
                  f"idx={planner._local_path_idx}")

if __name__ == "__main__":
    run_debug()

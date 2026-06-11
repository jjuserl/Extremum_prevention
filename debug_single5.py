"""调试: 追踪 cell 8 何时被加入 tour 并被处理"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from hcpp.scenarios import ScenarioGenerator
from hcpp.sensor import SensorModel
from hcpp.hcpp_planner import HCPPPlanner
from hcpp.map_grid import GridMap

def run_debug():
    grid_map, (start_gx, start_gy) = ScenarioGenerator.scenario2_sparse()
    sensor = SensorModel(range_max=3.0, angle_resolution=2.0, fov=360.0)
    planner = HCPPPlanner(grid_map, sensor)
    planner.initialize(start_gx, start_gy)

    # Track when cells 8, 9, 38, 39, 31 transition to DONE
    target_cells = {8, 9, 38, 39, 31, 37, 35, 33}
    prev_state = {}
    for cid in target_cells:
        t = planner._get_task_by_id(cid)
        prev_state[cid] = t.completed if t else None

    max_steps = 300
    for step in range(1, max_steps + 1):
        result = planner.step()
        if result is None:
            break

        for cid in target_cells:
            t = planner._get_task_by_id(cid)
            cur = t.completed if t else None
            if cur != prev_state.get(cid):
                print(f"Step {step}: Cell {cid} -> {'DONE' if cur else 'ACTIVE'} "
                      f"(px={t.px if t else '?'}, y=[{t.pd if t else '?'},{t.pu if t else '?'}])")
                prev_state[cid] = cur

        # Print tour every 10 steps for cells 100-300
        if step % 10 == 0 and 100 <= step <= 250:
            curr_tid = None
            if planner._global_tour and planner._current_task_idx < len(planner._global_tour):
                curr_tid = planner._global_tour[planner._current_task_idx]
            print(f"Step {step}: pos=({planner.rx},{planner.ry}), task={curr_tid}, "
                  f"tour={planner._global_tour[:10]}")
            # Check brim status for cell 8/9/31
            for cid in [8, 9, 31]:
                task = planner._get_task_by_id(cid)
                if task and not task.completed:
                    pxs = set()
                    for nid in task.adj:
                        nt = planner._get_task_by_id(nid)
                        if nt and not nt.completed:
                            pxs.add(nt.px)
                    print(f"   Cell {cid}: adj={[n for n in task.adj if planner._get_task_by_id(n) and not planner._get_task_by_id(n).completed]}, col_deg={len(pxs)}")

if __name__ == "__main__":
    run_debug()

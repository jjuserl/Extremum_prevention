"""调试: 精确定位 step 88 cell 38 -> cell 8 的决策过程"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hcpp.scenarios import ScenarioGenerator
from hcpp.sensor import SensorModel
from hcpp.hcpp_planner import HCPPPlanner

def run_debug():
    grid_map, (start_gx, start_gy) = ScenarioGenerator.scenario2_sparse()
    sensor = SensorModel(range_max=3.0, angle_resolution=2.0, fov=360.0)
    planner = HCPPPlanner(grid_map, sensor)
    planner.initialize(start_gx, start_gy)

    for step in range(1, 95):
        result = planner.step()
        if result is None:
            break

        if step == 87 or step == 88:
            print(f"\n=== Step {step}, robot=({planner.rx},{planner.ry}) ===")
            print(f"  _global_tour: {planner._global_tour[:15]}")
            print(f"  _current_task_idx: {planner._current_task_idx}")
            current_tid = planner._global_tour[planner._current_task_idx] if planner._global_tour else None
            print(f"  current task id from tour: {current_tid}")
            # Check which cell is being worked on
            for t in planner.cts:
                if t.px == planner.rx and t.pd <= planner.ry <= t.pu:
                    print(f"  robot is in cell {t.id}: px={t.px}, y=[{t.pd},{t.pu}], done={t.completed}")
            # Print cell 8 and 38 status
            for cid in [8, 38, 39, 37, 35, 33, 31]:
                t = planner._get_task_by_id(cid)
                if t:
                    print(f"  cell {cid}: px={t.px}, y=[{t.pd},{t.pu}], adj={sorted(t.adj)}, done={t.completed}")

            # Now call _generate_global_tour and print its output
            tour = planner._generate_global_tour()
            print(f"  freshly generated tour first 15: {tour[:15]}")
            print(f"  planner._local_path = {planner._local_path[:10] if planner._local_path else None}")
            print(f"  planner._local_path_idx = {planner._local_path_idx}")

if __name__ == "__main__":
    run_debug()

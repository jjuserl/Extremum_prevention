"""调试: 深入追踪 GTP 生成，特别关注 cell 8 的 brim 分类"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from hcpp.scenarios import ScenarioGenerator
from hcpp.sensor import SensorModel
from hcpp.hcpp_planner import HCPPPlanner
from hcpp.map_grid import GridMap

def debug_gtp(planner, step):
    active = [t for t in planner.cts if not t.completed]
    print(f"\n=== GTP debug at step {step}, robot=({planner.rx},{planner.ry}) ===")
    print(f"Active cells: {len(active)}")

    # Build adj_dict exactly like _generate_global_tour does
    adj_dict = {}
    for task in active:
        adj_dict[task.id] = [n for n in task.adj
                             if planner._get_task_by_id(n)
                             and not planner._get_task_by_id(n).completed]

    def col_degree(tid):
        pxs = set()
        for nid in adj_dict.get(tid, []):
            nt = planner._get_task_by_id(nid)
            if nt is not None:
                pxs.add(nt.px)
        return len(pxs)

    def is_brim(tid):
        return col_degree(tid) <= 1

    brim_set = set()
    for tid in adj_dict:
        if is_brim(tid):
            brim_set.add(tid)

    print(f"Brim cells: {sorted(brim_set)}")
    for tid in sorted(brim_set):
        t = planner._get_task_by_id(tid)
        dist = abs(t.px - planner.rx) + min(abs(t.pu - planner.ry), abs(t.pd - planner.ry))
        print(f"   Cell {tid:3d}: px={t.px}, y=[{t.pd},{t.pu}], dist={dist}, "
              f"adj={adj_dict[tid]}, col_deg={col_degree(tid)}")

    print(f"Internal cells (showing col_degree > 1, px<=20):")
    for tid in sorted(adj_dict.keys()):
        if tid in brim_set:
            continue
        t = planner._get_task_by_id(tid)
        if t.px > 20:
            continue
        dist = abs(t.px - planner.rx) + min(abs(t.pu - planner.ry), abs(t.pd - planner.ry))
        print(f"   Cell {tid:3d}: px={t.px}, y=[{t.pd},{t.pu}], dist={dist}, "
              f"adj={adj_dict[tid]}, col_deg={col_degree(tid)}")


def run_debug():
    grid_map, (start_gx, start_gy) = ScenarioGenerator.scenario2_sparse()
    sensor = SensorModel(range_max=3.0, angle_resolution=2.0, fov=360.0)
    planner = HCPPPlanner(grid_map, sensor)
    planner.initialize(start_gx, start_gy)

    # Run and capture debug at critical steps
    for step in range(1, 220):
        result = planner.step()
        if result is None:
            break

        if step in [89, 90, 100, 120, 180, 205]:
            debug_gtp(planner, step)
            if planner._global_tour:
                print(f"Current tour: {planner._global_tour[:15]}")
                curr = planner._global_tour[planner._current_task_idx] if planner._current_task_idx < len(planner._global_tour) else None
                print(f"Current task: {curr}")

if __name__ == "__main__":
    run_debug()

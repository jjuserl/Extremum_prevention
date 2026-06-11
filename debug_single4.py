"""调试: 深入检查 build_adjacency 以及 brim 分类逻辑"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from hcpp.scenarios import ScenarioGenerator
from hcpp.sensor import SensorModel
from hcpp.hcpp_planner import HCPPPlanner
from hcpp.map_grid import GridMap

def check_adj_through_obstacle(planner):
    """检查两个单元是否被障碍物阻隔，但仍被标记为相邻"""
    gm = planner.grid_map
    print("\n=== Checking adjacency validity ===")
    for t1 in planner.cts:
        if t1.completed:
            continue
        for nid in t1.adj:
            t2 = planner._get_task_by_id(nid)
            if t2 is None or t2.completed:
                continue
            # Check if they're adjacent columns with overlapping y-ranges
            if abs(t1.px - t2.px) != 1:
                continue
            y_overlap_min = max(t1.pd, t2.pd)
            y_overlap_max = min(t1.pu, t2.pu)
            if y_overlap_max < y_overlap_min:
                continue
            # Check if there's a clear path (no OBSTACLE) in the overlap
            blocked = False
            for y in range(y_overlap_min, y_overlap_max + 1):
                if gm.grid[y, t1.px] == GridMap.OBSTACLE or gm.grid[y, t2.px] == GridMap.OBSTACLE:
                    blocked = True
                    break
            if blocked:
                print(f"  BLOCKED adj: Cell {t1.id} (px={t1.px}, y=[{t1.pd},{t1.pu}]) <-> "
                      f"Cell {t2.id} (px={t2.px}, y=[{t2.pd},{t2.pu}])")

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

        if step in [180, 200, 205]:
            print(f"\n=== Step {step} - Robot at ({planner.rx},{planner.ry}) ===")
            check_adj_through_obstacle(planner)
            
            # Check specific cells
            for cid in [8, 9, 31, 38, 39, 28, 29]:
                task = planner._get_task_by_id(cid)
                if task and not task.completed:
                    # col_deg
                    pxs = set()
                    for nid in task.adj:
                        nt = planner._get_task_by_id(nid)
                        if nt and not nt.completed:
                            pxs.add(nt.px)
                    print(f"  Cell {cid}: px={task.px}, y=[{task.pd},{task.pu}], "
                          f"adj={[n for n in task.adj if planner._get_task_by_id(n) and not planner._get_task_by_id(n).completed]}, "
                          f"col_deg={len(pxs)} {'BRIM' if len(pxs) <= 1 else 'INTERNAL'}")

if __name__ == "__main__":
    run_debug()

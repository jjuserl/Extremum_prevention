"""调试: 追踪什么时候 GTP 被重新生成，以及为什么选择 cell 8 作为起点"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from hcpp.scenarios import ScenarioGenerator
from hcpp.sensor import SensorModel
from hcpp.hcpp_planner import HCPPPlanner
from hcpp.map_grid import GridMap

# Monkey patch: 让 _generate_global_tour 在被调用时打印信息
original_generate_global_tour = HCPPPlanner._generate_global_tour

def patched_generate_global_tour(self):
    result = original_generate_global_tour(self)

    # Print decision info
    active = [t for t in self.cts if not t.completed]
    adj_dict = {}
    for task in active:
        adj_dict[task.id] = [n for n in task.adj
                             if self._get_task_by_id(n)
                             and not self._get_task_by_id(n).completed]

    def col_degree(tid):
        pxs = set()
        for nid in adj_dict.get(tid, []):
            nt = self._get_task_by_id(nid)
            if nt is not None:
                pxs.add(nt.px)
        return len(pxs)

    def is_brim(tid):
        return col_degree(tid) <= 1

    brim_set = set(tid for tid in adj_dict if is_brim(tid))

    brim_active = [t for t in active if t.id in brim_set]
    start_task = result[0] if result else None
    start_info = self._get_task_by_id(start_task) if start_task else None

    is_brim_start = start_task in brim_set

    print(f"\n=== GTP regenerated at step {self._step_count}, robot=({self.rx},{self.ry}) ===")
    print(f"Start task: {start_task} (px={start_info.px if start_info else '?'}, y=[{start_info.pd if start_info else '?'},{start_info.pu if start_info else '?'}]), is_brim={is_brim_start}")
    print(f"Brim cells (col_deg<=1): {sorted(brim_set)}")
    if brim_active:
        def dist(t):
            return abs(t.px - self.rx) + min(abs(t.pu - self.ry), abs(t.pd - self.ry))
        brim_sorted = sorted(brim_active, key=dist)
        print("Brim cells by distance:")
        for t in brim_sorted[:5]:
            print(f"   Cell {t.id}: px={t.px}, y=[{t.pd},{t.pu}], dist={dist(t)}")
    print(f"Tour first 15: {result[:15]}")

    return result

HCPPPlanner._generate_global_tour = patched_generate_global_tour


def run_debug():
    grid_map, (start_gx, start_gy) = ScenarioGenerator.scenario2_sparse()
    sensor = SensorModel(range_max=3.0, angle_resolution=2.0, fov=360.0)
    planner = HCPPPlanner(grid_map, sensor)
    planner.initialize(start_gx, start_gy)

    for step in range(1, 250):
        result = planner.step()
        if result is None:
            break

if __name__ == "__main__":
    run_debug()

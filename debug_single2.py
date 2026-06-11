"""深入调试: 追踪 cell 31 完成后的 GTP 生成逻辑"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from hcpp.scenarios import ScenarioGenerator
from hcpp.sensor import SensorModel
from hcpp.hcpp_planner import HCPPPlanner
from hcpp.map_grid import GridMap
from collections import deque

def dump_adj_graph(planner):
    adj_dict = {}
    active = [t for t in planner.cts if not t.completed]
    for task in active:
        adj_dict[task.id] = [n for n in task.adj
                             if planner._get_task_by_id(n)
                             and not planner._get_task_by_id(n).completed]
    
    print("\n=== Adjacency graph (only active tasks) ===")
    for tid in sorted(adj_dict.keys()):
        task = planner._get_task_by_id(tid)
        print(f"  Cell {tid:3d} (px={task.px}, y=[{task.pd},{task.pu}]) -> "
              f"{adj_dict[tid]}")
    
    # BFS from cell 31
    print("\n=== BFS reachable from cell 31 ===")
    if 31 in adj_dict:
        visited = {31}
        queue = deque([31])
        while queue:
            cur = queue.popleft()
            for nid in adj_dict.get(cur, []):
                if nid not in visited:
                    visited.add(nid)
                    queue.append(nid)
        print(f"  Reachable: {sorted(visited)}")
    else:
        print("  Cell 31 not in adj_dict (already completed)")
    
    # Find connected components
    print("\n=== Connected components ===")
    seen = set()
    comp_idx = 0
    for tid in adj_dict:
        if tid in seen:
            continue
        comp_idx += 1
        visited = {tid}
        queue = deque([tid])
        while queue:
            cur = queue.popleft()
            for nid in adj_dict.get(cur, []):
                if nid not in visited:
                    visited.add(nid)
                    queue.append(nid)
        seen |= visited
        print(f"  Component {comp_idx}: {sorted(visited)}")
    
    return adj_dict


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
        
        if step == 204:
            print(f"\n=== BEFORE STEP 205 (cell 31 should be completing) ===")
            print(f"Robot pos: ({planner.rx}, {planner.ry})")
            print(f"Current task idx: {planner._current_task_idx}, tour: {planner._global_tour[:15]}")
            dump_adj_graph(planner)
            
        if step == 205:
            print(f"\n=== AFTER STEP 205 (just switched to cell 9) ===")
            print(f"Robot pos: ({planner.rx}, {planner.ry})")
            print(f"Current task idx: {planner._current_task_idx}, tour: {planner._global_tour[:15]}")
            dump_adj_graph(planner)

if __name__ == "__main__":
    run_debug()

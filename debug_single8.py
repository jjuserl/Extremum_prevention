"""调试: 验证 build_adjacency 中列相邻单元的实际连通性"""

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

    # Advance to step 180
    for step in range(1, 181):
        result = planner.step()
        if result is None:
            break

    print(f"=== After step {step}, robot=({planner.rx},{planner.ry}) ===")
    gm = planner.grid_map

    # Check specific pair: cell 31 (x=3, y=12-28) and cell 33 (x=4, y=12-28)
    # For adjacency to be valid, there must exist a y where both columns are FREE (not obstacle)
    print("\nChecking adjacency validity for cells with px=3 (cell 31) and px=4 (cell 33):")
    for y in range(12, 29):
        s3 = gm.grid[y, 3]
        s4 = gm.grid[y, 4]
        mark = ""
        if s3 == GridMap.OBSTACLE or s4 == GridMap.OBSTACLE:
            mark = " <-- OBSTACLE BLOCKS"
        label = {GridMap.FREE: "F", GridMap.COVERED: "C", GridMap.OBSTACLE: "X", GridMap.UNKNOWN: "?"}
        print(f"  y={y}: col3={label.get(s3, '?')}, col4={label.get(s4, '?')}{mark}")

    # Check cell 33 (x=4, y=12-28) and cell 35 (x=5, y=12-28)
    print("\nChecking adjacency validity for cells with px=4 (cell 33) and px=5 (cell 35):")
    for y in range(12, 29):
        s4 = gm.grid[y, 4]
        s5 = gm.grid[y, 5]
        mark = ""
        if s4 == GridMap.OBSTACLE or s5 == GridMap.OBSTACLE:
            mark = " <-- OBSTACLE BLOCKS"
        label = {GridMap.FREE: "F", GridMap.COVERED: "C", GridMap.OBSTACLE: "X", GridMap.UNKNOWN: "?"}
        print(f"  y={y}: col4={label.get(s4, '?')}, col5={label.get(s5, '?')}{mark}")

    # Dump adj for specific cells
    print("\nSpecific cell adjacencies:")
    for cid in [31, 33, 35, 37, 39, 8, 9, 28, 29]:
        task = planner._get_task_by_id(cid)
        if task:
            status = "DONE" if task.completed else "ACTIVE"
            print(f"  Cell {cid}: px={task.px}, y=[{task.pd},{task.pu}], adj={sorted(task.adj)}, [{status}]")

    # Now check: is there any path between cell 31 (px=3, y=12-28) and cell 9 (px=9, y=1-28)
    # via free grid cells?
    print("\n=== Checking grid connectivity from cell 31 region to cell 9 region ===")
    # BFS from (3,20) allowing only FREE/COVERED cells
    start = (3, 20)
    targets = [(9, 14)]
    if not gm.is_obstacle(start[0], start[1]):
        visited_g = {start}
        queue = [start]
        found = False
        while queue:
            x, y = queue.pop(0)
            if (x, y) in targets:
                found = True
                break
            for dx, dy in [(1,0),(-1,0),(0,1),(0,-1)]:
                nx, ny = x+dx, y+dy
                if 0<=nx<gm.width and 0<=ny<gm.height and (nx,ny) not in visited_g:
                    if gm.grid[ny, nx] in (GridMap.FREE, GridMap.COVERED):
                        visited_g.add((nx,ny))
                        queue.append((nx,ny))
        print(f"  Grid path from {start} to {targets[0]}: {'EXISTS' if found else 'BLOCKED'}")

    # Also check cell decomposition connectivity
    active = [t for t in planner.cts if not t.completed]
    adj = {}
    for task in active:
        adj[task.id] = [n for n in task.adj if planner._get_task_by_id(n) and not planner._get_task_by_id(n).completed]
    
    # BFS from 31
    from collections import deque
    if 31 in adj:
        visited = {31}
        q = deque([31])
        while q:
            c = q.popleft()
            for n in adj.get(c, []):
                if n not in visited:
                    visited.add(n)
                    q.append(n)
        print(f"  Cell-decomposition: cell 31 connects to: {sorted(visited)}")
        print(f"  Does cell 31 connect to cell 9? {9 in visited}")
        print(f"  Does cell 31 connect to cell 28? {28 in visited}")

if __name__ == "__main__":
    run_debug()

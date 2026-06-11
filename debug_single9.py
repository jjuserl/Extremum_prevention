"""调试: 追踪单元完成时下一个单元的选择逻辑
   重点: 当一个单元被完成时，_generate_global_tour 是如何选下一个的
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from collections import deque
from hcpp.scenarios import ScenarioGenerator
from hcpp.sensor import SensorModel
from hcpp.hcpp_planner import HCPPPlanner

def _patched_generate_global_tour(self, verbose=False):
    """原始逻辑复现 + 打印，便于分析"""
    active_tasks = [t for t in self.cts if not t.completed]
    if not active_tasks:
        return []

    adj_dict = {}
    for task in active_tasks:
        adj_dict[task.id] = [n for n in task.adj
                             if self._get_task_by_id(n)
                             and not self._get_task_by_id(n).completed]

    def dist_to_robot(task):
        return abs(task.px - self.rx) + min(
            abs(task.pu - self.ry), abs(task.pd - self.ry))

    def _col_degree(tid):
        pxs = set()
        for nid in adj_dict.get(tid, []):
            nt = self._get_task_by_id(nid)
            if nt is not None:
                pxs.add(nt.px)
        return len(pxs)

    def _is_brim(tid):
        return _col_degree(tid) <= 1

    brim_set = set()
    for tid in adj_dict:
        if _is_brim(tid):
            brim_set.add(tid)

    if verbose:
        print(f"  robot=({self.rx},{self.ry})")
        print(f"  active cells: {sorted([t.id for t in active_tasks])}")
        print(f"  brim cells: {sorted(brim_set)}")
        for t in active_tasks:
            print(f"    cell {t.id}: px={t.px}, y=[{t.pd},{t.pu}], "
                  f"adj={sorted(adj_dict[t.id])}, col_deg={_col_degree(t.id)}, "
                  f"brim={'Y' if _is_brim(t.id) else 'N'}, dist={dist_to_robot(t)}")

    # Choose start
    brim_active = [t for t in active_tasks if t.id in brim_set]
    if brim_active:
        start_task = min(brim_active, key=dist_to_robot)
    else:
        start_task = min(active_tasks, key=dist_to_robot)
    if verbose:
        print(f"  start_task: cell {start_task.id}")

    tour = [start_task.id]
    visited = {start_task.id}

    # Remove visited from adj_dict to update degrees dynamically
    for nid in adj_dict.get(start_task.id, []):
        if nid in adj_dict:
            adj_dict[nid] = [n for n in adj_dict[nid] if n != start_task.id]
    for tid in list(adj_dict.keys()):
        if tid not in visited and _is_brim(tid):
            brim_set.add(tid)

    step_count = 0
    while len(tour) < len(active_tasks):
        current_id = tour[-1]
        neighbors = [n for n in adj_dict.get(current_id, [])
                     if n not in visited and n in adj_dict]

        if not neighbors:
            # No unvisited neighbors: BFS for nearest unvisited task
            unvisited = [t for t in active_tasks if t.id not in visited]
            if not unvisited:
                break
            next_id = self._bfs_nearest_unvisited(current_id, visited, adj_dict)
            if next_id is None:
                nearest = min(unvisited, key=dist_to_robot)
                next_id = nearest.id
            if verbose and step_count < 3:
                print(f"  [BFS jump] current={current_id}, next={next_id}")
            tour.append(next_id)
            visited.add(next_id)
            for nid in adj_dict.get(next_id, []):
                if nid in adj_dict:
                    adj_dict[nid] = [n for n in adj_dict[nid] if n != next_id]
            for tid in list(adj_dict.keys()):
                if tid not in visited and _is_brim(tid):
                    brim_set.add(tid)
            step_count += 1
            continue

        cur_task = self._get_task_by_id(current_id)
        cur_px = cur_task.px if cur_task else self.rx

        def _brim_dist_via(nid):
            if _is_brim(nid):
                return 0
            q = deque([(nid, 0)])
            bfs_vis = {nid, current_id}
            while q:
                cur, d = q.popleft()
                for nn in adj_dict.get(cur, []):
                    if nn not in bfs_vis and nn not in visited:
                        if _is_brim(nn):
                            return d + 1
                        bfs_vis.add(nn)
                        q.append((nn, d + 1))
            return float('inf')

        # Score neighbors
        if verbose and step_count < 5:
            print(f"  [pick next] from current={current_id}, neighbors={sorted(neighbors)}:")
            for nid in sorted(neighbors):
                bd = _brim_dist_via(nid)
                nt = self._get_task_by_id(nid)
                pxdiff = abs(nt.px - cur_px) if nt else 999
                print(f"    cell {nid}: brim_dist={bd}, px_diff={pxdiff}")

        next_id = min(neighbors, key=lambda nid: (
            _brim_dist_via(nid),
            abs(self._get_task_by_id(nid).px - cur_px) if self._get_task_by_id(nid) else 999))

        if verbose and step_count < 5:
            print(f"    -> picked cell {next_id}")

        tour.append(next_id)
        visited.add(next_id)
        for nid in adj_dict.get(next_id, []):
            if nid in adj_dict:
                adj_dict[nid] = [n for n in adj_dict[nid] if n != next_id]
        for tid in list(adj_dict.keys()):
            if tid not in visited and _is_brim(tid):
                brim_set.add(tid)
        step_count += 1

    return tour


def run_debug():
    grid_map, (start_gx, start_gy) = ScenarioGenerator.scenario2_sparse()
    sensor = SensorModel(range_max=3.0, angle_resolution=2.0, fov=360.0)
    planner = HCPPPlanner(grid_map, sensor)
    planner.initialize(start_gx, start_gy)

    last_task_id = None
    task_transitions = []

    for step in range(1, 1000):
        result = planner.step()
        if result is None:
            break

        # Find current task (from planner's active)
        cur = None
        for t in planner.cts:
            if not t.completed and t.px == planner.rx and t.pd <= planner.ry <= t.pu:
                cur = t.id
                break
        if cur is None:
            # fallback: find any active task where robot is inside
            for t in planner.cts:
                if not t.completed and t.pd <= planner.ry <= t.pu:
                    cur = t.id
                    break

        if cur != last_task_id:
            task_transitions.append((step, last_task_id, cur, planner.rx, planner.ry))
            # When we transition TO a new cell, it means the previous one was just completed
            # Print analysis at interesting transitions
            if last_task_id is not None and step > 50:
                print(f"\n=== Step {step}: transition cell {last_task_id} -> cell {cur} ===")
                print(f"  robot at ({planner.rx},{planner.ry})")
                print(f"  _global_tour: {planner._global_tour[:20]}")
                print(f"  _current_task_idx: {planner._current_task_idx}")
                # Print current state with patched tour generator
                tour = _patched_generate_global_tour(planner, verbose=True)
                print(f"  regenerated tour first 15: {tour[:15]}")
                if len(task_transitions) > 8:
                    break
            last_task_id = cur

    print("\n=== Summary of task transitions ===")
    for s, from_t, to_t, x, y in task_transitions:
        print(f"  Step {s}: cell {from_t} -> cell {to_t}, robot=({x},{y})")


if __name__ == "__main__":
    run_debug()

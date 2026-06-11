"""
HCPP: 分层覆盖路径规划 (Hierarchy Coverage Path Planning)
     带主动极值预防 (Proactive Extremum Prevention)

严格遵循论文 "Hierarchy Coverage Path Planning With Proactive
Extremum Prevention in Unknown Environments" (IEEE RAL, 2025) 实现。

核心模块:
  (1) 任务管理 (Task Management) - Boustrophedon 单元分解 + 动态更新
  (2) 全局巡游规划 (GTP) - 邻接图 + 顶点分类(边缘/内部) + brim-first 巡游
  (3) 局部路径规划 (LPP) - 沿未覆盖区域边界移动，保持连通性
  (4) HCPP 主循环 (Algorithm 4) - 感知→更新CTS→GTP→LPP→执行→循环
"""

import numpy as np
from collections import deque
import heapq
import math
from .map_grid import GridMap


# =============================================================================
# 覆盖任务结构 (CTS: Coverage Task Structure)
# =============================================================================

class CoverageTask:
    """
    覆盖单元的五元组: {ID, px, pu, pd, adj}

    论文定义:
      ID  - 单元唯一标识
      px  - 单元中线 x 坐标 (centerline)
      pu  - 单元上端点 y 坐标
      pd  - 单元下端点 y 坐标
      adj - 相邻单元 ID 列表 (共享公共边界)
    """
    __slots__ = ('id', 'px', 'pu', 'pd', 'adj', 'completed',
                 'visited_segments', 'r1', 'split_flag')

    def __init__(self, task_id, px, pu, pd, adj=None, r1=10):
        self.id = task_id
        self.px = px
        self.pu = pu          # upper y
        self.pd = pd          # lower y
        self.adj = adj if adj is not None else []
        self.completed = False
        self.r1 = r1
        # 跟踪机器人实际访问过的中线y范围 [(y_start, y_end), ...]
        self.visited_segments = []
        self.split_flag = False  # 标记是否已被拆分

    def __repr__(self):
        return (f"CT(id={self.id}, px={self.px}, "
                f"pu={self.pu}, pd={self.pd}, adj={self.adj}, "
                f"done={self.completed})")

    @property
    def upper_endpoint(self):
        return (self.px, self.pu)

    @property
    def lower_endpoint(self):
        return (self.px, self.pd)

    @property
    def length(self):
        return abs(self.pu - self.pd)

    def y_range(self):
        return (min(self.pu, self.pd), max(self.pu, self.pd))

    def mark_visited_y(self, gy):
        """标记中线 y 坐标已被机器人访问"""
        y_min, y_max = self.y_range()
        if gy < y_min or gy > y_max:
            return
        # 扩展已有段或创建新段
        merged = False
        for i, (s, e) in enumerate(self.visited_segments):
            if s - 1 <= gy <= e + 1:
                self.visited_segments[i] = (min(s, gy), max(e, gy))
                merged = True
                break
        if not merged:
            self.visited_segments.append((gy, gy))
        # 合并重叠段
        self._merge_segments()
        # 检查是否完成
        self._check_completion()

    def _merge_segments(self):
        if len(self.visited_segments) <= 1:
            return
        sorted_segs = sorted(self.visited_segments)
        merged = [sorted_segs[0]]
        for seg in sorted_segs[1:]:
            last = merged[-1]
            if seg[0] <= last[1] + 1:
                merged[-1] = (last[0], max(last[1], seg[1]))
            else:
                merged.append(seg)
        self.visited_segments = merged

    def _check_completion(self):
        """当所有中线 y 都被访问过时，标记完成 (100% 覆盖)"""
        y_min, y_max = self.y_range()
        covered_y = 0
        for s, e in self.visited_segments:
            cs = max(s, y_min)
            ce = min(e, y_max)
            if ce >= cs:
                covered_y += (ce - cs + 1)
        total_y = y_max - y_min + 1
        self.completed = (covered_y >= total_y)

    def get_uncovered_segments(self):
        """返回单元内未覆盖的 y 范围列表 [(start, end), ...]"""
        y_min, y_max = self.y_range()
        if not self.visited_segments:
            return [(y_min, y_max)]
        gaps = []
        cur = y_min
        for s, e in sorted(self.visited_segments):
            if s > cur:
                gaps.append((cur, s - 1))
            cur = max(cur, e + 1)
        if cur <= y_max:
            gaps.append((cur, y_max))
        return gaps


# =============================================================================
# HCPP 规划器主类
# =============================================================================

class HCPPPlanner:
    """
    HCPP 规划器: 分层覆盖路径规划与主动极值预防

    严格遵循论文 Algorithm 1-4 实现。
    """

    def __init__(self, grid_map, sensor, cell_width=None):
        self.grid_map = grid_map
        self.sensor = sensor
        # 传感器覆盖半径 (格数)
        self.r = int(sensor.range_max / grid_map.resolution)
        # 单元宽 r1 = 工具宽度 (默认1=单格子)
        if cell_width is not None:
            self.r1 = cell_width
        else:
            self.r1 = 1

        self.rx = self.ry = 0
        self.path = []
        self.extremum_count = 0
        self.comp_time = 0.0

        # CTS
        self.cts = []
        self._next_id = 0
        self._task_id_map = {}      # O(1) task lookup by id
        self._cached_adj_dict = None  # cached adjacency graph
        self._global_tour = []
        self._current_task_idx = 0
        self._local_path = []
        self._local_path_idx = 0

        self._step_count = 0
        self._initialized = False

        # 已访问集合 (用于覆盖判断)
        self._visited_cells = set()

        # 方向定义: 上右下左 (4邻域)
        self._dirs_4 = [(0, -1), (1, 0), (0, 1), (-1, 0)]
        # 8邻域
        self._dirs_8 = [(0, -1), (1, -1), (1, 0), (1, 1),
                        (0, 1), (-1, 1), (-1, 0), (-1, -1)]

    # -------------------------------------------------------------------------
    # 初始化
    # -------------------------------------------------------------------------

    def initialize(self, sx, sy):
        """初始化机器人起始位置并执行初始感知"""
        self.rx, self.ry = sx, sy
        self.grid_map.set_free(sx, sy)
        self.grid_map.set_covered(sx, sy)
        self.path = [(sx, sy)]
        self._visited_cells = {(sx, sy)}
        self._initialized = True

        # 初始感知 (仅发现，不标记覆盖)
        self._sense()

        # 基于当前已知区域执行Boustrophedon单元分解
        self._init_cell_decomposition()

        # 生成初始全局巡游
        self._global_tour = self._generate_global_tour()
        self._current_task_idx = 0
        self._local_path = []
        self._local_path_idx = 0

    def _sense(self):
        """
        传感器感知: 将传感器范围内的 UNKNOWN 格子标记为 FREE

        使用简单的圆形区域检测 (比逐射线追踪快很多)。
        对于已知地图的仿真，圆形检测足够准确。
        """
        gm = self.grid_map
        r = self.r
        rx, ry = self.rx, self.ry
        r2 = r * r

        # 使用numpy切片加速
        x_min = max(0, rx - r)
        x_max = min(gm.width - 1, rx + r)
        y_min = max(0, ry - r)
        y_max = min(gm.height - 1, ry + r)

        for gy in range(y_min, y_max + 1):
            for gx in range(x_min, x_max + 1):
                dx = gx - rx
                dy = gy - ry
                if dx * dx + dy * dy <= r2:
                    if gm.grid[gy, gx] == GridMap.UNKNOWN:
                        gm.set_free(gx, gy)

    def _cover_nearby(self):
        """
        标记当前格子为已覆盖 (单格工具宽度)。
        与对比基线保持一致: 走到才算覆盖。
        """
        gm = self.grid_map
        rx, ry = self.rx, self.ry
        if gm.grid[ry, rx] == GridMap.FREE:
            gm.grid[ry, rx] = GridMap.COVERED

    # -------------------------------------------------------------------------
    # Algorithm 1: 任务管理 (Boustrophedon 单元分解)
    # -------------------------------------------------------------------------

    def _init_cell_decomposition(self):
        """
        初始单元分解:
        未探索前，按等长垂直条带将地图划分成初步单元。
        每个宽度为 r1 的列创建一个覆盖整个地图高度的单元。
        真正的障碍物分割发生在后续的 _update_cell_decomposition 中。
        """
        gm = self.grid_map
        self.cts = []
        self._next_id = 0

        half_w = self.r1 // 2

        # 以 r1 为步长创建垂直条带单元，每个单元占据整列高度
        for px in range(half_w, gm.width, self.r1):
            # 初始时假设整列为一个单元；障碍物发现后在 update 中分割
            task = CoverageTask(
                self._next_id, px, gm.height - 1, 0,
                r1=self.r1
            )
            self.cts.append(task)
            self._next_id += 1

        # 构建相邻关系
        self._build_adjacency()

    def _build_adjacency(self):
        """构建单元间邻接关系: 相邻列的 y 范围重叠视为相邻"""
        # Rebuild task ID map
        self._task_id_map = {t.id: t for t in self.cts}
        # Invalidate adjacency cache
        self._cached_adj_dict = None

        for t in self.cts:
            t.adj = []

        sorted_tasks = sorted(self.cts, key=lambda t: (t.px, t.pd))

        for i, t1 in enumerate(sorted_tasks):
            for t2 in sorted_tasks[i + 1:]:
                if t2.px - t1.px > self.r1:
                    break
                if t2.px - t1.px == self.r1:
                    y1_min, y1_max = t1.y_range()
                    y2_min, y2_max = t2.y_range()
                    if y1_min <= y2_max and y2_min <= y1_max:
                        t1.adj.append(t2.id)
                        t2.adj.append(t1.id)

    def _update_cell_decomposition(self, do_splitting=False):
        """
        动态任务更新 (Algorithm 1):
        1. 检测已探索的障碍物侵入已知单元 → 仅在障碍物真正阻断单元中线时分割
        2. 根据实际发现的 FREE 区域，合并或扩展单元边界
        3. 为新探索区域创建覆盖单元

        关键原则: 单元分割只发生在"发现障碍物边界"之后，
        通过沿障碍物边界一圈鉴别后，才重新划分被障碍物真正阻断的单元。
        do_splitting: 是否执行访问段分割 (较少频率执行)
        """
        gm = self.grid_map
        tasks_to_remove = set()
        new_tasks = []
        has_changes = False

        # ---- Step 0: 访问段分割 - 将机器人已访问中段的单元拆分为子单元 ----
        # 论文规则: 覆盖到单元中段 → 拆分为上下两个独立单元
        # 仅在 do_splitting=True 时执行 (避免过于频繁触发GTP重建)
        if do_splitting:
            for task in self.cts:
                if task.completed or not task.visited_segments:
                    continue
                gaps = task.get_uncovered_segments()
                if not gaps:
                    continue
                # Only split if there are multiple gaps or significant uncovered portions
                non_trivial_gaps = [(s, e) for s, e in gaps if (e - s + 1) >= 2]
                if len(non_trivial_gaps) >= 2 or (
                        len(non_trivial_gaps) == 1 and len(gaps) >= 2):
                    tasks_to_remove.add(task.id)
                    for gap_s, gap_e in non_trivial_gaps:
                        new_task = CoverageTask(
                            self._next_id, task.px, gap_e, gap_s,
                            r1=task.r1
                        )
                        new_tasks.append(new_task)
                        self._next_id += 1

        # ---- Step 1: 障碍物检测与单元分割（仅在障碍物真正阻断中线时分割） ----
        for task in self.cts:
            if task.completed or task.id in tasks_to_remove:
                continue

            px = task.px
            y_min, y_max = task.y_range()

            # 收集单元中线上的已探索障碍物连续段
            obstacle_segments = []
            seg_start = None
            for gy in range(y_min, y_max + 1):
                if gm.grid[gy, px] == GridMap.OBSTACLE:
                    if seg_start is None:
                        seg_start = gy
                else:
                    if seg_start is not None:
                        obstacle_segments.append((seg_start, gy - 1))
                        seg_start = None
            if seg_start is not None:
                obstacle_segments.append((seg_start, y_max))

            if not obstacle_segments:
                continue

            # 仅当障碍物段完全跨越单元中线（从 y_min 到 y_max 有"阻断"段时才分割）
            # 一个障碍物段 (os, oe) 阻断单元当且仅当它真正将单元分成多个 FREE/COVERED 段
            # 即：单元被障碍物段打断后仍剩余至少一段可通行区域
            # 这里简化：只要障碍物占据了单元的部分行，就将剩余 FREE/COVERED 连续段转为子单元
            # 并将原单元废弃
            free_segments = []
            curr = y_min
            for os, oe in obstacle_segments:
                if curr < os:
                    # (curr, os-1) 是一段自由区域；需要确认真实可通行
                    has_traversable = False
                    for gy in range(curr, os):
                        if gm.grid[gy, px] in (GridMap.FREE,
                                               GridMap.COVERED):
                            has_traversable = True
                            break
                    if has_traversable:
                        free_segments.append((curr, os - 1))
                curr = max(curr, oe + 1)
            if curr <= y_max:
                has_traversable = False
                for gy in range(curr, y_max + 1):
                    if gm.grid[gy, px] in (GridMap.FREE, GridMap.COVERED):
                        has_traversable = True
                        break
                if has_traversable:
                    free_segments.append((curr, y_max))

            # 只有当障碍物真正将单元拆分成多个可通行子单元时才分割
            # free_segments >= 2：障碍物在单元中部，上下都有 free
            # free_segments == 1：障碍物只在单元顶部/底部，不需要分割，只需收缩单元边界
            if len(free_segments) >= 2:
                tasks_to_remove.add(task.id)
                for fd, fu in free_segments:
                    new_task = CoverageTask(
                        self._next_id, px, fu, fd, r1=self.r1
                    )
                    new_tasks.append(new_task)
                    self._next_id += 1
            elif len(free_segments) == 1:
                # 障碍物仅在单元顶部/底部，收缩单元边界
                fd, fu = free_segments[0]
                if fd != y_min or fu != y_max:
                    task.pu = fu
                    task.pd = fd
                    has_changes = True

        # ---- Step 2: 新区域扩展 ----
        new_cell_tasks = self._extend_decomposition_for_new_areas()
        if new_cell_tasks:
            new_tasks.extend(new_cell_tasks)
            has_changes = True

        # ---- Step 3: 应用变更 ----
        if tasks_to_remove or new_tasks:
            has_changes = True
            self.cts = [t for t in self.cts if t.id not in tasks_to_remove]
            self.cts.extend(new_tasks)
            self._build_adjacency()

        return has_changes

    def _extend_decomposition_for_new_areas(self):
        """
        为新探索的 FREE 空间创建覆盖单元。
        仅当某列没有对应单元（或列中发现了现有单元覆盖范围之外的连续 FREE 段）时才创建。
        """
        gm = self.grid_map
        new_tasks = []

        # 收集已有单元覆盖的区域（包括已完成的单元，它们仍然占据空间）
        covered_regions = {}
        for task in self.cts:
            if task.px not in covered_regions:
                covered_regions[task.px] = []
            covered_regions[task.px].append(task.y_range())

        half_w = self.r1 // 2

        for px in range(half_w, gm.width, self.r1):
            existing_ranges = covered_regions.get(px, [])

            in_free = False
            segment_start = 0

            for gy in range(gm.height):
                cell_state = gm.grid[gy, px]
                is_valid_cell = (cell_state == GridMap.FREE or
                                 cell_state == GridMap.COVERED)

                if is_valid_cell and not in_free:
                    in_free = True
                    segment_start = gy
                elif (not is_valid_cell) and in_free:
                    in_free = False
                    if not self._segment_overlaps_existing(
                            segment_start, gy - 1, existing_ranges):
                        new_task = CoverageTask(
                            self._next_id, px, gy - 1, segment_start,
                            r1=self.r1
                        )
                        new_tasks.append(new_task)
                        self._next_id += 1

            if in_free:
                if not self._segment_overlaps_existing(
                        segment_start, gm.height - 1, existing_ranges):
                    new_task = CoverageTask(
                        self._next_id, px, gm.height - 1, segment_start,
                        r1=self.r1
                    )
                    new_tasks.append(new_task)
                    self._next_id += 1

        return new_tasks

    def _segment_overlaps_existing(self, y1, y2, existing_ranges):
        new_min, new_max = min(y1, y2), max(y1, y2)
        for ey_min, ey_max in existing_ranges:
            if new_min <= ey_max and ey_min <= new_max:
                return True
        return False

    def _is_task_done(self):
        return all(t.completed for t in self.cts)

    # -------------------------------------------------------------------------
    # Algorithm 2: 全局巡游规划 (GTP)
    # -------------------------------------------------------------------------

    def _build_adjacency_graph(self):
        """构建邻接图 G=(V,E) (使用缓存)"""
        if self._cached_adj_dict is not None:
            return self._cached_adj_dict
        adj_dict = {}
        for task in self.cts:
            if not task.completed:
                adj_dict[task.id] = [n for n in task.adj
                                     if self._get_task_by_id(n)
                                     and not self._get_task_by_id(n).completed]
        self._cached_adj_dict = adj_dict
        return adj_dict

    def _classify_vertices(self, adj_dict):
        """
        顶点分类:
        - Brim vertex (边缘顶点): degree ≤ 1, 位于未覆盖区域边界
        - Internal vertex (内部顶点): degree > 1, 移除会导致图分裂
        """
        brim_set = set()
        internal_set = set()
        for tid, neighbors in adj_dict.items():
            if len(neighbors) <= 1:
                brim_set.add(tid)
            else:
                internal_set.add(tid)
        return brim_set, internal_set

    def _get_task_by_id(self, task_id):
        return self._task_id_map.get(task_id)

    def _generate_global_tour(self):
        """
        GTP 全局巡游生成 (Algorithm 2):

        核心策略: 优先选择边缘顶点 (brim-first) + 动态更新
        - 从距离机器人最近的边缘单元开始
        - 每步: 若候选是边缘顶点，直接加入GT
        - 若候选是内部顶点，BFS找最近的边缘顶点
        - 加入GT后，更新剩余顶点的度数，重新分类 brim/internal
        - 这确保机器人始终从"边缘"工作，防止创建不连通的未覆盖区域

        计算复杂度: O(N^2), N = 当前单元数
        """
        active_tasks = [t for t in self.cts if not t.completed]
        if not active_tasks:
            return []

        # Build mutable adjacency graph
        adj_dict = {}
        for task in active_tasks:
            adj_dict[task.id] = [n for n in task.adj
                                 if self._get_task_by_id(n)
                                 and not self._get_task_by_id(n).completed]

        def dist_to_robot(task):
            return abs(task.px - self.rx) + min(
                abs(task.pu - self.ry), abs(task.pd - self.ry))

        # Dynamic brim classification: degree <= 1 = brim
        brim_set = set()
        for tid, neighbors in adj_dict.items():
            if len(neighbors) <= 1:
                brim_set.add(tid)

        # Choose start: nearest brim cell (or nearest overall)
        brim_active = [t for t in active_tasks if t.id in brim_set]
        if brim_active:
            start_task = min(brim_active, key=dist_to_robot)
        else:
            start_task = min(active_tasks, key=dist_to_robot)

        tour = [start_task.id]
        visited = {start_task.id}

        # Remove visited from adj_dict to update degrees dynamically
        for nid in adj_dict.get(start_task.id, []):
            if nid in adj_dict:
                adj_dict[nid] = [n for n in adj_dict[nid]
                                 if n != start_task.id]

        while len(tour) < len(active_tasks):
            current_id = tour[-1]

            # Get unvisited neighbors still in the active graph
            neighbors = [n for n in adj_dict.get(current_id, [])
                         if n not in visited and n in adj_dict]

            if not neighbors:
                # No unvisited neighbors: BFS for nearest unvisited task
                unvisited = [t for t in active_tasks if t.id not in visited]
                if not unvisited:
                    break
                next_id = self._bfs_nearest_unvisited(
                    current_id, visited, adj_dict)
                if next_id is None:
                    nearest = min(unvisited, key=dist_to_robot)
                    next_id = nearest.id
                tour.append(next_id)
                visited.add(next_id)
                # Remove from adj to update degrees
                for nid in adj_dict.get(next_id, []):
                    if nid in adj_dict:
                        adj_dict[nid] = [n for n in adj_dict[nid]
                                         if n != next_id]
                # Reclassify: vertices that lost neighbors may become brim
                for tid in list(adj_dict.keys()):
                    if tid not in visited and len(adj_dict[tid]) <= 1:
                        brim_set.add(tid)
                continue

            # Prefer brim neighbor
            brim_neighbors = [n for n in neighbors if n in brim_set]
            if brim_neighbors:
                def _brim_dist(nid):
                    t = self._get_task_by_id(nid)
                    if t is None:
                        return float('inf')
                    return dist_to_robot(t)
                next_id = min(brim_neighbors, key=_brim_dist)
            else:
                # All neighbors are internal: BFS find nearest brim
                next_id = self._bfs_find_brim(
                    current_id, adj_dict, brim_set, visited)
                if next_id is None:
                    next_id = min(neighbors,
                                  key=lambda nid: dist_to_robot(
                                      self._get_task_by_id(nid)))

            tour.append(next_id)
            visited.add(next_id)

            # Remove visited from neighbors' adj lists -> update degrees
            for nid in adj_dict.get(next_id, []):
                if nid in adj_dict:
                    adj_dict[nid] = [n for n in adj_dict[nid]
                                     if n != next_id]

            # Reclassify: vertices whose degree dropped to <= 1 become brim
            for tid in list(adj_dict.keys()):
                if tid not in visited and len(adj_dict[tid]) <= 1:
                    brim_set.add(tid)

        return tour

    def _bfs_nearest_unvisited(self, start_id, visited, adj_dict):
        """BFS 搜索最近的未访问单元"""
        queue = deque([start_id])
        bfs_visited = {start_id}
        while queue:
            cur = queue.popleft()
            for nid in adj_dict.get(cur, []):
                if nid in bfs_visited:
                    continue
                bfs_visited.add(nid)
                if nid not in visited:
                    return nid
                queue.append(nid)
        return None

    def _bfs_find_brim(self, start_id, adj_dict, brim_set, visited):
        """BFS 搜索第一个边缘顶点"""
        queue = deque([start_id])
        bfs_visited = {start_id}
        while queue:
            cur = queue.popleft()
            for nid in adj_dict.get(cur, []):
                if nid in bfs_visited:
                    continue
                bfs_visited.add(nid)
                if nid in visited:
                    continue
                if nid in brim_set:
                    return nid
                queue.append(nid)
        return None

    # -------------------------------------------------------------------------
    # Algorithm 3: 局部路径规划 (LPP)
    # -------------------------------------------------------------------------

    def _generate_local_path(self, current_task_id, next_task_id):
        """
        局部路径规划 (Algorithm 3):

        核心原则: 沿未覆盖区域边界移动，保持未覆盖区域的连通性

        情况:
        - 相邻或不连通: A* 直接路径 + 中线覆盖
        - 连通但不相邻: 沿边界路径 (右手/左手法则)，选较短者
        """
        current = self._get_task_by_id(current_task_id)
        next_task = self._get_task_by_id(next_task_id)

        if current is None or next_task is None:
            return self._fallback_frontier_path()

        is_adjacent = next_task_id in current.adj
        is_connected = self._cells_connected(current, next_task)

        if is_adjacent or not is_connected:
            return self._plan_direct_path(current, next_task)
        else:
            return self._plan_boundary_path(current, next_task)

    def _cells_connected(self, task1, task2):
        """BFS 检查两个单元是否连通"""
        adj_dict = self._build_adjacency_graph()
        if task1.id not in adj_dict or task2.id not in adj_dict:
            return False

        queue = deque([task1.id])
        visited = {task1.id}
        while queue:
            cur = queue.popleft()
            if cur == task2.id:
                return True
            for nid in adj_dict.get(cur, []):
                if nid not in visited:
                    visited.add(nid)
                    queue.append(nid)
        return False

    def _plan_direct_path(self, current, next_task):
        """
        直接路径: A* 到较近端点 + 沿中线覆盖
        """
        gm = self.grid_map

        # 选择较近端点
        dist_upper = abs(self.rx - next_task.px) + abs(self.ry - next_task.pu)
        dist_lower = abs(self.rx - next_task.px) + abs(self.ry - next_task.pd)

        if dist_upper <= dist_lower:
            target = (next_task.px, next_task.pu)
            start_y = next_task.pu
            end_y = next_task.pd
        else:
            target = (next_task.px, next_task.pd)
            start_y = next_task.pd
            end_y = next_task.pu

        path = []

        # 1. A* 到目标端点 (允许穿越UNKNOWN以到达目标)
        move_path = self._astar(self.rx, self.ry, target[0], target[1],
                                allow_unknown=True)
        if move_path:
            path.extend(move_path)

        # 2. 中线覆盖
        step = -1 if start_y > end_y else 1
        y = start_y + step
        while y != end_y + step:
            if gm.is_valid(next_task.px, y) and not gm.is_obstacle(next_task.px, y):
                path.append((next_task.px, y))
            y += step

        if not path:
            return self._fallback_frontier_path()
        return path

    def _plan_boundary_path(self, current, next_task):
        """
        沿边界路径规划 (Algorithm 3):

        生成顺时针/逆时针两条沿未覆盖区域边界的路径，选择较短者
        """
        gm = self.grid_map

        # 选择较近端点
        dist_upper = abs(self.rx - next_task.px) + abs(self.ry - next_task.pu)
        dist_lower = abs(self.rx - next_task.px) + abs(self.ry - next_task.pd)

        if dist_upper <= dist_lower:
            target = (next_task.px, next_task.pu)
            start_y, end_y = next_task.pu, next_task.pd
        else:
            target = (next_task.px, next_task.pd)
            start_y, end_y = next_task.pd, next_task.pu

        # 生成顺时针路径 (右手法则)
        cw_path = self._trace_boundary(
            self.rx, self.ry, target[0], target[1],
            clockwise=True, max_steps=3000)

        # 生成逆时针路径 (左手法则)
        ccw_path = self._trace_boundary(
            self.rx, self.ry, target[0], target[1],
            clockwise=False, max_steps=3000)

        # 选择较短者
        best_path = None
        if cw_path and ccw_path:
            best_path = cw_path if len(cw_path) <= len(ccw_path) else ccw_path
        elif cw_path:
            best_path = cw_path
        elif ccw_path:
            best_path = ccw_path

        if best_path is None:
            best_path = self._astar(self.rx, self.ry, target[0], target[1],
                                    allow_unknown=True)
            if best_path is None:
                return self._fallback_frontier_path()

        # 追加中线覆盖
        step = -1 if start_y > end_y else 1
        y = start_y + step
        while y != end_y + step:
            if gm.is_valid(next_task.px, y) and not gm.is_obstacle(next_task.px, y):
                best_path.append((next_task.px, y))
            y += step

        return best_path

    def _trace_boundary(self, sx, sy, gx, gy, clockwise=True, max_steps=3000):
        """
        沿未覆盖区域边界追踪 (右手/左手法则)

        关键: 沿未覆盖区域 (FREE格子) 与障碍物/未知区域的边界移动
        """
        gm = self.grid_map

        # direction order for boundary following
        dirs = [(0, -1), (1, 0), (0, 1), (-1, 0)]  # N, E, S, W

        if clockwise:
            # 右手法则: 优先右转
            turn_order = [1, 0, -1, 2]  # right, forward, left, back
        else:
            # 左手法则: 优先左转
            turn_order = [-1, 0, 1, 2]  # left, forward, right, back

        # 初始方向: 指向目标
        if abs(gx - sx) >= abs(gy - sy):
            init_dir = 1 if gx > sx else 3  # E or W
        else:
            init_dir = 2 if gy > sy else 0  # S or N

        path = [(sx, sy)]
        cx, cy = sx, sy
        cur_dir = init_dir
        visited_local = {(sx, sy)}
        steps = 0

        while steps < max_steps:
            if (cx, cy) == (gx, gy):
                return path

            # 防止路径过长
            if len(path) > max_steps:
                break

            moved = False
            for turn in turn_order:
                new_dir = (cur_dir + turn) % 4
                dx, dy = dirs[new_dir]
                nx, ny = cx + dx, cy + dy

                if not gm.is_valid(nx, ny):
                    continue
                if gm.is_obstacle(nx, ny):
                    continue
                if not gm.is_explored(nx, ny):
                    continue

                # 边界偏好: 邻接未知或障碍物的格子
                is_boundary = self._is_boundary_cell(nx, ny)

                if is_boundary or (nx, ny) not in visited_local:
                    cx, cy = nx, ny
                    cur_dir = new_dir
                    path.append((cx, cy))
                    visited_local.add((cx, cy))
                    moved = True
                    break

            if not moved:
                # 回退: 选择任意可通行的未访问邻居
                for turn in turn_order:
                    new_dir = (cur_dir + turn) % 4
                    dx, dy = dirs[new_dir]
                    nx, ny = cx + dx, cy + dy
                    if gm.is_valid(nx, ny) and not gm.is_obstacle(nx, ny) \
                       and gm.is_explored(nx, ny):
                        cx, cy = nx, ny
                        cur_dir = new_dir
                        path.append((cx, cy))
                        visited_local.add((cx, cy))
                        moved = True
                        break

            if not moved:
                break

            steps += 1

        return None if (cx, cy) != (gx, gy) else path

    def _is_boundary_cell(self, gx, gy):
        """检查格子是否为边界格子 (邻接障碍物或未知区域)"""
        gm = self.grid_map
        for dx, dy in self._dirs_4:
            nx, ny = gx + dx, gy + dy
            if not gm.is_valid(nx, ny):
                return True
            if gm.is_unknown(nx, ny) or gm.is_obstacle(nx, ny):
                return True
        return False

    def _fallback_frontier_path(self):
        """回退策略: 寻找最近前沿，A* 规划到那里 (允许穿越UNKNOWN)"""
        frontier = self._find_frontier()
        if frontier:
            path = self._astar(self.rx, self.ry, frontier[0], frontier[1],
                               allow_unknown=True)
            if path:
                return path
        return []

    # -------------------------------------------------------------------------
    # Algorithm 4: HCPP 主循环
    # -------------------------------------------------------------------------

    def step(self):
        """
        执行单步规划 (Algorithm 4):

        1. 感知环境 (每3步)
        2. 传感器覆盖当前区域
        3. 更新 CTS (每10步)
        4. 若 CTS 变更 → 重新生成 GTP
        5. 生成局部路径 (若当前路径已耗尽)
        6. 沿路径移动一步
        7. 检查终止条件 (每20步)
        """
        import time
        t0 = time.time()
        self._step_count += 1

        # 感知: 每步执行一次 (确保及时感知障碍物和前沿)
        self._sense()

        # 标记传感器范围内的FREE格子为COVERED
        self._cover_nearby()

        # 更新当前任务的中线访问记录
        self._update_task_visit()

        # 检查是否完成 (每10步详细检查)
        if self._step_count % 10 == 0:
            if self._is_done():
                self.comp_time += time.time() - t0
                return None

        # Step 1: 更新 CTS (每10步)
        do_split = (self._step_count % 50 == 0)  # 访问段分割每50步
        if self._step_count % 10 == 0:
            has_changes = self._update_cell_decomposition(do_splitting=do_split)
        else:
            has_changes = False

        # Step 2: 若 CTS 变更 → 重新生成 GTP
        if has_changes:
            old_tid = None
            if self._global_tour and self._current_task_idx < len(self._global_tour):
                old_tid = self._global_tour[self._current_task_idx]

            self._global_tour = self._generate_global_tour()

            if old_tid is not None:
                try:
                    self._current_task_idx = self._global_tour.index(old_tid)
                except ValueError:
                    self._current_task_idx = 0
            else:
                self._current_task_idx = 0

            if not self._local_path or old_tid is None:
                self._local_path = []
                self._local_path_idx = 0

        # 过滤已完成任务
        self._global_tour = [tid for tid in self._global_tour
                             if self._get_task_by_id(tid)
                             and not self._get_task_by_id(tid).completed]

        if not self._global_tour:
            # 沿缓存路径移动
            if self._local_path and self._local_path_idx < len(self._local_path):
                next_cell = self._local_path[self._local_path_idx]
                if self._try_move(next_cell[0], next_cell[1]):
                    self._local_path_idx += 1
                    self.comp_time += time.time() - t0
                    return (self.rx, self.ry)
                else:
                    self._local_path = []
                    self._local_path_idx = 0

            # 没有活跃任务 → 找最近的未覆盖 FREE 格子
            if not self._local_path or self._local_path_idx >= len(self._local_path):
                target = self._find_nearest_free()
                if target:
                    path = self._astar(self.rx, self.ry,
                                       target[0], target[1],
                                       allow_unknown=True)
                    if path and len(path) > 1:
                        self._local_path = path[1:]  # skip current pos
                        self._local_path_idx = 0
                
                if not self._local_path:
                    # 没有 FREE 格子，尝试前沿探索
                    frontier = self._find_frontier()
                    if frontier:
                        path = self._astar(self.rx, self.ry,
                                           frontier[0], frontier[1],
                                           allow_unknown=True)
                        if path and len(path) > 1:
                            self._local_path = path[1:]
                            self._local_path_idx = 0

            if self._step_count % 10 == 0 and self._is_done():
                self.comp_time += time.time() - t0
                return None
            
            # 前沿模式: 找不到 FREE/frontier，尝试回溯
            if (not self._local_path or self._local_path_idx >= len(self._local_path)):
                if self._step_count % 10 == 0 and not self._is_done():
                    self._local_path = self._backtrack_path()
                    self._local_path_idx = 0

            self.comp_time += time.time() - t0
            return (self.rx, self.ry)

        # 确保索引有效
        if self._current_task_idx >= len(self._global_tour):
            self._current_task_idx = 0

        # Step 3: 若当前路径耗尽，生成新路径 (每5步检查一次)
        if (not self._local_path or self._local_path_idx >= len(self._local_path)
                or self._step_count % 5 == 0):
            if not self._local_path or self._local_path_idx >= len(self._local_path):
                current_tid = self._global_tour[self._current_task_idx]
                current_task = self._get_task_by_id(current_tid)

                if current_task and current_task.completed:
                    self._current_task_idx = (self._current_task_idx + 1) % len(self._global_tour)
                    current_tid = self._global_tour[self._current_task_idx]

                if len(self._global_tour) == 1:
                    task = self._get_task_by_id(current_tid)
                    if task:
                        self._local_path = self._generate_single_task_path(task)
                    else:
                        self._local_path = []
                else:
                    next_idx = (self._current_task_idx + 1) % len(self._global_tour)
                    next_tid = self._global_tour[next_idx]
                    self._local_path = self._generate_local_path(current_tid, next_tid)

                self._local_path_idx = 0

                # 路径生成后，前进到下一个任务
                if len(self._global_tour) > 1:
                    self._current_task_idx = (self._current_task_idx + 1) % len(self._global_tour)

        if not self._local_path:
            # 所有路径生成失败 → 尝试前沿探索或最近 FREE 格子
            if self._step_count % 5 == 0:
                target = self._find_nearest_free()
                if target:
                    self._local_path = self._astar(
                        self.rx, self.ry, target[0], target[1],
                        allow_unknown=True)
                    self._local_path_idx = 0
            if not self._local_path and self._step_count % 5 == 0:
                frontier = self._find_frontier()
                if frontier:
                    self._local_path = self._astar(
                        self.rx, self.ry, frontier[0], frontier[1],
                        allow_unknown=True)
                    self._local_path_idx = 0
            if not self._local_path:
                # 跳过当前任务，前进到下一个
                if len(self._global_tour) > 1:
                    self._current_task_idx = (self._current_task_idx + 1) % len(self._global_tour)
                self.extremum_count += 1
                # 尝试回溯: 机器人可能陷入死胡同
                if self.extremum_count % 5 == 0 and not self._is_done():
                    # 还有可达的未覆盖区域，但机器人被困 → 回溯
                    self._local_path = self._backtrack_path()
                    self._local_path_idx = 0
                # 检查是否应该终止 (无可达的未覆盖区域)
                if self.extremum_count % 10 == 0 and self._is_done():
                    self.comp_time += time.time() - t0
                    return None
                self.comp_time += time.time() - t0
                return (self.rx, self.ry)

        # Step 4: 沿路径移动一步
        if self._local_path_idx < len(self._local_path):
            target = self._local_path[self._local_path_idx]
            if self._try_move(target[0], target[1]):
                self._local_path_idx += 1
            else:
                # 移动失败: 清除当前路径，下次重新规划
                self._local_path = []
                self._local_path_idx = 0

        self.comp_time += time.time() - t0
        return (self.rx, self.ry)

    def _update_task_visit(self):
        """更新机器人所在位置对应的任务访问记录"""
        rx, ry = self.rx, self.ry
        for task in self.cts:
            if task.completed:
                continue
            half_w = self.r1 // 2
            if abs(rx - task.px) <= half_w:
                y_min, y_max = task.y_range()
                if y_min <= ry <= y_max:
                    task.mark_visited_y(ry)

    def _generate_single_task_path(self, task):
        """为单个任务生成覆盖路径"""
        gm = self.grid_map

        dist_upper = abs(self.rx - task.px) + abs(self.ry - task.pu)
        dist_lower = abs(self.rx - task.px) + abs(self.ry - task.pd)

        if dist_upper <= dist_lower:
            target = (task.px, task.pu)
            start_y = task.pu
            end_y = task.pd
        else:
            target = (task.px, task.pd)
            start_y = task.pd
            end_y = task.pu

        path = []
        move_path = self._astar(self.rx, self.ry, target[0], target[1],
                                allow_unknown=True)
        if move_path:
            path.extend(move_path)

        step = -1 if start_y > end_y else 1
        y = start_y + step
        while y != end_y + step:
            if gm.is_valid(task.px, y) and not gm.is_obstacle(task.px, y):
                path.append((task.px, y))
            y += step

        return path

    def _is_done(self):
        """
        终止条件:
        多源 BFS 从所有 COVERED 格子出发，检查是否有可达的 FREE 或 UNKNOWN 格子。
        这避免了机器人被困在死胡同中过早终止的问题。
        """
        gm = self.grid_map
        # Quick check: any FREE or UNKNOWN cells?
        if not np.any(gm.grid == GridMap.FREE) and not np.any(gm.grid == GridMap.UNKNOWN):
            return True

        # Multi-source BFS from ALL COVERED cells
        q = deque()
        vis = set()
        for cy in range(gm.height):
            for cx in range(gm.width):
                if gm.grid[cy, cx] == GridMap.COVERED:
                    if (cx, cy) not in vis:
                        vis.add((cx, cy))
                        q.append((cx, cy))

        while q:
            gx, gy = q.popleft()
            for nx, ny in gm.get_neighbors_4(gx, gy):
                if (nx, ny) in vis:
                    continue
                if gm.is_obstacle(nx, ny):
                    continue
                vis.add((nx, ny))
                cell = gm.grid[ny, nx]
                if cell == GridMap.FREE:
                    return False  # Reachable FREE cell exists
                if cell == GridMap.UNKNOWN:
                    return False  # Reachable UNKNOWN cell exists
                if cell == GridMap.COVERED:
                    q.append((nx, ny))
        return True  # No reachable FREE or UNKNOWN from any COVERED cell

    def _count_reachable_free(self):
        """BFS 计数从机器人位置可达的 FREE 格子"""
        gm = self.grid_map
        count = 0
        queue = deque([(self.rx, self.ry)])
        visited = {(self.rx, self.ry)}
        while queue:
            gx, gy = queue.popleft()
            if gm.grid[gy, gx] == GridMap.FREE:
                count += 1
            for nx, ny in gm.get_neighbors_4(gx, gy):
                if (nx, ny) in visited:
                    continue
                if gm.is_obstacle(nx, ny):
                    continue
                visited.add((nx, ny))
                if gm.grid[ny, nx] in (GridMap.FREE, GridMap.COVERED):
                    queue.append((nx, ny))
        return count

    def _count_reachable_unknown(self):
        """BFS 检查是否有UNKNOWN格子可通过FREE/COVERED区域接触到"""
        gm = self.grid_map
        queue = deque([(self.rx, self.ry)])
        visited = {(self.rx, self.ry)}
        while queue:
            gx, gy = queue.popleft()
            for nx, ny in gm.get_neighbors_4(gx, gy):
                if (nx, ny) in visited:
                    continue
                if gm.is_obstacle(nx, ny):
                    continue
                visited.add((nx, ny))
                if gm.is_unknown(nx, ny):
                    return 1  # 至少一个未知格子可达
                if gm.grid[ny, nx] in (GridMap.FREE, GridMap.COVERED):
                    queue.append((nx, ny))
        return 0

    def _find_frontier(self):
        """BFS 寻找最近前沿 (FREE/COVERED 邻接 UNKNOWN 的格子)"""
        gm = self.grid_map
        queue = deque([(self.rx, self.ry)])
        visited = {(self.rx, self.ry)}
        while queue:
            gx, gy = queue.popleft()
            for nx, ny in gm.get_neighbors_4(gx, gy):
                if (nx, ny) in visited:
                    continue
                if gm.is_obstacle(nx, ny):
                    continue
                visited.add((nx, ny))
                if gm.is_unknown(nx, ny):
                    return (gx, gy)  # 返回父格子
                if gm.grid[ny, nx] in (GridMap.FREE, GridMap.COVERED):
                    queue.append((nx, ny))
        return None

    def _find_nearest_free(self):
        """BFS 寻找最近的 FREE 格子 (优先于前沿探索)"""
        gm = self.grid_map
        queue = deque([(self.rx, self.ry)])
        visited = {(self.rx, self.ry)}
        while queue:
            gx, gy = queue.popleft()
            if gm.grid[gy, gx] == GridMap.FREE:
                return (gx, gy)
            for nx, ny in gm.get_neighbors_4(gx, gy):
                if (nx, ny) in visited:
                    continue
                if gm.is_obstacle(nx, ny):
                    continue
                visited.add((nx, ny))
                if gm.grid[ny, nx] in (GridMap.FREE, GridMap.COVERED):
                    queue.append((nx, ny))
        return None

    def _backtrack_path(self):
        """
        回溯路径: 当机器人陷入死胡同时，沿历史路径回退到有出口的位置。
        """
        if len(self.path) < 2:
            return []
        # 从当前位置沿路径历史向回查找，找到第一个有开阔出口的位置
        for i in range(len(self.path) - 2, -1, -3):
            hx, hy = self.path[i]
            open_count = 0
            for nx, ny in self.grid_map.get_neighbors_4(hx, hy):
                if not self.grid_map.is_obstacle(nx, ny):
                    open_count += 1
            if open_count >= 3:
                backtrack = list(reversed(self.path[i+1:]))
                if backtrack:
                    return backtrack
                return []
        # 找不到开阔的位置，回退到路径历史早期位置
        if len(self.path) > 10:
            return list(reversed(self.path[1:]))
        return []

    # -------------------------------------------------------------------------
    # 通用工具方法
    # -------------------------------------------------------------------------

    def _try_move(self, gx, gy):
        """
        尝试移动到相邻格子

        关键修复: 只允许移动到相邻(8邻域)格子，防止"瞬移"
        """
        if not self.grid_map.is_valid(gx, gy):
            return False
        if self.grid_map.is_obstacle(gx, gy):
            return False

        # 检查相邻性
        dx = abs(gx - self.rx)
        dy = abs(gy - self.ry)
        if dx > 1 or dy > 1:
            # 不是相邻格子，不允许瞬移
            # 使用A*逐步靠近
            path = self._astar(self.rx, self.ry, gx, gy, allow_unknown=True)
            if path and len(path) > 1:
                next_cell = path[1]
                return self._try_move(next_cell[0], next_cell[1])
            return False

        # 相邻格子: 执行移动
        self.rx, self.ry = gx, gy
        self.path.append((gx, gy))
        self._visited_cells.add((gx, gy))
        # 标记为已覆盖
        self.grid_map.set_covered(gx, gy)
        return True

    def _astar(self, sx, sy, gx, gy, allow_unknown=False):
        """A* 路径规划 (8邻域)
        allow_unknown=True 时允许穿越 UNKNOWN 格子 (用于前沿探索)
        """
        gm = self.grid_map
        if (sx, sy) == (gx, gy):
            return [(sx, sy)]

        open_set = [(0, (sx, sy))]
        came_from = {}
        g_score = {(sx, sy): 0}
        closed = set()

        while open_set:
            _, cur = heapq.heappop(open_set)
            if cur in closed:
                continue
            closed.add(cur)
            if cur == (gx, gy):
                path = [cur]
                while cur in came_from:
                    cur = came_from[cur]
                    path.append(cur)
                path.reverse()
                return path

            for nx, ny in gm.get_neighbors_8(cur[0], cur[1]):
                if (nx, ny) in closed:
                    continue
                if gm.is_obstacle(nx, ny):
                    continue
                if not allow_unknown and not gm.is_explored(nx, ny):
                    continue

                move_cost = 1.414 if nx != cur[0] and ny != cur[1] else 1.0
                t = g_score[cur] + move_cost

                if (nx, ny) not in g_score or t < g_score[(nx, ny)]:
                    g_score[(nx, ny)] = t
                    came_from[(nx, ny)] = cur
                    h = abs(nx - gx) + abs(ny - gy)
                    heapq.heappush(open_set, (t + h, (nx, ny)))

        return None

    def run(self, max_steps=30000):
        """运行规划器直到完成"""
        for _ in range(max_steps):
            if self.step() is None:
                break
        return self.path
    def run(self, max_steps=30000):
        """运行规划器直到完成"""
        for _ in range(max_steps):
            if self.step() is None:
                break
        return self.path

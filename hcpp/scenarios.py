"""
实验场景生成模块 (Experiment Scenarios)

基于论文中的设置，创建多种仿真环境：
- 8 个基础场景：不同障碍物配置
- 岛屿场景 (Island, 100m x 100m)
- 室内场景 (Indoor, 房屋布局)
"""

import numpy as np
from .map_grid import GridMap


class ScenarioGenerator:
    """生成实验评估场景"""

    @staticmethod
    def scenario1_random(width=30, height=30, num_obstacles=5):
        """
        场景 1：随机障碍物
        在 300x200 地图上随机放置矩形障碍物，
        边界区域保留为自由空间
        """
        grid = GridMap(width, height, resolution=1.0)
        # 边界区域保留为自由空间（地图的 10%）
        grid.grid[0:int(0.1*height), :] = GridMap.FREE
        grid.grid[int(0.9*height):, :] = GridMap.FREE
        grid.grid[:, 0:int(0.1*width)] = GridMap.FREE
        grid.grid[:, int(0.9*width):] = GridMap.FREE

        # 放置随机障碍物
        rng = np.random.RandomState(42)
        for _ in range(num_obstacles):
            ox = rng.randint(int(0.15*width), int(0.85*width))
            oy = rng.randint(int(0.15*height), int(0.85*height))
            o_size = rng.randint(2, 4)
            for dx in range(-o_size, o_size + 1):
                for dy in range(-o_size // 2, o_size // 2 + 1):
                    if grid.is_valid(ox + dx, oy + dy):
                        grid.set_obstacle(ox + dx, oy + dy)

        return grid, (int(0.05*width), int(0.5*height))

    @staticmethod
    def scenario2_sparse(width=30, height=30, num_obstacles=2):
        """
        场景 2：稀疏障碍物
        随机放置少量圆形障碍物
        """
        grid = GridMap(width, height, resolution=1.0)
        rng = np.random.RandomState(123)
        for _ in range(num_obstacles):
            ox = rng.randint(int(0.1*width), int(0.9*width))
            oy = rng.randint(int(0.1*height), int(0.9*height))
            o_size = rng.randint(2, 4)
            for dx in range(-o_size, o_size + 1):
                for dy in range(-o_size, o_size + 1):
                    r = np.sqrt(dx**2 + dy**2)
                    if r <= o_size and grid.is_valid(ox + dx, oy + dy):
                        grid.set_obstacle(ox + dx, oy + dy)

        return grid, (int(0.05*width), int(0.5*height))

    @staticmethod
    def scenario3_dense(width=30, height=30, num_obstacles=5):
        """
        场景 3：密集障碍物
        随机放置大量小型障碍物
        """
        grid = GridMap(width, height, resolution=1.0)
        rng = np.random.RandomState(456)
        for _ in range(num_obstacles):
            ox = rng.randint(int(0.1*width), int(0.9*width))
            oy = rng.randint(int(0.1*height), int(0.9*height))
            o_size = rng.randint(1, 3)
            for dx in range(-o_size, o_size + 1):
                for dy in range(-o_size, o_size + 1):
                    if grid.is_valid(ox + dx, oy + dy):
                        grid.set_obstacle(ox + dx, oy + dy)

        return grid, (int(0.05*width), int(0.5*height))

    @staticmethod
    def scenario4_columns(width=30, height=30):
        """
        场景 4：柱状障碍物
        在网格状排列的圆形柱体
        """
        grid = GridMap(width, height, resolution=1.0)
        col_spacing_x = 10  # 列间距
        col_spacing_y = 10  # 行间距
        col_radius = 2  # 柱子半径

        for gx in range(col_spacing_x, width - col_spacing_x, col_spacing_x):
            for gy in range(col_spacing_y, height - col_spacing_y, col_spacing_y):
                for dx in range(-col_radius, col_radius + 1):
                    for dy in range(-col_radius, col_radius + 1):
                        if dx**2 + dy**2 <= col_radius**2:
                            if grid.is_valid(gx + dx, gy + dy):
                                grid.set_obstacle(gx + dx, gy + dy)

        return grid, (2, height // 2)

    @staticmethod
    def scenario5_walls(width=30, height=30):
        """
        场景 5：墙壁障碍物
        水平和垂直墙壁形成走廊结构，带有通行缺口
        """
        grid = GridMap(width, height, resolution=1.0)
        wall_thickness = 1

        # 水平墙壁（带缺口）
        for wy in [10, 20]:
            for gx in range(3, width - 3):
                gap_positions = [10, 20]
                # 只有当 gx 不在任何缺口范围内时才设置障碍物
                in_gap = any(abs(gx - gap) <= 2 for gap in gap_positions)
                if not in_gap:
                    for dy in range(wall_thickness):
                        if grid.is_valid(gx, wy + dy):
                            grid.set_obstacle(gx, wy + dy)

        # 垂直墙壁（带缺口）
        for wx in [10, 20]:
            for gy in range(3, height - 3):
                gap_positions = [10, 20]
                in_gap = any(abs(gy - gap) <= 2 for gap in gap_positions)
                if not in_gap:
                    for dx in range(wall_thickness):
                        if grid.is_valid(wx + dx, gy):
                            grid.set_obstacle(wx + dx, gy)

        return grid, (2, 10)

    @staticmethod
    def scenario6_maze(width=30, height=30):
        """
        场景 6：迷宫结构
        简单的迷宫式布局
        """
        grid = GridMap(width, height, resolution=1.0)
        wall_thickness = 1

        walls_h = [(0, 8), (12, 20), (24, width)]
        walls_v = [(0, 8), (12, 20), (24, height)]

        for y_start, y_end in walls_h:
            for gx in range(y_start, y_end):
                for dy in range(wall_thickness):
                    for y_pos in [10, 20]:
                        if grid.is_valid(gx, y_pos + dy):
                            grid.set_obstacle(gx, y_pos + dy)

        for y_start, y_end in walls_v:
            for gy in range(y_start, y_end):
                for dx in range(wall_thickness):
                    for x_pos in [10, 20]:
                        if grid.is_valid(x_pos + dx, gy):
                            grid.set_obstacle(x_pos + dx, gy)

        return grid, (2, 2)

    @staticmethod
    def scenario7_corner(width=30, height=30):
        """
        场景 7：角落障碍物
        障碍物集中在四个角落和边缘区域
        """
        grid = GridMap(width, height, resolution=1.0)
        obs_size = 3

        # 四个角落的障碍物
        corners = [
            (obs_size, obs_size),
            (width - obs_size - 1, obs_size),
            (obs_size, height - obs_size - 1),
            (width - obs_size - 1, height - obs_size - 1),
        ]
        for cx, cy in corners:
            for dx in range(-obs_size + 1, obs_size):
                for dy in range(-obs_size + 1, obs_size):
                    if dx**2 + dy**2 <= obs_size**2:
                        if grid.is_valid(cx + dx, cy + dy):
                            grid.set_obstacle(cx + dx, cy + dy)

        # 边缘障碍物
        for gx in range(0, width, 6):
            for dy in range(1):
                if grid.is_valid(gx, dy):
                    grid.set_obstacle(gx, dy)
                if grid.is_valid(gx, height - 1 - dy):
                    grid.set_obstacle(gx, height - 1 - dy)

        for gy in range(0, height, 6):
            for dx in range(1):
                if grid.is_valid(dx, gy):
                    grid.set_obstacle(dx, gy)
                if grid.is_valid(width - 1 - dx, gy):
                    grid.set_obstacle(width - 1 - dx, gy)

        return grid, (width // 2, height // 2)

    @staticmethod
    def scenario8_rooms(width=30, height=30):
        """
        场景 8：房间结构
        多个房间，通过门道连接
        """
        grid = GridMap(width, height, resolution=1.0)
        wall_thickness = 1

        # 外墙
        for gx in range(width):
            for dy in range(wall_thickness):
                grid.set_obstacle(gx, dy)
                grid.set_obstacle(gx, height - 1 - dy)
        for gy in range(height):
            for dx in range(wall_thickness):
                grid.set_obstacle(dx, gy)
                grid.set_obstacle(width - 1 - dx, gy)

        # 内墙，形成房间（带门洞）
        room_walls = [
            (width // 3, 2, width // 3, height // 2 - 3),  # 竖墙左上
            (width // 3, height // 2 + 3, width // 3, height - 2),  # 竖墙左下
            (2 * width // 3, 2, 2 * width // 3, height // 2 - 3),  # 竖墙右上
            (2 * width // 3, height // 2 + 3, 2 * width // 3, height - 2),  # 竖墙右下
            (wall_thickness + 1, height // 3, width // 3 - 3, height // 3),  # 横墙左上
            (width // 3 + 3, height // 3, 2 * width // 3 - 3, height // 3),  # 横墙中上
            (2 * width // 3 + 3, height // 3, width - wall_thickness - 1, height // 3),  # 横墙右上
            (wall_thickness + 1, 2 * height // 3, width // 2 - 3, 2 * height // 3),  # 横墙左下
            (width // 2 + 3, 2 * height // 3, width - wall_thickness - 1, 2 * height // 3),  # 横墙右下
        ]

        for x0, y0, x1, y1 in room_walls:
            for gx in range(min(x0, x1), max(x0, x1)):
                for gy in range(min(y0, y1), max(y0, y1)):
                    if grid.is_valid(gx, gy):
                        grid.set_obstacle(gx, gy)

        return grid, (wall_thickness + 2, wall_thickness + 2)

    @staticmethod
    def scenario_island(width=30, height=30):
        """
        岛屿场景：中心有一个大型不规则障碍物，周围是自由空间
        30m x 30m 地图
        """
        grid = GridMap(width, height, resolution=1.0)
        island_cx = width // 2
        island_cy = height // 2
        island_radius = 6

        # 创建不规则形状的岛屿
        rng = np.random.RandomState(789)
        for gx in range(island_cx - island_radius, island_cx + island_radius):
            for gy in range(island_cy - island_radius, island_cy + island_radius):
                dx = gx - island_cx
                dy = gy - island_cy
                dist = np.sqrt(dx**2 + dy**2)
                noise = rng.uniform(-1, 1)
                if dist + noise < island_radius:
                    if grid.is_valid(gx, gy):
                        grid.set_obstacle(gx, gy)

        return grid, (2, height // 2)

    @staticmethod
    def scenario_indoor(width=30, height=30):
        """
        室内场景：房屋/公寓布局，包含多个房间和走廊
        30m x 30m 地图
        """
        grid = GridMap(width, height, resolution=1.0)
        wall_thickness = 1

        # 外墙
        for gx in range(width):
            for dy in range(wall_thickness):
                grid.set_obstacle(gx, dy)
                grid.set_obstacle(gx, height - 1 - dy)
        for gy in range(height):
            for dx in range(wall_thickness):
                grid.set_obstacle(dx, gy)
                grid.set_obstacle(width - 1 - dx, gy)

        # 房间布局
        self_add_wall = ScenarioGenerator._add_wall
        self_add_wall(grid, 10, wall_thickness, 10, 15)  # 竖墙分隔
        self_add_wall(grid, wall_thickness + 1, 10, 8, 10)  # 横墙分隔
        self_add_wall(grid, 12, 10, 18, 10)  # 横墙续

        # 厨房（右上）
        self_add_wall(grid, 18, wall_thickness, 18, 15)

        # 卧室 1（左下）
        self_add_wall(grid, 8, 18, 15, 18)
        self_add_wall(grid, 8, 18, 8, height - wall_thickness - 1)

        # 卧室 2（右下）
        self_add_wall(grid, 18, 15, 18, height - wall_thickness - 1)

        # 门洞（墙壁缺口）
        for gx, gy in [(10, 8), (10, 15), (18, 15), (8, 12), (15, 12)]:
            for dx in range(-1, 2):
                for dy in range(-1, 2):
                    if grid.is_valid(gx + dx, gy + dy):
                        grid.set_free(gx + dx, gy + dy)

        return grid, (wall_thickness + 1, wall_thickness + 1)

    @staticmethod
    def _add_wall(grid, x0, y0, x1, y1):
        """辅助函数：添加一段墙壁"""
        for gx in range(min(x0, x1), max(x0, x1)):
            for gy in range(min(y0, y1), max(y0, y1)):
                if grid.is_valid(gx, gy):
                    grid.set_obstacle(gx, gy)

    @staticmethod
    def get_all_scenarios():
        """Get all standard (8) scenarios with start positions."""
        scenarios = [
            ("Scenario1_Random", ScenarioGenerator.scenario1_random),
            ("Scenario2_Sparse", ScenarioGenerator.scenario2_sparse),
            ("Scenario3_Dense", ScenarioGenerator.scenario3_dense),
            ("Scenario4_Columns", ScenarioGenerator.scenario4_columns),
            ("Scenario5_Walls", ScenarioGenerator.scenario5_walls),
            ("Scenario6_Maze", ScenarioGenerator.scenario6_maze),
            ("Scenario7_Corner", ScenarioGenerator.scenario7_corner),
            ("Scenario8_Rooms", ScenarioGenerator.scenario8_rooms),
        ]
        return scenarios

    @staticmethod
    def get_complex_scenarios():
        """Get complex scenarios (island, indoor)."""
        return [
            ("Scenario_Island", ScenarioGenerator.scenario_island),
            ("Scenario_Indoor", ScenarioGenerator.scenario_indoor),
        ]
"""
模拟传感器模块 (Sensor Model)

模拟360度LiDAR测距传感器，每度发射一条射线。
使用Bresenham直线算法检测障碍物遮挡。
"""

import numpy as np
from .map_grid import GridMap


class SensorModel:
    """模拟测距传感器 (360° LiDAR with ray casting)"""

    def __init__(self, range_max=8.0, angle_resolution=1.0, fov=360.0):
        """
        初始化传感器模型

        参数:
            range_max: 传感器最大量程 (米)
            angle_resolution: 角度分辨率 (度)，默认1度=360条射线
            fov: 视场角 (度)，默认360度
        """
        self.range_max = range_max
        self.angle_resolution = angle_resolution
        self.fov = fov
        self.num_beams = int(fov / angle_resolution)

    def sense(self, grid_map, robot_x, robot_y, robot_theta=0.0):
        """
        执行传感器扫描 (带遮挡检测)

        使用Bresenham直线算法模拟每条激光束:
        - 光束路径上的格子标记为FREE
        - 遇到障碍物时停止当前射线
        - 障碍物后的格子保持UNKNOWN (被遮挡)

        参数:
            grid_map: GridMap对象
            robot_x, robot_y: 机器人世界坐标 (米)
            robot_theta: 机器人朝向 (弧度)

        返回:
            GridMap: 更新后的网格地图
        """
        r_gx, r_gy = grid_map.world_to_grid(robot_x, robot_y)
        max_range_cells = int(self.range_max / grid_map.resolution)

        for i in range(self.num_beams):
            angle = robot_theta + np.radians(i * self.angle_resolution)
            end_x = r_gx + max_range_cells * np.cos(angle)
            end_y = r_gy + max_range_cells * np.sin(angle)
            end_x = int(round(end_x))
            end_y = int(round(end_y))

            line = grid_map.bresenham_line(r_gx, r_gy, end_x, end_y)

            for gx, gy in line[1:]:  # 跳过机器人自身
                if not grid_map.is_valid(gx, gy):
                    break
                if grid_map.grid[gy, gx] == GridMap.OBSTACLE:
                    # 遇到障碍物: 标记障碍物，停止当前射线
                    break
                if grid_map.grid[gy, gx] == GridMap.UNKNOWN:
                    grid_map.set_free(gx, gy)

        return grid_map

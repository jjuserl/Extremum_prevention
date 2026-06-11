import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import copy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from hcpp.map_grid import GridMap
from hcpp.sensor import SensorModel
from hcpp.baselines import FSSTCPlanner
from hcpp.scenarios import ScenarioGenerator

# 用带障碍物的地图测试
width, height = 10, 10
gm = GridMap(width, height, 1.0)
for y in range(height):
    for x in range(width):
        gm.grid[y, x] = GridMap.FREE

# 添加一些障碍物
for y in range(3, 5):
    gm.grid[y, 5] = GridMap.OBSTACLE
gm.grid[2, 7] = GridMap.OBSTACLE
gm.grid[7, 3] = GridMap.OBSTACLE

sensor = SensorModel(range_max=3.0, angle_resolution=2.0, fov=360.0)
planner = FSSTCPlanner(gm, sensor)
planner.initialize(0, 0)

path = planner._cached_path
print(f"=== cached_path ({len(path)} points) ===")

prev_dir = None
zigzag = 0
backtrack = 0
for i in range(1, len(path)):
    dx = path[i][0] - path[i-1][0]
    dy = path[i][1] - path[i-1][1]
    cur_dir = (dx, dy)
    status = ""
    if prev_dir and prev_dir != cur_dir:
        status = " TURN"
        zigzag += 1
        if (prev_dir[0] == -cur_dir[0] and prev_dir[1] == -cur_dir[1]):
            status = " BACKTRACK"
            backtrack += 1
    d = abs(dx) + abs(dy)
    if d != 1:
        status += f" [DIST={d}!]"
    print(f"  {i:3d}: {path[i-1]} -> {path[i]} {cur_dir}{status}")
    prev_dir = cur_dir

print(f"\nTotal turns: {zigzag}, backtracks: {backtrack}")
free_count = int((gm.grid == GridMap.FREE).sum())
print(f"Path length: {len(path)}, unique cells: {len(set(path))}, free cells: {free_count}")
print(f"Coverage: {len(set(path))}/{free_count} = {100.0*len(set(path))/free_count:.1f}%")

# 可视化
fig, ax = plt.subplots(1, 1, figsize=(12, 10))
vis_data = np.zeros((height, width, 3))
for y in range(height):
    for x in range(width):
        if gm.grid[y, x] == GridMap.OBSTACLE:
            vis_data[y, x] = [0.1, 0.1, 0.1]
        else:
            vis_data[y, x] = [0.95, 0.95, 0.95]

cs = 2
for cy in range((height + cs - 1) // cs):
    for cx in range((width + cs - 1) // cs):
        rect = plt.Rectangle((cx*cs-0.5, cy*cs-0.5), cs, cs, fill=False, edgecolor='gray', linewidth=1.5, alpha=0.6)
        ax.add_patch(rect)

ax.imshow(vis_data, origin='lower', extent=[-0.5, width-0.5, -0.5, height-0.5])
xs = [p[0] for p in path]
ys = [p[1] for p in path]
for i in range(len(xs)-1):
    ratio = i / max(len(xs)-1, 1)
    ax.plot([xs[i], xs[i+1]], [ys[i], ys[i+1]], color=(1-ratio*0.5, 0.3, 0.3+ratio*0.4), linewidth=2)
    if i % 5 == 0:
        ax.annotate(str(i), (xs[i], ys[i]), fontsize=7, ha='center', va='center', color='black')

ax.scatter([xs[0]], [ys[0]], c='blue', s=200, marker='o', zorder=10, label='Start', edgecolors='black', linewidths=1.5)
ax.scatter([xs[-1]], [ys[-1]], c='red', s=200, marker='X', zorder=10, label='End', edgecolors='black', linewidths=1.5)
ax.set_title(f'FS-STC with Obstacles ({len(path)} pts, {zigzag} turns, {backtrack} bk, {100.0*len(set(path))/free_count:.1f}%)')
ax.grid(True, alpha=0.3)
ax.legend()
plt.tight_layout()
plt.savefig('results/fsstc_diag_obstacles.png', dpi=150, bbox_inches='tight')
print("Saved results/fsstc_diag_obstacles.png")

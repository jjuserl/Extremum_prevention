"""
运行 HCPP 实验 (Run HCPP Experiments)

用法:
    python run_experiment.py              # 运行所有实验 (8标准 + 2复杂场景)
    python run_experiment.py --quick      # 快速测试 (2个场景)
    python run_experiment.py --single     # 单场景测试 (HCPP算法, Scenario1)
"""

import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hcpp.experiment import main as run_all
from hcpp.experiment import (run_single_experiment, print_summary_table,
                              generate_visualizations, calculate_coverage_ratio)
from hcpp.scenarios import ScenarioGenerator
from hcpp.sensor import SensorModel
from hcpp.visualization import plot_map, plot_map_with_direction, plot_coverage_progress
from hcpp.map_grid import GridMap


def quick_test():
    """
    快速测试: 仅运行2个场景，用于快速验证代码正确性
    """
    print("Running quick test (2 scenarios)...")
    algorithms = ["HCPP", "BSA", "FS-STC", "SP2E", "Epsilon*"]
    scenarios = ScenarioGenerator.get_all_scenarios()[:2]

    from hcpp.experiment import run_experiments
    results = run_experiments(scenarios, algorithms, max_steps=15000,
                              save_dir="results/quick_test")
    print_summary_table(results)
    generate_visualizations(results, "results/quick_test")
    return results


def single_test():
    """
    单场景测试: 仅运行 Scenario1_Random + HCPP 算法
    用于调试和验证算法实现
    """
    print("Running single test (Scenario1_Random + HCPP)...")
    grid_map, (start_gx, start_gy) = ScenarioGenerator.scenario2_sparse()
    sensor = SensorModel(range_max=3.0, angle_resolution=2.0, fov=360.0)

    from hcpp.hcpp_planner import HCPPPlanner
    planner = HCPPPlanner(grid_map, sensor)
    planner.initialize(start_gx, start_gy)

    print(f"Start position: ({start_gx}, {start_gy})")
    print(f"Map size: {grid_map.width}x{grid_map.height}")
    total_free = np.sum(grid_map.grid != GridMap.OBSTACLE)
    print(f"Total non-obstacle cells: {total_free}")

    max_steps = 30000
    for step in range(max_steps):
        result = planner.step()
        if result is None:
            print(f"Coverage complete after {step} steps!")
            break
        if step % 500 == 0:
            # 使用可达覆盖率
            cov = calculate_coverage_ratio(grid_map, planner.rx, planner.ry)
            free_remaining = np.sum(grid_map.grid == GridMap.FREE)
            print(f"  Step {step}: coverage={cov:.2%}, "
                  f"FREE remaining={free_remaining}, "
                  f"CTS tasks={len([t for t in planner.cts if not t.completed])}")

    # 最终统计
    cov = calculate_coverage_ratio(grid_map, planner.rx, planner.ry)
    print(f"\nFinal coverage: {cov:.2%}")
    print(f"Path length: {len(planner.path)}")
    print(f"Local extremums: {planner.extremum_count}")
    print(f"Computation time: {planner.comp_time:.3f}s")
    print(f"CTS cells: {len(planner.cts)}")

    # 绘制并保存地图（普通路径图）
    plot_map(grid_map, planner.path, title="HCPP - Single Test (Scenario1)",
             save_path="results/single_test.png")
    print("Plot saved to results/single_test.png")
    
    # 绘制带方向箭头的路径图
    plot_map_with_direction(grid_map, planner.path, 
                           title="HCPP - Path with Direction (Scenario1)",
                           save_path="results/single_test_direction.png",
                           arrow_interval=5)
    print("Direction plot saved to results/single_test_direction.png")

    # 绘制单元分解图
    from hcpp.visualization import plot_hcpp_cells
    plot_hcpp_cells(grid_map, planner.cts, planner.path, planner.r1,
                    title="HCPP Cell Decomposition - Single Test",
                    save_path="results/single_test_cells.png")
    print("Cells plot saved to results/single_test_cells.png")

    return planner


if __name__ == "__main__":
    if "--quick" in sys.argv:
        quick_test()
    elif "--single" in sys.argv:
        single_test()
    else:
        run_all()

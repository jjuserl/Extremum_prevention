"""Test all scenarios with the fixed planner"""
import time, copy
from hcpp.map_grid import GridMap
from hcpp.sensor import SensorModel
from hcpp.hcpp_planner import HCPPPlanner
from hcpp.scenarios import ScenarioGenerator

scenarios = ScenarioGenerator.get_all_scenarios()
complex_scenarios = ScenarioGenerator.get_complex_scenarios()

print(f"{'Scenario':<25} {'Cov%':>6} {'Path':>6} {'Steps':>6} {'Time':>7} {'Ext':>4}")
print("-" * 60)

for name, gen_func in scenarios + complex_scenarios:
    gm, (sx, sy) = gen_func()
    gc = copy.deepcopy(gm)
    s = SensorModel(3.0, 1.0, 360.0)
    p = HCPPPlanner(gc, s)
    p.initialize(sx, sy)
    
    t0 = time.time()
    steps = 0
    for i in range(50000):
        result = p.step()
        steps += 1
        if result is None:
            break
    
    elapsed = time.time() - t0
    free_count = (gc.grid == GridMap.FREE).sum()
    covered_count = (gc.grid == GridMap.COVERED).sum()
    total = free_count + covered_count
    cov = covered_count / total * 100 if total > 0 else 0
    
    print(f"{name:<25} {cov:>5.1f}% {len(p.path):>6} {steps:>6} {elapsed:>6.2f}s {p.extremum_count:>4}")

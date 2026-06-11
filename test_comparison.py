"""Full comparison: HCPP vs baselines"""
import time, copy
from hcpp.map_grid import GridMap
from hcpp.sensor import SensorModel
from hcpp.hcpp_planner import HCPPPlanner
from hcpp.baselines import EpsilonStarPlanner, BSAPlanner, FSSTCPlanner, SP2EPlanner
from hcpp.scenarios import ScenarioGenerator

scenarios = ScenarioGenerator.get_all_scenarios() + ScenarioGenerator.get_complex_scenarios()
planners = [
    ("HCPP", HCPPPlanner),
    ("Epsilon*", EpsilonStarPlanner),
    ("BSA", BSAPlanner),
    ("FS-STC", FSSTCPlanner),
    ("SP2E", SP2EPlanner),
]

# Header
header = f"{'Scenario':<22}"
for pname, _ in planners:
    header += f" | {pname:>8} {'Cov':>5} {'Path':>5} {'Time':>6}"
print(header)
print("-" * len(header))

for name, gen_func in scenarios:
    gm, (sx, sy) = gen_func()
    row = f"{name:<22}"
    
    for pname, PlannerClass in planners:
        gc = copy.deepcopy(gm)
        s = SensorModel(3.0, 1.0, 360.0)
        if pname == "HCPP":
            p = PlannerClass(gc, s)
        else:
            p = PlannerClass(gc, s)
        p.initialize(sx, sy)
        
        t0 = time.time()
        for i in range(30000):
            result = p.step()
            if result is None:
                break
        
        elapsed = time.time() - t0
        free = (gc.grid == GridMap.FREE).sum()
        covered = (gc.grid == GridMap.COVERED).sum()
        total = free + covered
        cov = covered / total * 100 if total > 0 else 0
        path_len = len(p.path)
        
        row += f" | {pname:>8} {cov:>4.0f}% {path_len:>5} {elapsed:>5.2f}s"
    
    print(row)

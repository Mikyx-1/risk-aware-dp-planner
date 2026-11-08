"""Compare adaptive and fixed-budget DP with identical independent forecasts."""
from risk_aware_dp import adaptive_plan, fixed_budget_plan


def main():
    task = dict(shape=(5, 7), obstacles={(3, 1), (3, 3)}, start=(0, 2), goal=(6, 2),
                human_starts=[(6, 2)], human_goals=[(0, 2)], horizon=10, seed=7)
    # Warm native compilation outside the reported comparison timers.
    fixed_budget_plan(**task, scenarios=2)
    adaptive = adaptive_plan(**task, max_scenarios=16384, min_scenarios=128,
                             epsilon=.25, delta=.05)
    fixed = fixed_budget_plan(**task, scenarios=16384)
    print("Certified:", adaptive["certified"])
    print("Expected-count regret bound:", adaptive["certificate_gap"])
    print("Forecasts consumed:", adaptive["forecast_scenarios"], "/", fixed["forecast_scenarios"])
    print("Adaptive / fixed planning seconds:", adaptive["total_seconds"], "/", fixed["total_seconds"])
    print("Selected path:", adaptive["path"])


if __name__ == "__main__":
    main()

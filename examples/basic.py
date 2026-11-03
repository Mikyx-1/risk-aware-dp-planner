"""Plan around crossing pedestrians in a small synthetic grid."""

from risk_aware_dp import plan


def main():
    result = plan(
        shape=(5, 7),
        obstacles={(3, 1), (3, 3)},
        start=(0, 2),
        goal=(6, 2),
        human_starts=[(6, 2)],
        human_goals=[(0, 2)],
        scenarios=2000,
        horizon=10,
        seed=7,
    )
    print("Path:", result["path"])
    print("Steps:", result["steps"])
    print("Forecast expected conflicts:", result["forecast_expected_conflicts"])


if __name__ == "__main__":
    main()

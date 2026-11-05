"""Copy this interface when developing a new fixed-path algorithm."""
def plan(problem, forecasts, rng):
    # forecasts: scenario × stable human ID × time (including zero) × (x,y).
    # They are private model forecasts, never the held-out execution future.
    # Use rng for private randomness. Global Python/NumPy RNGs are also isolated.
    from comparison_workflow.core import default_planner
    return default_planner(problem, forecasts, rng)

    # A new implementation can instead return:
    # return [(0, 0), (1, 0), ... , problem.goal]
    # return {'path': route}
    # return None  # honest no-path result; counted as failure, not omitted

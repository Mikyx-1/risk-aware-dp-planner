"""Bound automatic trial parallelism to the CPUs available to this process."""
import os


def worker_count(value, trials):
    """Resolve ``auto`` or a positive worker count, capped to scheduled trials.

    Twelve processes bound memory use for the full forecast arrays. CPU affinity
    is respected on systems that provide it, including restricted CPU sets.
    Explicit counts allow callers to tune larger machines themselves.
    """
    if value == 'auto':
        try:
            cpus = len(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            cpus = os.cpu_count() or 1
        count = min(12, max(1, cpus))
    else:
        try:
            count = int(value)
        except (TypeError, ValueError):
            raise ValueError('--workers must be auto or a positive integer') from None
        if str(count) != str(value) or count < 1:
            raise ValueError('--workers must be auto or a positive integer')
    return min(count, max(1, trials))

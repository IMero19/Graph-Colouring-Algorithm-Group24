# MA entry point; evolutionary.py contains the shared search operators.
from evolutionary import run_memetic_algorithm as _run_standard, run_fixed_k_algorithm


def run_memetic_algorithm(graph, params=None, seed=None, callback=None):
    # Use the original standard-mode solver.
    return _run_standard(graph, params, seed, callback)


def run_fixed_k(graph, k, params=None, seed=None, callback=None, convergence_callback=None):
    # Fixed-k search without DSATUR seed or fallback.
    return run_fixed_k_algorithm(graph, "MA", k, params, seed,
                                 callback=callback, convergence_callback=convergence_callback)

# Separate fixed-k convergence study; original benchmark files are not overwritten.
import bisect
import json
import os
import platform
import statistics
import sys
import time
from evolutionary import Params
from genetic_algorithm import run_fixed_k as run_ga
from memetic_algorithm import run_fixed_k as run_ma
from graph import report_graphs


def best_at(points, position, axis):
    # Hold the last recorded best after stopping, including failed runs.
    idx = bisect.bisect_right([p[axis] for p in points], position) - 1
    return points[max(0, idx)][2]


def run_convergence(runs, limit, use_memory, folder):
    from experiments import measured, record, write_rows, SEEDS_START
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    graph_name = 'G(60,0.2)'
    graph, k = report_graphs()[graph_name]
    params = Params(time_limit=limit)
    traces, rows, events = {}, [], []
    for seed in range(SEEDS_START, SEEDS_START + runs):
        for algorithm, solver in [('GA', run_ga), ('MA', run_ma)]:
            points = []
            result = measured(lambda: solver(graph, k, params, seed,
                convergence_callback=lambda g, t, c: points.append((g, t, c))), use_memory)
            assert points and points[-1][2] == result.conflicts
            assert all(a[2] >= b[2] for a,b in zip(points, points[1:]))
            traces[algorithm, seed] = points
            rows.append(record(result, graph, graph_name, 'convergence', k))
            events.extend(dict(algorithm=algorithm, seed=seed, generation=g,
                               elapsed_s=t, best_conflicts=c) for g,t,c in points)
            print(f'  {algorithm} seed {seed}: {result.conflicts} conflicts', flush=True)
    write_rows(rows, folder, 'runs')
    write_rows(events, folder, 'trace')
    with open(os.path.join(folder,'environment.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(python=sys.version.split()[0], platform=platform.platform(),
                       processor=platform.processor() or platform.machine(),
                       matplotlib=matplotlib.__version__, date=time.strftime('%Y-%m-%d %H:%M'),
                       graph=graph_name, n=graph.n, m=graph.m, graph_seed=2, target_k=k,
                       params=params.as_dict(), runs_per_algorithm=runs, traced_memory=use_memory,
                       seeds=list(range(SEEDS_START, SEEDS_START+runs)),
                       aggregation='Best-so-far, last value held after stopping; time axis starts after all initial populations are scored.'), f, indent=2)
    # Include partial generations where a better child was scored before timeout.
    first_time = max(p[0][1] for p in traces.values())
    last_generation = max(max(p[-1][0], r['steps']) for p,r in zip(traces.values(), rows))
    generation_grid = list(range(last_generation+1))
    time_grid = sorted(set([first_time, limit] + [limit*i/100 for i in range(101) if limit*i/100 >= first_time]))
    aggregate = []
    fig, axes = plt.subplots(1,2,figsize=(10,3.8))
    for algorithm, colour in [('GA','#f58231'),('MA','#3cb44b')]:
        group = [p for (a,_),p in traces.items() if a == algorithm]
        for axis, grid, column in [(0,generation_grid,'generation'),(1,time_grid,'elapsed_s')]:
            means = [statistics.mean(best_at(p,x,axis) for p in group) for x in grid]
            aggregate.extend(dict(algorithm=algorithm, axis=column, position=x, mean_best_conflicts=y,
                                  runs=runs) for x,y in zip(grid,means))
            axes[axis].plot(grid,means,label=algorithm,color=colour,linewidth=2)
    for ax, xlabel in zip(axes,['Generation (incl. partial)','Elapsed time (s)']):
        ax.set(xlabel=xlabel,ylabel='Mean best conflicts'); ax.set_ylim(bottom=0)
        ax.grid(alpha=.2); ax.legend()
    fig.suptitle(f'Fixed-k convergence: {graph_name}, k={k}, {runs} runs per algorithm')
    fig.tight_layout()
    fig.savefig(os.path.join(folder,'fig13_convergence.png'),dpi=300)
    plt.close(fig)
    write_rows(aggregate,folder,'curve')

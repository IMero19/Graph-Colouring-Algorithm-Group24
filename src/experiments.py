# experiments.py - runs the experiments from Section 4 and makes the tables and charts
#
# how to run it:
#   python experiments.py protocol-a     normal mode on Myciel3-5, 1 s per run (Table 11)
#   python experiments.py protocol-b     fixed k on all 6 graphs, 2 s per run, 126 runs (Figures 5-8 and 10)
#   python experiments.py sensitivity    Myciel5 with k=6, 9 settings x 10 runs = 90 (Figure 9)
#   python experiments.py convergence    supplementary GA/MA fixed-k convergence
#   python experiments.py all            runs all four studies
#
# extra options: --runs 10  --exact-runs 1  --time-limit 2.0  --output output  --no-memory
#
# every run gets checked with is_valid and we save the seed so it can be repeated.
# for each study we write runs.csv/json (one row per run), summary.csv/json
# (mean, median, SD, best, worst) and the charts as png files

import argparse
import csv
import json
import os
import platform
import statistics
import sys
import time
import tracemalloc

from backtracking import run_backtracking
from evolutionary import Params, run_fixed_k_algorithm
from genetic_algorithm import run_genetic_algorithm
from memetic_algorithm import run_memetic_algorithm
from graph import is_valid, report_graphs

SEEDS_START = 20261207          # 10 runs use the seeds 20261207 to 20261216


# ---------------- running one algorithm ----------------
def measured(run_function, use_memory):
    # runs one algorithm and, if use_memory is on, measures its peak memory in MB with tracemalloc
    if use_memory:
        tracemalloc.start()
    result = run_function()
    if use_memory:
        result.memory_mb = round(tracemalloc.get_traced_memory()[1] / 2 ** 20, 4)
        tracemalloc.stop()
    return result


def record(result, graph, graph_name, protocol, target_k, extra=None):
    # makes one row for runs.csv. success means it reached the target k with 0 conflicts
    assert result.valid == is_valid(graph, result.colouring)       # double check with the same validator
    row = {"protocol": protocol, "graph": graph_name, "n": graph.n, "m": graph.m,
           "target_k": target_k}
    row.update(result.to_dict())
    row["success"] = (result.valid and result.colours <= target_k
                      if result.algorithm != "Backtracking" else result.valid)
    row.update(extra or {})
    return row


# ---------------- the three studies ----------------
def protocol_a(runs, exact_runs, time_limit, use_memory):
    # Protocol A: the normal mode, same as the GUI (with DSATUR seed and fallback)
    rows = []
    graphs = {name: v for name, v in report_graphs().items() if name.startswith("myciel")}
    for name, (graph, target) in graphs.items():
        for _ in range(exact_runs):
            r = measured(lambda: run_backtracking(graph, time_limit), use_memory)
            rows.append(record(r, graph, name, "A", target))
        for algorithm, run in (("GA", run_genetic_algorithm), ("MA", run_memetic_algorithm)):
            for seed in range(SEEDS_START, SEEDS_START + runs):
                r = measured(lambda: run(graph, Params(time_limit=time_limit), seed), use_memory)
                rows.append(record(r, graph, name, "A", target))
        print(f"  Protocol A: {name} done")
    return rows


def protocol_b(runs, exact_runs, time_limit, use_memory):
    # Protocol B: fixed k, fully random populations and no DSATUR fallback. our main comparison
    rows = []
    for name, (graph, target) in report_graphs().items():
        for _ in range(exact_runs):
            r = measured(lambda: run_backtracking(graph, time_limit), use_memory)
            rows.append(record(r, graph, name, "B", target))
        for algorithm in ("GA", "MA"):
            for seed in range(SEEDS_START, SEEDS_START + runs):
                r = measured(lambda: run_fixed_k_algorithm(
                    graph, algorithm, target, Params(time_limit=time_limit), seed), use_memory)
                rows.append(record(r, graph, name, "B", target))
        print(f"  Protocol B: {name} done")
    return rows


SENSITIVITY_SETTINGS = [
    ("GA", "mutation_rate", 0.02), ("GA", "mutation_rate", 0.08), ("GA", "mutation_rate", 0.20),
    ("MA", "local_search_moves", 5), ("MA", "local_search_moves", 25), ("MA", "local_search_moves", 50),
    ("MA", "local_search_probability", 0.1), ("MA", "local_search_probability", 0.5),
    ("MA", "local_search_probability", 1.0),
]


def sensitivity(runs, exact_runs, time_limit, use_memory):
    # sensitivity study on Myciel5 with k = 6: we change one parameter at a time
    # and keep all the others at the Table 6 values
    rows = []
    graph, target = report_graphs()["myciel5"]
    for algorithm, parameter, value in SENSITIVITY_SETTINGS:
        params = Params(time_limit=time_limit, **{parameter: value})
        for seed in range(SEEDS_START, SEEDS_START + runs):
            r = measured(lambda: run_fixed_k_algorithm(graph, algorithm, target, params, seed), use_memory)
            rows.append(record(r, graph, "myciel5", "sensitivity", target,
                               {"setting": f"{parameter}={value}"}))
        print(f"  Sensitivity: {algorithm} {parameter}={value} done")
    return rows


# ---------------- statistics ----------------
def describe(values):
    # mean, median, standard deviation, best (smallest) and worst (largest)
    values = [v for v in values if v is not None]
    if not values:
        return {}
    return {"mean": round(statistics.mean(values), 4),
            "median": round(statistics.median(values), 4),
            "sd": round(statistics.stdev(values), 4) if len(values) > 1 else None,
            "best": min(values), "worst": max(values)}


def summarise(rows, group_by):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[g] for g in group_by), []).append(row)
    summary = []
    for key, group in groups.items():
        line = dict(zip(group_by, key))
        line.update(runs=len(group), successes=sum(r["success"] for r in group),
                    proven=sum(r["proven_optimal"] for r in group))
        for metric in ("time_s", "conflicts", "colours", "steps", "tabu_moves", "memory_mb"):
            for stat, value in describe([r[metric] for r in group]).items():
                line[f"{metric}_{stat}"] = value
        summary.append(line)
    return summary


# ---------------- writing files and charts ----------------
def write_rows(rows, folder, stem):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, stem + ".json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with open(os.path.join(folder, stem + ".csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def print_table(summary, label_keys):
    print(f"\n{'':24}{'success':>9}{'time mean':>11}{'± SD':>9}{'conflicts':>10}{'steps':>9}"
          f"{'tabu':>9}{'mem MB':>8}")
    for s in summary:
        label = " ".join(str(s[k]) for k in label_keys)
        sd = s.get("time_s_sd")
        mem = s.get("memory_mb_mean")
        print(f"{label:24}{s['successes']:>4}/{s['runs']:<4}{s['time_s_mean']:>11.4f}"
              f"{(sd if sd is not None else 0):>9.4f}{s['conflicts_mean']:>10.2f}{s['steps_mean']:>9.1f}"
              f"{s['tabu_moves_mean']:>9.1f}{(mem if mem is not None else 0):>8.3f}")


def chart_runtime_loglog(ax, rows, colours):
    # Plot the mean of the recorded runtimes on log-scaled axes.
    for algorithm, colour in colours.items():
        by_graph = {}
        for row in rows:
            if row["algorithm"] == algorithm:
                key = (row["n"], row["graph"])
                by_graph.setdefault(key, []).append(row["time_s"])
        series = [(key[0], statistics.mean(times)) for key, times in sorted(by_graph.items())]
        # A log axis cannot show a runtime recorded as zero.
        positive = [(size, runtime) for size, runtime in series if runtime > 0]
        if positive:
            sizes, runtimes = zip(*positive)
            ax.loglog(sizes, runtimes, marker="o", label=algorithm, color=colour)
    sizes = sorted({row["n"] for row in rows})
    ax.set_xticks(sizes, [str(size) for size in sizes])
    ax.set(xlabel="Vertices (log scale)", ylabel="Mean runtime (s, log scale)",
           title="Runtime by graph size")
    ax.grid(axis="y", alpha=0.22)
    ax.legend()


def charts_protocol_b(summary, folder, rows):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib not installed: charts skipped)")
        return
    graphs = list(dict.fromkeys(s["graph"] for s in summary))
    get = lambda g, a, key: next((s.get(key) for s in summary if s["graph"] == g and s["algorithm"] == a), None)
    colours = {"Backtracking": "#4363d8", "GA": "#f58231", "MA": "#3cb44b"}
    labels = [f"{g}\n(n={get(g, 'GA', 'n')})" for g in graphs]

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(os.path.join(folder, name), dpi=300)
        plt.close(fig)

    # Figure 5: success rate
    fig, ax = plt.subplots(figsize=(8.25, 5.97))
    width = 0.27
    for i, alg in enumerate(("Backtracking", "GA", "MA")):
        rates = [100 * get(g, alg, "successes") / get(g, alg, "runs") for g in graphs]
        ax.bar([x + (i - 1) * width for x in range(len(graphs))], rates, width, label=alg, color=colours[alg])
    ax.set_xticks(range(len(graphs)), labels)
    ax.set_ylabel("Success rate (%)")
    ax.set_title("Target-k success rate (Backtracking: valid colouring returned)")
    ax.set_ylim(0, 105)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False)
    save(fig, "fig5_success_rate.png")

    # Figures 6, 7 and 8: runtime, memory and conflicts for each graph
    for key, ylabel, title, name, algs in (
            ("time_s_mean", "Runtime (s)", "Mean runtime per run", "fig6_runtime.png", ("Backtracking", "GA", "MA")),
            ("memory_mb_mean", "Peak traced memory (MB)", "Peak traced Python memory", "fig7_memory.png",
             ("Backtracking", "GA", "MA")),
            ("conflicts_mean", "Mean conflicts at target k", "Mean conflicts at target k (0 = valid colouring)",
             "fig8_conflicts.png", ("Backtracking", "GA", "MA"))):
        if get(graphs[0], "GA", key) is None:
            continue
        fig, ax = plt.subplots(figsize=(8.25, 5.97))
        for alg in algs:
            values = [get(g, alg, key) for g in graphs]
            if key == "time_s_mean" and alg != "Backtracking":
                errors = [get(g, alg, "time_s_sd") or 0 for g in graphs]
                ax.errorbar(labels, values, yerr=errors, capsize=3, marker="o", label=alg, color=colours[alg])
            else:
                ax.plot(labels, values, marker="o", label=alg, color=colours[alg])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False)
        save(fig, name)

    fig, ax = plt.subplots(figsize=(8.25, 5.97))
    chart_runtime_loglog(ax, rows, colours)
    save(fig, "fig10_runtime_loglog.png")


def chart_sensitivity(summary, folder):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    parameter_labels = {
        "mutation_rate": "mutation",
        "local_search_moves": "moves",
        "local_search_probability": "probability",
    }
    labels = []
    for result in summary:
        parameter, value = result["setting"].split("=", 1)
        labels.append(f"{result['algorithm']} {parameter_labels[parameter]}\n{value}")
    rates = [100 * s["successes"] / s["runs"] for s in summary]
    fig, ax = plt.subplots(figsize=(8.25, 5.97))
    bars = ax.bar(range(len(labels)), rates, color=["#f58231" if s["algorithm"] == "GA" else "#3cb44b" for s in summary])
    ax.bar_label(bars, fmt="%g%%", padding=3, fontsize=9)
    ax.set_xticks(range(len(labels)), labels, fontsize=8)
    ax.set_ylim(0, 115)
    ax.set_ylabel("Success rate (%)")
    ax.set_title("Sensitivity on Myciel5 (k = 6)")
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "fig9_sensitivity.png"), dpi=300)
    plt.close(fig)


# ---------------- main ----------------
def main(argv=None):
    parser = argparse.ArgumentParser(description="Runs the graph colouring experiments from the report.")
    parser.add_argument("study", choices=["protocol-a", "protocol-b", "sensitivity", "convergence", "all"])
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--exact-runs", type=int, default=1)
    parser.add_argument("--time-limit", type=float, default=None)
    parser.add_argument("--output", default="output")
    parser.add_argument("--no-memory", action="store_true")
    args = parser.parse_args(argv)

    studies = ["protocol-a", "protocol-b", "sensitivity", "convergence"] if args.study == "all" else [args.study]
    environment = {"python": sys.version.split()[0], "platform": platform.platform(),
                   "processor": platform.processor() or platform.machine(),
                   "seeds": f"{SEEDS_START}..{SEEDS_START + args.runs - 1}",
                   "date": time.strftime("%Y-%m-%d %H:%M")}

    for study in studies:
        limit = args.time_limit or (1.0 if study == "protocol-a" else 2.0)
        folder = os.path.join(args.output, study.replace("-", "_"))
        print(f"\n=== {study}  (time limit {limit} s, {args.runs} runs, output {folder})")
        if study == "convergence":
            from convergence import run_convergence
            run_convergence(args.runs, limit, not args.no_memory, folder)
            continue
        run = {"protocol-a": protocol_a, "protocol-b": protocol_b, "sensitivity": sensitivity}[study]
        rows = run(args.runs, args.exact_runs, limit, not args.no_memory)

        group_by = ["algorithm", "setting"] if study == "sensitivity" else ["graph", "algorithm"]
        summary = summarise(rows, group_by)
        if study != "sensitivity":
            for s in summary:
                s["n"] = next(r["n"] for r in rows if r["graph"] == s["graph"])
        write_rows(rows, folder, "runs")
        write_rows(summary, folder, "summary")
        with open(os.path.join(folder, "environment.json"), "w", encoding="utf-8") as f:
            json.dump({**environment, "time_limit": limit, "params": Params(time_limit=limit).as_dict(),
                       "graph_provenance": "myciel: Mycielski construction (DIMACS numbering); "
                                           "G(n,0.2): random_graph(n, 0.2, seed) with seeds 1, 2, 3"}, f, indent=2)
        print_table(summary, group_by)
        if study == "protocol-b":
            charts_protocol_b(summary, folder, rows)
        if study == "sensitivity":
            chart_sensitivity(summary, folder)
        print(f"  {len(rows)} runs written to {folder}")


if __name__ == "__main__":
    main()

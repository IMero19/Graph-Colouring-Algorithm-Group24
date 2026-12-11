# gui.py - the Tkinter app
#
# we kept it to one window:
# - top bar: pick a graph or load a file, pick the algorithm (or all three), run, export
# - parameters box: time limit, the GA/MA settings, the seed and the fixed k option
# - three panels: the same graph coloured by Backtracking, GA and MA, updated while running
# - table at the bottom: every run we did, this is what gets exported
#
# the algorithms run in a separate thread, otherwise the window would freeze while
# they're working

import csv
import json
import math
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from backtracking import run_backtracking
from evolutionary import Params, run_fixed_k_algorithm
from genetic_algorithm import run_genetic_algorithm
from memetic_algorithm import run_memetic_algorithm
from graph import GraphError, clique_lower_bound, count_colours, dsatur, load_graph, report_graphs

ALGORITHMS = ("Backtracking", "GA", "MA")
COLOURS = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6",
           "#bfef45", "#fabed4", "#469990", "#dcbeff", "#9a6324", "#fffac8", "#800000",
           "#aaffc3", "#808000", "#ffd8b1", "#000075", "#a9a9a9", "#ffe119"]
PARAMETERS = [("time_limit", "Time limit (s)"), ("population_size", "Population"),
              ("generations", "Generations"), ("crossover_rate", "Crossover"),
              ("mutation_rate", "Mutation"), ("elitism", "Elitism"),
              ("tournament_size", "Tournament"), ("local_search_probability", "LS prob. (MA)"),
              ("local_search_moves", "LS moves (MA)"), ("tabu_tenure", "Tabu tenure (MA)")]
COLUMNS = ("graph", "algorithm", "mode", "colours", "conflicts", "valid", "time_s",
           "steps", "evaluations", "proven_optimal", "status")


class GraphPanel(ttk.Frame):
    # one panel = the graph drawn on a circle + the result text under it

    def __init__(self, master, title, size=370):
        super().__init__(master)
        self.size = size
        ttk.Label(self, text=title, font=("Segoe UI", 11, "bold")).pack()
        self.canvas = tk.Canvas(self, width=size, height=size, bg="white",
                                highlightthickness=1, highlightbackground="#cccccc")
        self.canvas.pack()
        self.info = ttk.Label(self, text="", justify="center")
        self.info.pack(pady=3)
        self.graph = None

    def draw(self, graph):
        self.graph = graph
        self.canvas.delete("all")
        self.info.config(text="")
        n, c, radius = graph.n, self.size / 2, self.size / 2 - 22
        r = max(4, min(14, 240 / max(n, 1)))
        pos = [(c + radius * math.cos(2 * math.pi * i / n - math.pi / 2),
                c + radius * math.sin(2 * math.pi * i / n - math.pi / 2)) for i in range(n)]
        self.edges = [self.canvas.create_line(*pos[u], *pos[v], fill="#c0c0c0")
                      for u, v in graph.edges]
        self.nodes = [self.canvas.create_oval(x - r, y - r, x + r, y + r, fill="white")
                      for x, y in pos]
        if n <= 50:
            for i, (x, y) in enumerate(pos):
                self.canvas.create_text(x, y, text=str(i + 1), font=("Segoe UI", max(6, int(r * 0.7))))

    def colour(self, colouring):
        # colours the vertices, and if both ends of an edge have the same colour we draw it red
        for item, col in zip(self.nodes, colouring):
            self.canvas.itemconfig(item, fill="white" if col < 0 else COLOURS[col % len(COLOURS)])
        for item, (u, v) in zip(self.edges, self.graph.edges):
            clash = colouring[u] >= 0 and colouring[u] == colouring[v]
            self.canvas.itemconfig(item, fill="red" if clash else "#c0c0c0", width=2 if clash else 1)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Graph Colouring Solver — Backtracking, GA, MA")
        self.graph, self.graph_name = None, ""
        self.running = False
        self.live = None          # the latest state from the running algorithm
        self.finished = []        # finished results waiting to be shown
        self.rows = []            # all rows of the table, used for export
        self._build()
        self.select_graph()
        self.after(60, self._refresh)

    # ---------- building the window ----------
    def _build(self):
        bar = ttk.Frame(self, padding=8)
        bar.pack(fill="x")
        ttk.Label(bar, text="Graph:").pack(side="left")
        self.graph_box = ttk.Combobox(bar, values=list(report_graphs()), state="readonly", width=12)
        self.graph_box.set("myciel3")
        self.graph_box.bind("<<ComboboxSelected>>", lambda e: self.select_graph())
        self.graph_box.pack(side="left", padx=4)
        ttk.Button(bar, text="Load file…", command=self.load_file).pack(side="left")
        self.graph_info = ttk.Label(bar, text="", foreground="#444")
        self.graph_info.pack(side="left", padx=12)

        ttk.Button(bar, text="Export JSON", command=lambda: self.export("json")).pack(side="right")
        ttk.Button(bar, text="Export CSV", command=lambda: self.export("csv")).pack(side="right", padx=4)
        self.run_button = ttk.Button(bar, text="▶ Run", command=self.run)
        self.run_button.pack(side="right", padx=8)
        self.algorithm = ttk.Combobox(bar, values=ALGORITHMS + ("All three",), state="readonly", width=12)
        self.algorithm.set("All three")
        self.algorithm.pack(side="right")
        ttk.Label(bar, text="Algorithm:").pack(side="right", padx=4)

        box = ttk.LabelFrame(self, text="Parameters", padding=6)
        box.pack(fill="x", padx=8)
        defaults = Params()
        self.vars = {}
        fields = PARAMETERS + [("seed", "Seed")]
        for i, (name, label) in enumerate(fields):
            value = 20261207 if name == "seed" else getattr(defaults, name)
            self.vars[name] = tk.StringVar(value=str(value))
            ttk.Label(box, text=label).grid(row=i // 6, column=(i % 6) * 2, sticky="e", padx=(8, 2))
            ttk.Entry(box, textvariable=self.vars[name], width=8).grid(row=i // 6, column=(i % 6) * 2 + 1, pady=2)
        self.fixed_k = tk.BooleanVar(value=False)
        self.vars["k"] = tk.StringVar(value="4")
        ttk.Checkbutton(box, text="GA/MA fixed k =", variable=self.fixed_k).grid(row=1, column=10, sticky="e")
        ttk.Entry(box, textvariable=self.vars["k"], width=8).grid(row=1, column=11)

        panels = ttk.Frame(self, padding=8)
        panels.pack()
        self.panels = {}
        for name in ALGORITHMS:
            self.panels[name] = GraphPanel(panels, name)
            self.panels[name].pack(side="left", padx=6)

        self.table = ttk.Treeview(self, columns=COLUMNS, show="headings", height=6)
        for col in COLUMNS:
            self.table.heading(col, text=col)
            self.table.column(col, width=140 if col == "status" else 90, anchor="center")
        self.table.pack(fill="both", expand=True, padx=8, pady=(0, 4))
        self.status = ttk.Label(self, text="Ready.", padding=(8, 0, 8, 6))
        self.status.pack(anchor="w")

    # ---------- choosing / loading the graph ----------
    def set_graph(self, graph, name):
        self.graph, self.graph_name = graph, name
        upper, lower = count_colours(dsatur(graph)), clique_lower_bound(graph)
        self.graph_info.config(text=f"n={graph.n}  m={graph.m}  density={graph.density:.3f}  "
                                    f"DSATUR U={upper}  clique L={lower}")
        target = report_graphs().get(name, (None, None))[1]
        self.vars["k"].set(str(target or max(1, upper - 1)))
        for panel in self.panels.values():
            panel.draw(graph)

    def select_graph(self):
        if not self.running:
            name = self.graph_box.get()
            self.set_graph(report_graphs()[name][0], name)

    def load_file(self):
        if self.running:
            return
        path = filedialog.askopenfilename(filetypes=[("Graph files", "*.col *.txt"), ("All files", "*.*")])
        if path:
            try:
                graph = load_graph(path)
                if graph.n == 0:
                    raise GraphError("The file contains no vertices")
                name = path.replace("\\", "/").split("/")[-1]
                self.graph_box.set(name)
                self.set_graph(graph, name)
            except (OSError, GraphError) as e:
                messagebox.showerror("Could not load graph", str(e))

    # ---------- running the algorithms ----------
    def read_settings(self):
        try:
            values = {}
            for name, label in PARAMETERS:
                text = self.vars[name].get().strip()
                try:
                    values[name] = float(text) if isinstance(getattr(Params(), name), float) else int(text)
                except ValueError:
                    raise ValueError(f"{label}: '{text}' is not a valid number") from None
            params = Params(**values).validate()
            seed = int(self.vars["seed"].get()) if self.vars["seed"].get().strip() else int(time.time())
            k = int(self.vars["k"].get())
            if k < 1:
                raise ValueError("k must be at least 1")
            return params, seed, k, self.fixed_k.get()
        except ValueError as e:
            messagebox.showerror("Invalid parameters", str(e))
            return None

    def run(self):
        if self.running:
            return
        settings = self.read_settings()
        if settings is None:
            return
        chosen = self.algorithm.get()
        algorithms = ALGORITHMS if chosen == "All three" else (chosen,)
        for name in algorithms:
            self.panels[name].draw(self.graph)
        self.running = True
        self.run_button.state(["disabled"])
        threading.Thread(target=self._worker, args=(algorithms, self.graph, self.graph_name, *settings),
                         daemon=True).start()

    def _worker(self, algorithms, graph, graph_name, params, seed, k, fixed):
        # this runs in the background thread. it runs the chosen algorithms one by one.
        # we can't touch Tkinter from here, so we just store the results in lists
        # and _refresh picks them up
        for name in algorithms:
            panel = self.panels[name]
            fixed_here = fixed and name != "Backtracking"
            try:
                if name == "Backtracking":
                    result = run_backtracking(graph, params.time_limit, callback=lambda col, nodes:
                                              setattr(self, "live", (panel, col, f"Backtracking: {nodes} nodes")))
                else:
                    callback = lambda best, gen, conf, nm=name: setattr(
                        self, "live", (panel, list(best), f"{nm}: generation {gen}, best conflicts {conf}"))
                    if fixed_here:
                        result = run_fixed_k_algorithm(graph, name, k, params, seed, callback=callback)
                    else:
                        run = run_genetic_algorithm if name == "GA" else run_memetic_algorithm
                        result = run(graph, params, seed, callback=callback)
                self.finished.append((panel, result, graph_name, "fixed k" if fixed_here else "standard"))
            except Exception as e:
                self.finished.append((panel, e, graph_name, ""))
        self.finished.append(None)   # None tells _refresh that we're done

    def _refresh(self):
        # called every 60 ms by Tkinter: redraws the live colouring and shows any finished results
        if self.live:
            panel, colouring, text = self.live
            panel.colour(list(colouring))
            self.status.config(text=text)
        while self.finished:
            item = self.finished.pop(0)
            self.live = None
            if item is None:
                self.running = False
                self.run_button.state(["!disabled"])
                self.status.config(text="Done.")
            elif isinstance(item[1], Exception):
                messagebox.showerror("Run failed", str(item[1]))
            else:
                self.show_result(*item)
        self.after(60, self._refresh)

    def show_result(self, panel, result, graph_name, mode):
        panel.colour(result.colouring)
        panel.info.config(text=f"{result.colours} colours · {result.conflicts} conflict{'' if result.conflicts == 1 else 's'} · "
                               f"{'valid' if result.valid else 'NOT valid'}\n"
                               f"{result.time:.3f} s · {result.steps} "
                               f"{'nodes' if result.algorithm == 'Backtracking' else 'generations'} · "
                               f"optimal proven: {'yes' if result.proven_optimal else 'no'}")
        row = result.to_dict()
        row.update(graph=graph_name, mode=mode)
        self.rows.append(row)
        self.table.insert("", "end", values=[row[c] for c in COLUMNS])
        self.table.see(self.table.get_children()[-1])

    # ---------- export ----------
    def export(self, kind):
        if not self.rows:
            messagebox.showinfo("Nothing to export", "Run an algorithm first.")
            return
        path = filedialog.asksaveasfilename(defaultextension="." + kind, filetypes=[(kind.upper(), "*." + kind)])
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            if kind == "csv":
                writer = csv.DictWriter(f, fieldnames=list(self.rows[0]))
                writer.writeheader()
                writer.writerows(self.rows)
            else:
                json.dump(self.rows, f, indent=2)
        self.status.config(text=f"Exported {len(self.rows)} results to {path}")


def main():
    App().mainloop()


if __name__ == "__main__":
    main()

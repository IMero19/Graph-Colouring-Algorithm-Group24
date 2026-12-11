# Graph Colouring Problem Solver – Group 24 (Project 08)

This is our project for **Logic & Artificial Intelligence (26CSCI05I)** at BUE.
The program colours a graph so that no two connected vertices get the same colour,
and it tries to use as few colours as possible. We implemented three algorithms
and compare them on the same graphs:

- **Backtracking** – the exact one. It can prove that a colouring is optimal, but it gets slow on bigger graphs.
- **Genetic Algorithm (GA)** – tournament selection, uniform crossover, mutation and elitism.
- **Memetic Algorithm (MA)** – the same GA, but some children also get improved by a short tabu search (TabuCol). This is the only difference between GA and MA.

DSATUR is used as a helper: it gives Backtracking its starting colouring (upper bound)
and the order in which it picks vertices.

---

## What you need

- **Python 3.10 or newer** (we used Python 3.13.5). Tkinter comes with Python on Windows and macOS.
  On Linux you might need to install it: `sudo apt install python3-tk`
- **matplotlib** is optional. It is only used by `experiments.py` to save PNG charts:

      python -m pip install -r requirements.txt

Everything else is the Python standard library, so there is nothing else to install.

---

## Files

| File | What it does |
|---|---|
| `main.py` | Starts the app |
| `gui.py` | The Tkinter window |
| `graph.py` | Graph class, the validity check, DSATUR, the clique lower bound, loading/saving graph files and the test graphs |
| `backtracking.py` | Algorithm 1 – Backtracking |
| `evolutionary.py` | Shared evolutionary engine, operators and TabuCol local search |
| `genetic_algorithm.py` / `memetic_algorithm.py` | Separate GA and MA entry points that call the shared implementation in `evolutionary.py` |
| `convergence.py` | Best-so-far convergence experiment and Matplotlib chart |
| `experiments.py` | Runs Protocol A, Protocol B, the sensitivity study and the convergence study |
| `test_project.py` | 15 automated tests, including the timeout regression |
| `data/` | `myciel3.col`, `myciel4.col` and `myciel5.col` (DIMACS format) |
| `output/` | The results of our experiment runs (CSV, JSON and charts) |

The Python modules are in `src/`. See `UserManual.pdf` for the GUI controls and result definitions.

---

## Running the app

Open a terminal in the project folder and run:

    python src/main.py

(on some Windows machines it's `py src/main.py`)

How to use it:

1. Pick a graph from the **Graph** list (the six graphs from our report), or click **Load file…**
   to open your own graph. It can be a DIMACS `.col` file or a `.txt` file with one edge per line.
2. Pick the algorithm: **Backtracking**, **GA**, **MA** or **All three**.
3. Change the parameters if you want. The default values are the ones we used in the report
   (population 40, 200 generations, crossover 0.85, mutation 0.08, elitism 2, tournament 3,
   local search probability 0.5, 25 local search moves, tabu tenure 8, 2 second time limit).
   - **Seed**: fixes the random choices. A wall-clock cutoff can still affect when a run stops.
   - **GA/MA fixed k**: tick this to make GA and MA try to colour the graph using at most k colours,
     starting from a fully random population (this is Protocol B from the report). k is filled in
     automatically for our six graphs.
4. Click **Run**. The graph gets recoloured while the algorithm is working, and edges where both
   ends have the same colour are drawn in red.
5. When it finishes, the result is shown under each graph (colours, conflicts, time, steps, and
   whether the result is proven optimal) and added to the results table at the bottom.
6. Use **Export CSV** or **Export JSON** to save the results table.

If you type a wrong value (for example a population of 2, or letters instead of a number) the app
shows an error message instead of crashing. You also can't start a second run while one is still going.

---

## Running the experiments

    python src/experiments.py all

This runs the three main studies and the supplementary convergence study and takes about 2 minutes. You can also run one at a time:

    python src/experiments.py protocol-a     # normal mode on Myciel3-5, 1 s per run (63 runs)
    python src/experiments.py protocol-b     # fixed k on all six graphs, 2 s per run (126 runs)
    python src/experiments.py sensitivity    # Myciel5 with k = 6, 9 settings x 10 runs (90 runs)
    python src/experiments.py convergence    # G(60,0.2), k=5, 10 GA + 10 MA runs

Extra options: `--runs 10`, `--exact-runs 1`, `--time-limit 2.0`, `--output output`, `--no-memory`.

The results go into `output/protocol_a/`, `output/protocol_b/`, `output/sensitivity/` and `output/convergence/`:

- `runs.csv` / `runs.json` – one row for every run (with its seed)
- `summary.csv` / `summary.json` – mean, median, standard deviation, best and worst for each group
- `environment.json` – Python version, computer, parameters and where the graphs came from
- Matplotlib PNGs for Figures 5–8 and 10 in `output/protocol_b/`, and Figure 9 in `output/sensitivity/`. Figure 8 includes Backtracking, GA and MA; Backtracking has zero conflicts on all six instances.
  Figure 10 plots the mean of the recorded runtimes against vertex count on log-scaled axes.

**Important:** the times (and how many MA runs finish on G(60) and G(100) within 2 seconds) depend on
the computer, so if you run the experiments again the numbers will be a bit different from the ones in
our report. The main study numbers and Figures 5–10 come from the saved runs in `output/`.

Appendix C describes a separate historical 30-run Myciel4 sensitivity study.
That study used an archived implementation and is not reproduced by the current
experiment runner. Keep its original records and source separately for verification
of the report.

---

## Running the tests

    python -m unittest discover -s src -p test_project.py -v

All 15 tests should pass. They check things like the validity check, Backtracking on the
reference graph (Myciel3), GA and MA finding valid colourings, self-loops being rejected,
reading DIMACS and edge-list files, isolated vertices not getting lost, the official Myciel
sizes, what happens when fixed k fails, and that the random graphs are reproducible. The timeout
regression confirms that the solver keeps a valid child found before a later child times out.

---

## Graph file formats

DIMACS (`.col`) – vertices are numbered from 1:

    p edge 4 3
    e 1 2
    e 2 3
    e 3 4

Edge list (`.txt`) – one edge per line, vertices numbered from 1. A line with only one number
is a vertex with no edges, and anything after `#` is ignored:

    1 2
    2 3
    5        # vertex 5 has no edges

---

## Group 24

Logic & Artificial Intelligence (26CSCI05I), Fall 2026 – The British University in Egypt.

## Supplementary convergence study

`python src/experiments.py convergence` writes `output/convergence/fig13_convergence.png`, `trace.csv/json`, `curve.csv/json`, `runs.csv/json` and `environment.json`. The curves use ten paired seeds, the same graph and Protocol B settings; final best values are carried forward after stopping. The supplied convergence runs were measured separately on the Linux environment recorded in that folder, not on the original Windows laptop. Existing Windows benchmark data are preserved. Matplotlib 3.10.8 is pinned for chart reproduction.

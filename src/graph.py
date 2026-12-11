# graph.py - everything the three algorithms share:
# the Graph class, the validity check, DSATUR, the lower bound, loading/saving
# graph files, the test graph generators and the Result record.
#
# Note: inside the code we number vertices 0..n-1 because it's easier with lists,
# but in files and in the GUI they start from 1 like in DIMACS files.
# A colouring is just a list where colouring[v] is the colour of vertex v,
# and -1 means the vertex has no colour yet.
# If the input is wrong we raise GraphError so the GUI can show a message
# instead of crashing.

import random
from dataclasses import dataclass, field


class GraphError(ValueError):
    pass


# ---------------- the graph itself ----------------
class Graph:
    def __init__(self, n=0, edges=()):
        if n < 0:
            raise GraphError("Number of vertices cannot be negative")
        self.n = n
        self.adj = [set() for _ in range(n)]   # adj[v] is the set of neighbours of v
        self.edges = []                        # we keep every edge once, smaller vertex first
        for u, v in edges:
            self.add_edge(u, v)

    # functions for changing the graph
    def add_vertex(self):
        # adds one vertex at the end and returns its number
        self.adj.append(set())
        self.n += 1
        return self.n - 1

    def remove_vertex(self, v):
        # removes v, so every vertex after v shifts down by one
        self._check_vertex(v)
        kept = [(a, b) for a, b in self.edges if v not in (a, b)]
        shift = lambda x: x - 1 if x > v else x
        self.__init__(self.n - 1, [(shift(a), shift(b)) for a, b in kept])

    def add_edge(self, u, v):
        # adds the edge u-v. we don't allow self-loops or vertices that don't exist,
        # and if the edge is already there we just ignore it
        self._check_vertex(u)
        self._check_vertex(v)
        if u == v:
            raise GraphError(f"Self-loop on vertex {u + 1} is not allowed")
        if v in self.adj[u]:
            return False
        self.adj[u].add(v)
        self.adj[v].add(u)
        self.edges.append((min(u, v), max(u, v)))
        return True

    def remove_edge(self, u, v):
        if v not in self.adj[u]:
            raise GraphError(f"Edge ({u + 1}, {v + 1}) does not exist")
        self.adj[u].discard(v)
        self.adj[v].discard(u)
        self.edges.remove((min(u, v), max(u, v)))

    def _check_vertex(self, v):
        if not isinstance(v, int) or not 0 <= v < self.n:
            raise GraphError(f"Unknown vertex {v + 1 if isinstance(v, int) else v} "
                             f"(valid vertices are 1..{self.n})")

    # small helper properties
    @property
    def m(self):
        return len(self.edges)

    @property
    def density(self):
        return 0.0 if self.n < 2 else 2 * self.m / (self.n * (self.n - 1))

    def degree(self, v):
        return len(self.adj[v])

    def copy(self):
        return Graph(self.n, self.edges)

    def __repr__(self):
        return f"Graph(n={self.n}, m={self.m}, density={self.density:.3f})"


# ---------------- checking a colouring ----------------
def count_conflicts(graph, colouring):
    # counts the edges where both ends got the same colour (these are the conflicts)
    return sum(1 for u, v in graph.edges
               if colouring[u] != -1 and colouring[u] == colouring[v])


def count_colours(colouring):
    return len({c for c in colouring if c != -1})


def is_valid(graph, colouring):
    # a colouring is valid only if every vertex has a colour and there are no conflicts.
    # we use this one function everywhere (GUI, experiments, tests) so that all
    # three algorithms are judged in exactly the same way
    return (len(colouring) == graph.n
            and all(isinstance(c, int) and c >= 0 for c in colouring)
            and count_conflicts(graph, colouring) == 0)


# ---------------- result of one run ----------------
@dataclass
class Result:
    algorithm: str                     # "Backtracking", "GA" or "MA"
    colouring: list
    colours: int = 0
    conflicts: int = 0
    valid: bool = False
    time: float = 0.0                  # seconds
    steps: int = 0                     # Backtracking nodes, or GA/MA generations
    evaluations: int = 0               # fitness evaluations (GA/MA)
    tabu_moves: int = 0                # MA local-search moves
    proven_optimal: bool = False       # True only if we actually proved it (backtracking finished, or L == U)
    status: str = ""                   # "optimal", "time limit", "target reached", "not solved"...
    source: str = ""                   # "search" if the algorithm found it, "dsatur" if it's the DSATUR fallback
    k: int = None                      # target colour count (fixed-k runs)
    seed: int = None
    lower_bound: int = None
    upper_bound: int = None
    memory_mb: float = None            # peak memory measured with tracemalloc (only in experiments)
    trace: list = field(default_factory=list, repr=False)   # saved steps of the search (not exported)

    def check(self, graph):
        # fills in colours, conflicts and valid using the checks above
        self.colours = count_colours(self.colouring)
        self.conflicts = count_conflicts(graph, self.colouring)
        self.valid = is_valid(graph, self.colouring)
        return self

    def to_dict(self):
        # turns the result into one row for the CSV/JSON files
        return {
            "algorithm": self.algorithm, "colours": self.colours, "conflicts": self.conflicts,
            "valid": self.valid, "time_s": round(self.time, 6), "steps": self.steps,
            "evaluations": self.evaluations, "tabu_moves": self.tabu_moves,
            "proven_optimal": self.proven_optimal, "status": self.status, "source": self.source,
            "k": self.k, "seed": self.seed, "lower_bound": self.lower_bound,
            "upper_bound": self.upper_bound, "memory_mb": self.memory_mb,
            "colouring": " ".join(map(str, self.colouring)),
        }


# ---------------- DSATUR and the bounds ----------------
def select_dsatur_vertex(graph, colouring):
    # picks the uncoloured vertex whose neighbours already use the most different colours
    # (this is called saturation). if two vertices tie we take the one with higher degree
    best, best_key = -1, None
    for v in range(graph.n):
        if colouring[v] != -1:
            continue
        saturation = len({colouring[u] for u in graph.adj[v] if colouring[u] != -1})
        key = (saturation, graph.degree(v))
        if best_key is None or key > best_key:
            best, best_key = v, key
    return best


def dsatur(graph):
    # DSATUR greedy colouring: keep picking the most saturated vertex and give it the
    # smallest colour that its neighbours don't use. the result is always valid,
    # so the number of colours it uses is our upper bound U
    colouring = [-1] * graph.n
    for _ in range(graph.n):
        v = select_dsatur_vertex(graph, colouring)
        used = {colouring[u] for u in graph.adj[v]}
        colour = 0
        while colour in used:
            colour += 1
        colouring[v] = colour
    return colouring


def clique_lower_bound(graph):
    # builds a clique greedily starting from every vertex and keeps the biggest one.
    # if there is a clique of q vertices we need at least q colours, so this is our lower bound L
    best = 1 if graph.n else 0
    for seed in range(graph.n):
        size, candidates = 1, set(graph.adj[seed])
        while candidates:
            v = max(candidates, key=graph.degree)
            size += 1
            candidates &= graph.adj[v]
        best = max(best, size)
    return best


# ---------------- reading and writing graph files ----------------
def parse_graph(text):
    # reads either a DIMACS file (if there's a 'p' line) or a simple edge list.
    # DIMACS looks like 'p edge n m' then lines 'e u v' (vertices from 1 to n),
    # and we check that the number of edges matches what the 'p' line says.
    # an edge list is just 'u v' on each line, a line with one number is a vertex
    # with no edges, and anything after # is ignored
    lines = [line.split("#")[0].strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    try:
        if any(line.startswith("p ") for line in lines):
            return _parse_dimacs(lines)
        if any(line.startswith("e ") for line in lines):
            raise GraphError("DIMACS file has no 'p edge n m' line")
        return _parse_edge_list(lines)
    except GraphError:
        raise
    except ValueError:
        raise GraphError("Vertex numbers must be whole numbers") from None


def _parse_dimacs(lines):
    graph, declared_m, read_m = None, 0, 0
    for line in lines:
        parts = line.split()
        if parts[0] == "p":
            if graph is not None:
                raise GraphError("More than one 'p' line")
            if len(parts) != 4 or parts[1] not in ("edge", "col"):
                raise GraphError("Problem line must look like 'p edge <n> <m>'")
            graph, declared_m = Graph(int(parts[2])), int(parts[3])
        elif parts[0] == "e":
            if graph is None:
                raise GraphError("Edge line found before the 'p edge n m' line")
            if len(parts) != 3:
                raise GraphError(f"Bad edge line: '{line}'")
            u, v = int(parts[1]), int(parts[2])
            if not (1 <= u <= graph.n and 1 <= v <= graph.n):
                raise GraphError(f"Edge '{line}' uses a vertex outside 1..{graph.n}")
            graph.add_edge(u - 1, v - 1)
            read_m += 1
    if graph is None:
        raise GraphError("No 'p edge n m' line found")
    if read_m != declared_m:
        raise GraphError(f"File declares {declared_m} edges but contains {read_m}")
    return graph


def _parse_edge_list(lines):
    pairs, n = [], 0
    for line in lines:
        nums = [int(x) for x in line.replace(",", " ").split()]
        if len(nums) not in (1, 2) or min(nums) < 1:
            raise GraphError(f"Bad line '{line}': expected 'u v' or a single vertex (numbered from 1)")
        n = max(n, max(nums))
        if len(nums) == 2:
            pairs.append((nums[0] - 1, nums[1] - 1))
    return Graph(n, pairs)


def load_graph(path):
    with open(path, encoding="utf-8") as f:
        return parse_graph(f.read())


def graph_to_text(graph, dimacs=True):
    # makes the text of the file. in the edge list format, vertices with no edges
    # get their own line so they don't get lost when we load the file again
    if dimacs:
        lines = [f"p edge {graph.n} {graph.m}"] + [f"e {u + 1} {v + 1}" for u, v in graph.edges]
    else:
        lines = [f"{u + 1} {v + 1}" for u, v in graph.edges]
        lines += [str(v + 1) for v in range(graph.n) if graph.degree(v) == 0]
    return "\n".join(lines) + "\n"


def save_graph(graph, path):
    # .col or .dimacs files are saved as DIMACS, anything else as an edge list
    dimacs = str(path).lower().endswith((".col", ".dimacs"))
    with open(path, "w", encoding="utf-8") as f:
        f.write(graph_to_text(graph, dimacs))


# ---------------- test graphs ----------------
def random_graph(n, p, seed):
    # random graph G(n, p): every pair of vertices gets an edge with probability p.
    # we use a fixed seed so we always get the same graph (seeds 1, 2, 3 for n = 30, 60, 100)
    if not 0 <= p <= 1:
        raise GraphError("Edge probability p must be between 0 and 1")
    rng = random.Random(seed)
    return Graph(n, [(u, v) for u in range(n) for v in range(u + 1, n) if rng.random() < p])


def myciel_graph(k):
    # builds the Mycielski graphs used in the report, numbered the same way as the
    # official DIMACS files. myciel3 has 11 vertices/20 edges, myciel4 23/71,
    # myciel5 47/236, and myciel_k needs exactly k+1 colours.
    # we start from a 5-cycle and apply the Mycielski step k-2 times
    if k < 3:
        raise GraphError("k must be at least 3")
    graph = Graph(5, [(0, 1), (1, 2), (2, 4), (4, 3), (3, 0)])    # the 5-cycle 1-2-3-5-4-1
    for _ in range(k - 2):
        n = graph.n
        bigger = Graph(2 * n + 1)
        for u, v in graph.edges:
            bigger.add_edge(u, v)          # original edge
            bigger.add_edge(u, n + v)      # u is connected to the copy of v
            bigger.add_edge(v, n + u)      # v is connected to the copy of u
        for i in range(n):
            bigger.add_edge(n + i, 2 * n)  # all the copies connect to one new vertex
        graph = bigger
    return graph


# the six graphs we used in the report (Table 8), with the target k for each one
def report_graphs():
    return {
        "myciel3": (myciel_graph(3), 4),
        "myciel4": (myciel_graph(4), 5),
        "G(30,0.2)": (random_graph(30, 0.2, 1), 4),
        "myciel5": (myciel_graph(5), 6),
        "G(60,0.2)": (random_graph(60, 0.2, 2), 5),
        "G(100,0.2)": (random_graph(100, 0.2, 3), 8),
    }

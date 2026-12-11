# backtracking.py - Algorithm 1, the exact search (Section 3.2 in the report)
#
# How it works:
# 1. first we get an upper bound U from DSATUR and a lower bound L from the clique
# 2. then we ask "can the graph be coloured with k colours?" for k = U-1, U-2, ... down to L
# 3. inside the search we always colour the vertex with the most different neighbour
#    colours next (DSATUR order), we skip colours a neighbour already has, and we only
#    allow opening ONE new colour at a time. the last trick is symmetry breaking: swapping
#    colour names gives the same solution, so there's no point trying all of them
# 4. if we find a k-colouring we keep it and try k-1.
#    if the search runs out of options, no k-colouring exists, so our best one is optimal.
#    if we hit the time limit we return the best one we have but we can't say it's optimal.
#
# worst case time is O(k^n * (n+m)) which is why it gets slow on big graphs,
# memory is O(n+m) plus recursion and the bounded trace (up to 20,000 pairs).

import time

from graph import Result, clique_lower_bound, count_colours, dsatur, select_dsatur_vertex


class _TimeUp(Exception):
    pass


def run_backtracking(graph, time_limit=10.0, callback=None, max_trace=20000):
    # runs the exact search with a time limit.
    # callback is optional, the GUI passes one so it can redraw the graph while we search.
    # trace saves every (vertex, colour) step, -1 means we undid that vertex
    start = time.perf_counter()
    deadline = start + time_limit

    best = dsatur(graph)
    upper = count_colours(best)
    lower = clique_lower_bound(graph)
    source = "dsatur"
    nodes = 0
    trace = []

    def record(vertex, colour, partial):
        if len(trace) < max_trace:
            trace.append((vertex, colour))
        if callback:
            callback(partial, nodes)

    def k_colourable(k, partial, coloured):
        # the recursive part: returns True if we can finish colouring with colours 0..k-1
        nonlocal nodes
        if coloured == graph.n:
            return True
        if time.perf_counter() > deadline:
            raise _TimeUp

        vertex = select_dsatur_vertex(graph, partial)
        used_neighbour_colours = {partial[u] for u in graph.adj[vertex] if partial[u] != -1}
        highest_existing = max(partial)                     # -1 if nothing is coloured yet
        max_allowed = min(k - 1, highest_existing + 1)      # symmetry breaking: at most one new colour

        for colour in range(max_allowed + 1):
            if colour in used_neighbour_colours:
                continue
            partial[vertex] = colour
            nodes += 1
            record(vertex, colour, partial)
            if k_colourable(k, partial, coloured + 1):
                return True
            partial[vertex] = -1                            # didn't work, undo and try the next colour
            record(vertex, -1, partial)
        return False

    proven = graph.n == 0 or lower >= upper                 # if L == U then DSATUR is already optimal
    status = "optimal" if proven else ""
    k = count_colours(best) - 1

    try:
        while not proven:
            if k < lower:                                   # we reached the lower bound so we can't do better
                proven = True
                break
            partial = [-1] * graph.n
            if k_colourable(k, partial, 0):
                best, source = partial[:], "search"         # found a better colouring, keep it
                k = count_colours(best) - 1
            else:
                proven = True                               # searched everything, so k colours is impossible
        status = "optimal"
    except _TimeUp:
        status = "time limit"

    result = Result(
        algorithm="Backtracking",
        colouring=best,
        time=time.perf_counter() - start,
        steps=nodes,
        proven_optimal=proven,
        status=status,
        source=source,
        lower_bound=lower,
        upper_bound=upper,
        trace=trace,
    )
    return result.check(graph)

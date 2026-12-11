# evolutionary.py - Algorithms 2 and 3, the Genetic Algorithm and the Memetic Algorithm
# (Sections 3.3, 3.4 and 4.2 in the report)
#
# a chromosome is just a list with one colour (0..k-1) for each vertex,
# and its cost is the number of conflicting edges, so cost 0 = a valid k-colouring.
#
# GA = tournament selection + uniform crossover + mutation + elitism
# MA = exactly the same GA, but some children also get improved by a short tabu search
#      (TabuCol). this is the ONLY difference between them, so any difference in the
#      results comes from the local search.
#
# there are two ways to run them:
# - run_genetic_algorithm / run_memetic_algorithm: the normal mode (Protocol A).
#   it starts from the DSATUR colouring and tries k = U-1, U-2, ...
#   one individual is made from DSATUR, and if nothing better is found we return DSATUR.
# - run_fixed_k_algorithm: the mode we used for the main comparison (Protocol B).
#   one fixed k, the population is completely random and there is no DSATUR fallback,
#   so the result is only what the GA/MA found by itself.
#   if it fails, that does NOT prove k colours is impossible, we just didn't find one.

import random
import time
from dataclasses import asdict, dataclass

from graph import Result, clique_lower_bound, count_colours, count_conflicts, dsatur


# ---------------- parameters (default values from Table 6) ----------------
@dataclass
class Params:
    population_size: int = 40
    generations: int = 200
    crossover_rate: float = 0.85
    mutation_rate: float = 0.08
    elitism: int = 2
    tournament_size: int = 3
    local_search_probability: float = 0.5   # MA only: chance that a child gets local search
    local_search_moves: int = 25            # MA only: max tabu moves per local search
    tabu_tenure: int = 8                    # MA only (we add a small random number to it)
    time_limit: float = 2.0                 # seconds allowed for one run

    def validate(self):
        # checks the values the user typed (the limits from Section 3.5).
        # if something is wrong we raise ValueError and the GUI shows the message
        if not 0 < self.time_limit <= 300:
            raise ValueError("Time limit must be between 0 and 300 seconds")
        if self.population_size < 4:
            raise ValueError("Population size must be at least 4")
        if self.generations < 1:
            raise ValueError("Generations must be at least 1")
        for name in ("crossover_rate", "mutation_rate", "local_search_probability"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name.replace('_', ' ').capitalize()} must be between 0 and 1")
        if not 0 <= self.elitism < self.population_size:
            raise ValueError("Elitism must be below the population size")
        if not 2 <= self.tournament_size <= self.population_size:
            raise ValueError("Tournament size must be between 2 and the population size")
        if self.tabu_tenure < 1:
            raise ValueError("Tabu tenure must be at least 1")
        if self.local_search_moves < 1:
            raise ValueError("Local-search moves must be at least 1")
        return self

    def as_dict(self):
        return asdict(self)


class _TimeUp(Exception):
    pass


# ---------------- the operators GA and MA both use ----------------
def _random_chromosome(n, k, rng):
    return [rng.randrange(k) for _ in range(n)]


def _tournament_select(population, scores, size, rng):
    # tournament selection: pick a few random individuals and take the best one (fewest conflicts)
    best = min(rng.sample(range(len(population)), size), key=lambda i: scores[i])
    return population[best]


def _uniform_crossover(parent_a, parent_b, rate, rng):
    # uniform crossover: copy both parents, then each gene has a 50% chance to be swapped.
    # if the random number is above the crossover rate we just return the copies
    child_a, child_b = list(parent_a), list(parent_b)
    if rng.random() >= rate:
        return child_a, child_b
    for index in range(len(parent_a)):
        if rng.random() < 0.5:
            child_a[index], child_b[index] = child_b[index], child_a[index]
    return child_a, child_b


def _mutate(chromosome, mutation_rate, colour_limit, rng):
    # mutation: each gene has a small chance to get a new colour.
    # we make sure the new colour is different from the old one
    if colour_limit <= 1:
        return
    for index in range(len(chromosome)):
        if rng.random() < mutation_rate:
            old_colour = chromosome[index]
            new_colour = rng.randrange(colour_limit - 1)
            if new_colour >= old_colour:
                new_colour += 1
            chromosome[index] = new_colour


def _tabu_search_improve(graph, chromosome, k, max_moves, tenure, rng, deadline):
    # the tabu search used by MA (TabuCol, Section 3.4).
    # every move gives a new colour to one vertex that is in a conflict. we always take
    # the best allowed move, even if it makes things a bit worse, so we don't get stuck.
    # after a move, putting that vertex back to its old colour is "tabu" (not allowed)
    # for a few iterations, unless it would give a better result than anything so far
    # (that's called aspiration). at the end we return the best colouring we saw.
    current = list(chromosome)
    current_conflicts = count_conflicts(graph, current)
    best, best_conflicts = list(current), current_conflicts
    tabu_until = {}                                    # (vertex, colour) -> iteration until it is tabu
    moves = 0

    for iteration in range(max_moves):
        if current_conflicts == 0:
            break
        if time.perf_counter() > deadline:
            # Return the best candidate and count the moves already completed.
            break

        # find all vertices that are in a conflict right now
        conflicted = set()
        for u, v in graph.edges:
            if current[u] == current[v]:
                conflicted.add(u)
                conflicted.add(v)

        admissible = []
        for vertex_index in conflicted:
            neighbour_colours = [0] * k
            for u in graph.adj[vertex_index]:
                neighbour_colours[current[u]] += 1
            old_incident = neighbour_colours[current[vertex_index]]
            for new_colour in range(k):
                if new_colour == current[vertex_index]:
                    continue
                new_incident = neighbour_colours[new_colour]
                candidate_cost = current_conflicts - old_incident + new_incident
                expiry = tabu_until.get((vertex_index, new_colour), -1)
                tabu = expiry > iteration
                aspiration = candidate_cost < best_conflicts
                if not tabu or aspiration:
                    admissible.append((candidate_cost, vertex_index, new_colour))

        if not admissible:
            continue
        lowest = min(move[0] for move in admissible)
        cost, vertex, colour = rng.choice([mv for mv in admissible if mv[0] == lowest])

        # don't let this vertex go back to its old colour for a while
        tabu_until[(vertex, current[vertex])] = iteration + tenure + rng.randint(0, 2)
        current[vertex] = colour
        current_conflicts = cost
        moves += 1
        if current_conflicts < best_conflicts:
            best, best_conflicts = list(current), current_conflicts

    return best, best_conflicts, moves


# ---------------- the main GA/MA loop for one k ----------------
def _run_evolutionary_search_for_k(graph, k, params, rng, deadline, use_local_search,
                                   seed_colouring=None, callback=None, stats=None):
    # runs GA (use_local_search=False) or MA (True) trying to colour with k colours.
    # returns the best chromosome and its number of conflicts.
    # stats is a dict where we count generations, evaluations and tabu moves,
    # we use a dict so the counts are still there if the time runs out
    n, p = graph.n, params

    population = [_random_chromosome(n, k, rng) for _ in range(p.population_size)]
    if seed_colouring is not None:                     # only in the normal mode
        population[0] = [c if c < k else rng.randrange(k) for c in seed_colouring]
    scores = [count_conflicts(graph, ind) for ind in population]
    stats["evaluations"] += len(population)

    best_i = min(range(len(population)), key=scores.__getitem__)
    stats["best"] = (list(population[best_i]), scores[best_i])
    if stats.get("observe"):
        stats["observe"](0, scores[best_i])
    if scores[best_i] == 0:
        return stats["best"]

    for generation in range(1, p.generations + 1):
        if time.perf_counter() > deadline:
            raise _TimeUp

        # elitism: the best ones go to the next generation without changes
        ranked = sorted(range(len(population)), key=scores.__getitem__)
        next_population = [list(population[i]) for i in ranked[:p.elitism]]
        next_scores = [scores[i] for i in ranked[:p.elitism]]

        while len(next_population) < p.population_size:
            parent_1 = _tournament_select(population, scores, p.tournament_size, rng)
            parent_2 = _tournament_select(population, scores, p.tournament_size, rng)
            for child in _uniform_crossover(parent_1, parent_2, p.crossover_rate, rng):
                if len(next_population) == p.population_size:
                    break
                if time.perf_counter() > deadline:
                    raise _TimeUp
                _mutate(child, p.mutation_rate, k, rng)
                if use_local_search and rng.random() < p.local_search_probability:
                    child, cost, moves = _tabu_search_improve(
                        graph, child, k, p.local_search_moves, p.tabu_tenure, rng, deadline)
                    stats["tabu_moves"] += moves
                else:
                    cost = count_conflicts(graph, child)
                stats["evaluations"] += 1
                # A later child can time out before this generation is complete.
                if cost < stats["best"][1]:
                    stats["best"] = (list(child), cost)
                    if stats.get("observe"):
                        stats["observe"](generation, cost)
                next_population.append(child)
                next_scores.append(cost)

        population, scores = next_population, next_scores
        stats["generations"] += 1

        best_i = min(range(len(population)), key=scores.__getitem__)
        if callback:
            callback(population[best_i], stats["generations"], scores[best_i])
        if scores[best_i] == 0:
            break

    return stats["best"]


def _new_stats():
    return {"generations": 0, "evaluations": 0, "tabu_moves": 0, "best": None}


# ---------------- normal mode (GUI and Protocol A) ----------------
def _run_standard(graph, name, use_local_search, params, seed, callback):
    params.validate()
    rng = random.Random(seed)
    start = time.perf_counter()
    deadline = start + params.time_limit

    incumbent = dsatur(graph)                          # start with DSATUR so we always have a valid answer
    source = "dsatur"
    lower = clique_lower_bound(graph)
    upper = count_colours(incumbent)
    stats = _new_stats()
    trace = [list(incumbent)]
    status = "no improvement on DSATUR"

    def on_generation(best, generation, conflicts):
        if len(trace) < 2000:
            trace.append(list(best))
        if callback:
            callback(best, generation, conflicts)

    k = upper - 1
    try:
        while k >= max(lower, 1):
            candidate, conflicts = _run_evolutionary_search_for_k(
                graph, k, params, rng, deadline, use_local_search,
                seed_colouring=incumbent, callback=on_generation, stats=stats)
            if conflicts != 0:
                status = f"stopped: no {k}-colouring found"
                break
            incumbent, source = candidate, "search"
            status = f"improved to {count_colours(incumbent)} colours"
            k = count_colours(incumbent) - 1
    except _TimeUp:
        status = "time limit"
        if stats["best"] is not None and stats["best"][1] == 0:
            incumbent, source = stats["best"][0], "search"

    colours = count_colours(incumbent)
    result = Result(
        algorithm=name, colouring=incumbent, time=time.perf_counter() - start,
        steps=stats["generations"], evaluations=stats["evaluations"],
        tabu_moves=stats["tabu_moves"],
        proven_optimal=colours <= lower,               # GA/MA can't prove anything, only if we reached L
        status=status, source=source, seed=seed, lower_bound=lower, upper_bound=upper,
        trace=trace,
    )
    return result.check(graph)


def run_genetic_algorithm(graph, params=None, seed=None, callback=None):
    return _run_standard(graph, "GA", False, params or Params(), seed, callback)


def run_memetic_algorithm(graph, params=None, seed=None, callback=None):
    return _run_standard(graph, "MA", True, params or Params(), seed, callback)


# ---------------- fixed-k mode (Protocol B) ----------------
def run_fixed_k_algorithm(graph, algorithm, k, params=None, seed=None,
                          include_dsatur_seed=False, callback=None, convergence_callback=None):
    # runs GA or MA with one fixed k. it counts as a success only if the best
    # colouring has zero conflicts (checked with is_valid).
    # by default include_dsatur_seed=False, so the population is fully random
    # and there's no DSATUR fallback. this is what we used in Protocol B
    if algorithm not in ("GA", "MA"):
        raise ValueError("algorithm must be 'GA' or 'MA'")
    if k < 1:
        raise ValueError("k must be at least 1")
    params = (params or Params()).validate()
    rng = random.Random(seed)
    start = time.perf_counter()
    deadline = start + params.time_limit
    stats = _new_stats()
    # Record initial fitness and each improvement only when requested.
    if convergence_callback is not None:
        stats["observe"] = lambda generation, cost: convergence_callback(
            generation, time.perf_counter() - start, cost)
    trace = []

    def on_generation(best, generation, conflicts):
        if len(trace) < 2000:
            trace.append(list(best))
        if callback:
            callback(best, generation, conflicts)

    seed_colouring = dsatur(graph) if include_dsatur_seed else None
    timed_out = False
    try:
        best, conflicts = _run_evolutionary_search_for_k(
            graph, k, params, rng, deadline, algorithm == "MA",
            seed_colouring=seed_colouring, callback=on_generation, stats=stats)
    except _TimeUp:
        best, conflicts = stats["best"] if stats["best"] else (_random_chromosome(graph.n, k, rng), None)
        timed_out = True

    if conflicts == 0:
        status = "target reached"
    else:
        status = "not solved (time limit)" if timed_out else "not solved (generation limit)"

    result = Result(
        algorithm=algorithm, colouring=best, time=time.perf_counter() - start,
        steps=stats["generations"], evaluations=stats["evaluations"],
        tabu_moves=stats["tabu_moves"], proven_optimal=False, status=status,
        source="search", k=k, seed=seed, trace=trace,
    )
    return result.check(graph)

# test_project.py - the automated tests described in Section 5 of the report
#
# run them with:   python -m unittest test_project -v
#
# they check the things we said we tested: the reference graph, GA and MA finding
# valid colourings, self-loops being rejected, reading DIMACS and edge list files,
# isolated vertices not getting lost, the official Myciel sizes, what happens when
# fixed k fails, random graphs being reproducible and the solution source label.

import os
import tempfile
import unittest
from unittest.mock import patch

from backtracking import run_backtracking
from evolutionary import Params, _TimeUp, run_fixed_k_algorithm, run_genetic_algorithm
from graph import (Graph, GraphError, count_conflicts, is_valid, load_graph, myciel_graph,
                   parse_graph, random_graph, save_graph)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data")
SEED = 20261207


class TestProject(unittest.TestCase):

    # 1. the reference graph (Myciel3, our worked example in Section 3.2).
    # backtracking should prove that 4 colours is optimal using exactly 26 nodes
    def test_01_reference_graph_backtracking(self):
        result = run_backtracking(myciel_graph(3), time_limit=10)
        self.assertTrue(result.valid)
        self.assertEqual(result.colours, 4)
        self.assertTrue(result.proven_optimal)
        self.assertEqual(result.steps, 26)

    # 2. backtracking should also prove the optimum on the other small graphs
    def test_02_backtracking_proves_small_graphs(self):
        for graph, colours in ((myciel_graph(4), 5), (random_graph(30, 0.2, 1), 4)):
            result = run_backtracking(graph, time_limit=10)
            self.assertTrue(result.valid)
            self.assertEqual(result.colours, colours)
            self.assertTrue(result.proven_optimal)

    # 3. GA should find a valid 4-colouring of Myciel3 on its own (random start)
    def test_03_ga_feasibility(self):
        result = run_fixed_k_algorithm(myciel_graph(3), "GA", 4, Params(time_limit=5), SEED)
        self.assertTrue(result.valid)
        self.assertEqual(result.conflicts, 0)
        self.assertLessEqual(result.colours, 4)

    # 4. MA should find a valid 6-colouring of Myciel5, which GA usually can't
    def test_04_ma_feasibility(self):
        result = run_fixed_k_algorithm(myciel_graph(5), "MA", 6, Params(time_limit=5), SEED)
        self.assertTrue(result.valid)
        self.assertEqual(result.status, "target reached")

    # 5. the validator has to notice conflicts and vertices with no colour
    def test_05_validator(self):
        triangle = Graph(3, [(0, 1), (1, 2), (0, 2)])
        self.assertTrue(is_valid(triangle, [0, 1, 2]))
        self.assertFalse(is_valid(triangle, [0, 0, 1]))     # vertices 1 and 2 clash
        self.assertEqual(count_conflicts(triangle, [0, 0, 0]), 3)
        self.assertFalse(is_valid(triangle, [0, 1, -1]))    # vertex 3 has no colour

    # 6. self-loops must be rejected, both in the code and in a DIMACS file
    def test_06_self_loop_rejected(self):
        with self.assertRaises(GraphError):
            Graph(3, [(1, 1)])
        with self.assertRaises(GraphError):
            parse_graph("p edge 3 1\ne 2 2\n")

    # 7. reading a correct DIMACS file, and rejecting broken ones
    def test_07_dimacs_parsing(self):
        graph = parse_graph("c a comment\np edge 4 3\ne 1 2\ne 2 3\ne 3 4\n")
        self.assertEqual((graph.n, graph.m), (4, 3))
        self.assertEqual(graph.edges, [(0, 1), (1, 2), (2, 3)])
        bad_files = ["p edge 3 2\ne 1 2\n",       # says 2 edges but only has 1
                     "p edge 2 1\ne 1 5\n",       # vertex 5 doesn't exist
                     "e 1 2\n",                   # no 'p' line
                     "p edge x 1\ne 1 2\n"]       # n is not a number
        for text in bad_files:
            with self.assertRaises(GraphError):
                parse_graph(text)

    # 8. reading a plain edge list (with a comment and a vertex that has no edges)
    def test_08_edge_list_parsing(self):
        graph = parse_graph("1 2\n2,3   # comma also works\n5\n")
        self.assertEqual(graph.n, 5)
        self.assertEqual(graph.edges, [(0, 1), (1, 2)])
        with self.assertRaises(GraphError):
            parse_graph("1 2 3\n")                 # three numbers on one line

    # 9. vertices with no edges should still be there after saving and loading again
    def test_09_isolated_vertices_preserved(self):
        graph = Graph(6, [(0, 1), (3, 4)])          # vertices 3 and 6 have no edges
        with tempfile.TemporaryDirectory() as folder:
            for name in ("g.col", "g.txt"):
                path = os.path.join(folder, name)
                save_graph(graph, path)
                again = load_graph(path)
                self.assertEqual(again.n, 6)
                self.assertEqual(sorted(again.edges), sorted(graph.edges))

    # 10. our Myciel graphs need to have the official sizes, and the files in data/ must match
    def test_10_official_myciel_dimensions(self):
        for k, n, m in ((3, 11, 20), (4, 23, 71), (5, 47, 236)):
            graph = myciel_graph(k)
            self.assertEqual((graph.n, graph.m), (n, m))
            from_file = load_graph(os.path.join(DATA, f"myciel{k}.col"))
            self.assertEqual(sorted(from_file.edges), sorted(graph.edges))

    # 11. when fixed k fails we must NOT pretend it worked: no valid flag, no proof,
    # conflicts are still there, and the result doesn't fall back to DSATUR
    def test_11_fixed_k_failure(self):
        graph = random_graph(100, 0.2, 3)
        params = Params(time_limit=0.5, generations=5)
        result = run_fixed_k_algorithm(graph, "GA", 8, params, SEED)
        self.assertFalse(result.valid)
        self.assertGreater(result.conflicts, 0)
        self.assertFalse(result.proven_optimal)
        self.assertTrue(result.status.startswith("not solved"))
        self.assertEqual(result.source, "search")

    # 12. same seed = same random graph, different seed = different graph
    def test_12_random_graph_reproducible(self):
        a, b = random_graph(60, 0.2, 2), random_graph(60, 0.2, 2)
        self.assertEqual(a.edges, b.edges)
        self.assertEqual(a.m, 338)                  # the G(60, 0.2) graph from Table 8
        self.assertNotEqual(a.edges, random_graph(60, 0.2, 99).edges)

    # 13. the source label has to say where the answer came from.
    # in normal mode on Myciel3, DSATUR is already optimal so GA can't improve it,
    # which means the answer is the DSATUR fallback. in fixed-k mode it's always "search"
    def test_13_solution_source_label(self):
        normal = run_genetic_algorithm(myciel_graph(3), Params(time_limit=1), SEED)
        self.assertTrue(normal.valid)
        self.assertEqual(normal.source, "dsatur")
        fixed = run_fixed_k_algorithm(myciel_graph(3), "GA", 4, Params(time_limit=1), SEED)
        self.assertEqual(fixed.source, "search")

    # 14. wrong parameter values should be rejected before anything runs
    def test_14_parameter_checks(self):
        bad_values = [dict(population_size=3), dict(time_limit=0), dict(mutation_rate=1.5),
                      dict(elitism=40), dict(tournament_size=1), dict(tabu_tenure=0)]
        for values in bad_values:
            with self.assertRaises(ValueError):
                Params(**values).validate()

    def test_15_fixed_k_keeps_valid_child_on_mid_generation_timeout(self):
        """A completed child's solution survives a timeout in a later child."""
        graph = Graph(2, [(0, 1)])
        params = Params(population_size=4, elitism=0, tournament_size=2,
                        local_search_probability=1.0)
        with patch("evolutionary._random_chromosome", return_value=[0, 0]), patch(
            "evolutionary._tabu_search_improve",
            side_effect=[([0, 1], 0, 1), _TimeUp()],
        ):
            result = run_fixed_k_algorithm(graph, "MA", 2, params, SEED)
        self.assertTrue(result.valid)
        self.assertEqual(result.colouring, [0, 1])
        self.assertEqual(result.steps, 0)
        self.assertEqual(result.status, "target reached")


if __name__ == "__main__":
    unittest.main()

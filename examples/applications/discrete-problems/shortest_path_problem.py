#!/usr/bin/env python
# Created by "Thieu" at 15:29, 07/11/2023 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

"""Find a route between fixed endpoints in a small directed graph.

The example finds a path from node 0 to node 5. The graph is directed, so
the cost of going from i to j can differ from the cost of going from j to i.
A zero off the diagonal marks a missing edge.

A permutation ranks the intermediate nodes, and a separate integer counts
how many of those nodes to visit. A count of zero represents the direct
route from start to finish. This encoding lets the optimizer skip nodes and
prevents revisiting an intermediate node. The fitness sums the costs of
consecutive edges and assigns missing edges a penalty above any valid
route cost in the sample graph.

Application background
----------------------

In this example, the graph is represented as a NumPy array where each element represents the cost or distance between two nodes.

Please keep in mind that this implementation is a basic example and may not be optimized for large-scale problems.
Further modifications and optimizations may be required depending on your specific use case.
"""

import numpy as np

from mealpy import IntegerVar, PermutationVar, Problem, WOA


class ShortestPathProblem(Problem):
    def __init__(self, graph, start, end):
        self.graph = graph
        self.start = start
        self.end = end
        intermediate = [node for node in range(len(graph)) if node not in (start, end)]
        # Even the longest simple path uses fewer than len(graph) edges.
        self.missing_edge_cost = len(graph) * np.max(graph) + 1
        bounds = [
            PermutationVar(valid_set=intermediate, name="order"),
            IntegerVar(lb=0, ub=len(intermediate), name="n_intermediate"),
        ]
        super().__init__(bounds=bounds, minmax="min", log_to=None)

    def path(self, solution):
        decoded = self.decode_solution(solution)
        return [self.start, *decoded["order"][:decoded["n_intermediate"]], self.end]

    def obj_func(self, solution):
        route = self.path(solution)
        # Pair each node with its successor to look up the directed edge costs.
        weights = self.graph[route[:-1], route[1:]]
        return np.where(weights == 0, self.missing_edge_cost, weights).sum()


def main():
    # A zero entry means there is no directed edge between the nodes.
    graph = np.array([
        [0, 2, 4, 0, 7, 9],
        [2, 0, 1, 4, 2, 8],
        [4, 1, 0, 1, 3, 0],
        [6, 4, 5, 0, 3, 2],
        [0, 2, 3, 3, 0, 2],
        [9, 0, 4, 2, 2, 0],
    ])
    problem = ShortestPathProblem(graph, start=0, end=5)
    best = WOA.OriginalWOA(epoch=60, pop_size=20).solve(problem, seed=42)
    print(f"Route = {problem.path(best.solution)}")
    print(f"Distance = {best.target.fitness:g}")


if __name__ == "__main__":
    main()

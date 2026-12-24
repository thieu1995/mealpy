#!/usr/bin/env python
# Created by "Thieu" at 16:31, 07/11/2023 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

"""Open five stores and minimize travel to each customer's nearest store.

A retailer wants to open exactly five stores. The coordinate list gives
both the candidate store sites and the customer areas. Each customer area
has the same demand and travels to its nearest open store.

The optimizer proposes an ordering of sites. The first five positions
identify the open stores, so every proposal has exactly five distinct sites.
The distance matrix contains the Euclidean distances from every customer
area to every candidate site. For each area, find the minimum distance
among the open sites and sum those minimum distances to score the proposal.

Application background
----------------------

Location optimization, also known as facility location optimization or site location optimization, is a field of study in operations research
and mathematical optimization that focuses on determining the optimal locations for facilities or resources. It involves making
decisions about where to locate facilities, such as warehouses, distribution centers, healthcare clinics, schools, or other
types of facilities, to meet specific objectives and constraints.

The goal of location optimization is to find the best configuration of facility locations that minimizes costs, maximizes efficiency,
improves service coverage, or achieves other desired objectives. The specific objectives can vary depending on the application
and industry. Some common objectives include minimizing transportation costs, reducing customer waiting times, maximizing market
coverage, minimizing facility construction costs, or balancing the workload among facilities.

Location optimization problems typically involve a set of potential locations, each with associated costs, capacities, and other constraints.
The problem also considers the demand or service requirements that need to be satisfied by the facilities. The decision variables in location
optimization are the selection of facility locations and the allocation of demand or resources to those locations.

Solving a location optimization problem often requires considering factors such as transportation costs, travel distances,
population density, market demand, geographical features, infrastructure availability, and other relevant spatial or non-spatial data.
Mathematical modeling techniques, such as integer programming, network optimization, or heuristic algorithms, are commonly
used to formulate and solve location optimization problems.

Location optimization has applications in various industries and sectors, including supply chain and logistics, retail planning,
healthcare resource allocation, emergency service planning, telecommunications network design, and many others. By strategically determining
the optimal locations of facilities, organizations can improve operational efficiency, reduce costs, enhance customer service, and
make informed decisions about resource allocation.

Note that this example is a simplified illustration, and in real-world scenarios, location optimization problems can involve more
complex constraints, additional factors, and larger datasets. However, the general process remains similar, involving data analysis,
mathematical modeling, and optimization techniques to determine the optimal locations for facilities.
"""

import numpy as np

from mealpy import PermutationVar, Problem, WOA


class LocationProblem(Problem):
    def __init__(self, locations, n_stores):
        self.distances = np.linalg.norm(locations[:, None, :] - locations[None, :, :], axis=2)
        self.n_stores = n_stores
        bounds = PermutationVar(valid_set=tuple(range(len(locations))), name="location_order")
        super().__init__(bounds=bounds, minmax="min", log_to=None)

    def stores(self, solution):
        return self.decode_solution(solution)["location_order"][:self.n_stores]

    def obj_func(self, solution):
        return self.distances[:, self.stores(solution)].min(axis=1).sum()


def main():
    # Each candidate site also represents one customer area with equal demand.
    locations = np.array([[2, 4], [5, 6], [9, 3], [7, 8], [1, 10], [3, 2], [5, 5], [8, 2], [7, 6], [1, 9]])
    problem = LocationProblem(locations, n_stores=5)
    best = WOA.OriginalWOA(epoch=50, pop_size=20).solve(problem, seed=42)
    print(f"Open store coordinates = {locations[problem.stores(best.solution)].tolist()}")
    print(f"Total travel distance = {best.target.fitness:.3f}")


if __name__ == "__main__":
    main()

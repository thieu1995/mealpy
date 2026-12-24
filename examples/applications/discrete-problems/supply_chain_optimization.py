#!/usr/bin/env python
# Created by "Thieu" at 17:03, 07/11/2023 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

"""Assign each product to one distribution center while respecting capacities.

A manufacturer needs to assign ten products to five distribution centers.
The transportation cost matrix gives the cost of sending each product to
each center. A product consumes one unit of the assigned center's capacity.

A candidate stores one center index per product. Loads are the counts of
products assigned to each center. Fitness is the sum of the chosen
transportation costs plus a penalty proportional to total excess capacity.
One unit of excess costs more than the maximum transportation cost of a
complete assignment, which puts feasible allocations first.

Application background
----------------------

Supply chain optimization refers to the process of maximizing the efficiency and effectiveness of a supply chain network. It involves making
strategic decisions and implementing operational improvements to optimize the flow of goods, services, and information from suppliers to customers.

A supply chain encompasses all the activities, processes, and resources involved in delivering a product or service to the end customer.
It typically includes suppliers, manufacturers, distributors, retailers, and logistics providers. Supply chain optimization aims to
streamline and enhance various aspects of the supply chain, such as inventory management, production planning, transportation logistics,
and demand forecasting.

The primary goals of supply chain optimization are to:
1. Minimize Costs: Reduce operational costs associated with inventory holding, transportation, warehousing, and other supply chain activities.
2. Improve Customer Service: Enhance customer satisfaction by ensuring timely and accurate product delivery, minimizing stockouts,
      and improving responsiveness to customer demands.
3. Increase Efficiency: Optimize the utilization of resources, reduce waste, and improve the overall efficiency of supply chain processes.
4. Enhance Agility: Develop flexibility and responsiveness in the supply chain to adapt to changing market conditions,
      customer requirements, and unforeseen disruptions.

To achieve these goals, supply chain optimization involves various strategies and techniques, including:
1. Network Design: Determining the optimal configuration of the supply chain network, including the number and location of
      facilities (e.g., warehouses, distribution centers) and the allocation of demand to these facilities.
2. Inventory Optimization: Balancing inventory levels to minimize costs while meeting customer demand. This includes optimizing
      reorder points, safety stock levels, and order quantities.
3. Demand Planning and Forecasting: Accurately predicting future customer demand to optimize production and
      procurement plans, minimizing stockouts and overstock situations.
4. Transportation and Logistics Optimization: Optimizing transportation routes, modes, and carriers to minimize transportation costs,
      reduce delivery lead times, and improve overall logistics efficiency.
5. Supplier Relationship Management: Developing strategies to collaborate closely with suppliers, negotiate favorable terms,
      and improve visibility into the supplier base for better demand planning and risk management.
6. Performance Metrics and Analytics: Implementing key performance indicators (KPIs) and data analytics to monitor and measure
      supply chain performance, identify areas for improvement, and support decision-making processes.

Consider a manufacturing company that produces and distributes consumer electronics products. The company has multiple manufacturing plants,
distribution centers, and retail stores located in different regions. The goal is to optimize the supply chain to minimize costs while
meeting customer demand and ensuring timely product delivery.

1. Network Design: The company can use supply chain optimization techniques to determine the optimal location and number of manufacturing
plants and distribution centers. By considering factors such as production costs, transportation costs, and customer demand patterns, the
company can design an efficient network that minimizes overall costs while meeting service level requirements.

2. Inventory Optimization: The company can optimize inventory levels to minimize carrying costs while avoiding stockouts and ensuring
product availability. By analyzing demand patterns, lead times, and production capacities, the company can determine optimal reorder
points, safety stock levels, and replenishment strategies for each product and location.

3. Production Planning: Supply chain optimization can help in optimizing the production planning process. By considering factors such as
production capacities, raw material availability, and customer demand forecasts, the company can create an optimal production plan that
minimizes costs, maximizes resource utilization, and meets customer demand in an efficient manner.

4. Transportation and Logistics Optimization: The company can optimize its transportation and logistics operations by selecting the most
cost-effective transportation modes, routes, and carriers. By considering factors such as transportation costs, transit times, and service
level requirements, the company can design an optimal transportation network that minimizes costs and ensures timely product delivery to customers.

5. Supplier Management: Supply chain optimization can help in managing supplier relationships effectively. By analyzing supplier performance,
lead times, and costs, the company can identify the most reliable and cost-effective suppliers. It can also optimize order quantities,
delivery schedules, and payment terms to balance costs and service levels.

6. Demand Planning and Forecasting: Accurate demand planning and forecasting are crucial for supply chain optimization. By analyzing
historical sales data, market trends, and customer insights, the company can improve demand forecasts, resulting in better inventory
management, production planning, and resource allocation.

By implementing supply chain optimization strategies and leveraging advanced analytical tools, the manufacturing company can achieve several benefits, including:

1. Reduced costs through optimized inventory levels, production planning, and transportation logistics.
2. Improved customer service by ensuring product availability and timely delivery.
3. Enhanced operational efficiency through better resource utilization and reduced waste.
4. Increased agility and ability to respond to market dynamics and customer demands.
5. Improved visibility and control over the supply chain network and processes.
6. Better decision-making through data-driven insights and analytics.

Overall, supply chain optimization plays a vital role in improving the efficiency, responsiveness, and profitability of manufacturing
companies by optimizing various aspects of the supply chain and aligning them with business objectives and customer requirements.

Let's assume we have a supply chain network with 5 distribution centers (DC1, DC2, DC3, DC4, DC5) and 10 products (P1, P2, P3, ..., P10).
Our goal is to determine the optimal allocation of products to the distribution centers in a way that minimizes the total transportation cost.
"""

import numpy as np

from mealpy import IntegerVar, Problem, WOA


class SupplyChainProblem(Problem):
    def __init__(self, costs, capacity):
        self.costs = np.asarray(costs)
        self.capacity = np.asarray(capacity)
        n_products, n_centers = self.costs.shape
        self.products = np.arange(n_products)
        self.penalty = self.costs.max(axis=1).sum() + 1
        bounds = IntegerVar(lb=[0] * n_products, ub=[n_centers - 1] * n_products, name="center")
        super().__init__(bounds=bounds, minmax="min", log_to=None)

    def center_load(self, assignment):
        return np.bincount(assignment, minlength=len(self.capacity))

    def obj_func(self, solution):
        assignment = self.decode_solution(solution)["center"]
        excess = np.maximum(0, self.center_load(assignment) - self.capacity).sum()
        return self.costs[self.products, assignment].sum() + self.penalty * excess


def main():
    costs = np.random.default_rng(42).integers(1, 10, size=(10, 5))
    problem = SupplyChainProblem(costs, capacity=[4] * 5)
    best = WOA.OriginalWOA(epoch=60, pop_size=20).solve(problem, seed=42)
    assignment = problem.decode_solution(best.solution)["center"]
    print(f"Center assigned to each product = {assignment}")
    print(f"Loads by center = {problem.center_load(assignment)}")
    print(f"Penalized cost = {best.target.fitness:g}")


if __name__ == "__main__":
    main()

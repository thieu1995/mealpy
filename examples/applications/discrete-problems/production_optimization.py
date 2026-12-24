#!/usr/bin/env python
# Created by "Thieu" at 20:42, 07/11/2023 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

"""Maximize production profit under capacity, time, and quality limits.

The toy model assigns production tasks to resources. A row is a task, a
column is a resource, and a 1 means that resource performs one copy of the
task. Every task must run at least once. Column totals count assignments
against resource capacities, while row totals count how often each task runs.

Multiply the row totals by task processing times to get total time. The
quality limit applies to expected defective units divided by total units
produced, so a high-volume task contributes more to the defect rate.
The objective maximizes output value minus production cost, with a penalty
large enough to rank feasible proposals above any profit from a violation.

Application background
----------------------

Production optimization, also known as production planning, is the process of determining the most efficient and effective way to produce goods
or services in a manufacturing or production environment. It involves making strategic decisions to allocate resources, schedule production
activities, and optimize various factors to achieve the desired production goals.

The objective of production optimization is to find the optimal production plan that maximizes production output, minimizes production costs,
and ensures efficient utilization of resources while meeting customer demand and other relevant constraints. The production plan typically
includes decisions related to production quantities, production schedules, resource allocation, inventory management, and more.

The production optimization process typically involves the following steps:
  1. Demand Forecasting: Estimating the future demand for the products or services to be produced. This forecast provides a
      basis for planning production quantities and schedules.
  2. Capacity Planning: Assessing the available production capacity and determining if it is sufficient to meet the forecasted demand.
      Capacity planning involves evaluating current resources, such as machinery, labor, and facilities, and making decisions on
      resource allocation and potential expansion or contraction.
  3. Production Scheduling: Creating a detailed schedule that specifies when and how each production task or operation will
      be executed. This includes determining the order of production, the allocation of resources to specific tasks, and the
      sequencing of activities to optimize efficiency.
  4. Inventory Management: Determining the optimal levels of raw materials, work-in-progress (WIP), and finished goods inventory
      to ensure smooth production flow, minimize stockouts, and control inventory holding costs.
  5. Resource Allocation: Assigning resources such as labor, equipment, and materials to different production tasks or processes
      in the most efficient manner. This involves considering factors such as resource availability, skill requirements,
      and minimizing idle time or bottlenecks.
  6. Performance Monitoring and Optimization: Continuously monitoring the production process and performance metrics to
      identify areas for improvement and make adjustments to the production plan. This may involve analyzing key performance indicators (KPIs)
      like production output, cycle time, lead time, quality, and cost to identify bottlenecks, inefficiencies, or opportunities for optimization.

By optimizing the production plan, businesses can improve operational efficiency, reduce costs, enhance customer satisfaction through
timely delivery, and gain a competitive advantage in the market. It's worth noting that production optimization can vary significantly
depending on the specific industry, production processes, and objectives of the organization. Different industries may have unique
considerations, such as perishable goods, complex supply chains, or regulatory requirements, which need to be incorporated into the
production planning process. Overall, production optimization aims to strike a balance between maximizing production output, minimizing costs,
and meeting customer demands, while considering various constraints and factors specific to the production environment.

Let's consider a simplified example of production optimization in the context of a manufacturing company that produces electronic devices,
such as smartphones. The objective is to maximize production output while minimizing production costs.

  1. Demand Forecasting: The company analyzes market trends, historical sales data, and other relevant factors to forecast the demand for
      smartphones. Based on this forecast, they estimate that the demand for the upcoming quarter will be 10,000 smartphones.
  2. Capacity Planning: The company evaluates its production capacity, including factors such as available machinery, labor resources,
      and production floor space. They determine that their current capacity allows them to produce up to 12,000 smartphones per quarter.
  3. Production Scheduling: The production team creates a detailed schedule that specifies the production quantities and sequences.
      They decide to divide the production into two batches: one batch of 8,000 smartphones in the first half of the quarter and another
      batch of 4,000 smartphones in the second half. This scheduling decision is based on optimizing the utilization of resources and minimizing setup times.
4. Inventory Management: The company maintains an inventory of raw materials and components required for smartphone production. They monitor
      the inventory levels and ensure that they have sufficient materials to meet the production schedule without excessive stockouts or
      excess inventory. By optimizing inventory management, they minimize holding costs while ensuring uninterrupted production.
5. Resource Allocation: The production team assigns the available labor and machinery to the production tasks based on their capabilities
      and requirements. They optimize the allocation of resources to balance the workload and minimize idle time. This may involve cross-training
      employees to handle multiple tasks and optimizing the utilization of machinery to avoid bottlenecks.
6. Performance Monitoring and Optimization: Throughout the production process, the company closely monitors key performance indicators
      (KPIs) such as production output, cycle time, defect rate, and production costs. They identify areas of improvement, such as optimizing
      production line layouts, streamlining assembly processes, or implementing quality control measures. By continuously monitoring and
      optimizing performance, they strive to improve efficiency and reduce costs.

By following these steps and continuously optimizing their production plan, the company can maximize their smartphone production output
while minimizing production costs. This, in turn, helps them meet customer demand, reduce time-to-market, and enhance their competitiveness in the market.
It's important to note that this example is simplified for illustrative purposes.
"""

import numpy as np

from mealpy import BinaryVar, Problem, WOA


class ProductionProblem(Problem):
    def __init__(self, times, capacities, costs, outputs, defect_rates, max_time, max_defect_rate):
        self.times = np.asarray(times)
        self.capacities = np.asarray(capacities)
        self.costs = np.asarray(costs)
        self.outputs = np.asarray(outputs)
        self.defect_rates = np.asarray(defect_rates)
        self.max_time = max_time
        self.max_defect_rate = max_defect_rate
        self.shape = (len(self.times), len(self.capacities))
        self.penalty = 1 + np.abs(self.outputs - self.costs).sum() * self.shape[1]
        bounds = BinaryVar(n_vars=self.shape[0] * self.shape[1], name="assignment")
        super().__init__(bounds=bounds, minmax="max", log_to=None)

    def assignment(self, solution):
        return self.decode_solution(solution)["assignment"].reshape(self.shape)

    def obj_func(self, solution):
        assignment = self.assignment(solution)
        # Row totals count copies of each task. Column totals count resource load.
        copies = assignment.sum(axis=1)
        if np.any(copies == 0):
            return -self.penalty - np.count_nonzero(copies == 0)
        time = self.times @ copies
        output = self.outputs @ copies
        # A task's estimate of defective units is its output times its defect rate.
        defects = (self.defect_rates * self.outputs) @ copies
        violations = (
            np.count_nonzero(assignment.sum(axis=0) > self.capacities)
            + int(time > self.max_time)
            + int(defects / output > self.max_defect_rate)
        )
        return (self.outputs - self.costs) @ copies - self.penalty * violations


def main():
    problem = ProductionProblem(
        times=[2, 3, 4, 2, 3, 2, 3, 4, 2, 3],
        capacities=[4, 4, 3, 5, 5],
        costs=[5, 6, 4, 7, 8, 9, 5, 6, 7, 8],
        outputs=[20, 18, 16, 22, 25, 24, 20, 18, 19, 21],
        defect_rates=[0.06, 0.09, 0.15, 0.08, 0.12, 0.10, 0.07, 0.05, 0.09, 0.11],
        max_time=50,
        max_defect_rate=0.1,
    )
    best = WOA.OriginalWOA(epoch=100, pop_size=30).solve(problem, seed=42)
    print(f"Production assignment =\n{problem.assignment(best.solution)}")
    print(f"Penalized profit = {best.target.fitness:g}")


if __name__ == "__main__":
    main()

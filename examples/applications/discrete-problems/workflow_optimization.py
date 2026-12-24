#!/usr/bin/env python
# Created by "Thieu" at 18:43, 07/11/2023 ----------%
#       Email: nguyenthieu2102@gmail.com            %
#       Github: https://github.com/thieu1995        %
# --------------------------------------------------%

"""Assign jobs to rooms in a synthetic capacity-constrained workflow.

This toy example isolates the allocation step of a workflow. It assigns
each job to one room with a fixed capacity. The waiting-time table records
the assumed delay for each job and room combination.

One integer per job gives its room index. Counting those indices gives
the load in each room. The objective adds the assigned waiting times and
charges a penalty for each job above a room's capacity. The original
emergency-department scenario below provides context for the allocation
problem. The executable example uses synthetic jobs and a fixed delay table.

Application background
----------------------

Workflow optimization refers to the process of improving the efficiency, productivity, and effectiveness of workflows within an organization
or system. A workflow represents a series of interconnected tasks or activities that are performed to achieve a specific outcome or goal.

A workflow optimization problem involves analyzing and optimizing various aspects of a workflow, such as task allocation, task sequencing,
resource allocation, and process automation. The objective is to streamline the flow of work, eliminate bottlenecks, reduce delays,
minimize resource utilization, and enhance overall performance.

Workflow optimization problems can arise in various domains and industries, including manufacturing, healthcare, logistics,
software development, finance, and many others. Here are a few examples of workflow optimization problems in different contexts:

1. Manufacturing Workflow Optimization:
  + Optimizing the sequence of production tasks to minimize production time and maximize resource utilization.
  + Allocating resources (e.g., machines, labor) to different production tasks to achieve the highest efficiency.
  + Optimizing inventory management and supply chain processes to reduce lead times and minimize stockouts.

2. Healthcare Workflow Optimization:
  + Optimizing patient scheduling and appointment sequencing to reduce waiting times and improve patient satisfaction.
  + Allocating healthcare professionals and resources efficiently to different patient care tasks.
  + Streamlining administrative processes, such as patient registration and documentation, to reduce paperwork and improve data accuracy.

3. Software Development Workflow Optimization:
  + Optimizing the allocation of development tasks to software engineers to maximize productivity and minimize project delays.
  + Streamlining the code review and testing processes to ensure high-quality software and faster delivery.
  + Implementing agile methodologies and continuous integration/continuous delivery (CI/CD) practices to streamline development and deployment workflows.

4. Financial Workflow Optimization:
  + Optimizing the approval and authorization processes for financial transactions to reduce processing time and improve accuracy.
  + Automating routine financial tasks, such as invoice processing and expense management, to improve efficiency and reduce manual errors.
  + Optimizing cash flow management and forecasting processes to ensure optimal utilization of financial resources.

Workflow optimization problems can be addressed using various optimization techniques, such as mathematical programming, simulation,
machine learning, and process mining. The specific approach depends on the complexity of the workflow, available data, problem constraints,
and the desired optimization objectives.

Let's consider an example of healthcare workflow optimization in a hospital setting. One common challenge in healthcare is optimizing
the patient flow and resource allocation to ensure efficient and timely delivery of care. Here's an example scenario:

Scenario: Emergency Department (ED) Workflow Optimization

Problem: The emergency department of a hospital is experiencing high patient wait times, overcrowding, and inefficient
  resource allocation. The goal is to optimize the workflow to reduce patient waiting times, improve resource utilization,
  and enhance the overall efficiency of the emergency department.

Solution Approach:
  1. Patient Triage: Implement an efficient patient triage system to categorize patients based on the severity of their condition.
      This helps prioritize patients who require immediate attention, ensuring that critical cases are attended to promptly.
  2. Resource Allocation: Analyze the availability and utilization of resources, such as doctors, nurses, examination rooms, and medical equipment.
      Optimize the allocation of resources based on patient demand and the severity of their conditions. This may involve adjusting staff schedules,
      reallocating resources between different areas of the emergency department, or identifying bottlenecks in resource availability.
  3. Workflow Redesign: Analyze the current patient flow and identify bottlenecks or inefficiencies. Redesign the workflow to streamline
      the patient journey from arrival to discharge. This may involve optimizing the sequence of activities, improving communication
      between departments, and implementing standardized protocols for common procedures.
  4. Capacity Planning: Analyze historical data to understand patient arrival patterns, peak hours, and seasonal variations. Use this
      information to plan for capacity adjustments, such as staffing levels and resource availability, during peak demand periods.
      This helps ensure that sufficient resources are available to handle the expected patient volume.
  5. Process Automation: Identify routine administrative tasks that can be automated to reduce manual effort and improve efficiency.
      For example, automate patient registration, data entry, and documentation processes to free up staff time for patient care activities.
  6. Data Analytics: Utilize data analytics techniques to monitor key performance indicators, track patient flow metrics, and identify
      areas for further improvement. This includes analyzing patient wait times, length of stay, resource utilization rates, and patient
      satisfaction scores. Data-driven insights can help identify trends, patterns, and potential areas of optimization.
  7. Continuous Improvement: Establish a culture of continuous improvement by regularly reviewing and evaluating the effectiveness of implemented changes.
      Solicit feedback from staff, patients, and stakeholders to identify further opportunities for optimization and address any unforeseen challenges.

Please note that this implementation is a basic template and may require further customization based on the specific objectives, constraints,
and evaluation criteria of your healthcare workflow optimization problem. You'll need to define the specific fitness
function and optimization objectives based on the factors you want to optimize, such as patient waiting times, resource utilization, and
other relevant metrics in the healthcare workflow context.
"""

import numpy as np

from mealpy import IntegerVar, Problem, WOA


class WorkflowProblem(Problem):
    def __init__(self, wait_times, room_capacity):
        self.wait_times = np.asarray(wait_times)
        self.room_capacity = room_capacity
        n_jobs, self.n_rooms = self.wait_times.shape
        self.jobs = np.arange(n_jobs)
        self.penalty = self.wait_times.max(axis=1).sum() + 1
        bounds = IntegerVar(lb=[0] * n_jobs, ub=[self.n_rooms - 1] * n_jobs, name="room")
        super().__init__(bounds=bounds, minmax="min", log_to=None)

    def room_load(self, assignment):
        return np.bincount(assignment, minlength=self.n_rooms)

    def obj_func(self, solution):
        assignment = self.decode_solution(solution)["room"]
        excess = np.maximum(0, self.room_load(assignment) - self.room_capacity).sum()
        wait = self.wait_times[self.jobs, assignment].sum()
        return wait + self.penalty * excess


def main():
    wait_times = np.random.default_rng(42).integers(1, 10, size=(20, 5))
    problem = WorkflowProblem(wait_times, room_capacity=5)
    best = WOA.OriginalWOA(epoch=60, pop_size=30).solve(problem, seed=42)
    assignment = problem.decode_solution(best.solution)["room"]
    print(f"Room assigned to each job = {assignment}")
    print(f"Room loads = {problem.room_load(assignment)}")
    print(f"Penalized waiting time = {best.target.fitness:g}")


if __name__ == "__main__":
    main()

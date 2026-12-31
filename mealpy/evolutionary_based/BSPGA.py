"""Non-revisiting binary genetic search."""

import numpy as np
from mealpy.optimizer import Optimizer
from mealpy.utils.opt_info import OptInfo
from mealpy.utils.space import BinaryVar


class _Node:
    def __init__(self, bits):
        self.bits = bits
        self.children = None


class OriginalBSPGA(Optimizer):
    """
    Binary Space Partition Tree based Genetic Algorithm (Su et al., 2020).

    Use BinaryVar bounds and a deterministic objective. A leaf holds one
    explored string. Inserting another string splits the leaf on its next
    bit. Offspring may learn the prefix of the best leaf. Evaluation is
    sequential because the next split depends on the current best.

    Parameters
    ----------
    epoch, pop_size : int
        Generations and number of distinct binary parents.
    pc, learning_rate : float
        Probabilities of uniform crossover and of learning the best prefix.
    mutation : float
        Expected number of bit flips per child, capped at the string length.

    References
    ----------
    Su, Y. et al. (2020). A non-revisiting genetic algorithm based on a novel
    binary space partition tree. Information Sciences, 512, 661–674.
    doi:10.1016/j.ins.2019.10.016
    """

    OPT_INFO = OptInfo(name="Binary Space Partition Tree Genetic Algorithm", year=2020, difficulty="medium", kind="original")

    def __init__(self, epoch: int = 1000, pop_size: int = 50, pc: float = 0.5, mutation: float = 1.,
                 learning_rate: float = 0.05, **kwargs):
        super().__init__(**kwargs)
        self.epoch = self.validator.check_int("epoch", epoch, [1, 100000])
        self.pop_size = self.validator.check_int("pop_size", pop_size, [2, 10000])
        self.pc = self.validator.check_float("pc", pc, [0, 1])
        self.mutation = self.validator.check_float("mutation", mutation, [0, float("inf")])
        self.learning_rate = self.validator.check_float("learning_rate", learning_rate, [0, 1])
        self.set_parameters(["epoch", "pop_size", "pc", "mutation", "learning_rate"])
        self.is_parallelizable = False

    def initialize_variables(self):
        if not all(type(b) is BinaryVar for b in self.problem.bounds):
            raise ValueError("BSPGA requires BinaryVar bounds.")
        if self.pop_size > 2 ** self.problem.n_dims:
            raise ValueError("pop_size exceeds the number of distinct binary strings.")
        self.tree = self.best_bits = None
        self.best_depth = 0
        self.visited = set()

    def _insert(self, bits, preserve=False):
        bits = np.asarray(bits, dtype=float).copy()
        depth, node = 0, self.tree
        candidates = []
        if node is None:
            self.tree = _Node(bits)
        else:
            while node.children is not None:
                node = node.children[int(bits[depth])]
                depth += 1
            if node.bits is None:
                node.bits = bits
            elif depth == len(bits):
                return []
            else:
                old = node.bits.copy()
                if preserve:
                    # Supplied solutions must reach the objective unchanged. Branch
                    # on their common prefix until the first differing bit.
                    if np.array_equal(old, bits):
                        return []
                    while old[depth] == bits[depth]:
                        node.children = [_Node(None), _Node(None)]
                        node.bits = None
                        node = node.children[int(bits[depth])]
                        depth += 1
                elif old[depth] == bits[depth]:
                    if np.count_nonzero(bits != self.best_bits) < np.count_nonzero(old != self.best_bits):
                        bits[depth] = 1 - bits[depth]
                    else:
                        old[depth] = 1 - old[depth]
                        candidates.append(old)
                node.children = [_Node(old), _Node(bits)] if old[depth] == 0 else [_Node(bits), _Node(old)]
                node.bits = None
                depth += 1
        candidates.append(bits)
        agents = []
        for x in candidates:
            key = np.packbits(x.astype(np.uint8)).tobytes()
            if key in self.visited:
                continue
            self.visited.add(key)
            agent = self.generate_agent(x)
            agents.append(agent)
            if self.best_bits is None or self.compare_target(agent.target, self.best_target, self.problem.minmax):
                self.best_bits, self.best_target, self.best_depth = x, agent.target, depth
        return agents

    def before_initialization(self, starting_solutions=None):
        if starting_solutions is not None:
            starts = np.asarray(starting_solutions)
            if starts.shape != (self.pop_size, self.problem.n_dims) or not np.all(np.isin(starts, [0, 1])):
                raise ValueError("starting_solutions must contain pop_size binary strings.")
            self.pop = [a for x in starts for a in self._insert(x, preserve=True)]

    def initialization(self):
        if self.pop is None:
            self.pop = []
        while len(self.pop) < self.pop_size:
            self.pop.extend(self._insert(self.problem.generate_solution()))
        self.pop = self.get_sorted_and_trimmed_population(self.pop, self.pop_size, self.problem.minmax)

    def evolve(self, epoch):
        if len(self.visited) == 2 ** self.problem.n_dims:
            return
        d = self.problem.n_dims
        pairs = self.generator.permutation(self.pop_size)
        if self.pop_size % 2:
            pairs = np.append(pairs, pairs[0])
        children = []
        for i, j in pairs.reshape(-1, 2):
            x, y = self.pop[i].solution, self.pop[j].solution
            swap = (self.generator.random(d) < 0.5) & (self.generator.random() < self.pc)
            for bits in (np.where(swap, x, y), np.where(swap, y, x)):
                flip = self.generator.random(d) < self.mutation / d
                bits[flip] = 1 - bits[flip]
                if self.generator.random() < self.learning_rate:
                    bits[:self.best_depth] = self.best_bits[:self.best_depth]
                children.extend(self._insert(bits))
        self.pop = self.get_sorted_and_trimmed_population(self.pop + children, self.pop_size, self.problem.minmax)

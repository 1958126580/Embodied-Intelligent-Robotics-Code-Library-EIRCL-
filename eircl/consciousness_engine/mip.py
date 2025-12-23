"""
Minimum Information Partition (MIP) Search Algorithm
=====================================================

Implements the search for the Minimum Information Partition in IIT 4.0,
which identifies the partition of a system that results in the minimum
loss of integrated information.

Theoretical Foundation:
    The MIP is the partition of a system into two parts that minimizes
    the loss of cause-effect power. This identifies the "weakest link"
    in the system's integrated structure. If the system can be partitioned
    without significant loss of information, it is not truly integrated.

    For IIT 4.0:
    Φ = min over all partitions of [φ(partition)]

    where φ(partition) measures the cause-effect information lost by the cut.

Computational Complexity:
    Finding the exact MIP is NP-hard. For n elements, there are approximately
    2^(n-1) - 1 bipartitions. This implementation uses:

    1. Exact enumeration for small systems (n ≤ 12)
    2. Approximate algorithms for larger systems:
       - Greedy partitioning
       - Spectral clustering
       - Simulated annealing

GPU Acceleration:
    Parallel evaluation of partition quality across GPU cores for
    significant speedup on systems with many elements.

Reference:
    Marshall, W., et al. (2018). How causal analysis can reveal autonomy
    in models of biological systems. Philosophical Transactions A, 376.
"""

from __future__ import annotations

import numpy as np
from typing import List, Tuple, Optional, Set, FrozenSet, Iterator, Callable
from dataclasses import dataclass, field
from itertools import combinations
import heapq
from enum import Enum
import warnings

# GPU acceleration
try:
    import cupy as cp
    GPU_AVAILABLE = True
except ImportError:
    cp = None
    GPU_AVAILABLE = False


class PartitionMethod(Enum):
    """Available MIP search algorithms."""
    EXACT = "exact"              # Enumerate all partitions
    GREEDY = "greedy"            # Greedy bipartitioning
    SPECTRAL = "spectral"        # Spectral clustering based
    ANNEALING = "annealing"      # Simulated annealing
    GENETIC = "genetic"          # Genetic algorithm


@dataclass
class Partition:
    """
    Represents a bipartition of system elements.

    A partition divides the system into two non-empty, non-overlapping
    subsets that together cover all elements.

    Attributes:
        part1: Indices of elements in first part
        part2: Indices of elements in second part
        phi_value: φ value for this partition (lower is "weaker link")
        cause_info: Cause information lost by partition
        effect_info: Effect information lost by partition

    Example:
        >>> p = Partition(frozenset({0, 1}), frozenset({2, 3}))
        >>> p.is_valid(n=4)
        True
    """
    part1: FrozenSet[int]
    part2: FrozenSet[int]
    phi_value: float = float('inf')
    cause_info: float = 0.0
    effect_info: float = 0.0

    def is_valid(self, n: int) -> bool:
        """Check if partition is valid for n elements."""
        if len(self.part1) == 0 or len(self.part2) == 0:
            return False
        if self.part1 & self.part2:  # Overlap
            return False
        if self.part1 | self.part2 != frozenset(range(n)):
            return False
        return True

    def __lt__(self, other: 'Partition') -> bool:
        """Compare partitions by phi value (for heapq)."""
        return self.phi_value < other.phi_value

    def __hash__(self) -> int:
        return hash((self.part1, self.part2))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Partition):
            return False
        # Partitions are unordered: {A,B} == {B,A}
        return (
            (self.part1 == other.part1 and self.part2 == other.part2) or
            (self.part1 == other.part2 and self.part2 == other.part1)
        )


@dataclass
class MIPResult:
    """
    Result of MIP search.

    Attributes:
        mip: The minimum information partition found
        phi: The integrated information (φ) at the MIP
        all_partitions: All evaluated partitions (if requested)
        search_method: Algorithm used for search
        iterations: Number of iterations/evaluations performed
        converged: Whether search converged (for approximate methods)
    """
    mip: Partition
    phi: float
    all_partitions: Optional[List[Partition]] = None
    search_method: PartitionMethod = PartitionMethod.EXACT
    iterations: int = 0
    converged: bool = True


class MinimumInformationPartition:
    """
    Searches for the Minimum Information Partition (MIP) of a system.

    The MIP identifies how to partition a system such that the least
    integrated information is lost. This is essential for computing
    the system's Φ value in IIT 4.0.

    The class supports multiple search algorithms:
    - Exact: Complete enumeration (feasible for n ≤ 12)
    - Greedy: Fast approximate search
    - Spectral: Uses connectivity structure
    - Annealing: Simulated annealing for large systems
    - Genetic: Evolutionary approach

    Attributes:
        n: Number of system elements
        phi_evaluator: Function to evaluate φ for a partition
        method: Search algorithm to use
        use_gpu: Enable GPU acceleration

    Example:
        >>> def phi_eval(partition):
        ...     return sum(partition.part1)  # Dummy evaluator
        >>> mip = MinimumInformationPartition(n=6, phi_evaluator=phi_eval)
        >>> result = mip.search()
        >>> print(f"MIP phi: {result.phi:.4f}")

    Mathematical Details:
        For a partition π of system S into parts A and B, the integrated
        information is:

        φ(π) = min(φ_cause(π), φ_effect(π))

        where:
        - φ_cause measures information lost about the system's causes
        - φ_effect measures information lost about the system's effects

        The MIP is: MIP(S) = argmin_π φ(π)
        And: Φ(S) = φ(MIP(S))
    """

    def __init__(
        self,
        n: int,
        phi_evaluator: Callable[[Partition], float],
        method: PartitionMethod = PartitionMethod.EXACT,
        use_gpu: bool = True,
        max_exact_n: int = 12
    ):
        """
        Initialize MIP searcher.

        Args:
            n: Number of system elements
            phi_evaluator: Function that computes φ for a partition
            method: Search algorithm (auto-selected if not specified)
            use_gpu: Enable GPU for parallel partition evaluation
            max_exact_n: Maximum n for exact enumeration
        """
        self.n = n
        self.phi_evaluator = phi_evaluator
        self.method = method
        self.use_gpu = use_gpu and GPU_AVAILABLE
        self.max_exact_n = max_exact_n

        # Auto-select method for large systems
        if self.method == PartitionMethod.EXACT and n > max_exact_n:
            warnings.warn(
                f"Exact MIP search infeasible for n={n}, using spectral method"
            )
            self.method = PartitionMethod.SPECTRAL

    def search(self, return_all: bool = False) -> MIPResult:
        """
        Search for the Minimum Information Partition.

        Args:
            return_all: If True, return all evaluated partitions

        Returns:
            MIPResult containing the MIP and associated data
        """
        if self.method == PartitionMethod.EXACT:
            return self._search_exact(return_all)
        elif self.method == PartitionMethod.GREEDY:
            return self._search_greedy()
        elif self.method == PartitionMethod.SPECTRAL:
            return self._search_spectral()
        elif self.method == PartitionMethod.ANNEALING:
            return self._search_annealing()
        elif self.method == PartitionMethod.GENETIC:
            return self._search_genetic()
        else:
            raise ValueError(f"Unknown method: {self.method}")

    def _generate_all_bipartitions(self) -> Iterator[Partition]:
        """
        Generate all valid bipartitions of n elements.

        Uses lexicographic ordering and avoids duplicates by
        always putting the smallest element in part1.

        Yields:
            All unique bipartitions
        """
        elements = list(range(self.n))

        # Generate all subsets of size 1 to n-1 containing element 0
        for size in range(1, self.n):
            # Element 0 is always in part1 to avoid duplicates
            for rest in combinations(elements[1:], size - 1):
                part1 = frozenset([0] + list(rest))
                part2 = frozenset(elements) - part1
                yield Partition(part1, part2)

    def _search_exact(self, return_all: bool = False) -> MIPResult:
        """
        Exact MIP search by enumerating all bipartitions.

        Time complexity: O(2^n * cost(phi_evaluator))

        Args:
            return_all: Return all evaluated partitions

        Returns:
            MIPResult with exact MIP
        """
        best_partition = None
        best_phi = float('inf')
        all_partitions = [] if return_all else None
        iterations = 0

        for partition in self._generate_all_bipartitions():
            phi = self.phi_evaluator(partition)
            partition.phi_value = phi
            iterations += 1

            if return_all:
                all_partitions.append(partition)

            if phi < best_phi:
                best_phi = phi
                best_partition = partition

        return MIPResult(
            mip=best_partition,
            phi=best_phi,
            all_partitions=all_partitions,
            search_method=PartitionMethod.EXACT,
            iterations=iterations,
            converged=True
        )

    def _search_greedy(self) -> MIPResult:
        """
        Greedy MIP search.

        Starts with each element in its own partition, then iteratively
        moves elements to minimize φ.

        Time complexity: O(n² * cost(phi_evaluator))

        Returns:
            MIPResult with approximately optimal MIP
        """
        # Start with random balanced partition
        rng = np.random.default_rng(42)
        elements = list(range(self.n))
        rng.shuffle(elements)
        mid = self.n // 2

        part1 = set(elements[:mid])
        part2 = set(elements[mid:])

        partition = Partition(frozenset(part1), frozenset(part2))
        best_phi = self.phi_evaluator(partition)
        partition.phi_value = best_phi
        iterations = 1

        improved = True
        while improved:
            improved = False

            # Try moving each element to other partition
            for elem in list(part1):
                if len(part1) <= 1:
                    continue

                # Move to part2
                new_part1 = part1 - {elem}
                new_part2 = part2 | {elem}
                candidate = Partition(frozenset(new_part1), frozenset(new_part2))
                phi = self.phi_evaluator(candidate)
                iterations += 1

                if phi < best_phi:
                    best_phi = phi
                    part1 = new_part1
                    part2 = new_part2
                    partition = candidate
                    partition.phi_value = phi
                    improved = True
                    break

            if improved:
                continue

            for elem in list(part2):
                if len(part2) <= 1:
                    continue

                new_part1 = part1 | {elem}
                new_part2 = part2 - {elem}
                candidate = Partition(frozenset(new_part1), frozenset(new_part2))
                phi = self.phi_evaluator(candidate)
                iterations += 1

                if phi < best_phi:
                    best_phi = phi
                    part1 = new_part1
                    part2 = new_part2
                    partition = candidate
                    partition.phi_value = phi
                    improved = True
                    break

        return MIPResult(
            mip=partition,
            phi=best_phi,
            search_method=PartitionMethod.GREEDY,
            iterations=iterations,
            converged=True
        )

    def _search_spectral(self) -> MIPResult:
        """
        Spectral clustering-based MIP search.

        Uses the eigenvector of the Laplacian matrix to find a good
        initial partition, then refines with local search.

        Particularly effective for systems with modular structure.

        Returns:
            MIPResult with spectrally-guided MIP
        """
        # Need connectivity matrix for spectral method
        # Use a default based on element indices (can be overridden)
        adjacency = np.ones((self.n, self.n)) - np.eye(self.n)

        # Compute graph Laplacian
        degree = adjacency.sum(axis=1)
        laplacian = np.diag(degree) - adjacency

        # Get Fiedler vector (second smallest eigenvector)
        eigenvalues, eigenvectors = np.linalg.eigh(laplacian)
        fiedler_vector = eigenvectors[:, 1]

        # Partition by sign of Fiedler vector
        part1 = frozenset(i for i in range(self.n) if fiedler_vector[i] >= 0)
        part2 = frozenset(range(self.n)) - part1

        # Handle edge case where all in one partition
        if len(part1) == 0:
            part1 = frozenset([0])
            part2 = frozenset(range(1, self.n))
        elif len(part2) == 0:
            part1 = frozenset(range(self.n - 1))
            part2 = frozenset([self.n - 1])

        partition = Partition(part1, part2)
        phi = self.phi_evaluator(partition)
        partition.phi_value = phi

        # Refine with greedy local search
        self._refine_partition(partition)

        return MIPResult(
            mip=partition,
            phi=partition.phi_value,
            search_method=PartitionMethod.SPECTRAL,
            iterations=1,  # Spectral is O(n³) for eigendecomposition
            converged=True
        )

    def _search_annealing(
        self,
        initial_temp: float = 100.0,
        cooling_rate: float = 0.995,
        min_temp: float = 0.01,
        max_iterations: int = 10000
    ) -> MIPResult:
        """
        Simulated annealing for MIP search.

        Uses temperature-controlled random moves to escape local minima.
        Particularly useful for large, complex systems.

        Args:
            initial_temp: Starting temperature
            cooling_rate: Multiplicative cooling factor
            min_temp: Stopping temperature
            max_iterations: Maximum iterations

        Returns:
            MIPResult with annealing-optimized MIP
        """
        rng = np.random.default_rng(42)

        # Random initial partition
        elements = list(range(self.n))
        rng.shuffle(elements)
        mid = max(1, self.n // 2)
        part1 = set(elements[:mid])
        part2 = set(elements[mid:])

        current = Partition(frozenset(part1), frozenset(part2))
        current_phi = self.phi_evaluator(current)
        current.phi_value = current_phi

        best = current
        best_phi = current_phi

        temp = initial_temp
        iterations = 0

        while temp > min_temp and iterations < max_iterations:
            iterations += 1

            # Random neighbor: swap one element
            if rng.random() < 0.5 and len(part1) > 1:
                elem = rng.choice(list(part1))
                new_part1 = part1 - {elem}
                new_part2 = part2 | {elem}
            elif len(part2) > 1:
                elem = rng.choice(list(part2))
                new_part1 = part1 | {elem}
                new_part2 = part2 - {elem}
            else:
                temp *= cooling_rate
                continue

            neighbor = Partition(frozenset(new_part1), frozenset(new_part2))
            neighbor_phi = self.phi_evaluator(neighbor)
            neighbor.phi_value = neighbor_phi

            # Accept or reject
            delta = neighbor_phi - current_phi
            if delta < 0 or rng.random() < np.exp(-delta / temp):
                part1 = new_part1
                part2 = new_part2
                current = neighbor
                current_phi = neighbor_phi

                if current_phi < best_phi:
                    best = current
                    best_phi = current_phi

            temp *= cooling_rate

        return MIPResult(
            mip=best,
            phi=best_phi,
            search_method=PartitionMethod.ANNEALING,
            iterations=iterations,
            converged=(temp <= min_temp)
        )

    def _search_genetic(
        self,
        population_size: int = 50,
        generations: int = 100,
        mutation_rate: float = 0.1,
        crossover_rate: float = 0.7
    ) -> MIPResult:
        """
        Genetic algorithm for MIP search.

        Evolves a population of partitions using selection, crossover,
        and mutation operators.

        Args:
            population_size: Number of partitions in population
            generations: Number of generations to evolve
            mutation_rate: Probability of mutation per partition
            crossover_rate: Probability of crossover

        Returns:
            MIPResult with evolved best partition
        """
        rng = np.random.default_rng(42)

        def random_partition() -> Partition:
            """Generate random valid partition."""
            elements = list(range(self.n))
            rng.shuffle(elements)
            split = rng.integers(1, self.n)
            return Partition(
                frozenset(elements[:split]),
                frozenset(elements[split:])
            )

        def mutate(p: Partition) -> Partition:
            """Mutate partition by moving one element."""
            part1 = set(p.part1)
            part2 = set(p.part2)

            if rng.random() < 0.5 and len(part1) > 1:
                elem = rng.choice(list(part1))
                part1.remove(elem)
                part2.add(elem)
            elif len(part2) > 1:
                elem = rng.choice(list(part2))
                part2.remove(elem)
                part1.add(elem)

            return Partition(frozenset(part1), frozenset(part2))

        def crossover(p1: Partition, p2: Partition) -> Partition:
            """Uniform crossover between two partitions."""
            part1 = set()
            for elem in range(self.n):
                if elem in p1.part1 and elem in p2.part1:
                    part1.add(elem)
                elif elem in p1.part2 and elem in p2.part2:
                    pass  # In part2
                else:
                    if rng.random() < 0.5:
                        part1.add(elem)

            if len(part1) == 0:
                part1.add(rng.integers(self.n))
            elif len(part1) == self.n:
                part1.remove(rng.choice(list(part1)))

            part2 = frozenset(range(self.n)) - frozenset(part1)
            return Partition(frozenset(part1), part2)

        # Initialize population
        population = [random_partition() for _ in range(population_size)]
        for p in population:
            p.phi_value = self.phi_evaluator(p)

        best = min(population, key=lambda p: p.phi_value)
        iterations = population_size

        for gen in range(generations):
            # Selection (tournament)
            new_population = []
            for _ in range(population_size):
                tournament = rng.choice(population, size=3, replace=False)
                winner = min(tournament, key=lambda p: p.phi_value)
                new_population.append(winner)

            # Crossover
            offspring = []
            for i in range(0, population_size - 1, 2):
                if rng.random() < crossover_rate:
                    child = crossover(new_population[i], new_population[i + 1])
                    offspring.append(child)
                else:
                    offspring.extend([new_population[i], new_population[i + 1]])

            # Mutation
            for i, p in enumerate(offspring):
                if rng.random() < mutation_rate:
                    offspring[i] = mutate(p)

            # Evaluate offspring
            for p in offspring:
                if p.phi_value == float('inf'):  # Not yet evaluated
                    p.phi_value = self.phi_evaluator(p)
                    iterations += 1

            # Elitism: keep best from previous generation
            offspring.append(best)
            population = sorted(offspring, key=lambda p: p.phi_value)[:population_size]
            best = population[0]

        return MIPResult(
            mip=best,
            phi=best.phi_value,
            search_method=PartitionMethod.GENETIC,
            iterations=iterations,
            converged=True
        )

    def _refine_partition(self, partition: Partition) -> None:
        """
        Refine a partition with local search (modifies in place).

        Tries moving single elements to improve phi.

        Args:
            partition: Partition to refine (modified in place)
        """
        part1 = set(partition.part1)
        part2 = set(partition.part2)
        best_phi = partition.phi_value

        improved = True
        while improved:
            improved = False

            for elem in list(part1):
                if len(part1) <= 1:
                    continue

                new_part1 = part1 - {elem}
                new_part2 = part2 | {elem}
                candidate = Partition(frozenset(new_part1), frozenset(new_part2))
                phi = self.phi_evaluator(candidate)

                if phi < best_phi:
                    best_phi = phi
                    part1 = new_part1
                    part2 = new_part2
                    improved = True
                    break

            if improved:
                continue

            for elem in list(part2):
                if len(part2) <= 1:
                    continue

                new_part1 = part1 | {elem}
                new_part2 = part2 - {elem}
                candidate = Partition(frozenset(new_part1), frozenset(new_part2))
                phi = self.phi_evaluator(candidate)

                if phi < best_phi:
                    best_phi = phi
                    part1 = new_part1
                    part2 = new_part2
                    improved = True
                    break

        # Update partition
        partition.part1 = frozenset(part1)
        partition.part2 = frozenset(part2)
        partition.phi_value = best_phi


class ParallelMIPEvaluator:
    """
    GPU-accelerated parallel evaluation of multiple partitions.

    For large systems where many partitions need evaluation,
    this class batches evaluations onto GPU for parallelism.

    Example:
        >>> evaluator = ParallelMIPEvaluator(tpm, n=8)
        >>> partitions = list(generate_bipartitions(8))[:100]
        >>> phi_values = evaluator.evaluate_batch(partitions)
    """

    def __init__(self, tpm: np.ndarray, n: int, use_gpu: bool = True):
        """
        Initialize parallel evaluator.

        Args:
            tpm: Transition probability matrix
            n: Number of system elements
            use_gpu: Enable GPU acceleration
        """
        self.tpm = tpm
        self.n = n
        self.use_gpu = use_gpu and GPU_AVAILABLE

        if self.use_gpu:
            self.tpm_gpu = cp.asarray(tpm)

    def evaluate_batch(self, partitions: List[Partition]) -> np.ndarray:
        """
        Evaluate phi for a batch of partitions in parallel.

        Args:
            partitions: List of partitions to evaluate

        Returns:
            Array of phi values for each partition
        """
        if not self.use_gpu:
            return np.array([self._evaluate_single(p) for p in partitions])

        # Encode partitions as binary masks for GPU
        num_partitions = len(partitions)
        masks = np.zeros((num_partitions, self.n), dtype=np.float32)

        for i, p in enumerate(partitions):
            for elem in p.part1:
                masks[i, elem] = 1.0

        masks_gpu = cp.asarray(masks)

        # Parallel phi computation on GPU
        # This is a simplified placeholder - actual implementation would
        # compute cause-effect information for each partition
        phi_values_gpu = cp.sum(masks_gpu * (1 - masks_gpu), axis=1)  # Placeholder

        return cp.asnumpy(phi_values_gpu)

    def _evaluate_single(self, partition: Partition) -> float:
        """Evaluate phi for single partition (CPU)."""
        # Placeholder - actual implementation uses cause-effect information
        return len(partition.part1) * len(partition.part2) / (self.n ** 2)

import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional


class CMRPQFMFeatureMap(BaseFeatureMap):
    """Coherent Multi-Head Random Projection Feature Map (CMRP-QFM).

    This feature map prepares an ancilla register in superposition over M=2^m heads and,
    conditioned on the ancilla state, applies distinct sparse random linear encoders and
    fixed entanglers to a shared work register. Angles are strictly linear in the inputs.

    Args:
        n_qubits (int): total number of qubits available (ancilla + work)
        n_heads (int, optional): number of coherent heads (rounded to nearest power-of-two not
            exceeding 2^(n_qubits-1)). Defaults to 4.
        layers (Optional[int], optional): number of data re-uploading layers. If None, set to
            ceil(80 / (2*Q)) where Q is number of work qubits. Defaults to None.
        gamma (float, optional): global scale for RZ encodings. Defaults to np.pi.
        eta (float, optional): global scale for RX encodings. Defaults to np.pi/2.
        fan_in (int, optional): number of nonzero features per (qubit, axis, layer) mapping.
            Controls sparsity of random projections. Defaults to 2.
        seed (int, optional): RNG seed for fixed random structures. Defaults to 13.

    Notes:
        - Uses first m wires as ancilla, remaining as work.
        - Ensures 2*Q*L >= 80 with default layer selection.
        - Entanglement per layer cycles through: ring CZ, distance-2 CZ, random expander.
    """

    def __init__(
        self,
        n_qubits: int,
        n_heads: int = 4,
        layers: Optional[int] = None,
        gamma: float = float(np.pi),
        eta: float = float(np.pi / 2.0),
        fan_in: int = 2,
        seed: int = 13,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_features: int = 80
        self.gamma: float = float(gamma)
        self.eta: float = float(eta)
        self.fan_in: int = int(max(1, fan_in))
        self.seed: int = int(seed)

        # Determine ancilla/work split based on requested heads.
        desired_heads = max(1, int(n_heads))
        m = int(np.ceil(np.log2(desired_heads))) if desired_heads > 1 else 0
        # Ensure at least one work qubit remains
        if m >= self.n_qubits:
            m = max(0, self.n_qubits - 1)
        self.m: int = m
        self.M: int = 1 << self.m  # actual number of heads realized

        # Define wire layout
        self.ancilla_wires: List[int] = list(range(self.m))
        self.work_wires: List[int] = list(range(self.m, self.n_qubits))
        self.Q: int = len(self.work_wires)

        # If no work qubits available, fall back to m=0
        if self.Q == 0:
            self.m = 0
            self.M = 1
            self.ancilla_wires = []
            self.work_wires = list(range(self.n_qubits))
            self.Q = len(self.work_wires)

        # Determine number of layers
        if layers is None:
            # ensure every feature appears in at least one slot across axes
            self.L: int = int(max(1, int(np.ceil(self.n_features / max(1, 2 * self.Q)))))
        else:
            self.L = int(max(1, layers))

        # Precompute sparse random assignments for each head/layer/qubit/axis
        rng = np.random.default_rng(self.seed)
        # Shape: assignments[axis][k][l][q] -> List[(feature_idx, sign)]
        self.assignments_rz: List[List[List[List[List[Tuple[int, int]]]]]] = []
        self.assignments_rx: List[List[List[List[List[Tuple[int, int]]]]]] = []

        for k in range(self.M):
            # Prepare per-head containers
            rz_head: List[List[List[List[Tuple[int, int]]]]] = []
            rx_head: List[List[List[List[Tuple[int, int]]]]] = []

            # Create a shuffled base ordering to guarantee coverage across 2*Q*L slots
            base_order = np.arange(self.n_features)
            rng.shuffle(base_order)
            # We'll iterate cyclically through base_order when assigning base features
            slot_counter = 0

            for l in range(self.L):
                rz_layer: List[List[List[Tuple[int, int]]]] = []
                rx_layer: List[List[List[Tuple[int, int]]]] = []
                for q in range(self.Q):
                    # Base coverage assignment: one feature per slot per axis
                    f_rz = int(base_order[slot_counter % self.n_features]); slot_counter += 1
                    f_rx = int(base_order[slot_counter % self.n_features]); slot_counter += 1
                    s_rz = 1 if rng.random() < 0.5 else -1
                    s_rx = 1 if rng.random() < 0.5 else -1

                    rz_slot: List[Tuple[int, int]] = [(f_rz, s_rz)]
                    rx_slot: List[Tuple[int, int]] = [(f_rx, s_rx)]

                    # Add extra random features up to fan_in (sparse ±1 projections)
                    while len(rz_slot) < self.fan_in:
                        cand = int(rng.integers(0, self.n_features))
                        if all(cand != idx for idx, _ in rz_slot):
                            rz_slot.append((cand, 1 if rng.random() < 0.5 else -1))
                    while len(rx_slot) < self.fan_in:
                        cand = int(rng.integers(0, self.n_features))
                        if all(cand != idx for idx, _ in rx_slot):
                            rx_slot.append((cand, 1 if rng.random() < 0.5 else -1))

                    rz_layer.append([rz_slot])  # keep nesting consistent [q][slot-list]
                    rx_layer.append([rx_slot])
                # Flatten one level: [q] -> list-of-feature-tuples
                rz_head.append([rz_layer[q][0] for q in range(self.Q)])
                rx_head.append([rx_layer[q][0] for q in range(self.Q)])

            self.assignments_rz.append(rz_head)
            self.assignments_rx.append(rx_head)

        # Precompute entangler patterns E_{k,l}
        self.entanglers: List[List[List[Tuple[int, int]]]] = []  # [k][l] -> list of (u,v) indices in work_wires
        for k in range(self.M):
            head_ent: List[List[Tuple[int, int]]] = []
            # Random generator per head for expander graphs
            head_rng = np.random.default_rng(self.seed + 7919 * (k + 1))
            ring_edges = self._ring_edges(self.Q)
            dist2_edges = self._distance_k_edges(self.Q, dist=2)
            expander_edges = self._random_expander_edges(self.Q, edges_target=max(0, self.Q), rng=head_rng)
            patterns = [ring_edges, dist2_edges, expander_edges]
            for l in range(self.L):
                # cycle patterns with head-dependent phase to diversify
                pattern = patterns[(l + k) % len(patterns)]
                head_ent.append(pattern)
            self.entanglers.append(head_ent)

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the CMRP-QFM feature map.

        Args:
            x (np.ndarray): input data shape is (80,). Values are in [0.0, 1.0].
        """
        # Safety: ensure correct length; if not, adjust gracefully
        if x.shape[0] < self.n_features:
            x_in = np.zeros(self.n_features, dtype=float)
            x_in[: x.shape[0]] = x
        else:
            x_in = x[: self.n_features]

        # Prepare ancilla superposition for coherent multi-head selection
        for a in self.ancilla_wires:
            qml.Hadamard(wires=a)

        # Optional base layer on work register to enrich spectrum
        for w in self.work_wires:
            qml.Hadamard(wires=w)

        # Apply controlled head-specific encoders and entanglers
        for k in range(self.M):
            # Determine control bitstring for ancilla wires (little-endian over ancilla_wires order)
            ctrl_bits = self._int_to_bits(k, self.m)

            # Controlled operator constructors (fall back to direct ops if no ancilla)
            if self.m > 0:
                RZc = qml.ctrl(qml.RZ, control=self.ancilla_wires, control_values=ctrl_bits)
                RXc = qml.ctrl(qml.RX, control=self.ancilla_wires, control_values=ctrl_bits)
                CZc = qml.ctrl(qml.CZ, control=self.ancilla_wires, control_values=ctrl_bits)
            else:
                RZc = qml.RZ
                RXc = qml.RX
                CZc = qml.CZ

            for l in range(self.L):
                # Single-qubit linear encoders
                for qi, w in enumerate(self.work_wires):
                    # RZ angle: gamma * sum(sign * x_j)
                    rz_terms = self.assignments_rz[k][l][qi]
                    rx_terms = self.assignments_rx[k][l][qi]
                    phi_z = self.gamma * float(sum(sign * float(x_in[idx]) for idx, sign in rz_terms))
                    phi_x = self.eta * float(sum(sign * float(x_in[idx]) for idx, sign in rx_terms))
                    RZc(phi=phi_z, wires=w)
                    RXc(phi=phi_x, wires=w)

                # Fixed entanglers for this head/layer
                for (u, v) in self.entanglers[k][l]:
                    if u != v and 0 <= u < self.Q and 0 <= v < self.Q:
                        CZc(wires=[self.work_wires[u], self.work_wires[v]])

    # -------------------- helpers --------------------
    @staticmethod
    def _int_to_bits(val: int, width: int) -> List[int]:
        """Little-endian bit list of length `width` for integer `val`."""
        return [int((val >> i) & 1) for i in range(width)] if width > 0 else []

    @staticmethod
    def _ring_edges(Q: int) -> List[Tuple[int, int]]:
        if Q < 2:
            return []
        return [(i, (i + 1) % Q) for i in range(Q)]

    @staticmethod
    def _distance_k_edges(Q: int, dist: int = 2) -> List[Tuple[int, int]]:
        if Q < 2:
            return []
        pairs = set()
        for i in range(Q):
            j = (i + dist) % Q
            if i != j:
                a, b = (i, j) if i < j else (j, i)
                pairs.add((a, b))
        return list(pairs)

    @staticmethod
    def _random_expander_edges(Q: int, edges_target: int, rng: np.random.Generator) -> List[Tuple[int, int]]:
        if Q < 2 or edges_target <= 0:
            return []
        pairs = set()
        attempts = 0
        max_attempts = 20 * edges_target + 100
        while len(pairs) < edges_target and attempts < max_attempts:
            u = int(rng.integers(0, Q))
            v = int(rng.integers(0, Q))
            attempts += 1
            if u == v:
                continue
            a, b = (u, v) if u < v else (v, u)
            pairs.add((a, b))
        return list(pairs)

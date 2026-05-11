import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional


class QSAFFeatureMap(BaseFeatureMap):
    """Quantum Scattering Angle Feature Map (QSAF).

    Multi-resolution, Haar-like linear encodings with dyadic-scale entanglement.
    Angles are linear in inputs and the construction adapts to any number of qubits.

    Args:
        n_qubits (int): number of qubits (all used as data/work qubits)
        layers (Optional[int], optional): number of data re-uploading layers; if None, set to
            ceil(80/(2*Q)). Defaults to None.
        gamma (float, optional): global scale for RZ encodings. Defaults to np.pi.
        eta (float, optional): global scale for RX encodings. Defaults to np.pi/2.
        seed (int, optional): RNG seed for deterministic assignment/coverage. Defaults to 7.
    """

    def __init__(
        self,
        n_qubits: int,
        layers: Optional[int] = None,
        gamma: float = float(np.pi),
        eta: float = float(np.pi / 2.0),
        seed: int = 7,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_features: int = 80
        self.gamma: float = float(gamma)
        self.eta: float = float(eta)
        self.seed: int = int(seed)

        # All qubits are work qubits
        self.work_wires: List[int] = list(range(self.n_qubits))
        self.Q: int = len(self.work_wires)

        # Layers: ensure at least one and 2*Q*L >= 80 when None
        if layers is None:
            self.L: int = int(max(1, int(np.ceil(self.n_features / max(1, 2 * self.Q)))))
        else:
            self.L = int(max(1, layers))

        # Precompute scale schedule s(l) increasing dyadically, capped by feature length
        self.s_max: int = int(np.ceil(np.log2(max(1, self.n_features))))  # sufficient scales
        self.scale_schedule: List[int] = [min(l, self.s_max - 1) for l in range(self.L)]

        # Build Haar-like linear forms per scale (low-pass and high-pass lists)
        self.forms_low: List[List[List[Tuple[int, int]]]] = []  # [s] -> list of [(idx, coeff)]
        self.forms_high: List[List[List[Tuple[int, int]]]] = []
        for s in range(self.s_max):
            low_s, high_s = self._build_scale_forms(s)
            self.forms_low.append(low_s)
            self.forms_high.append(high_s)

        # Greedy assignment of forms to slots to guarantee broad coverage
        self.assignments_rz: List[List[List[Tuple[int, int]]]]
        self.assignments_rx: List[List[List[Tuple[int, int]]]]
        (
            self.assignments_rz,
            self.assignments_rx,
        ) = self._build_assignments()

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the QSAF feature map.

        Args:
            x (np.ndarray): input data shape is (80,), values in [0, 1].
        """
        # Safe copy/clip to expected feature length
        if x.shape[0] < self.n_features:
            x_in = np.zeros(self.n_features, dtype=float)
            x_in[: x.shape[0]] = x
        else:
            x_in = x[: self.n_features]

        # Initial mixing
        for w in self.work_wires:
            qml.Hadamard(wires=w)

        # Layers: linear encodings followed by dyadic entanglers
        for l in range(self.L):
            # Single-qubit linear encoders (RZ low-pass; RX high-pass)
            for qi, w in enumerate(self.work_wires):
                rz_terms = self.assignments_rz[l][qi]
                rx_terms = self.assignments_rx[l][qi]
                phi_z = self.gamma * float(sum(coeff * float(x_in[idx]) for idx, coeff in rz_terms))
                phi_x = self.eta * float(sum(coeff * float(x_in[idx]) for idx, coeff in rx_terms))
                qml.RZ(phi=phi_z, wires=w)
                qml.RX(phi=phi_x, wires=w)

            # Dyadic-scale entanglement pattern at scale s(l)
            s = self.scale_schedule[l]
            edges = self._dyadic_entangler_edges(Q=self.Q, scale=s)
            for (u, v) in edges:
                if 0 <= u < self.Q and 0 <= v < self.Q and u != v:
                    qml.CZ(wires=[self.work_wires[u], self.work_wires[v]])

    # -------------------- construction helpers --------------------
    def _build_scale_forms(
        self, s: int
    ) -> Tuple[List[List[Tuple[int, int]]], List[List[Tuple[int, int]]]]:
        """Build low/high linear forms for scale s using Haar-like sums/differences.

        Returns:
            (low_forms, high_forms), each a list of sparse terms [(idx, coeff)].
        """
        n = self.n_features
        B = 1 << (s + 1)  # block size 2^{s+1}
        low_forms: List[List[Tuple[int, int]]] = []
        high_forms: List[List[Tuple[int, int]]] = []
        for start in range(0, n, B):
            stop = min(start + B, n)
            mid = start + (stop - start) // 2
            # low: sum over entire block
            low_terms: List[Tuple[int, int]] = [(i, 1) for i in range(start, stop)]
            # high: first half (+1) minus second half (-1)
            high_terms: List[Tuple[int, int]] = []
            for i in range(start, mid):
                high_terms.append((i, 1))
            for i in range(mid, stop):
                high_terms.append((i, -1))
            # handle degenerate tiny blocks by ensuring at least one term exists
            if len(high_terms) == 0 and stop > start:
                high_terms = [(start, 1)]
            low_forms.append(low_terms)
            high_forms.append(high_terms)
        return low_forms, high_forms

    def _build_assignments(
        self,
    ) -> Tuple[List[List[List[Tuple[int, int]]]], List[List[List[Tuple[int, int]]]]]:
        """Assign, per layer and qubit, a low form (RZ) and a high form (RX) with broad coverage.

        Returns:
            assignments_rz, assignments_rx with shapes [L][Q][list of (idx, coeff)].
        """
        rng = np.random.default_rng(self.seed)
        assign_rz: List[List[List[Tuple[int, int]]]] = [[[] for _ in range(self.Q)] for _ in range(self.L)]
        assign_rx: List[List[List[Tuple[int, int]]]] = [[[] for _ in range(self.Q)] for _ in range(self.L)]

        covered_low = np.zeros(self.n_features, dtype=bool)
        covered_high = np.zeros(self.n_features, dtype=bool)

        for l in range(self.L):
            s = self.scale_schedule[l]
            low_forms = list(self.forms_low[s])
            high_forms = list(self.forms_high[s])
            # shuffle to diversify selection when coverage scores tie
            rng.shuffle(low_forms)
            rng.shuffle(high_forms)

            # select Q forms greedily by maximizing new coverage
            for qi in range(self.Q):
                # Low-pass (RZ)
                rz_idx = self._pick_form_index(low_forms, covered_low)
                rz_terms = low_forms[rz_idx]
                assign_rz[l][qi] = rz_terms
                for idx, _ in rz_terms:
                    covered_low[idx] = True
                # rotate form to end to allow reuse later if needed
                low_forms.append(low_forms.pop(rz_idx))

                # High-pass (RX)
                rx_idx = self._pick_form_index(high_forms, covered_high)
                rx_terms = high_forms[rx_idx]
                assign_rx[l][qi] = rx_terms
                for idx, _ in rx_terms:
                    covered_high[idx] = True
                high_forms.append(high_forms.pop(rx_idx))

        return assign_rz, assign_rx

    @staticmethod
    def _pick_form_index(forms: List[List[Tuple[int, int]]], covered: np.ndarray) -> int:
        """Choose the index of the form that adds the most uncovered features.
        Falls back to the first form if all scores tie.
        """
        if len(forms) == 0:
            return 0
        best_idx = 0
        best_gain = -1
        for i, terms in enumerate(forms):
            gain = 0
            for (idx, _coeff) in terms:
                if idx < covered.shape[0] and not bool(covered[idx]):
                    gain += 1
            if gain > best_gain:
                best_gain = gain
                best_idx = i
        return best_idx

    @staticmethod
    def _dyadic_entangler_edges(Q: int, scale: int) -> List[Tuple[int, int]]:
        """CZ edges within groups of size 2^scale and between adjacent group representatives."""
        if Q < 2:
            return []
        g = 1 << scale
        edges: List[Tuple[int, int]] = []
        if g <= 1:
            # nearest-neighbor chain at base scale
            for i in range(Q - 1):
                edges.append((i, i + 1))
            return edges

        # Within-group nearest-neighbor chains
        for start in range(0, Q, g):
            end = min(start + g, Q)
            for i in range(start, end - 1):
                edges.append((i, i + 1))

        # Between adjacent group representatives (group starts)
        group_starts = list(range(0, Q, g))
        for i in range(len(group_starts) - 1):
            u = group_starts[i]
            v = group_starts[i + 1]
            if u != v:
                edges.append((u, v))
        return edges

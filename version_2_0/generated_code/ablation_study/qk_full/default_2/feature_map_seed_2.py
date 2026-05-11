import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional


class DERMWalshFeatureMap(BaseFeatureMap):
    """Dyadic-Scale Entangling Re-uploading Map with Walsh Mixing (DERM-Walsh).

    This feature map encodes inputs via linear combinations defined by sparse Walsh-Hadamard
    sign patterns and interleaves dyadic-distance CZ entanglers across layers. It adapts to any
    number of qubits Q and selects the number of layers L so that 2*Q*L >= 80.

    Args:
        n_qubits (int): Number of qubits (all used as data qubits).
        layers (Optional[int], optional): Number of data re-uploading layers. If None, set to
            ceil(80 / (2*Q)). Defaults to None.
        gamma (float, optional): Global scale for RZ encodings. Defaults to np.pi.
        eta (float, optional): Global scale for RX encodings. Defaults to np.pi/2.
        fan_in (int, optional): Number of nonzero features per (qubit, axis, layer) after
            sparsification of Walsh rows. Defaults to 8.
        seed (int, optional): RNG seed for deterministic structure. Defaults to 23.

    Notes:
        - Per layer ℓ, entanglement E_ℓ uses CZ(q, (q + d(ℓ)) mod Q) with dyadic distances
          cycling through {1, 2, 4, ...} < Q.
        - For each layer and qubit, two sparse sign patterns P and Q (for RZ and RX) are built
          from distinct Walsh rows; each slot includes at least one unique feature to guarantee
          full coverage of all 80 dimensions across the circuit.
        - Angles are strictly linear in the inputs.
    """

    def __init__(
        self,
        n_qubits: int,
        layers: Optional[int] = None,
        gamma: float = float(np.pi),
        eta: float = float(np.pi / 2.0),
        fan_in: int = 8,
        seed: int = 23,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_features: int = 80
        self.gamma: float = float(gamma)
        self.eta: float = float(eta)
        self.fan_in: int = int(max(1, fan_in))
        self.seed: int = int(seed)

        # All available wires are used as data/work wires
        self.work_wires: List[int] = list(range(self.n_qubits))
        self.Q: int = len(self.work_wires)

        # Determine number of layers to ensure 2*Q*L >= 80
        if layers is None:
            self.L: int = int(max(1, int(np.ceil(self.n_features / max(1, 2 * self.Q)))))
        else:
            self.L = int(max(1, layers))

        # Small fixed per-layer phase offset to break degeneracies (constant, not data-dependent)
        self._offset_eps: float = 0.03  # rad

        # Precompute dyadic distances and sparse Walsh-based assignments
        self.distances: List[int] = self._dyadic_distances(self.Q)
        self.assignments_rz: List[List[List[Tuple[int, int]]]]
        self.assignments_rx: List[List[List[Tuple[int, int]]]]
        (
            self.assignments_rz,
            self.assignments_rx,
        ) = self._build_sparse_walsh_assignments()

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the DERM-Walsh feature map.

        Args:
            x (np.ndarray): input data shape is (80,), values in [0.0, 1.0].
        """
        # Safe input handling
        if x.shape[0] < self.n_features:
            x_in = np.zeros(self.n_features, dtype=float)
            x_in[: x.shape[0]] = x
        else:
            x_in = x[: self.n_features]

        # Initial Walsh mixing start: put work qubits into superposition
        for w in self.work_wires:
            qml.H(wires=w)

        # Layers of linear encoding and dyadic entanglement
        for l in range(self.L):
            # Single-qubit linear encoders from sparse Walsh patterns
            for qi, w in enumerate(self.work_wires):
                rz_terms = self.assignments_rz[l][qi]
                rx_terms = self.assignments_rx[l][qi]
                phi_z = self.gamma * float(sum(sign * float(x_in[idx]) for idx, sign in rz_terms))
                phi_x = self.eta * float(sum(sign * float(x_in[idx]) for idx, sign in rx_terms))
                qml.RZ(phi=phi_z, wires=w)
                qml.RX(phi=phi_x, wires=w)
                # constant tiny offset (data-independent) to avoid symmetric degeneracies
                if self._offset_eps > 0.0:
                    delta = self._offset_eps * np.sin(0.37 * (l + 1) * (qi + 1))
                    qml.RZ(phi=float(delta), wires=w)

            # Dyadic-scale entanglers for this layer
            if self.Q >= 2 and len(self.distances) > 0:
                d = self.distances[l % len(self.distances)]
                for q in range(self.Q):
                    u = self.work_wires[q]
                    v = self.work_wires[(q + d) % self.Q]
                    if u != v:
                        qml.CZ(wires=[u, v])

    # -------------------- helpers --------------------
    def _build_sparse_walsh_assignments(
        self,
    ) -> Tuple[List[List[List[Tuple[int, int]]]], List[List[List[Tuple[int, int]]]]]:
        """Construct sparse ±1 patterns for RZ and RX from Walsh-Hadamard rows.

        Returns:
            Tuple of nested lists with shapes [L][Q][list of (feature_index, sign)].
        """
        rng = np.random.default_rng(self.seed)
        # Walsh-Hadamard of size >= n_features
        N = 1 << int(np.ceil(np.log2(max(1, self.n_features))))
        H = self._hadamard(N)  # integer ±1
        # Use a shuffled coverage order to guarantee each feature appears at least once
        cover_order = np.arange(self.n_features)
        rng.shuffle(cover_order)

        # Pre-allocate containers
        rz_all: List[List[List[Tuple[int, int]]]] = []  # [L][Q] -> list[(j, sgn)]
        rx_all: List[List[List[Tuple[int, int]]]] = []

        total_slots = max(1, 2 * self.Q * self.L)

        for l in range(self.L):
            rz_layer: List[List[Tuple[int, int]]] = []
            rx_layer: List[List[Tuple[int, int]]] = []
            for qi in range(self.Q):
                # slot indices for coverage
                slot_base = (l * self.Q + qi) * 2
                # Distinct Walsh rows for z/x to reduce correlation
                row_z = (5 * slot_base + 7) % N
                row_x = (11 * (slot_base + 1) + 13) % N
                wz = H[row_z, : self.n_features]
                wx = H[row_x, : self.n_features]

                # Coverage feature for this slot (unique across first 2*Q*L slots)
                base_idx_z = int(cover_order[slot_base % self.n_features])
                base_idx_x = int(cover_order[(slot_base + 1) % self.n_features])

                rz_terms = self._sparsify_from_row(
                    signs=wz,
                    base_idx=base_idx_z,
                    k=self.fan_in,
                    rng=rng,
                )
                rx_terms = self._sparsify_from_row(
                    signs=wx,
                    base_idx=base_idx_x,
                    k=self.fan_in,
                    rng=rng,
                )

                rz_layer.append(rz_terms)
                rx_layer.append(rx_terms)
            rz_all.append(rz_layer)
            rx_all.append(rx_layer)

        return rz_all, rx_all

    @staticmethod
    def _sparsify_from_row(
        signs: np.ndarray, base_idx: int, k: int, rng: np.random.Generator
    ) -> List[Tuple[int, int]]:
        """Build a sparse list of (feature_index, sign) from a Walsh row.

        Ensures `base_idx` is included, then samples remaining indices from positive/negative
        sets to balance signs.
        """
        n = signs.shape[0]
        k = max(1, int(k))
        # Start with the coverage feature, adopt its sign from the row
        terms: List[Tuple[int, int]] = [(int(base_idx), int(np.sign(signs[base_idx]) or 1))]

        # Candidates excluding base index
        pos = [int(i) for i in range(n) if i != base_idx and signs[i] > 0]
        neg = [int(i) for i in range(n) if i != base_idx and signs[i] < 0]

        # Alternate picks from pos/neg for balance
        want = k - 1
        pick_pos = True if rng.random() < 0.5 else False
        while want > 0 and (len(pos) > 0 or len(neg) > 0):
            if pick_pos and len(pos) > 0:
                idx = int(pos.pop(rng.integers(0, len(pos))))
                terms.append((idx, 1))
                want -= 1
            elif (not pick_pos) and len(neg) > 0:
                idx = int(neg.pop(rng.integers(0, len(neg))))
                terms.append((idx, -1))
                want -= 1
            pick_pos = not pick_pos

        return terms

    @staticmethod
    def _dyadic_distances(Q: int) -> List[int]:
        """Return dyadic distances < Q: [1, 2, 4, ...]."""
        dists: List[int] = []
        d = 1
        while d < Q:
            dists.append(d)
            d *= 2
        return dists

    @staticmethod
    def _hadamard(N: int) -> np.ndarray:
        """Construct a Sylvester-type Hadamard matrix of size pow2 >= N and return pow2 x pow2.
        If N is not a power of two, build the next power-of-two size.
        """
        size = 1 << int(np.ceil(np.log2(max(1, N))))
        H = np.array([[1]], dtype=int)
        while H.shape[0] < size:
            H = np.block([[H, H], [H, -H]])
        return H

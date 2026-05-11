import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml


class PH2H_LRCM_FD3P_QFM(BaseFeatureMap):
    """PH2H-LRCM-FD3P-QFM feature map.

    Deterministic, number-of-qubits independent streamed mapping with:
      - Two-pass (Z then X) canonical encoding using sparse PH-signed angles
      - Pairwise-balanced CZ entangler schedule with deterministic permutations
      - Mixer pilot (ancilla-free surrogate): data-driven RX on all wires between passes

    Notes
    - Input x must be 80-dimensional with values in [0, 1].
    - Gates used: Hadamard, RZ, RX, CZ, Permute.

    Args:
        n_qubits (int): number of data qubits
        f (int, optional): sparse fan-in per rotation (support size). Default 4.
        delta (float, optional): mixer strength delta in radians. Default pi/6.
        s_fixed (int, optional): pass-2 PH row/slot shift. Default 37.
        gamma_pair (tuple[float, float], optional): Z-encoding strengths cycle. Default (pi/2, pi/sqrt(2)).
        eta_pair (tuple[float, float], optional): X-encoding strengths cycle. Default (pi/4, 3pi/10).
        depth_repeats (int, optional): repeats of full coverage per pass. Default 1.
    """

    def __init__(
        self,
        n_qubits: int,
        f: int = 4,
        delta: float = float(np.pi / 6.0),
        s_fixed: int = 37,
        gamma_pair: tuple[float, float] = (float(np.pi / 2.0), float(np.pi / np.sqrt(2.0))),
        eta_pair: tuple[float, float] = (float(np.pi / 4.0), float(3.0 * np.pi / 10.0)),
        depth_repeats: int = 1,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.f: int = int(max(1, f))
        self.delta: float = float(delta)
        self.s_fixed: int = int(s_fixed)
        self.gamma_pair: tuple[float, float] = gamma_pair
        self.eta_pair: tuple[float, float] = eta_pair
        self.depth_repeats: int = int(max(1, depth_repeats))

        # constants for PH pool
        self._N_PH: int = 128  # PH pool size before pruning
        self._N_FEAT: int = 80  # PCA-compressed feature dimension

        # Precompute PH matrix rows (128 x 80), with a fixed pre-permutation of columns
        self._PH: np.ndarray = self._build_ph_pool(self._N_PH, self._N_FEAT)

        # Precompute mixer sparse balanced vector w (||w||_1 = f_w)
        self._w: np.ndarray = self._build_balanced_w(self._N_FEAT, target_support=4)
        self._fw: float = float(np.sum(np.abs(self._w))) if np.any(self._w) else 1.0

        # Precompute permutation library for wire reordering (deterministic)
        self._perm_lib = ("identity", "rotate1", "reverse", "shuffle")

    # -------------------- Public API --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.

        The input data is a sample of MNIST image data compressed to 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x, dtype=float).reshape(-1)
        # sanitize/clip to [0, 1]
        if x.size != self._N_FEAT:
            raise ValueError(f"Input x must have shape (80,), got {x.shape}.")
        x = np.clip(x, 0.0, 1.0)

        Q = self.n_qubits
        # Initial Hadamards on data wires
        for w in range(Q):
            qml.Hadamard(wires=w)

        # Compute number of rotation layers to stream all features per pass
        layers_per_pass = int(math.ceil(self._N_FEAT / Q)) * self.depth_repeats

        # Pass 1: Z-encoding (canonical)
        self._apply_streamed_pass(
            x=x,
            axis="Z",
            layers=layers_per_pass,
            ph_shift=0,
            kappa_cycle=self.gamma_pair,
        )

        # Mixer pilot (ancilla-free surrogate): RX(alpha(x)) on all wires
        alpha = self._alpha(x)
        for w in range(Q):
            qml.RX(phi=alpha, wires=w)

        # Pass 2: X-encoding (shifted)
        self._apply_streamed_pass(
            x=x,
            axis="X",
            layers=layers_per_pass,
            ph_shift=self.s_fixed,
            kappa_cycle=self.eta_pair,
        )

    # -------------------- Internal helpers --------------------
    def _apply_streamed_pass(
        self,
        x: np.ndarray,
        axis: str,
        layers: int,
        ph_shift: int,
        kappa_cycle: tuple[float, float],
    ) -> None:
        """Streamed pass of single-qubit encodings with interleaved entanglers and permutations.

        Args:
            x: input feature vector (80,)
            axis: 'Z' or 'X'
            layers: number of rotation layers in this pass
            ph_shift: PH row/slot shift for this pass
            kappa_cycle: tuple of two strengths to cycle per layer
        """
        Q = self.n_qubits
        f = self.f
        sqrt_f = math.sqrt(float(f))

        for ell in range(layers):
            # rotation layer
            for q in range(Q):
                # Canonical slot index and feature index for this slot
                t = ell * Q + q
                feat_idx = (t + ph_shift) % self._N_FEAT
                # choose PH row deterministically
                ph_row = (t + ph_shift) % self._N_PH
                # construct sparse support S_t of size f around feat_idx (deterministic coprime strides)
                support = self._sparse_support(feat_idx, f, self._N_FEAT)
                # PH signs for support indices
                signs = self._PH[ph_row, support]
                # linear encoded value with PH signs
                val = float(np.dot(signs.astype(float), x[support])) / sqrt_f
                # per-layer strength (cycle two values)
                kappa = kappa_cycle[ell % 2]
                angle = kappa * val

                if axis == "Z":
                    qml.RZ(phi=angle, wires=q)
                else:
                    qml.RX(phi=angle, wires=q)

            # entangler pattern after each rotation layer
            self._entangler_layer(layer_index=ell)
            # deterministic permutation to redistribute pairs
            self._apply_permutation(layer_index=ell)

    def _entangler_layer(self, layer_index: int) -> None:
        """Apply a pairwise-balanced CZ layer using cyclic distance patterns.

        Patterns cycle over ring (d=1), distance-2 (d=2), and coprime chord (d=coprime(Q)).
        Within a layer, generate a maximal matching to avoid wire reuse.
        """
        Q = self.n_qubits
        if Q <= 1:
            return
        # choose distance pattern
        pattern = layer_index % 3
        if pattern == 0:
            d = 1
        elif pattern == 1:
            d = 2 % Q
        else:
            d = self._coprime_step(Q)
            if d % Q == 0:
                d = 1
        # start offset shifts to balance coverage
        start_offset = layer_index % Q
        used = set()
        for i in range(Q):
            u = (i + start_offset) % Q
            v = (u + d) % Q
            if u == v or (u in used) or (v in used):
                continue
            qml.CZ(wires=(u, v))
            used.add(u)
            used.add(v)

    def _apply_permutation(self, layer_index: int) -> None:
        """Apply a deterministic permutation from a small library to redistribute connectivity."""
        Q = self.n_qubits
        if Q <= 2:
            return
        scheme = self._perm_lib[layer_index % len(self._perm_lib)]
        if scheme == "identity":
            return
        elif scheme == "rotate1":
            new_order = [(i + 1) % Q for i in range(Q)]
        elif scheme == "reverse":
            new_order = list(reversed(range(Q)))
        else:  # "shuffle"
            new_order = self._perfect_shuffle(Q)
        qml.Permute(permutation=new_order, wires=list(range(Q)))

    # -------------------- Math/structure utilities --------------------
    @staticmethod
    def _hadamard_matrix(n: int) -> np.ndarray:
        """Construct Walsh-Hadamard matrix (n must be power of two). Values are +/-1 (int8)."""
        if n == 1:
            return np.array([[1]], dtype=np.int8)
        if (n & (n - 1)) != 0:
            raise ValueError("Hadamard size must be power of two.")
        H = np.array([[1]], dtype=np.int8)
        k = 1
        while k < n:
            H = np.block([[H, H], [H, -H]]).astype(np.int8)
            k *= 2
        return H

    def _build_ph_pool(self, N: int, M_keep: int) -> np.ndarray:
        """Build PH pool P = D H_N Pi with fixed deterministic choices, then prune to M_keep columns.

        Returns an (N x M_keep) integer matrix with entries in {+1, -1}.
        """
        H = self._hadamard_matrix(N).astype(np.int8)
        # Column permutation Pi on 0..N-1 (deterministic perfect shuffle)
        pi = self._perfect_shuffle(N)
        # Choose the first M_keep permuted columns to represent the 80 features
        keep_cols = pi[:M_keep]
        P = H[:, keep_cols]
        # Diagonal D: alternate signs by row parity (deterministic)
        d = np.ones((N, 1), dtype=np.int8)
        d[1::2, 0] = -1
        P = (d * P).astype(np.int8)
        return P

    @staticmethod
    def _perfect_shuffle(n: int) -> list[int]:
        """Return a deterministic perfect out-shuffle mapping as a permutation list of size n."""
        if n <= 1:
            return list(range(n))
        if n % 2 == 1:
            # odd n: simple modular doubling
            return [(2 * i) % n for i in range(n)]
        # even n: interleave halves
        first = list(range(0, n // 2))
        second = list(range(n // 2, n))
        out = []
        for i in range(n // 2):
            out.append(first[i])
            out.append(second[i])
        return out

    @staticmethod
    def _coprime_step(q: int) -> int:
        """Smallest integer >1 coprime with q; fallback 1 if none."""
        for d in range(2, max(3, q)):
            if math.gcd(d, q) == 1:
                return d
        return 1

    @staticmethod
    def _sparse_support(center: int, f: int, n_feat: int) -> np.ndarray:
        """Deterministic balanced sparse support around a center index using coprime strides."""
        if f <= 1:
            return np.array([center % n_feat], dtype=int)
        # Use a set of co-prime offsets to cover features uniformly
        offsets = [0, 7, 23, 37, 11, 19, 29, 41][:f]
        supp = np.array([(center + o) % n_feat for o in offsets], dtype=int)
        # ensure uniqueness
        return np.unique(supp)[:f]

    @staticmethod
    def _build_balanced_w(n_feat: int, target_support: int = 4) -> np.ndarray:
        """Build a sparse balanced mixer vector w with +/-1 entries and small support."""
        w = np.zeros(n_feat, dtype=float)
        # deterministic spaced indices
        idxs = [(1 + 16 * i) % n_feat for i in range(target_support)]
        signs = [1.0, -1.0, 1.0, -1.0]
        for k, i in enumerate(idxs[:target_support]):
            w[i] = signs[k % len(signs)]
        return w

    def _alpha(self, x: np.ndarray) -> float:
        """Mixer angle alpha(x) = delta * (w^T x) / ||w||_1."""
        if self._fw <= 0:
            return 0.0
        return float(self.delta * float(np.dot(self._w, x)) / self._fw)

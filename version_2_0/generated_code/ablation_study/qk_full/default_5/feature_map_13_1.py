import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import List, Optional, Sequence
import pennylane as qml


class RIUNIGODEParFeatureMap(BaseFeatureMap):
    """RI-UNI-GO-DE-Par feature map (Reduced-L schedules, W ablations, parity gadgets).

    This implementation encodes 80-D PCA inputs via a mixed-α integer-offset schedule together with a
    sparse circulant embedding W, followed by parity gadgets synthesized as PauliRot(ZZZ) on disjoint
    triplets. It is independent of the number of qubits and scales dynamically.

    Default hyperparameters are chosen following the guidance in the idea section to provide strong
    practical performance on n_qubits≈10 and d=80.
    """

    def __init__(
        self,
        n_qubits: int,
        L: int = 20,
        alpha_cycle: Optional[Sequence[int]] = None,
        k: int = 6,
        gamma: int = 5,
        theta_y: float = np.pi,
        theta_z: float = 2 * np.pi,
        theta_par: float = 0.7 * np.pi,
        rho: int = 1,
        banks: int = 2,
        use_twirls: bool = True,
        m_triplets: Optional[int] = None,
    ) -> None:
        """Initialize the RI-UNI-GO-DE-Par feature map.

        Args:
            n_qubits (int): number of qubits.
            L (int, optional): number of encoding layers (reduced-L schedule). Defaults to 20.
            alpha_cycle (Sequence[int] or None, optional): cycle of integer α values coprime with d.
                Defaults to [1, 3, 7] filtered to be coprime with d.
            k (int, optional): sparsity of base vector v for circulant W (non-zeros). Defaults to 6.
            gamma (int, optional): shift step for circulant columns, gcd(gamma, d)=1 preferred. Defaults to 5.
            theta_y (float, optional): scaling for Y-encoding angles. Defaults to π.
            theta_z (float, optional): scaling for Z-encoding angles. Defaults to 2π.
            theta_par (float, optional): scaling for parity gadget angles. Defaults to 0.7π.
            rho (int, optional): anchor rotation step for triplets across layers. Defaults to 1.
            banks (int, optional): number of Z-encoding banks per layer. Defaults to 2.
            use_twirls (bool, optional): whether to apply layer-wise H twirls. Defaults to True.
            m_triplets (int or None, optional): number of disjoint parity triplets per layer. If None,
                uses n_qubits // 3. Defaults to None.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # constants
        self.d: int = 80  # PCA dimensionality

        # hyperparameters
        self.n_qubits: int = n_qubits
        self.L: int = int(L)
        self.theta_y: float = float(theta_y)
        self.theta_z: float = float(theta_z)
        self.theta_par: float = float(theta_par)
        self.rho: int = int(max(1, rho))
        self.banks: int = int(max(1, banks))
        self.use_twirls: bool = bool(use_twirls)
        self.k: int = int(max(1, k))
        self.gamma: int = int(gamma)
        self.m_triplets: int = (n_qubits // 3) if m_triplets is None else int(max(0, min(m_triplets, n_qubits // 3)))

        # schedule parameters
        self.alpha_cycle: List[int] = self._make_alpha_cycle(alpha_cycle)
        self.R: int = len(self.alpha_cycle)

        # index stride and base δ^0 (balanced, with r ones)
        self.t: int = self.d // self.n_qubits
        self.r: int = self.d - self.n_qubits * self.t
        self.delta0: np.ndarray = np.zeros(self.n_qubits, dtype=int)
        if self.r > 0:
            self.delta0[: self.r] = 1

        # β bank offsets using low-discrepancy-like spacing
        # Deterministic spread across d to reduce collisions for small L
        self.beta_banks: List[int] = [((s + 1) * self.d) // (self.banks + 1) for s in range(self.banks)]
        self.beta_par: int = self.d // 7  # separate offset for parity gadgets

        # validate gamma and ensure coprime fallback
        if np.gcd(self.gamma, self.d) != 1:
            # choose the smallest coprime >=1
            for g in range(1, self.d):
                if np.gcd(g, self.d) == 1:
                    self.gamma = g
                    break

        # construct base vector v for circulant embedding W (sparse, L1-normalized)
        self.v_pos, self.v_sign = self._make_base_v(self.d, self.k)

    # ---------------------------- helpers ----------------------------
    def _make_alpha_cycle(self, alpha_cycle: Optional[Sequence[int]]) -> List[int]:
        # default mixed-α schedule {1,3,7} filtered to be coprime with d
        if alpha_cycle is None or len(alpha_cycle) == 0:
            alpha_cycle = [1, 3, 7]
        alphas = [int(abs(a)) for a in alpha_cycle if a is not None]
        alphas = [a if a > 0 else 1 for a in alphas]
        alphas = [a for a in alphas if np.gcd(a, self.d) == 1]
        if len(alphas) == 0:
            alphas = [1]
        return alphas

    def _make_base_v(self, d: int, k: int) -> (np.ndarray, np.ndarray):
        # spread k positions uniformly, alternating signs to reduce autocorrelation
        # positions are deterministic and cover [0, d)
        pos = np.array(np.floor(np.linspace(0, d - 1, k, endpoint=True)), dtype=int)
        pos = np.unique(pos)  # uniqueness (in case of k>d edge cases; here k<=d always)
        # ensure exactly k entries (if uniqueness shrank it, pad deterministically)
        while len(pos) < k:
            candidate = (pos[-1] + (d // k + 1)) % d
            if candidate in pos:
                candidate = (candidate + 1) % d
            pos = np.append(pos, candidate)
        pos = pos[:k]
        sign = np.array([1 if (j % 2 == 0) else -1 for j in range(k)], dtype=int)
        return pos, sign

    def _circ_y_embed(self, x: np.ndarray) -> np.ndarray:
        # compute per-qubit linear embedding via circulant W columns
        y = np.zeros(self.n_qubits, dtype=float)
        for q in range(self.n_qubits):
            shift = (q * self.gamma) % self.d
            acc = 0.0
            for p, sgn in zip(self.v_pos, self.v_sign):
                idx = (p + shift) % self.d
                acc += sgn * (x[idx] - 0.5)  # center to [−0.5, 0.5]
            y[q] = acc / float(self.k)
        return y

    # ---------------------------- circuit ----------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # validate and prepare input
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.shape[0] != self.d:
            raise ValueError(f"Expected input dimension {self.d}, got {x.shape[0]}")

        # precompute circulant Y-embeddings
        y_lin = self._circ_y_embed(x)  # linear combination in roughly [−1,1]

        # layer loop
        for l in range(self.L):
            alpha_l = self.alpha_cycle[l % self.R]
            # compute bank offsets for this layer
            o_layer = [int((alpha_l * l + b) % self.d) for b in self.beta_banks]
            o_par = int((alpha_l * l + self.beta_par) % self.d)

            # optional H twirls to toggle axes
            if self.use_twirls and (l % 2 == 0):
                for q in range(self.n_qubits):
                    qml.Hadamard(wires=q)

            # single-qubit encodings
            for q in range(self.n_qubits):
                # Y-axis embedding from circulant W
                phi_y = self.theta_y * y_lin[q]
                qml.RY(phi=self.theta_y * y_lin[q], wires=q)

                # Z banks using integer-offset schedule
                delta_l_q = self.delta0[(q + l) % self.n_qubits]
                base = q * self.t + delta_l_q
                for o in o_layer:
                    idx = (base + o) % self.d
                    val = x[idx] - 0.5
                    qml.RZ(phi=self.theta_z * val, wires=q)

            # parity gadgets on disjoint adjacent triplets with rotating anchors
            if self.m_triplets > 0 and self.n_qubits >= 3:
                anchor = (l * self.rho) % self.n_qubits
                for j in range(self.m_triplets):
                    a = (anchor + 3 * j) % self.n_qubits
                    b = (a + 1) % self.n_qubits
                    c = (a + 2) % self.n_qubits

                    # parity angle from scheduled indices (linear in x)
                    idx_a = ((a * self.t + self.delta0[(a + l) % self.n_qubits]) + o_par) % self.d
                    idx_b = ((b * self.t + self.delta0[(b + l) % self.n_qubits]) + o_par) % self.d
                    idx_c = ((c * self.t + self.delta0[(c + l) % self.n_qubits]) + o_par) % self.d
                    angle = self.theta_par * ((x[idx_a] - 0.5) + (x[idx_b] - 0.5) + (x[idx_c] - 0.5)) / 3.0

                    qml.PauliRot(theta=angle, pauli_word="ZZZ", wires=[a, b, c])

            # optional post-twirl to limit accumulation; keep same to allow local cancellations
            if self.use_twirls and (l % 2 == 0):
                for q in range(self.n_qubits):
                    qml.Hadamard(wires=q)

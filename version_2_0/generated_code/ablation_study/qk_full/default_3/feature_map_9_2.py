import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import Optional, Dict, List, Tuple
import pennylane as qml


class SYK_HPMTv9R2FeatureMap(BaseFeatureMap):
    """sY‑K‑HPMT‑v9R2: Robust HIS with Bijective Index Mixing, Per‑Feature Linear
    Scaling, κY Control and Geometric Y Diagnostics.

    - Linear, non-trainable angle embedding with compute–uncompute sandwich and
      data-independent mixers/entanglers.
    - Bijective index mixer based on LCG with power-of-two modulus and bit-rotate.
    - Optional preprocessing (fit once on training set): per-feature standardization
      and global linear rescale by 99th percentile.
    - Supports any number of qubits (n_qubits >= 1). Designed for Q=10 by default.

    Circuit per block b:
      A_{b,q}(κ s_b x_{σ_b(q)}) -> RZ(κ s_b x_{τ_b(q)}) -> U_M^{(b)} ->
      RZ(κ s_b x_{τ2_b(q)}) -> U_M^{(b)†} -> Y-gadget (optional) ->
      H^⊗Q -> E_b (CZ ring) -> H^⊗Q
    """

    def __init__(
        self,
        n_qubits: int,
        blocks: Optional[int] = None,
        kappa: float = float(np.pi / 2.0),
        kappa_y: Optional[float] = None,
        y_gadget: str = "hybrid",  # {"hybrid", "leader", "distributed", "none"}
        y_period: int = 1,
        schedule_params: Optional[Dict[str, int]] = None,
    ) -> None:
        """Initialize the sY‑K‑HPMT‑v9R2 feature map.

        Args:
            n_qubits: number of qubits Q.
            blocks: number of encoding blocks B; default ceil(80/(3Q)).
            kappa: global embedding strength for upload and parity RZ.
            kappa_y: Y-gadget amplitude; default kappa/4.
            y_gadget: Y injection strategy: 'hybrid' (single CZ), 'leader' (tree),
                      'distributed' (local Y), or 'none'.
            y_period: apply Y gadget every y_period blocks (default 1 = every block).
            schedule_params: optional overrides for LCG/permutation (keys: a1,a2,a3,c,
                              d1_0,d2_0,dY_0, M, r_bits, r0, u).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # Core hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.blocks: int = int(math.ceil(80.0 / (3.0 * max(1, n_qubits)))) if blocks is None else int(blocks)
        self.kappa: float = float(kappa)
        self.kappa_y: float = float(kappa / 4.0) if kappa_y is None else float(kappa_y)
        self.y_gadget: str = str(y_gadget).lower()
        self.y_period: int = max(1, int(y_period))

        # Dataset dimensionality (PCA-compressed MNIST features)
        self._D: int = 80

        # Power-of-two modulus m and its bit length n
        self._m, self._n_bits = self._calc_m_n(max(self._D, self.n_qubits))

        # Schedule parameters with robust defaults
        sp = {} if schedule_params is None else dict(schedule_params)
        self._a1: int = int(sp.get("a1", 5))      # a ≡ 1 (mod 4) for full period
        self._a2: int = int(sp.get("a2", 13))
        self._a3: int = int(sp.get("a3", 17))
        self._c: int = int(sp.get("c", 1))        # odd
        self._d1_0: int = int(sp.get("d1_0", 13))
        self._d2_0: int = int(sp.get("d2_0", 29))
        self._dY_0: int = int(sp.get("dY_0", 41))
        self._Mmul: int = int(sp.get("M", 3))     # multiplicative mixer (odd, coprime with 2^n)
        self._r_bits: int = int(sp.get("r_bits", max(1, self._n_bits // 2)))  # rotation amount
        self._r0: int = int(sp.get("r0", 7))       # odd stride for sigma
        self._u: int = int(sp.get("u", 11))        # odd block offset stride

        # s_b tone cycle
        phi = (1.0 + math.sqrt(5.0)) / 2.0
        self._s_cycle: Tuple[float, ...] = (
            1.0,
            1.0 / math.sqrt(2.0),
            0.5,
            1.0 / phi,
        )

        # Mixer family alternation per block: even->brickwork, odd->butterfly-lite
        self._alternate_mixers: bool = True

        # Optional preprocessing (fit once via fit_preprocessor). Defaults assume inputs in [0,1].
        self._use_pre: bool = False
        self._mu: Optional[np.ndarray] = None
        self._sigma: Optional[np.ndarray] = None
        self._S: float = 1.0
        self._pca_mat: Optional[np.ndarray] = None  # shape (D, D_pca) or (D, D), applied as x @ pca_mat

    # --------------------- Preprocessing (optional, offline fit) ---------------------
    def fit_preprocessor(
        self,
        X: np.ndarray,
        use_pca: bool = False,
        pca_matrix: Optional[np.ndarray] = None,
    ) -> None:
        """Fit linear preprocessing on training set and freeze it (optional).

        Pipeline: per-feature standardization -> optional PCA (no whitening) ->
        global linear rescale by 99th percentile of absolute values.

        Args:
            X: training data, shape (N, 80).
            use_pca: whether to apply a fixed PCA projection thereafter.
            pca_matrix: optional projection matrix of shape (80, K). If None and
                        use_pca=True, PCA is not applied.
        """
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != self._D:
            raise ValueError(f"X must have shape (N, {self._D})")
        mu = X.mean(axis=0)
        sigma = X.std(axis=0, ddof=1)
        sigma[sigma < 1e-8] = 1.0
        Xz = (X - mu) / sigma
        if use_pca and pca_matrix is not None:
            P = np.asarray(pca_matrix)
            if P.shape[0] != self._D:
                raise ValueError("pca_matrix must have shape (80, K)")
            Xz = Xz @ P
            self._pca_mat = P
        else:
            self._pca_mat = None
        S = float(np.percentile(np.abs(Xz), 99))
        if not np.isfinite(S) or S < 1.0:
            S = 1.0
        self._mu = mu
        self._sigma = sigma
        self._S = S
        self._use_pre = True

    def _preprocess(self, x: np.ndarray) -> np.ndarray:
        if not self._use_pre:
            return x
        z = (x - self._mu) / self._sigma  # type: ignore[operator]
        if self._pca_mat is not None:
            z = z @ self._pca_mat
        z = z / self._S
        return z

    # --------------------- Schedule utilities ---------------------
    @staticmethod
    def _calc_m_n(target: int) -> Tuple[int, int]:
        n_bits = int(math.ceil(math.log2(max(1, target))))
        m = 1 << n_bits
        return m, n_bits

    def _rol_bits(self, val: int) -> int:
        # Rotate left over n_bits modulo m
        r = self._r_bits % self._n_bits
        mask = self._m - 1
        return ((val << r) & mask) | (val >> (self._n_bits - r))

    def _perm(self, d: int) -> int:
        # perm(d) = rol((M * d) mod m, r)
        return self._rol_bits((self._Mmul * d) % self._m)

    def _sigma_idx(self, b: int, q: int) -> int:
        base = (self._u * b + self._r0 * q) % self._m
        return self._perm(base)

    def _lcg_next(self, d: int, a: int) -> int:
        return (a * d + self._c) % self._m

    def _tau_indices(self, b: int, q: int, d1_b: int, d2_b: int) -> Tuple[int, int]:
        s = self._sigma_idx(b=b, q=q)
        return (s + self._perm(d1_b)) % self._m, (s + self._perm(d2_b)) % self._m

    def _tauY_index(self, b: int, q: int, dY_b: int) -> int:
        s = self._sigma_idx(b=b, q=q)
        return (s + self._perm(dY_b)) % self._m

    def _to_feat(self, idx: int) -> int:
        # Map index in [0, m) to feature index in [0, D)
        return int(idx % self._D)

    # --------------------- Circuit building helpers ---------------------
    def _apply_h_layer(self) -> None:
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)

    def _edges_brickwork(self) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        for i in range(0, self.n_qubits - 1, 2):
            edges.append((i, i + 1))
        for i in range(1, self.n_qubits - 1, 2):
            edges.append((i, i + 1))
        return edges

    def _edges_butterfly_lite(self) -> List[Tuple[int, int]]:
        if self.n_qubits <= 1:
            return []
        edges: List[Tuple[int, int]] = []
        # stride-1 chain
        for i in range(self.n_qubits - 1):
            edges.append((i, i + 1))
        # stride-2 pairs without duplicates
        for i in range(self.n_qubits):
            j = (i + 2) % self.n_qubits
            if i < j:
                edges.append((i, j))
        return edges

    def _apply_um(self, b: int, forward: bool = True) -> None:
        if self.n_qubits <= 1:
            return
        use_brick = (b % 2 == 0) if self._alternate_mixers else True
        edges = self._edges_brickwork() if use_brick else self._edges_butterfly_lite()
        ops = edges if forward else list(reversed(edges))
        for (ctl, tgt) in ops:
            qml.CNOT(wires=[ctl, tgt])

    def _apply_diffuser_Eb(self) -> None:
        if self.n_qubits <= 1:
            return
        for i in range(self.n_qubits):
            j = (i + 1) % self.n_qubits
            qml.CZ(wires=[i, j])

    def _apply_y_gadget(self, b: int, s_b: float, x_proc: np.ndarray, dY_b: int) -> None:
        if self.y_gadget == "none":
            return
        if (b % self.y_period) != 0:
            return
        ky = self.kappa_y * s_b
        if ky == 0.0:
            return

        if self.y_gadget == "distributed":
            # Local Y rotations (no 2q gates): RX(-pi/2) -> RZ(ky * x[idx]) -> RX(pi/2)
            for q in range(self.n_qubits):
                j = self._to_feat(self._tauY_index(b=b, q=q, dY_b=dY_b))
                theta = ky * float(x_proc[j])
                qml.RX(phi=-np.pi / 2.0, wires=q)
                qml.RZ(phi=theta, wires=q)
                qml.RX(phi=+np.pi / 2.0, wires=q)
            return

        if self.y_gadget == "hybrid":
            if self.n_qubits <= 1:
                return
            i = b % self.n_qubits
            j = (b + 3) % self.n_qubits
            j_feat = self._to_feat(self._tauY_index(b=b, q=i, dY_b=dY_b))
            theta = ky * float(x_proc[j_feat])
            qml.RX(phi=-np.pi / 2.0, wires=i)
            qml.RX(phi=-np.pi / 2.0, wires=j)
            qml.CZ(wires=[i, j])
            qml.RZ(phi=theta, wires=i)
            qml.RX(phi=+np.pi / 2.0, wires=j)
            qml.RX(phi=+np.pi / 2.0, wires=i)
            return

        if self.y_gadget == "leader":
            # Parity to leader l, apply RZ, then uncompute; surround by Y-basis rotation
            if self.n_qubits <= 1:
                return
            l = b % self.n_qubits
            for q in range(self.n_qubits):
                qml.RX(phi=-np.pi / 2.0, wires=q)
            # compute parity onto leader
            for q in range(self.n_qubits):
                if q == l:
                    continue
                qml.CNOT(wires=[q, l])
            j_feat = self._to_feat(self._tauY_index(b=b, q=l, dY_b=dY_b))
            theta = ky * float(x_proc[j_feat])
            qml.RZ(phi=theta, wires=l)
            # uncompute
            for q in reversed(range(self.n_qubits)):
                if q == l:
                    continue
                qml.CNOT(wires=[q, l])
            for q in range(self.n_qubits):
                qml.RX(phi=+np.pi / 2.0, wires=q)
            return

    # --------------------- Core feature map ---------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit of the feature map for a single sample.

        Args:
            x (np.ndarray): input data of shape (80,).
        """
        x = np.asarray(x, dtype=float)
        if x.ndim != 1 or x.shape[0] != self._D:
            raise ValueError(f"x must be a 1D array of shape ({self._D},)")

        # Optional preprocessing (if previously fit)
        x_proc = self._preprocess(x)

        # Init LCG states for this circuit run
        d1_b = self._d1_0
        d2_b = self._d2_0
        dY_b = self._dY_0

        for b in range(self.blocks):
            s_b = float(self._s_cycle[b % len(self._s_cycle)])

            # Upload A_{b,q} and first RZ layer
            for q in range(self.n_qubits):
                j_sigma = self._to_feat(self._sigma_idx(b=b, q=q))
                theta_sigma = self.kappa * s_b * float(x_proc[j_sigma])
                # Checkerboard RX/RY
                if (b + q) % 2 == 0:
                    qml.RX(phi=theta_sigma, wires=q)
                else:
                    qml.RY(phi=theta_sigma, wires=q)

            for q in range(self.n_qubits):
                j_tau, _ = self._tau_indices(b=b, q=q, d1_b=d1_b, d2_b=d2_b)
                j_tau = self._to_feat(j_tau)
                theta_tau = self.kappa * s_b * float(x_proc[j_tau])
                qml.RZ(phi=theta_tau, wires=q)

            # U_M forward
            self._apply_um(b=b, forward=True)

            # Second RZ layer
            for q in range(self.n_qubits):
                _, j_tau2 = self._tau_indices(b=b, q=q, d1_b=d1_b, d2_b=d2_b)
                j_tau2 = self._to_feat(j_tau2)
                theta_tau2 = self.kappa * s_b * float(x_proc[j_tau2])
                qml.RZ(phi=theta_tau2, wires=q)

            # U_M dagger
            self._apply_um(b=b, forward=False)

            # Optional Y gadget (controlled by y_period)
            self._apply_y_gadget(b=b, s_b=s_b, x_proc=x_proc, dY_b=dY_b)

            # Diffuser: H^⊗Q -> CZ ring -> H^⊗Q
            self._apply_h_layer()
            self._apply_diffuser_Eb()
            self._apply_h_layer()

            # Advance LCG states for next block
            d1_b = self._lcg_next(d=d1_b, a=self._a1)
            d2_b = self._lcg_next(d=d2_b, a=self._a2)
            dY_b = self._lcg_next(d=dY_b, a=self._a3)

import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml


class LinCohPentaEcho3AxisXYZQCalFeatureMap(BaseFeatureMap):
    """LinCoh-PentaEcho-3Axis-XYZ-QCal feature map.

    Design principles:
    - Linear 3-axis single-qubit encoding per layer
    - Two-qubit penta-echo with conjugated ZZ segments (ZZ, XX, YY, ZX, XZ)
    - Sparse triad rotations (ZZZ/XXX/YYY) for controlled nonlinearity
    - Dynamic in n_qubits; defaults tuned for n=10 noiseless simulator
    """

    def __init__(
        self,
        n_qubits: int,
        layers: int = 4,
        s_pair: float = 0.04,
        s_triad: float = 0.22,
        triad_density: float = 0.1,
        axis_scales: tuple | None = None,
        seed: int | None = 7,
    ) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): number of qubits
            layers (int, optional): number of encoding layers (circuit depth). Defaults to 4.
            s_pair (float, optional): pair-encoding strength; calibrated for epsilon_pair_q95≈0.01. Defaults to 0.04.
            s_triad (float, optional): triad-encoding strength; calibrated for eta_q95≈0.25. Defaults to 0.22.
            triad_density (float, optional): fraction of triads per layer (0..1). Defaults to 0.1.
            axis_scales (tuple|None, optional): per-axis scales for RX/RY/RZ. Defaults to (pi/3, pi/3, pi/3).
            seed (int|None, optional): RNG seed for deterministic composite vectors. Defaults to 7.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.layers: int = int(layers)
        self.s_pair: float = float(s_pair)
        self.s_triad: float = float(s_triad)
        self.triad_density: float = float(triad_density)
        if axis_scales is None:
            axis_scales = (np.pi / 3.0, np.pi / 3.0, np.pi / 3.0)
        self.axis_scales: tuple = tuple(float(v) for v in axis_scales)
        self.seed: int | None = int(seed) if seed is not None else None

        # internal state (initialized lazily on first call when input dim D is known)
        self._weights_initialized: bool = False
        self._D: int | None = None
        self._rng: np.random.Generator | None = None
        # Per-layer weights
        self._W_axes: list[np.ndarray] | None = None  # list of (n,3,D)
        self._B: list[np.ndarray] | None = None  # list of (n,D)
        self._C: list[np.ndarray] | None = None  # list of (n,D)

    # ----------------------- helpers -----------------------
    def _lazy_init_weights(self, D: int) -> None:
        if self._weights_initialized:
            return
        self._D = D
        self._rng = np.random.default_rng(self.seed)

        def _norm_rows(mat: np.ndarray) -> np.ndarray:
            eps = 1e-12
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms = np.where(norms < eps, eps, norms)
            return mat / norms

        self._W_axes = []
        self._B = []
        self._C = []
        for _ in range(self.layers):
            # 3-axis weights per qubit
            W = self._rng.normal(loc=0.0, scale=1.0, size=(self.n_qubits, 3, D))
            W = W.reshape(self.n_qubits * 3, D)
            W = _norm_rows(W)
            W = W.reshape(self.n_qubits, 3, D)
            self._W_axes.append(W)
            # pair and triad linear forms
            B = self._rng.normal(loc=0.0, scale=1.0, size=(self.n_qubits, D))
            C = self._rng.normal(loc=0.0, scale=1.0, size=(self.n_qubits, D))
            B = _norm_rows(B)
            C = _norm_rows(C)
            self._B.append(B)
            self._C.append(C)

        self._weights_initialized = True

    @staticmethod
    def _ring_pairs(n: int) -> list[tuple[int, int]]:
        # nearest-neighbor ring pairs (n edges)
        return [(i, (i + 1) % n) for i in range(n)] if n >= 2 else []

    @staticmethod
    def _even_odd_cz_layer(layer_index: int, n: int) -> None:
        # entangling pattern alternating even/odd edges
        if n < 2:
            return
        shift = layer_index % 2
        for a in range(shift, n - 1, 2):
            qml.CZ(wires=[a, a + 1])
        # for odd n, also couple last to first on matching parity
        if n % 2 == 1 and shift == 1:
            qml.CZ(wires=[n - 1, 0])

    def _conjugated_ising_zz(self, pauli: str, i: int, j: int, angle: float) -> None:
        # Apply ZZ under conjugation to get XX, YY, ZX, XZ variants
        def _pre() -> None:
            if pauli == "ZZ":
                return
            if pauli == "XX":
                qml.Hadamard(wires=i)
                qml.Hadamard(wires=j)
            elif pauli == "YY":
                qml.adjoint(qml.S)(wires=i)
                qml.adjoint(qml.S)(wires=j)
                qml.Hadamard(wires=i)
                qml.Hadamard(wires=j)
            elif pauli == "ZX":
                qml.Hadamard(wires=j)
            elif pauli == "XZ":
                qml.Hadamard(wires=i)

        _pre()
        qml.IsingZZ(phi=angle, wires=[i, j])
        qml.adjoint(_pre)()

    # --------------------- main circuit --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample compressed to 80D by PCA and scaled to [0,1].

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        n = self.n_qubits
        # center to [-1,1] to match linear-form assumptions
        x = np.asarray(x, dtype=float).reshape(-1)
        x_lin = 2.0 * x - 1.0

        # lazy weight init
        self._lazy_init_weights(D=x_lin.size)
        assert self._W_axes is not None and self._B is not None and self._C is not None

        # H^{\otimes n}
        for w in range(n):
            qml.Hadamard(wires=w)

        # layers
        for l in range(self.layers):
            # M_pre: sparse entangling CZ layer (alternating pattern)
            self._even_odd_cz_layer(layer_index=l, n=n)

            # U_{3-axis}: RX, RY, RZ with linear forms per axis
            W = self._W_axes[l]
            sx, sy, sz = self.axis_scales
            # projections per axis
            proj_x = W[:, 0, :] @ x_lin
            proj_y = W[:, 1, :] @ x_lin
            proj_z = W[:, 2, :] @ x_lin
            for q in range(n):
                if sx != 0.0:
                    qml.RX(phi=sx * proj_x[q], wires=q)
                if sy != 0.0:
                    qml.RY(phi=sy * proj_y[q], wires=q)
                if sz != 0.0:
                    qml.RZ(phi=sz * proj_z[q], wires=q)

            # E^{(2-penta)}: penta-echo per ring pair with conjugations
            pairs = self._ring_pairs(n)
            if n >= 2:
                bproj = self._B[l] @ x_lin
                for (i, j) in pairs:
                    # parity toggling
                    sign = 1.0 if ((i + j + l) % 2 == 0) else -1.0
                    gamma = self.s_pair * (bproj[i] + sign * bproj[j]) / np.sqrt(2.0)
                    eps = gamma / 5.0
                    # 5 conjugated ZZ segments: ZZ, XX, YY, ZX, XZ
                    self._conjugated_ising_zz(pauli="ZZ", i=i, j=j, angle=eps)
                    self._conjugated_ising_zz(pauli="XX", i=i, j=j, angle=eps)
                    self._conjugated_ising_zz(pauli="YY", i=i, j=j, angle=eps)
                    self._conjugated_ising_zz(pauli="ZX", i=i, j=j, angle=eps)
                    self._conjugated_ising_zz(pauli="XZ", i=i, j=j, angle=eps)

            # E^{(3)}: sparse triads (basis alternates across layers)
            if n >= 3 and self.triad_density > 0.0:
                triad_count = max(1, int(round(self.triad_density * n)))
                step = max(1, n // triad_count)
                starts = [(k * step) % n for k in range(triad_count)]
                cproj = self._C[l] @ x_lin
                # choose basis for triads per layer
                basis_cycle = ["ZZZ", "XXX", "YYY"]
                pauli_word = basis_cycle[l % len(basis_cycle)]
                for s in starts:
                    i, j, k = s % n, (s + 1) % n, (s + 2) % n
                    eta = self.s_triad * (cproj[i] + cproj[j] + cproj[k]) / np.sqrt(3.0)
                    qml.PauliRot(theta=eta, pauli_word=pauli_word, wires=[i, j, k])

            # M_post: light single-qubit Clifford mixing (deterministic pattern)
            for q in range(n):
                r = (q + 2 * l) % 3
                if r == 0:
                    qml.Hadamard(wires=q)
                elif r == 1:
                    qml.S(wires=q)
                # r==2: identity (no-op)

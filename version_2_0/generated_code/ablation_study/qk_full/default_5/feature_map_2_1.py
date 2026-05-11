import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, Sequence, List, Dict


class MuSCATCEppCanonical(BaseFeatureMap):
    """MuSCAT-CE++ (canonical) feature map.

    Strict linear canonical embedding Theta = C x with deterministic per-row safety scaling,
    heterogeneous twirls, and asymmetric echo using fixed XY-plane axes.

    Args:
        n_qubits (int): number of qubits
        n_layers (int, optional): number of encoding layers (depth). Defaults to 3.
        n_phase_slots (int, optional): number of twirled RZ upload slots per wire per layer. Defaults to 2.
        alpha_y (float, optional): base coefficient for RY uploads. Defaults to 0.35 * np.pi.
        betas (Optional[Sequence[float]], optional): coefficients for each phase slot. If None, a
            deterministic palette [0.6*pi, 0.45*pi, ...] is generated to match n_phase_slots. Defaults to None.
        gamma (float, optional): coefficient for R_xi echo uploads. Defaults to 0.22 * np.pi.
        theta_safe (float, optional): per-row safety angle bound used to pre-scale C rows. Defaults to 0.8 * np.pi.

    Notes:
        - No measurements are performed here; this class only prepares the state.
        - The coefficient matrix C is constructed lazily on the first call to feature_map(x),
          then cached for reuse. It is fixed for the given n_qubits, n_layers, and d=len(x).
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 3,
        n_phase_slots: int = 2,
        alpha_y: float = 0.35 * np.pi,
        betas: Optional[Sequence[float]] = None,
        gamma: float = 0.22 * np.pi,
        theta_safe: float = 0.8 * np.pi,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_layers: int = int(n_layers)
        self.n_phase_slots: int = int(n_phase_slots)
        self.alpha_y: float = float(alpha_y)
        self.gamma: float = float(gamma)
        self.theta_safe: float = float(theta_safe)

        # generate betas if none provided; cycle a deterministic palette to match n_phase_slots
        if betas is None or len(betas) == 0:
            base = [0.6 * np.pi, 0.45 * np.pi, 0.5 * np.pi]
            self.betas: List[float] = [base[i % len(base)] for i in range(self.n_phase_slots)]
        else:
            b = list(betas)
            if len(b) < self.n_phase_slots:
                # repeat deterministically to required length
                b = [b[i % len(b)] for i in range(self.n_phase_slots)]
            elif len(b) > self.n_phase_slots:
                b = b[: self.n_phase_slots]
            self.betas = [float(v) for v in b]

        # fixed structural constants (not exposed as __init__ args)
        self._g_stride: int = 3  # coprime with d=80; used in coverage patterns

        # lazily built canonical objects (set on first feature_map call for given d)
        self._built: bool = False
        self._d: Optional[int] = None
        self._C: Optional[np.ndarray] = None  # shape (M, d)
        self._row_info: Optional[List[Dict]] = None  # metadata for each row (gate kind, layer, wire, etc.)
        self._palette: Optional[np.ndarray] = None  # shape (L, S, n_qubits) with entries in {"I","H","HS"}
        self._m_schedule: Optional[List[float]] = None  # per-layer scale m_l

    # --------------- internal helpers ---------------
    def _entangle_E1(self) -> None:
        """Nearest-neighbor CZ ring."""
        n = self.n_qubits
        for q in range(n):
            qml.CZ(wires=[q, (q + 1) % n])

    def _entangle_E2(self) -> None:
        """Hop-2 CZ ring."""
        n = self.n_qubits
        for q in range(n):
            qml.CZ(wires=[q, (q + 2) % n])

    @staticmethod
    def _apply_S_dagger(wire: int) -> None:
        qml.adjoint(qml.S)(wires=wire)

    def _twirled_RZ(self, theta: float, wire: int, label: str) -> None:
        """Apply B^† RZ(theta) B for B in {I, H, HS} with HS := H · S^† (apply S^† then H)."""
        if label == "I":
            qml.RZ(phi=theta, wires=wire)
            return
        if label == "H":
            qml.Hadamard(wires=wire)
            qml.RZ(phi=theta, wires=wire)
            qml.Hadamard(wires=wire)
            return
        # label == "HS": B = H · S^†, so B^† = S · H
        qml.Hadamard(wires=wire)  # first H, then S gives operator S·H = B^†
        qml.S(wires=wire)
        qml.RZ(phi=theta, wires=wire)
        self._apply_S_dagger(wire=wire)
        qml.Hadamard(wires=wire)

    def _R_xi(self, theta: float, wire: int, xi: float) -> None:
        """Apply R_xi(theta) = exp(-i theta (cos xi X + sin xi Y)/2).
        Decomposition: RZ(xi) RX(theta) RZ(-xi) with RX via H RZ H.
        """
        qml.RZ(phi=xi, wires=wire)
        qml.Hadamard(wires=wire)
        qml.RZ(phi=theta, wires=wire)  # this is RX(theta) by conjugation
        qml.Hadamard(wires=wire)
        qml.RZ(phi=-xi, wires=wire)

    def _layer_schedule(self, L: int) -> List[float]:
        """Deterministic saturating m_l schedule."""
        # mild growth with depth; keeps within safety after scaling
        return [1.0 + 0.3 * l for l in range(L)]

    def _deterministic_palette(self, L: int, S: int, n: int) -> np.ndarray:
        """Return palette of B in {I,H,HS} with shape (L, S, n)."""
        labels = np.empty((L, S, n), dtype=object)
        choices = ["I", "H", "HS"]
        for l in range(L):
            for s in range(S):
                for q in range(n):
                    t = (q + l + s) % 3
                    labels[l, s, q] = choices[t]
        return labels

    def _make_pattern(self, kind: str, l: int, q: int, s: int, d: int) -> np.ndarray:
        """Deterministic L1-normalized pattern vector in R^d.
        kind in {"RY","RZ","Rxi"}.
        """
        g = self._g_stride
        base = (q * g + 7 * (l + 1) + 11 * (s + 1)) % d
        v = np.zeros(d, dtype=float)

        if kind == "RY":
            W = max(1, d // (4 + (l % 3)))
            for k in range(W):
                idx = (base + k * g) % d
                v[idx] += 1.0
        elif kind == "RZ":
            W = max(1, d // 5)
            alt = (q + l + s) & 1
            for k in range(W):
                idx = (base + k * g) % d
                sign = 1.0 if ((k + alt) % 2 == 0) else -1.0
                v[idx] += sign
        else:  # kind == "Rxi"
            p = 3 + ((q + l + s) % 5)  # 3..7
            r = base % p
            hits = 0
            for j in range(d):
                if j % p == r:
                    v[j] += 1.0
                    hits += 1
            if hits == 0:
                v[base] = 1.0

        s_abs = float(np.sum(np.abs(v)))
        if s_abs <= 0.0:
            return np.ones(d, dtype=float) / float(d)
        return v / s_abs

    def _build_canonical_C(self, d: int) -> None:
        """Construct and cache the canonical coefficient matrix C and metadata for given feature dimension d."""
        L = self.n_layers
        S = self.n_phase_slots
        n = self.n_qubits

        self._m_schedule = self._layer_schedule(L)
        self._palette = self._deterministic_palette(L, S, n)

        row_info: List[Dict] = []
        # order within each layer matches emission order in feature_map
        for l in range(L):
            # uploads: RY then S phase slots (twirled RZ) for all qubits first
            for q in range(n):
                row_info.append({"kind": "RY", "l": l, "q": q})
                for s in range(S):
                    row_info.append({
                        "kind": "RZ",
                        "l": l,
                        "q": q,
                        "s": s,
                        "B": self._palette[l, s, q],
                    })
            # echo rotation around XY-plane axis, applied after E2 for all qubits
            for q in range(n):
                xi = (np.pi / 4.0) * ((q + l) % 4)
                row_info.append({"kind": "Rxi", "l": l, "q": q, "xi": xi})

        M = len(row_info)
        C = np.zeros((M, d), dtype=float)

        for i, info in enumerate(row_info):
            l = info["l"]
            q = info["q"]
            m_l = self._m_schedule[l]

            if info["kind"] == "RY":
                coeff = self.alpha_y * m_l
                pattern = self._make_pattern("RY", l, q, 0, d)
            elif info["kind"] == "RZ":
                s = info["s"]
                coeff = self.betas[s] * m_l
                pattern = self._make_pattern("RZ", l, q, s, d)
            else:  # Rxi
                coeff = self.gamma * m_l
                pattern = self._make_pattern("Rxi", l, q, 0, d)

            # initial row (L1-normalized pattern scaled)
            row = coeff * pattern
            # per-row safety scaling (deterministic, linear)
            r_i = float(np.sum(np.abs(row)))
            if r_i > 0.0:
                s_i = min(1.0, self.theta_safe / r_i)
            else:
                s_i = 1.0
            C[i, :] = s_i * row

        self._C = C
        self._row_info = row_info
        self._d = d
        self._built = True

    # --------------- public API ---------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the MuSCAT-CE++ (canonical) feature map.
        The input data is a sample of MNIST image data decomposed into 80 PCA features.

        Args:
            x (np.ndarray): input data, shape (d,), values in [0, 1].
        """
        d = int(x.shape[0])
        if not self._built or (self._d is not None and self._d != d):
            self._build_canonical_C(d=d)

        # compute Theta = C x (robust to non-finite inputs)
        assert self._C is not None and self._row_info is not None
        x_vec = np.nan_to_num(np.asarray(x, dtype=float), nan=0.0, posinf=1.0, neginf=0.0)
        Theta = self._C @ x_vec  # shape (M,)

        idx = 0
        L = self.n_layers
        S = self.n_phase_slots
        n = self.n_qubits

        for l in range(L):
            # E1 entanglers
            self._entangle_E1()

            # uploads: RY then S phase slots (twirled RZ)
            for q in range(n):
                # RY upload
                theta_ry = float(Theta[idx]); idx += 1
                qml.RY(phi=theta_ry, wires=q)

                # phased uploads with twirls
                for s in range(S):
                    info = self._row_info[idx]
                    theta_rz = float(Theta[idx]); idx += 1
                    self._twirled_RZ(theta=theta_rz, wire=q, label=info["B"])  # B† RZ B

            # E2 entanglers (asymmetric echo)
            self._entangle_E2()

            # echo rotations R_xi
            for q in range(n):
                info = self._row_info[idx]
                theta_ex = float(Theta[idx]); idx += 1
                xi = float(info["xi"])  # fixed axis angle
                self._R_xi(theta=theta_ex, wire=q, xi=xi)

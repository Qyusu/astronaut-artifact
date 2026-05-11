import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import List, Tuple, Optional
import pennylane as qml


class EC3ColorRotateEdgeSweep(BaseFeatureMap):
    """EC3‑ColorRotate‑EdgeSweep (Local‑Block Cayley, Calibrated & Reproducible).

    Device-agnostic logical scheduling with a fixed logical window W, alternating A/B layers.
    Only W wires are actively driven per layer (time-multiplexed coverage). Defaults target
    10-qubit simulators well while remaining independent of qubit count.

    Args:
        n_qubits (int): Number of qubits.
        window_size (Optional[int]): Logical window W (active wires per layer). If None, set to
            min(5, n_qubits) with lower bound 2.
        s (float): Global feature scaling multiplier in [0.35, 0.5] (calibrated default 0.45).
        gamma_zz (float): Base ZZ interaction scale; IsingZZ angle = gamma_zz * s * (z_u * z_v).
            Default pi (kept in small-angle regime via s and centered features).
        layer_cap (Optional[int]): If provided, truncates total depth to at most this many layers
            (useful for rapid experiments). Default None uses the full schedule.
    """

    def __init__(
        self,
        n_qubits: int,
        window_size: Optional[int] = None,
        s: float = 0.45,
        gamma_zz: float = np.pi,
        layer_cap: Optional[int] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = int(n_qubits)
        # window W (>=2, <= Q)
        if window_size is None:
            w = min(5, max(2, self.n_qubits))
        else:
            w = int(window_size)
        self.window_size: int = int(max(2, min(self.n_qubits, w)))
        # data scaling and coupling
        self.s: float = float(s)
        self.gamma_zz: float = float(gamma_zz)
        # optional layer cap
        self.layer_cap: Optional[int] = int(layer_cap) if layer_cap is not None else None

        # fixed single-qubit encoder strengths (ratios chosen per design)
        self._alphaA: float = float(np.pi / 2)  # A-layer RX
        self._betaA: float = float(np.pi)       # A-layer RZ
        self._alphaB: float = float(np.pi / 3)  # B-layer RY
        self._betaB: float = float(np.pi / 2)   # B-layer RZ

    # ---------------- internal helpers (deterministic schedule) ----------------
    @staticmethod
    def _is_prime(n: int) -> bool:
        if n <= 1:
            return False
        if n <= 3:
            return True
        if n % 2 == 0 or n % 3 == 0:
            return False
        i = 5
        while i * i <= n:
            if n % i == 0 or n % (i + 2) == 0:
                return False
            i += 6
        return True

    @classmethod
    def _next_prime(cls, n: int) -> int:
        p = max(2, int(n))
        while not cls._is_prime(p):
            p += 1
        return p

    @staticmethod
    def _factorize(n: int) -> List[int]:
        factors: List[int] = []
        m = n
        d = 2
        while d * d <= m:
            if m % d == 0:
                factors.append(d)
                while m % d == 0:
                    m //= d
            d += 1 if d == 2 else 2  # skip even numbers after 2
        if m > 1:
            factors.append(m)
        return factors

    @classmethod
    def _primitive_root(cls, p: int) -> int:
        # find primitive root modulo prime p
        if p == 2:
            return 1
        phi = p - 1
        fac = cls._factorize(phi)
        for g in range(2, p):
            ok = True
            for q in fac:
                if pow(g, phi // q, p) == 1:
                    ok = False
                    break
            if ok:
                return g
        return 2  # fallback

    @staticmethod
    def _matching_indices(n: int, shift: int) -> List[Tuple[int, int]]:
        """Return a disjoint matching (size floor(n/2)) on indices [0..n-1] using a shift.
        If conflicts arise, greedily assign next available partner.
        """
        if n <= 1:
            return []
        shift = 0 if n == 0 else (shift % n)
        visited = [False] * n
        pairs: List[Tuple[int, int]] = []
        for i in range(n):
            if visited[i]:
                continue
            # preferred partner via shift
            j = (i + max(1, shift)) % n
            if j == i or visited[j]:
                # find next free partner
                j = -1
                for k in range(n):
                    if k != i and not visited[k]:
                        j = k
                        break
                if j == -1:
                    break
            visited[i] = True
            visited[j] = True
            a, b = (i, j) if i < j else (j, i)
            pairs.append((a, b))
        return pairs

    @staticmethod
    def _active_wires(layer: int, Q: int, w_act: int) -> List[int]:
        if w_act >= Q:
            return list(range(Q))
        # rotate a contiguous window deterministically
        start = (2 * layer) % Q
        return [((start + k) % Q) for k in range(w_act)]

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q: int = self.n_qubits
        if Q <= 0:
            return

        # Center features to [-0.5, 0.5] and scale
        x = np.asarray(x, dtype=float).reshape(-1)
        F: int = int(x.shape[0])
        if F == 0:
            for q in range(Q):
                qml.Hadamard(wires=q)
            return
        z = x - 0.5  # centered features

        # Initial superposition
        for q in range(Q):
            qml.Hadamard(wires=q)

        # Logical parameters
        P: int = self._next_prime(F)  # next prime >= F (e.g., 83 for F=80)
        W: int = self.window_size
        w_act: int = min(W, Q)
        L_full: int = 2 * int(np.ceil(P / max(1, W)))  # alternating A/B layers
        L: int = min(L_full, self.layer_cap) if self.layer_cap is not None else L_full

        g: int = self._primitive_root(P)

        for ell in range(L):
            is_A = (ell % 2 == 0)

            # active physical wires for this layer
            wires_act: List[int] = self._active_wires(layer=ell, Q=Q, w_act=w_act)

            # logical window V_ell using multiplicative base (Local-Block Cayley)
            a_ell = pow(g, (ell + 1), P)
            base = a_ell % P
            V = [int((base + j) % P) for j in range(W)]  # logical indices of length W

            # map first w_act logical indices to active wires; pad beyond F with zeros
            feat_vals: List[float] = []
            for j in range(w_act):
                vj = V[j]
                fv = 0.0 if vj >= F else float(z[vj])
                feat_vals.append(fv)

            # per-layer 1-factor matching (edge sweep) among active wires
            # shift progresses independently across A/B sub-cycles
            shift_cycle_base = (ell // 2)  # A and B each get their own progression
            shift = (shift_cycle_base % max(1, w_act - 1)) + 1 if w_act > 1 else 0
            pairs_local = self._matching_indices(n=w_act, shift=shift)

            if is_A:
                # A-layer encoders (RX, RZ) and EC3-style entanglers (CZ + IsingZZ)
                for idx, q in enumerate(wires_act):
                    v = feat_vals[idx]
                    if v != 0.0:
                        qml.RX(phi=self._alphaA * self.s * v, wires=q)
                        qml.RZ(phi=self._betaA * self.s * v, wires=q)
                    else:
                        # keep schedule balanced even for padding (apply identity effectively)
                        pass
                for (a, b) in pairs_local:
                    qa = wires_act[a]
                    qb = wires_act[b]
                    va = feat_vals[a]
                    vb = feat_vals[b]
                    # Prepend CZ (static) then data-conditioned ZZ
                    qml.CZ(wires=[qa, qb])
                    theta_zz = self.gamma_zz * self.s * (va * vb)
                    if abs(theta_zz) > 1e-12:
                        qml.IsingZZ(phi=theta_zz, wires=[qa, qb])
            else:
                # B-layer encoders (RY, RZ) and XY-like local mixing via sqrt-iSWAP
                for idx, q in enumerate(wires_act):
                    v = feat_vals[idx]
                    if v != 0.0:
                        qml.RY(phi=self._alphaB * self.s * v, wires=q)
                        qml.RZ(phi=self._betaB * self.s * v, wires=q)
                for (a, b) in pairs_local:
                    qa = wires_act[a]
                    qb = wires_act[b]
                    qml.SISWAP(wires=[qa, qb])

import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import pi, sqrt, ceil
from typing import Optional, List, Tuple, Dict, Set


class DualAxisDriftPaleyTriMixSCOFeatureMap(BaseFeatureMap):
    """Dual-Axis Drift-Paley TriMix-SCO feature map.

    - Deterministic, qubit-count agnostic, linear data embedding.
    - SCO remix per layer (exact real orthogonal circulant) for spectral diversity.
    - Paley expanders for offset generation in mixers.
    - Tri-mixer stack (A: CZ expander, B: XY brickwork, C: alternating ZZ/XX with RX conjugation).

    Args:
        n_qubits (int): number of qubits
        layers (Optional[int]): number of upload layers per pass (X then Y). If None, computed as ceil(F/Q).
        alpha (float): base amplitude for RA (RX/RY) embedding angles.
        beta (float): base amplitude for RZ embedding angles.
        theta0 (float): initial XY brickwork mixer angle.
        gamma0 (float): initial two-local mixer angle.
        lambda_xy (float): attenuation factor per layer for XY mixer.
        lambda_zz (float): attenuation factor per layer for two-local mixer.
        chi0 (float): bounded RX conjugation amplitude for C-layer.
    """

    # Fixed design constants (not exposed for init)
    EPS_ATTEN: float = 0.10  # small modulation epsilon for sign diversity
    PHI_CONST: float = (1.0 + 5.0 ** 0.5) / 2.0  # golden ratio
    R_MARGIN: float = 1.2   # prime search margin
    C_MAX: float = 3.5      # Lipschitz aggregate coefficient target cap
    T_REP: int = 3          # repetition cap for offsets across layers

    def __init__(
        self,
        n_qubits: int,
        layers: Optional[int] = None,
        alpha: float = 0.35,
        beta: float = 0.25,
        theta0: float = np.pi / 11.0,
        gamma0: float = np.pi / 10.0,
        lambda_xy: float = 0.92,
        lambda_zz: float = 0.92,
        chi0: float = 0.17,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        # hyperparameters
        self.layers: Optional[int] = layers
        self.alpha: float = float(alpha)
        self.beta: float = float(beta)
        self.theta0: float = float(theta0)
        self.gamma0: float = float(gamma0)
        self.lambda_xy: float = float(lambda_xy)
        self.lambda_zz: float = float(lambda_zz)
        self.chi0: float = float(chi0)

        # internal cache for Paley arithmetic (filled on demand)
        self._paley_params: Optional[Tuple[int, int, List[int], List[int]]] = None

    # ========================= Utility: number theory =========================
    @staticmethod
    def _is_prime(p: int) -> bool:
        if p < 2:
            return False
        if p % 2 == 0:
            return p == 2
        r = int(p ** 0.5)
        f = 3
        while f <= r:
            if p % f == 0:
                return False
            f += 2
        return True

    @classmethod
    def _next_prime_1mod4(cls, nmin: int) -> int:
        p = max(5, nmin)
        if p % 2 == 0:
            p += 1
        while True:
            if p % 4 == 1 and cls._is_prime(p):
                return p
            p += 2

    @staticmethod
    def _factorize(n: int) -> List[int]:
        fac = []
        m = n
        d = 2
        while d * d <= m:
            if m % d == 0:
                fac.append(d)
                while m % d == 0:
                    m //= d
            d += 1 if d == 2 else 2
        if m > 1:
            fac.append(m)
        return fac

    @classmethod
    def _primitive_root(cls, p: int) -> int:
        phi = p - 1
        factors = cls._factorize(phi)
        for g in range(2, p):
            ok = True
            for q in factors:
                if pow(g, phi // q, p) == 1:
                    ok = False
                    break
            if ok:
                return g
        return 2

    @staticmethod
    def _legendre_symbol(a: int, p: int) -> int:
        if a % p == 0:
            return 0
        ls = pow(a, (p - 1) // 2, p)
        return -1 if ls == p - 1 else ls

    # ========================= Utility: sequences and SCO =====================
    @staticmethod
    def _thue_morse(n: int, shift: int = 0) -> np.ndarray:
        # ±1 sequence
        def bitcount(x: int) -> int:
            c = 0
            while x:
                x &= x - 1
                c += 1
            return c
        arr = np.empty(n, dtype=int)
        for i in range(n):
            arr[i] = 1 if (bitcount(i + shift) % 2 == 0) else -1
        return arr

    @classmethod
    def _sco_matrix(cls, q: int, layer_idx: int, pass_idx: int) -> np.ndarray:
        # Build exact real orthogonal circulant: C = F^* diag(omega) F
        # omega in {±1}, conjugate symmetric: omega_k = omega_{q-k}
        # Deterministic choices via Thue-Morse with shifts
        half = q // 2
        base = cls._thue_morse(half + 1, shift=7 * layer_idx + 13 * pass_idx)
        omega = np.ones(q, dtype=float)
        for k in range(1, half + 1):
            val = float(base[k])
            omega[k] = val
            omega[(q - k) % q] = val
        omega[0] = 1.0
        # construct Fourier matrix
        idx = np.arange(q)
        F = np.exp(2j * np.pi * np.outer(idx, idx) / q) / sqrt(q)
        C = F.conj().T @ (omega * np.eye(q)) @ F
        C = np.real_if_close(C, tol=1e-10)
        return C

    @classmethod
    def _tau_signs(cls, q: int, layer_idx: int, pass_idx: int) -> np.ndarray:
        # Low-autocorrelation ±1 sequence for diagonal sign flips
        return cls._thue_morse(q, shift=5 * layer_idx + 11 * pass_idx).astype(float)

    @classmethod
    def _remix_block(cls, q: int, layer_idx: int, pass_idx: int) -> np.ndarray:
        C = cls._sco_matrix(q=q, layer_idx=layer_idx, pass_idx=pass_idx)
        tau = cls._tau_signs(q=q, layer_idx=layer_idx, pass_idx=pass_idx)
        D = np.diag(tau)
        return C @ D

    # ========================= Paley expanders and offset sets ===============
    def _init_paley(self, F: int) -> None:
        Q = self.n_qubits
        p0 = self._next_prime_1mod4(int(ceil(self.R_MARGIN * max(F, Q))))
        r = self._primitive_root(p0)
        # build quadratic residues and non-residues
        residues: Set[int] = set(pow(a, 2, p0) for a in range(1, p0))
        residues.discard(0)
        nonres = [a for a in range(1, p0) if a not in residues]
        res = sorted(list(residues))
        # select seed sets
        sA = max(2, min(4, Q // 4 if Q >= 8 else 2))
        A0 = res[:sA]
        C0 = nonres[:sA]
        self._paley_params = (p0, r, A0, C0)

    def _paley_offsets(self, layer_idx: int, use_A: bool = True) -> List[int]:
        assert self._paley_params is not None
        p0, r, A0, C0 = self._paley_params
        seeds = A0 if use_A else C0
        Q = self.n_qubits
        r_pos = pow(r, layer_idx % (p0 - 1), p0)
        r_neg = pow(r, (p0 - 1 - (layer_idx % (p0 - 1))) % (p0 - 1), p0)
        offs: List[int] = []
        for a in seeds:
            o1 = (r_pos * a) % p0
            o2 = (r_neg * a) % p0
            o1q = o1 % Q
            o2q = o2 % Q
            if o1q != 0:
                offs.append(o1q)
            if o2q != 0 and o2q != o1q:
                offs.append(o2q)
        # distinct, preserve order
        seen: Set[int] = set()
        out: List[int] = []
        for s in offs:
            if s not in seen:
                seen.add(s)
                out.append(s)
        return out

    # ========================= Mixers ========================================
    def _apply_A_mixer(self, layer_idx: int) -> None:
        Q = self.n_qubits
        offsets = self._paley_offsets(layer_idx=layer_idx, use_A=True)
        # apply CZ for each unique undirected edge across the ring
        used_edges: Set[Tuple[int, int]] = set()
        for s in offsets:
            for j in range(Q):
                a = j
                b = (j + s) % Q
                if a == b:
                    continue
                edge = (a, b) if a < b else (b, a)
                if edge in used_edges:
                    continue
                used_edges.add(edge)
                qml.CZ(wires=[edge[0], edge[1]])

    def _apply_B_mixer(self, layer_idx: int, k_active: int) -> None:
        Q = self.n_qubits
        theta_l = self.theta0 * (self.lambda_xy ** layer_idx) * sqrt(max(1, k_active) / Q)
        # even layer of brickwork
        for j in range(0, Q, 2):
            a = j
            b = (j + 1) % Q
            if a != b:
                qml.IsingXX(phi=theta_l, wires=[a, b])
                qml.IsingYY(phi=theta_l, wires=[a, b])
        # odd layer of brickwork
        for j in range(1, Q, 2):
            a = j
            b = (j + 1) % Q
            if a != b:
                qml.IsingXX(phi=theta_l, wires=[a, b])
                qml.IsingYY(phi=theta_l, wires=[a, b])

    def _apply_C_mixer(self, layer_idx: int) -> None:
        Q = self.n_qubits
        phi = self.PHI_CONST
        gamma_l = self.gamma0 * (self.lambda_zz ** layer_idx) * sqrt(1.0)
        # bounded RX conjugation
        chis = [self.chi0 * 2.0 * pi * ((j / phi) - int(j / phi)) for j in range(Q)]
        for j in range(Q):
            qml.RX(phi=chis[j], wires=j)
        # coupling pattern by Paley offsets
        offsets = self._paley_offsets(layer_idx=layer_idx, use_A=False)
        # color partition by Legendre symbol
        p0, _, _, _ = self._paley_params  # type: ignore
        color_plus: Set[int] = set()
        color_minus: Set[int] = set()
        for s in offsets:
            ls = self._legendre_symbol(s, p0)
            if ls >= 0:
                color_plus.add(s)
            else:
                color_minus.add(s)
        def _zz_block(phi_angle: float) -> None:
            used_edges: Set[Tuple[int, int]] = set()
            for s in color_plus:
                for j in range(Q):
                    a = j
                    b = (j + s) % Q
                    if a == b:
                        continue
                    e = (a, b) if a < b else (b, a)
                    if e in used_edges:
                        continue
                    used_edges.add(e)
                    qml.IsingZZ(phi=phi_angle, wires=[e[0], e[1]])
            used_edges2: Set[Tuple[int, int]] = set()
            for s in color_minus:
                for j in range(Q):
                    a = j
                    b = (j + s) % Q
                    if a == b:
                        continue
                    e = (a, b) if a < b else (b, a)
                    if e in used_edges2:
                        continue
                    used_edges2.add(e)
                    qml.IsingZZ(phi=phi_angle / sqrt(2.0), wires=[e[0], e[1]])
        if layer_idx % 2 == 0:
            # ZZ
            _zz_block(phi_angle=2.0 * gamma_l)
        else:
            # XX via H^{\otimes Q} ZZ H^{\otimes Q}
            for j in range(Q):
                qml.Hadamard(wires=j)
            _zz_block(phi_angle=2.0 * gamma_l / self.PHI_CONST)
            for j in range(Q):
                qml.Hadamard(wires=j)
        # undo conjugation
        for j in range(Q):
            qml.RX(phi=-chis[j], wires=j)

    # ========================= Embedding and Lipschitz ========================
    def _compute_eta_scale(self, x: np.ndarray, L: int) -> float:
        # Compute aggregate per-coordinate coefficients C_i for RZ and RA encoders.
        F = x.shape[0]
        Q = self.n_qubits
        C = np.zeros(F, dtype=float)
        for layer_idx in range(L):
            start = layer_idx * Q
            stop = min(start + Q, F)
            Qp = stop - start
            if Qp <= 0:
                continue
            # two passes: X and Y
            for pass_idx in (0, 1):
                R = self._remix_block(q=Qp, layer_idx=layer_idx, pass_idx=pass_idx)
                # Accumulate column L1 norms scaled by (alpha+beta)
                col_l1 = np.sum(np.abs(R), axis=0)  # length Qp
                scale = (abs(self.alpha) + abs(self.beta))
                C[start:stop] += scale * col_l1
        maxC = float(np.max(C)) if F > 0 else 0.0
        if maxC <= 1e-12:
            return 1.0
        eta = min(1.0, self.C_MAX / maxC)
        return float(eta)

    def _embed_slice(self, x_slice: np.ndarray, layer_idx: int, pass_idx: int, eta: float) -> None:
        Q = self.n_qubits
        Qp = x_slice.shape[0]
        R = self._remix_block(q=Qp, layer_idx=layer_idx, pass_idx=pass_idx)
        y = R @ x_slice  # linear remix
        # expand to Q by padding if needed
        if Qp < Q:
            y_full = np.zeros(Q, dtype=float)
            y_full[:Qp] = y
        else:
            y_full = y
        # signs for mild modulation
        sZ = self._tau_signs(q=Q, layer_idx=layer_idx, pass_idx=2 * pass_idx + 1)
        sR = self._tau_signs(q=Q, layer_idx=layer_idx, pass_idx=2 * pass_idx + 3)
        alpha_eff = eta * self.alpha
        beta_eff = eta * self.beta
        # RZ then RA (RX or RY depending on pass)
        for j in range(Q):
            theta_rz = beta_eff * (1.0 + self.EPS_ATTEN * sZ[j]) * y_full[j]
            qml.RZ(phi=theta_rz, wires=j)
        if pass_idx == 0:
            # X-pass
            for j in range(Q):
                theta_rx = alpha_eff * (1.0 + self.EPS_ATTEN * sR[j]) * y_full[j]
                qml.RX(phi=theta_rx, wires=j)
        else:
            # Y-pass
            for j in range(Q):
                theta_ry = alpha_eff * (1.0 + self.EPS_ATTEN * sR[j]) * y_full[j]
                qml.RY(phi=theta_ry, wires=j)

    # ========================= Main feature map ===============================
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the Dual‑Axis Drift‑Paley TriMix‑SCO feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x, dtype=float)
        F = int(x.shape[0])
        Q = self.n_qubits
        if self._paley_params is None:
            self._init_paley(F=F)
        # determine number of layers per pass
        L = self.layers if self.layers is not None else int(ceil(F / max(1, Q)))
        # Lipschitz-aware scaling of alpha/beta
        eta = self._compute_eta_scale(x=x, L=L)

        # Build blocks: first all X-pass layers, then all Y-pass layers
        # Each block: U_emb -> U_A -> H -> U_B -> H -> U_C -> H
        # Precompute per-layer slice boundaries
        for pass_idx in (0, 1):
            for layer_idx in range(L):
                start = layer_idx * Q
                stop = min(start + Q, F)
                Qp = max(0, stop - start)
                x_slice = x[start:stop] if Qp > 0 else np.zeros(0, dtype=float)
                if Qp < Q:
                    # pad to Q' effective size = Qp in remix, embedding pads to Q
                    pass
                # Embedding
                self._embed_slice(x_slice=x_slice, layer_idx=layer_idx, pass_idx=pass_idx, eta=eta)
                # A-mixer (CZ expander)
                self._apply_A_mixer(layer_idx=layer_idx)
                # H layer
                for j in range(Q):
                    qml.Hadamard(wires=j)
                # B-mixer (XY brickwork)
                self._apply_B_mixer(layer_idx=layer_idx, k_active=max(1, Qp))
                # H layer
                for j in range(Q):
                    qml.Hadamard(wires=j)
                # C-mixer (alternating ZZ/XX with RX conjugation)
                self._apply_C_mixer(layer_idx=layer_idx)
                # H layer
                for j in range(Q):
                    qml.Hadamard(wires=j)

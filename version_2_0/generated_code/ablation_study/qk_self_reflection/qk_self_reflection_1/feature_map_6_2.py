import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import pi, sqrt, ceil
from typing import Optional, List, Tuple, Set, Dict


class DriftPaleyTriMixLitePPFeatureMap(BaseFeatureMap):
    """Drift‑Paley TriMix‑Lite++ feature map (SCO uploads + ZZ‑only with corrected φ + bidirectional drift).

    Deterministic, qubit‑count agnostic, linear encoding with:
    - Orthogonal SCO remix per slice using DFT (+ Walsh‑Hadamard fallback for tiny slices)
    - A‑mixer: CZ expander from Paley bidirectional drift offsets
    - B‑mixer: XX+YY brickwork (exchange/XY family equivalent)
    - C‑mixer: ZZ‑only with RX conjugation and exact angle aggregation (phase‑gadget consolidation)

    Args:
        n_qubits (int): number of qubits
        layers (Optional[int]): number of upload layers per pass; if None, set to ceil(F/Q)
        alpha (float): base amplitude for RX/RY data encoders
        beta (float): base amplitude for RZ data encoders
        theta0 (float): initial XY brickwork strength
        gamma0 (float): initial ZZ gadget strength
        lambda_xy (float): per‑layer attenuation for XY brickwork
        lambda_zz (float): per‑layer attenuation for ZZ gadgets
        chi0 (float): RX conjugation base amplitude (irrational spacing)
        k_offsets (Optional[int]): max distinct drift offsets per layer (if None: 3 if Q>=8 else 2)
    """

    # fixed design constants
    EPS_ATTEN: float = 0.10  # small multiplicative modulation for angles
    PHI_CONST: float = (1.0 + 5.0 ** 0.5) / 2.0  # golden ratio
    R_MARGIN: float = 1.20  # prime search margin for Paley modulus
    C_MAX: float = 3.5      # Lipschitz aggregate target

    def __init__(
        self,
        n_qubits: int,
        layers: Optional[int] = None,
        alpha: float = 0.33,
        beta: float = 0.24,
        theta0: float = np.pi / 12.0,
        gamma0: float = np.pi / 9.5,
        lambda_xy: float = 0.93,
        lambda_zz: float = 0.93,
        chi0: float = 0.18,
        k_offsets: Optional[int] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.layers: Optional[int] = layers
        self.alpha: float = float(alpha)
        self.beta: float = float(beta)
        self.theta0: float = float(theta0)
        self.gamma0: float = float(gamma0)
        self.lambda_xy: float = float(lambda_xy)
        self.lambda_zz: float = float(lambda_zz)
        self.chi0: float = float(chi0)
        self.k_offsets: Optional[int] = int(k_offsets) if k_offsets is not None else None

        # internal caches for number theory
        self._paley_params: Optional[Tuple[int, int, List[int], List[int]]] = None  # (p0, r, A0, C0)

    # ========================= Number theory utils =========================
    @staticmethod
    def _is_prime(p: int) -> bool:
        if p < 2:
            return False
        if p % 2 == 0:
            return p == 2
        f = 3
        r = int(p ** 0.5)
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
        fac: List[int] = []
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
    def _legendre(a: int, p: int) -> int:
        if a % p == 0:
            return 0
        v = pow(a, (p - 1) // 2, p)
        return -1 if v == p - 1 else v

    # ========================= Sequences & SCO =============================
    @staticmethod
    def _thue_morse(n: int, shift: int = 0) -> np.ndarray:
        # returns ±1 pattern
        def popcnt(x: int) -> int:
            c = 0
            while x:
                x &= x - 1
                c += 1
            return c
        out = np.empty(n, dtype=int)
        for i in range(n):
            out[i] = 1 if (popcnt(i + shift) % 2 == 0) else -1
        return out

    @staticmethod
    def _hadamard(n: int) -> np.ndarray:
        if n == 1:
            return np.array([[1.0]])
        if n == 2:
            return (1.0 / sqrt(2.0)) * np.array([[1.0, 1.0], [1.0, -1.0]])
        if n == 4:
            H2 = (1.0 / sqrt(2.0)) * np.array([[1.0, 1.0], [1.0, -1.0]])
            return np.kron(H2, H2) / 1.0  # already normalized
        # fallback to DFT if other sizes
        idx = np.arange(n)
        F = np.exp(2j * np.pi * np.outer(idx, idx) / n) / sqrt(n)
        return F

    @classmethod
    def _sco_matrix(cls, q: int, layer_idx: int, pass_idx: int) -> np.ndarray:
        if q <= 0:
            return np.zeros((0, 0), dtype=float)
        # small-slice Walsh-Hadamard fallback
        if q in (1, 2, 4):
            H = cls._hadamard(q)
            sigma = cls._thue_morse(q, shift=3 * layer_idx + 7 * pass_idx).astype(float)
            C = H.T.conj() @ (np.diag(sigma)) @ H
            C = np.real_if_close(C, tol=1e-10)
            return C
        # DFT-based exact orthogonal circulant with conjugate-symmetric ±1 spectrum
        half = q // 2
        base = cls._thue_morse(half + 1, shift=5 * layer_idx + 11 * pass_idx)
        omega = np.ones(q, dtype=float)
        for k in range(1, half + 1):
            val = float(base[k])
            omega[k] = val
            omega[(q - k) % q] = val
        omega[0] = 1.0
        idx = np.arange(q)
        F = np.exp(2j * np.pi * np.outer(idx, idx) / q) / sqrt(q)
        C = F.conj().T @ (omega * np.eye(q)) @ F
        C = np.real_if_close(C, tol=1e-10)
        return C

    @classmethod
    def _remix_block(cls, q: int, layer_idx: int, pass_idx: int) -> np.ndarray:
        C = cls._sco_matrix(q=q, layer_idx=layer_idx, pass_idx=pass_idx)
        tau = cls._thue_morse(q, shift=7 * layer_idx + 13 * pass_idx).astype(float)
        return C @ np.diag(tau)

    # ========================= Paley expanders ==============================
    def _init_paley(self, F: int) -> None:
        Q = self.n_qubits
        p0 = self._next_prime_1mod4(int(ceil(self.R_MARGIN * max(F, Q + 1))))
        r = self._primitive_root(p0)
        # residues and non-residues
        residues: Set[int] = set(pow(a, 2, p0) for a in range(1, p0))
        residues.discard(0)
        nonres: List[int] = [a for a in range(1, p0) if a not in residues]
        res_sorted = sorted(list(residues))
        # choose seed sizes deterministically
        kmax = self.k_offsets if self.k_offsets is not None else (3 if Q >= 8 else 2)
        sA = max(2, min(5, kmax + 1))
        A0 = res_sorted[:sA]
        C0 = nonres[:sA]
        self._paley_params = (p0, r, A0, C0)

    def _choose_diverse(self, cands: List[int], k: int, Q: int) -> List[int]:
        # greedy max-min ring distance selection
        if not cands:
            return []
        uniq: List[int] = []
        seen: Set[int] = set()
        for c in cands:
            if c % Q == 0 or (c % Q) in seen:
                continue
            seen.add(c % Q)
            uniq.append(c % Q)
        if not uniq:
            return []
        sel: List[int] = [uniq[0]]
        def ring_dist(a: int, b: int) -> int:
            d = abs(a - b) % Q
            return min(d, Q - d)
        while len(sel) < min(k, len(uniq)):
            best = None
            best_score = -1
            for u in uniq:
                if u in sel:
                    continue
                score = min(ring_dist(u, s) for s in sel)
                if score > best_score:
                    best_score = score
                    best = u
            if best is None:
                break
            sel.append(best)
        return sel

    def _paley_offsets(self, layer_idx: int, use_A: bool, kmax: int) -> List[int]:
        assert self._paley_params is not None
        p0, r, A0, C0 = self._paley_params
        Q = self.n_qubits
        seeds = A0 if use_A else C0
        r_pos = pow(r, layer_idx % (p0 - 1), p0)
        r_neg = pow(r, (p0 - 1 - (layer_idx % (p0 - 1))) % (p0 - 1), p0)
        cands: List[int] = []
        for a in seeds:
            c1 = (r_pos * a) % p0
            c2 = (r_neg * a) % p0
            if c1 % Q != 0:
                cands.append(c1 % Q)
            if c2 % Q != 0:
                cands.append(c2 % Q)
        offs = self._choose_diverse(cands=cands, k=kmax, Q=Q)
        return offs

    # ========================= Mixers ======================================
    def _apply_A_mixer(self, layer_idx: int, k_active: int) -> None:
        Q = self.n_qubits
        kmax = self.k_offsets if self.k_offsets is not None else (3 if Q >= 8 else 2)
        offsets = self._paley_offsets(layer_idx=layer_idx, use_A=True, kmax=kmax)
        used: Set[Tuple[int, int]] = set()
        for s in offsets:
            for j in range(Q):
                a, b = j, (j + s) % Q
                if a == b:
                    continue
                e = (a, b) if a < b else (b, a)
                if e in used:
                    continue
                used.add(e)
                qml.CZ(wires=[e[0], e[1]])

    def _apply_B_mixer(self, layer_idx: int, k_active: int) -> None:
        Q = self.n_qubits
        theta_l = self.theta0 * (self.lambda_xy ** layer_idx) * sqrt(max(1, k_active) / Q)
        for j in range(0, Q, 2):
            a, b = j, (j + 1) % Q
            if a != b:
                qml.IsingXX(phi=theta_l, wires=[a, b])
                qml.IsingYY(phi=theta_l, wires=[a, b])
        for j in range(1, Q, 2):
            a, b = j, (j + 1) % Q
            if a != b:
                qml.IsingXX(phi=theta_l, wires=[a, b])
                qml.IsingYY(phi=theta_l, wires=[a, b])

    def _apply_C_mixer(self, layer_idx: int, k_active: int) -> None:
        Q = self.n_qubits
        p0, _, _, _ = self._paley_params  # type: ignore
        kmax = self.k_offsets if self.k_offsets is not None else (3 if Q >= 8 else 2)
        offsets = self._paley_offsets(layer_idx=layer_idx, use_A=False, kmax=kmax)
        # RX conjugation (deterministic irrational phases)
        chis = [self.chi0 * 2.0 * pi * ((j / self.PHI_CONST) - int(j / self.PHI_CONST)) for j in range(Q)]
        for j in range(Q):
            qml.RX(phi=chis[j], wires=j)
        # strengths
        gamma_l = self.gamma0 * (self.lambda_zz ** layer_idx) * sqrt(max(1, k_active) / Q)
        phi_main = 2.0 * gamma_l
        # Legendre coloring and edge aggregation
        color_plus: Set[int] = set()
        color_minus: Set[int] = set()
        for s in offsets:
            if self._legendre(s, p0) >= 0:
                color_plus.add(s)
            else:
                color_minus.add(s)
        # Build all ring edges and aggregate exact angles
        angle_map: Dict[Tuple[int, int], float] = {}
        def add_edge(a: int, b: int, ang: float) -> None:
            if a == b:
                return
            e = (a, b) if a < b else (b, a)
            angle_map[e] = angle_map.get(e, 0.0) + ang
        for s in color_plus:
            for j in range(Q):
                add_edge(j, (j + s) % Q, phi_main)
        for s in color_minus:
            for j in range(Q):
                add_edge(j, (j + s) % Q, phi_main / sqrt(2.0))
        # Apply consolidated ZZ gadgets (exact, commuting)
        for (a, b), ang in angle_map.items():
            if abs(ang) > 1e-12:
                qml.IsingZZ(phi=ang, wires=[a, b])
        # undo conjugation
        for j in range(Q):
            qml.RX(phi=-chis[j], wires=j)

    # ========================= Embedding & scaling ==========================
    def _compute_eta_scale(self, F: int, L: int) -> float:
        # bound aggregate per-feature coefficient via remix L1 norms
        Q = self.n_qubits
        C_agg = np.zeros(F, dtype=float)
        for layer_idx in range(L):
            start = layer_idx * Q
            stop = min(start + Q, F)
            q = stop - start
            if q <= 0:
                continue
            for pass_idx in (0, 1):
                R = self._remix_block(q=q, layer_idx=layer_idx, pass_idx=pass_idx)
                col_l1 = np.sum(np.abs(R), axis=0)
                C_agg[start:stop] += (abs(self.alpha) + abs(self.beta)) * col_l1
        maxC = float(np.max(C_agg)) if F > 0 else 0.0
        if maxC <= 1e-12:
            return 1.0
        return min(1.0, self.C_MAX / maxC)

    def _embed_slice(self, x_slice: np.ndarray, layer_idx: int, pass_idx: int, eta: float) -> None:
        Q = self.n_qubits
        q = x_slice.shape[0]
        if q > 0:
            R = self._remix_block(q=q, layer_idx=layer_idx, pass_idx=pass_idx)
            y = R @ x_slice
        else:
            y = np.zeros(0, dtype=float)
        if q < Q:
            y_full = np.zeros(Q, dtype=float)
            if q > 0:
                y_full[:q] = y
        else:
            y_full = y
        sZ = self._thue_morse(Q, shift=2 * layer_idx + 3 * pass_idx).astype(float)
        sR = self._thue_morse(Q, shift=5 * layer_idx + 7 * pass_idx).astype(float)
        alpha_eff = eta * self.alpha
        beta_eff = eta * self.beta
        for j in range(Q):
            theta_rz = beta_eff * (1.0 + self.EPS_ATTEN * sZ[j]) * y_full[j]
            qml.RZ(phi=theta_rz, wires=j)
        if pass_idx == 0:
            for j in range(Q):
                theta_rx = alpha_eff * (1.0 + self.EPS_ATTEN * sR[j]) * y_full[j]
                qml.RX(phi=theta_rx, wires=j)
        else:
            for j in range(Q):
                theta_ry = alpha_eff * (1.0 + self.EPS_ATTEN * sR[j]) * y_full[j]
                qml.RY(phi=theta_ry, wires=j)
        # deterministic micro phase to break symmetries (subset S)
        for j in range(Q):
            if (j + layer_idx + 3 * pass_idx) % 4 == 0:
                qml.S(wires=j)

    # ========================= Main feature map ============================
    def feature_map(self, x: np.ndarray) -> None:
        """Create the Drift‑Paley TriMix‑Lite++ feature map circuit.
        The input data is a sample of MNIST image data decomposed into 80 PCA features.

        Args:
            x (np.ndarray): input sample, shape (80,).
        """
        x = np.asarray(x, dtype=float)
        F = int(x.shape[0])
        Q = self.n_qubits
        if self._paley_params is None:
            self._init_paley(F=F)
        L = self.layers if self.layers is not None else int(ceil(F / max(1, Q)))
        eta = self._compute_eta_scale(F=F, L=L)

        # two passes: X then Y
        for pass_idx in (0, 1):
            for layer_idx in range(L):
                start = layer_idx * Q
                stop = min(start + Q, F)
                x_slice = x[start:stop] if start < stop else np.zeros(0, dtype=float)
                k_active = max(1, stop - start)
                # embedding
                self._embed_slice(x_slice=x_slice, layer_idx=layer_idx, pass_idx=pass_idx, eta=eta)
                # A-mixer
                self._apply_A_mixer(layer_idx=layer_idx, k_active=k_active)
                # H layer
                for j in range(Q):
                    qml.Hadamard(wires=j)
                # B-mixer
                self._apply_B_mixer(layer_idx=layer_idx, k_active=k_active)
                # H layer
                for j in range(Q):
                    qml.Hadamard(wires=j)
                # C-mixer (ZZ-only with RX conjugation and exact angle aggregation)
                self._apply_C_mixer(layer_idx=layer_idx, k_active=k_active)
                # H layer
                for j in range(Q):
                    qml.Hadamard(wires=j)

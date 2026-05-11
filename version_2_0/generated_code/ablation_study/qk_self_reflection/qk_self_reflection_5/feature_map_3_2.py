import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import List, Tuple


class GMEFTEchoFeatureMap(BaseFeatureMap):
    """GMEFT-Echo: Gray-MuSCAT with Equiangular-Frame Rows and balanced CZ–CR echo.

    Size-agnostic, deterministic feature map with Gray-scheduled single-qubit uploads,
    balanced echoed entanglement (CZ shells with sparse CRX/CRY), and a low-coherence
    deterministic row pool with provably bounded angles.

    Args:
        n_qubits (int): number of qubits (works for any n)
        d (int, optional): input feature dimension. Defaults to 80.
        layers (int, optional): number of layers L. Defaults to 3.
        redundancy (int, optional): row redundancy factor T, M=T*d rows. Defaults to 6.
        theta_max (float, optional): angle cap ensuring |theta|<=theta_max. Defaults to 0.8*pi.
        f_cr (float, optional): fraction of edges that receive CRX/CRY in each layer. Defaults to 0.33.
        mu_target (float, optional): target maximum row coherence for greedy selection. Defaults to 0.25.
        alpha (List[float] | None, optional): pre-rotation layer coefficients. Defaults to [0.20,0.18,0.16] (L=3) or decaying.
        beta (List[float] | None, optional): post-rotation layer coefficients. Defaults to [0.16,0.14,0.12] (L=3) or decaying.
        gamma_x (List[float] | None, optional): CRX angle layer coefficients. Defaults to [0.22,0.20,0.18] (L=3) or decaying.
        gamma_y (List[float] | None, optional): CRY angle layer coefficients. Defaults to [0.20,0.18,0.16] (L=3) or decaying.
    """

    def __init__(
        self,
        n_qubits: int,
        d: int = 80,
        layers: int = 3,
        redundancy: int = 6,
        theta_max: float = 0.8 * np.pi,
        f_cr: float = 0.33,
        mu_target: float = 0.25,
        alpha: List[float] | None = None,
        beta: List[float] | None = None,
        gamma_x: List[float] | None = None,
        gamma_y: List[float] | None = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.d: int = int(d)
        self.L: int = int(layers)
        self.T: int = int(redundancy)
        self.theta_max: float = float(theta_max)
        self.f_cr: float = float(np.clip(f_cr, 0.0, 1.0))
        self.mu_target: float = float(np.clip(mu_target, 0.05, 0.9))

        # default coefficient schedules (monotone, conservative)
        def _default_seq(start: float, step: float, L: int) -> List[float]:
            return [max(0.0, start - i * step) for i in range(L)]

        if alpha is None:
            alpha = [0.20, 0.18, 0.16] if self.L == 3 else _default_seq(0.20, 0.02, self.L)
        if beta is None:
            beta = [0.16, 0.14, 0.12] if self.L == 3 else _default_seq(0.16, 0.02, self.L)
        if gamma_x is None:
            gamma_x = [0.22, 0.20, 0.18] if self.L == 3 else _default_seq(0.22, 0.02, self.L)
        if gamma_y is None:
            gamma_y = [0.20, 0.18, 0.16] if self.L == 3 else _default_seq(0.20, 0.02, self.L)

        self.alpha: np.ndarray = np.asarray(alpha, dtype=float)
        self.beta: np.ndarray = np.asarray(beta, dtype=float)
        self.gamma_x: np.ndarray = np.asarray(gamma_x, dtype=float)
        self.gamma_y: np.ndarray = np.asarray(gamma_y, dtype=float)

        # master pool size
        self.M: int = int(self.T * self.d)

        # Build deterministic low-coherence frame rows and per-row scales
        self._rows: np.ndarray  # (M, d)
        self._scales: np.ndarray  # (M,)
        self._rows, self._scales = self._build_row_pool_and_scales()

        # layer masks: even -> Hadamard row, odd -> LFSR/m-seq
        self._masks: List[np.ndarray] = [self._layer_mask(l) for l in range(self.L)]

        # Gray schedule
        self._gray = ['X', 'Y', 'Z', 'Y']

        # index mapping triples (mod M). Small odd integers; deterministically chosen.
        self._wire_pre_coeffs = (5 % self.M, 7 % self.M, 11 % self.M)
        self._wire_post_coeffs = (13 % self.M, 17 % self.M, 19 % self.M)
        self._edge_x_coeffs = (23 % self.M, 29 % self.M, 31 % self.M)
        self._edge_y_coeffs = (37 % self.M, 41 % self.M, 43 % self.M)

    def feature_map(self, x: np.ndarray) -> None:
        """Create the GMEFT-Echo feature map circuit.

        Args:
            x (np.ndarray): input data shape is (d,). Values expected in [0,1].
        """
        if x.ndim != 1 or x.shape[0] != self.d:
            raise ValueError(f"Input x must be shape ({self.d},), got {x.shape}.")

        n = self.n_qubits

        for l in range(self.L):
            # T_l enter twirl
            self._apply_local_cliffords(l, enter=True)

            # apply per-layer mask (±1) before all projections
            mask = self._masks[l]
            y = x * mask

            # pre single-qubit uploads (Gray schedule)
            for q in range(n):
                axis = self._gray[(l + q) % 4]
                r_idx = self._wire_row_index(l=l, q=q, coeffs=self._wire_pre_coeffs)
                theta = self.alpha[l] * self._scales[r_idx] * float(np.dot(self._rows[r_idx], y))
                self._apply_single(axis=axis, theta=theta, wire=q)

            # build ring-chord edges
            edges = self._edges_for_layer(l)

            # first CZ shell
            for (i, j) in edges:
                qml.CZ(wires=[i, j])

            # select echoed subset E'_l (size ~ f_cr * |E_l|)
            m_edges = len(edges)
            if m_edges > 0 and self.f_cr > 0.0:
                e_sel = int(np.ceil(self.f_cr * m_edges))
                perm_stride = self._coprime_stride(2 * l + 1, max(1, m_edges))
                perm_offset = (l * 3) % max(1, m_edges)
                sel_indices = [((perm_stride * idx + perm_offset) % m_edges) for idx in range(e_sel)]
                sel_set = {edges[k] for k in sel_indices}
            else:
                sel_set = set()

            # echoed CR blocks on selected edges
            for e_idx, (i, j) in enumerate(edges):
                if (i, j) in sel_set:
                    # CRX control i->j, CRY control j->i
                    rx_idx = self._edge_row_index(l=l, e_idx=e_idx, coeffs=self._edge_x_coeffs)
                    ry_idx = self._edge_row_index(l=l, e_idx=e_idx, coeffs=self._edge_y_coeffs)
                    alpha_ij = self.gamma_x[l] * self._scales[rx_idx] * float(np.dot(self._rows[rx_idx], y))
                    beta_ji = self.gamma_y[l] * self._scales[ry_idx] * float(np.dot(self._rows[ry_idx], y))
                    qml.CRX(phi=alpha_ij, wires=[i, j])
                    qml.CRY(phi=beta_ji, wires=[j, i])

            # second CZ shell (echo end)
            for (i, j) in edges:
                qml.CZ(wires=[i, j])

            # post single-qubit uploads (Gray schedule, shifted)
            for q in range(n):
                axis = self._gray[(l + q + 1) % 4]
                v_idx = self._wire_row_index(l=l, q=q, coeffs=self._wire_post_coeffs)
                theta = self.beta[l] * self._scales[v_idx] * float(np.dot(self._rows[v_idx], y))
                self._apply_single(axis=axis, theta=theta, wire=q)

            # T_l exit (inverse)
            self._apply_local_cliffords(l, enter=False)

    # -----------------------------
    # Internal helpers
    # -----------------------------
    def _apply_single(self, axis: str, theta: float, wire: int) -> None:
        if axis == 'X':
            qml.RX(phi=theta, wires=wire)
        elif axis == 'Y':
            qml.RY(phi=theta, wires=wire)
        else:
            qml.RZ(phi=theta, wires=wire)

    def _apply_local_cliffords(self, l: int, enter: bool) -> None:
        # Twirl pattern: layer parity and wire parity decide H; S phases add variety.
        n = self.n_qubits
        for q in range(n):
            use_H = ((l % 2) == 0 and (q % 2) == 0) or ((l % 2) == 1 and (q % 2) == 1)
            use_S = ((q + l) % 3) == 0
            if enter:
                if use_H:
                    qml.Hadamard(wires=q)
                if use_S:
                    qml.adjoint(qml.S)(wires=q)
            else:
                if use_S:
                    qml.S(wires=q)
                if use_H:
                    qml.Hadamard(wires=q)

    def _wire_row_index(self, l: int, q: int, coeffs: Tuple[int, int, int]) -> int:
        a, b, c = coeffs
        return int((a * l + b * q + c) % self.M)

    def _edge_row_index(self, l: int, e_idx: int, coeffs: Tuple[int, int, int]) -> int:
        a, b, c = coeffs
        return int((a * l + b * e_idx + c) % self.M)

    def _edges_for_layer(self, l: int) -> List[Tuple[int, int]]:
        n = self.n_qubits
        if n <= 1:
            return []
        # choose up to 2 steps from {1, n//2, n//3}
        steps_all = []
        for s in [1, n // 2, n // 3]:
            if s > 0 and s < n and s not in steps_all:
                steps_all.append(s)
        use_k = min(2, len(steps_all))
        steps = [steps_all[(l + k) % len(steps_all)] for k in range(use_k)] if steps_all else []
        p_l = self._coprime_stride(2 * l + 1, n)
        o_l = (l * 3) % n
        edges_set = set()
        for s in steps:
            for q in range(n):
                t = (o_l + q + (s * p_l) % n) % n
                if q == t:
                    continue
                i, j = (q, t) if q < t else (t, q)
                edges_set.add((i, j))
        return sorted(edges_set)

    @staticmethod
    def _coprime_stride(start: int, n: int) -> int:
        if n <= 1:
            return 1
        val = max(1, start % n)
        while math.gcd(val, n) != 1:
            val = (val + 1) % n
            if val == 0:
                val = 1
        return val

    # -----------------------------
    # LCF rows and scaling
    # -----------------------------
    def _build_row_pool_and_scales(self) -> Tuple[np.ndarray, np.ndarray]:
        d = self.d
        M = self.M
        # generate an overcomplete deterministic pool
        C = self._generate_candidate_rows()
        # center and L2 normalize
        C = self._center_normalize(C)
        # greedy low-coherence selection
        rows = self._greedy_select(C, target_M=M, mu=self.mu_target)
        R = np.stack(rows, axis=0)  # (M, d)

        # per-row scale ensuring |theta| <= theta_max for any x in [0,1]^d
        l1 = np.sum(np.abs(R), axis=1)
        linf = np.max(np.abs(R), axis=1)
        cap_a = self.theta_max / np.sqrt(d)
        l1_safe = np.where(l1 > 0.0, l1, 1.0)
        linf_safe = np.where(linf > 0.0, linf, 1.0)
        s1 = self.theta_max / l1_safe
        s2 = self.theta_max / (d * linf_safe)
        scales = np.minimum(np.minimum(cap_a, s1), s2)
        return R, scales

    def _generate_candidate_rows(self) -> np.ndarray:
        d = self.d
        rows: List[np.ndarray] = []

        # 1) Circulant shifts of deterministic ±1 m-like sequence
        base1 = self._lcg_pm1(length=d, seed=514229)
        for k in range(d):
            rows.append(np.roll(base1, k).astype(float))

        # 2) Cosine and sine DCT-like modes with co-prime freqs
        j = np.arange(d, dtype=float) + 0.5
        for k in range(1, d + 1):
            rows.append(np.cos(2.0 * np.pi * k * j / d))
        for k in range(1, d + 1):
            rows.append(np.sin(2.0 * np.pi * k * j / d))

        # 3) Multi-scale localized Gaussian bumps (scales 1,2,4)
        for s in [1, 2, 4]:
            step = max(1, d // (6 * s))
            for c in range(0, d, step):
                xg = np.arange(d, dtype=float)
                sigma = max(1.0, 0.15 * d / s)
                g = np.exp(-0.5 * ((xg - c) / sigma) ** 2)
                rows.append(g)
                rows.append((-1.0) ** ((c // max(1, step)) % 2) * g)

        # 4) Secondary ±1 seed with different LCG seed
        base2 = self._lcg_pm1(length=d, seed=433494437)
        for k in range(d):
            rows.append(np.roll(base2, -k).astype(float))

        C = np.stack(rows, axis=0)  # (N, d)
        return C

    @staticmethod
    def _lcg_pm1(length: int, seed: int) -> np.ndarray:
        # LCG -> uniform -> sign -> ±1
        m = 2**31 - 1
        a = 1103515245
        c = 12345
        x = seed % m
        out = np.empty(length, dtype=float)
        for i in range(length):
            x = (a * x + c) % m
            out[i] = 1.0 if (x / m) >= 0.5 else -1.0
        return out

    def _center_normalize(self, C: np.ndarray) -> np.ndarray:
        Cc = C - np.mean(C, axis=1, keepdims=True)
        norms = np.linalg.norm(Cc, axis=1, keepdims=True)
        norms = np.where(norms > 1e-9, norms, 1.0)
        return Cc / norms

    def _greedy_select(self, C: np.ndarray, target_M: int, mu: float) -> List[np.ndarray]:
        # Deterministic greedy selection to enforce low coherence; relax mu if needed.
        N, d = C.shape
        # order candidates deterministically by a stride permutation
        stride = self._coprime_stride(7, max(1, N))
        order = [((stride * i) % N) for i in range(N)]
        selected: List[np.ndarray] = []
        mu_curr = float(mu)
        # iterate with up to two relaxations
        for relax in range(3):
            selected.clear()
            for idx in order:
                r = C[idx]
                if not selected:
                    selected.append(r)
                else:
                    corrs = np.abs(np.dot(np.stack(selected, axis=0), r))
                    if np.max(corrs) <= mu_curr:
                        selected.append(r)
                if len(selected) >= target_M:
                    break
            if len(selected) >= target_M:
                break
            mu_curr = min(0.95, mu_curr + 0.10)
        # if still short, fill by picking lowest max correlation
        if len(selected) < target_M:
            rem = [i for i in order if i not in set(order[:len(selected)])]
            pool = C[rem]
            while len(selected) < target_M and pool.shape[0] > 0:
                # compute max corr for each pool vector
                S = np.stack(selected, axis=0)
                corrs = np.max(np.abs(pool @ S.T), axis=1)
                best_idx = int(np.argmin(corrs))
                selected.append(pool[best_idx])
                pool = np.delete(pool, best_idx, axis=0)
        # final pad (should not happen) with first rows
        while len(selected) < target_M:
            selected.append(C[len(selected) % N])
        return selected[:target_M]

    # -----------------------------
    # Layer masks (±1)
    # -----------------------------
    def _layer_mask(self, l: int) -> np.ndarray:
        if (l % 2) == 0:
            return self._hadamard_mask(layer_index=l)
        else:
            return self._lfsr_mask(layer_index=l)

    def _hadamard_mask(self, layer_index: int) -> np.ndarray:
        d = self.d
        # build Sylvester Hadamard H_{2^k}
        k = int(np.ceil(np.log2(max(1, d))))
        nH = 1 << k
        H = np.array([[1.0]])
        while H.shape[0] < nH:
            H = np.block([[H, H], [H, -H]])
        r_idx = (3 * layer_index + 1) % nH
        row = H[r_idx, :d]
        return np.where(row >= 0, 1.0, -1.0)

    def _lfsr_mask(self, layer_index: int) -> np.ndarray:
        # Simple LFSR-inspired ±1 mask via xorshift; deterministic per layer.
        d = self.d
        x = 0x9E3779B97F4A7C15 ^ (layer_index * 0xBF58476D1CE4E5B9)
        out = np.empty(d, dtype=float)
        for i in range(d):
            x ^= (x << 13) & 0xFFFFFFFFFFFFFFFF
            x ^= (x >> 7)
            x ^= (x << 17) & 0xFFFFFFFFFFFFFFFF
            bit = (x >> 63) & 1
            out[i] = 1.0 if bit == 1 else -1.0
        return out

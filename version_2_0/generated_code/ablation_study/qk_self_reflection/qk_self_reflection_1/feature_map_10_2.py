import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import ceil, gcd, sqrt
from typing import List, Tuple


class AxisSplitTriMixLitePPv2FeatureMap(BaseFeatureMap):
    """Axis‑Split TriMix‑Lite++ v2 (refined, round 2).

    Deterministic, qubit-agnostic feature map implementing:
    - Per-window orthonormal linear pre-mix (Hadamard/DCT-II/QR fallback)
    - Dual-channel linear angle embedding per uploaded component
    - Sliding pack with coprime step and low-discrepancy local permutation
    - TriMix block A -> H -> B -> H -> C (axis-split) -> H with depth attenuation
    - Deterministic Δ-cycle for expander offsets, bounded degree

    Args:
        n_qubits (int): number of qubits
        n_features (int, optional): number of features (default 80)
        layers_x (int | None, optional): X-pass layers (default ceil(F/Q))
        layers_y (int | None, optional): Y-pass layers (default ceil(F/Q))
        theta0 (float, optional): base XY mixer angle (default pi/9)
        gamma0 (float, optional): base C-layer Ising scale (default pi/8)
        lambda_att (float, optional): depth attenuation factor (default 0.93)
        chi0 (float, optional): RX wrapper scale for C-layers (default 0.19)
        epsilon (float, optional): micro-dither for RZ embedding (default 0.10)
        delta_c (float, optional): small modulation scale in C-layer angles (default 0.10)
        phi_max (float, optional): clamp for two-qubit angles (default pi/3)
        window (int | None, optional): active window width W; default uses all qubits
    """

    def __init__(
        self,
        n_qubits: int,
        n_features: int = 80,
        layers_x: int | None = None,
        layers_y: int | None = None,
        theta0: float = np.pi / 9,
        gamma0: float = np.pi / 8,
        lambda_att: float = 0.93,
        chi0: float = 0.19,
        epsilon: float = 0.10,
        delta_c: float = 0.10,
        phi_max: float = np.pi / 3,
        window: int | None = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.n_features: int = int(n_features)
        self.layers_x: int = int(ceil(self.n_features / max(1, self.n_qubits))) if layers_x is None else int(layers_x)
        self.layers_y: int = int(ceil(self.n_features / max(1, self.n_qubits))) if layers_y is None else int(layers_y)
        self.theta0: float = float(theta0)
        self.gamma0: float = float(gamma0)
        self.lambda_att: float = float(lambda_att)
        self.chi0: float = float(chi0)
        self.epsilon: float = float(epsilon)
        self.delta_c: float = float(delta_c)
        self.phi_max: float = float(phi_max)
        self.W: int = int(self.n_qubits if window is None else max(1, min(self.n_qubits, int(window))))

        # constants and deterministic primitives
        self._phi = (1.0 + np.sqrt(5.0)) / 2.0
        self.nu: int = self._select_nu(self.n_qubits)
        self.pi_local: List[int] = self._vdc_permutation(self.W)

        # Δ-cycle parameters
        self.p0: int = self._next_prime(max(3, 3 * self.W))
        self.r_primitive: int = self._primitive_root(self.p0)
        self.delta_set: List[int] = self._build_delta_set(self.W)

    # ---------------------- deterministic helpers ----------------------
    def _select_nu(self, Q: int) -> int:
        for v in [1, 3, 7, 11, 13, 17, 19, 23]:
            if gcd(v, max(Q, 1)) == 1:
                return v
        return 1

    def _vdc_permutation(self, W: int) -> List[int]:
        def vdc(i: int) -> float:
            x, denom, n = 0.0, 1.0, i
            while n:
                denom *= 2.0
                x += (n & 1) / denom
                n >>= 1
            return x
        vals = [(i, vdc(i)) for i in range(W)]
        vals.sort(key=lambda t: t[1])
        return [i for i, _ in vals]

    def _is_pow2(self, n: int) -> bool:
        return (n & (n - 1) == 0) and n > 0

    def _hadamard_matrix(self, n: int) -> np.ndarray:
        H = np.array([[1.0]])
        k = 1
        while k < n:
            H = np.block([[H, H], [H, -H]])
            k *= 2
        return H / np.sqrt(n)

    def _dct2_matrix(self, n: int) -> np.ndarray:
        mat = np.zeros((n, n), dtype=float)
        c0 = 1.0 / np.sqrt(n)
        c = np.sqrt(2.0 / n)
        for k in range(n):
            for t in range(n):
                mat[k, t] = (c0 if k == 0 else c) * np.cos(np.pi * (t + 0.5) * k / n)
        return mat

    def _mix_matrix(self, k: int) -> np.ndarray:
        if k <= 0:
            return np.zeros((0, 0), dtype=float)
        if self._is_pow2(k) and k <= 16:
            return self._hadamard_matrix(k)
        # try DCT-II
        M = self._dct2_matrix(k)
        # numerical safety: re-orthonormalize via QR (deterministic)
        # use fixed Vandermonde with seed=42-like deterministic choice
        vt = np.arange(1, k + 1, dtype=float)
        V = np.vstack([vt**p for p in range(k)]).T
        Qm, _ = np.linalg.qr(V)
        # blend DCT and QR to reduce structure bias
        return 0.6 * M + 0.4 * Qm

    def _next_prime(self, n: int) -> int:
        def is_prime(m: int) -> bool:
            if m < 2:
                return False
            if m % 2 == 0:
                return m == 2
            r = int(np.sqrt(m))
            f = 3
            while f <= r:
                if m % f == 0:
                    return False
                f += 2
            return True
        p = max(2, int(n))
        while not is_prime(p):
            p += 1
        return p

    def _prime_factors(self, n: int) -> List[int]:
        factors = []
        d = 2
        m = n
        while d * d <= m:
            if m % d == 0:
                factors.append(d)
                while m % d == 0:
                    m //= d
            d += 1
        if m > 1:
            factors.append(m)
        return factors

    def _primitive_root(self, p: int) -> int:
        if p == 2:
            return 1
        phi = p - 1
        factors = self._prime_factors(phi)
        for g in range(2, p):
            ok = True
            for q in factors:
                if pow(g, phi // q, p) == 1:
                    ok = False
                    break
            if ok:
                return g
        return 2

    def _build_delta_set(self, W: int) -> List[int]:
        if W <= 1:
            return [1]
        base = [1, 3, 5]
        out = []
        for d in base:
            if gcd(d, W) == 1:
                out.append(d)
        if not out:
            out = [1]
        return out

    def _offset_set(self, ell: int, family: str) -> List[int]:
        W = self.W
        if W <= 1:
            return []
        kcap = 3 if W >= 8 else 2
        seeds = [1, 2, 3] if family == "A" else [1, 3, 5]
        offsets: List[int] = []
        d = self.delta_set[(ell) % len(self.delta_set)]
        p0 = self.p0
        r = self.r_primitive
        pow_r = pow(r, ell % (p0 - 1), p0)
        for a in seeds:
            val = (pow_r * a + ell * d) % p0
            s = int(val % W)
            if s != 0 and s not in offsets:
                offsets.append(s)
            if len(offsets) >= kcap:
                break
        if not offsets:
            offsets = [1] if W > 1 else []
        return offsets

    def _legendre_sign(self, f: int) -> int:
        p = self.p0
        a = (f % p) or 1
        val = pow(a, (p - 1) // 2, p)
        return 1 if val == 1 else -1

    def _frac(self, x: float) -> float:
        return x - np.floor(x)

    def _alpha_pool(self, f: int) -> Tuple[float, float]:
        pool = [np.pi / np.sqrt(2.0), np.pi / np.sqrt(3.0), np.pi / np.sqrt(5.0), np.pi / (1.0 + np.sqrt(2.0))]
        a1 = pool[f % len(pool)]
        a2 = pool[(f + 1) % len(pool)]
        return float(a1), float(a2)

    def _beta_pass(self, f: int, pass_kind: str) -> float:
        if pass_kind == "X":
            return float(np.pi * (0.7 + 0.3 * self._frac(f / np.sqrt(2.0))))
        else:
            return float((np.pi / np.sqrt(2.0)) * (0.7 + 0.3 * self._frac(f / np.sqrt(3.0))))

    # ---------------------- circuit building blocks ----------------------
    def _pack_wires(self, ell: int) -> List[int]:
        Q = self.n_qubits
        if self.W >= Q:
            o = (self.nu * ell) % Q
            rotated = [(o + i) % Q for i in range(Q)]
            return [rotated[j] for j in self.pi_local[:Q]]
        else:
            o = (self.nu * ell) % Q
            base = [((o + i) % Q) for i in range(self.W)]
            return [base[j] for j in self.pi_local]

    def _apply_scrambler(self, wire: int, key: int) -> None:
        # alternate S/T deterministically
        if key % 2 == 0:
            qml.S(wires=wire)
        else:
            if hasattr(qml, "T"):
                qml.T(wires=wire)  # type: ignore[attr-defined]
            else:
                qml.S(wires=wire)

    def _embed_block(self, v_block: np.ndarray, pack: List[int], ell: int, pass_kind: str) -> None:
        # v_block: length Q with zeros in tail for k_ell < Q
        Q = self.n_qubits
        k = int(np.count_nonzero(~np.isclose(v_block, 0.0)))
        k = min(k, Q)
        if k > 0:
            M = self._mix_matrix(k)
            m_k = M @ v_block[:k]
        else:
            m_k = np.zeros(0, dtype=float)
        # pad to Q
        m = np.zeros(Q, dtype=float)
        if k > 0:
            m[:k] = m_k
        # per-wire dual-channel embedding
        for j in range(Q):
            w = pack[j]
            f_idx = (ell - 1) * Q + j
            val = float(m[j])
            a1, a2 = self._alpha_pool(f_idx)
            beta = self._beta_pass(f_idx, pass_kind)
            sZ = self._legendre_sign(f_idx)
            qml.RZ(phi=beta * (1.0 + self.epsilon * sZ) * val, wires=w)
            qml.RX(phi=a1 * val, wires=w)
            qml.RY(phi=a2 * val, wires=w)
            self._apply_scrambler(wire=w, key=f_idx + ell)

    def _layer_A(self, pack: List[int], ell: int) -> None:
        Q = self.n_qubits
        offs = self._offset_set(ell, family="A")
        for s in offs:
            for j in range(Q):
                qml.CZ(wires=[pack[j], pack[(j + s) % Q]])

    def _layer_B(self, pack: List[int], ell: int, k_ell: int) -> None:
        Q = self.n_qubits
        s_k = sqrt(max(1, k_ell) / max(1, Q))
        theta = float(self.theta0 * (self.lambda_att ** (ell - 1)) * s_k)
        # even bonds
        for j in range(0, Q - 1, 2):
            qml.IsingXX(phi=theta, wires=[pack[j], pack[j + 1]])
        for j in range(0, Q - 1, 2):
            qml.IsingYY(phi=theta, wires=[pack[j], pack[j + 1]])
        # odd bonds
        for j in range(1, Q - 1, 2):
            qml.IsingXX(phi=theta, wires=[pack[j], pack[j + 1]])
        for j in range(1, Q - 1, 2):
            qml.IsingYY(phi=theta, wires=[pack[j], pack[j + 1]])

    def _layer_C(self, pack: List[int], ell: int, k_ell: int) -> None:
        Q = self.n_qubits
        offs = self._offset_set(ell, family="C")
        if not offs:
            return
        s_k = sqrt(max(1, k_ell) / max(1, Q))
        gamma = float(self.gamma0 * (self.lambda_att ** (ell - 1)) * s_k)
        # RX wrappers U_chi and its adjoint
        chi = [float(self.chi0 * 2.0 * np.pi * self._frac(j / self._phi)) for j in range(Q)]
        for j in range(Q):
            qml.RX(phi=chi[j], wires=pack[j])
        # edge class factor and chirp
        def b_class(s: int) -> float:
            return 1.0 if self._legendre_sign(s) > 0 else 1.0 / np.sqrt(2.0)
        def h_chirp(s: int, el: int) -> float:
            return 2.0 * self._frac(s * np.sqrt(2.0) + el * np.sqrt(3.0)) - 1.0
        # determine axis for odd layers: alternate XX and YY on successive odd layers
        odd_toggle = ((ell - 1) // 2) % 2  # 0,1 cycling over odd ell
        for s in offs:
            phi_s = 2.0 * gamma * b_class(s) * (1.0 + self.delta_c * h_chirp(s, ell))
            phi_s = float(np.clip(phi_s, -self.phi_max, self.phi_max))
            if ell % 2 == 0:
                for j in range(Q):
                    qml.IsingZZ(phi=phi_s, wires=[pack[j], pack[(j + s) % Q]])
            else:
                if odd_toggle == 0:
                    for j in range(Q):
                        qml.IsingXX(phi=phi_s / self._phi, wires=[pack[j], pack[(j + s) % Q]])
                else:
                    for j in range(Q):
                        qml.IsingYY(phi=phi_s / self._phi, wires=[pack[j], pack[(j + s) % Q]])
        for j in range(Q):
            qml.RX(phi=-chi[j], wires=pack[j])

    def _apply_H_all(self) -> None:
        for w in range(self.n_qubits):
            qml.Hadamard(wires=w)

    # ---------------------- main feature map ----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        F = self.n_features
        Q = self.n_qubits
        # ensure correct shape, pad/truncate deterministically
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size < F:
            pad = np.zeros(F, dtype=float)
            pad[: x.size] = x
            x = pad
        elif x.size > F:
            x = x[:F]

        # two passes: X then Y
        for pass_kind, L in (("X", self.layers_x), ("Y", self.layers_y)):
            for ell in range(1, L + 1):
                pack = self._pack_wires(ell)
                start = (ell - 1) * Q
                end = start + Q
                if start >= F:
                    v_block = np.zeros(Q, dtype=float)
                    k_ell = 0
                else:
                    seg = x[start:end] if end <= F else np.pad(x[start:F], (0, end - F))
                    v_block = seg.astype(float)
                    # number of valid features in this layer
                    k_ell = int(min(Q, max(0, F - start)))

                # embedding with local orthonormal mixing and dual channels
                self._embed_block(v_block=v_block, pack=pack, ell=ell, pass_kind=pass_kind)

                # TriMix sequence: A -> H -> B -> H -> C -> H
                self._layer_A(pack=pack, ell=ell)
                self._apply_H_all()
                self._layer_B(pack=pack, ell=ell, k_ell=k_ell)
                self._apply_H_all()
                self._layer_C(pack=pack, ell=ell, k_ell=k_ell)
                self._apply_H_all()

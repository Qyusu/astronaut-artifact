import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Optional


class LFSRTriadHDCTDyadicDitherFeatureMap(BaseFeatureMap):
    """LFSR‑Triad H/DCT + EC‑Dyadic‑Dither feature map (device‑agnostic, scalable H_{2^m}).

    Key ideas implemented:
    - Walsh/Hadamard codebook H_{2^m} with triad rows (r, r⊕g1, r⊕g2), g1=2^{m-2}, g2=2^{m-1}
    - Deterministic balanced column selection S (|S|=80) across two high-bit classes
    - Layer-wise orthonormal mixers Q_ell alternating (H_64 ⊕ H_16) and orthonormal DCT-80
    - Dithered single-qubit rotations with incommensurate frequencies
    - Dyadic entanglers with 3-color block scheduling and deterministic wrap handling

    Args:
        n_qubits (int): Number of qubits (dynamic; implementation scales to any n).
        layers (Optional[int], optional): Circuit depth (number of layers). If None, set as
            ceil(rho * 80 / (3 * n_qubits)). Defaults to None.
        rho (float, optional): Depth multiplier for the default depth rule. Defaults to 1.0.
        lambda_ (float, optional): Dithering center multiplier for single-qubit angles. Defaults to 0.38.
        epsilon (float, optional): Dithering guard band (0<epsilon<0.5). Defaults to 0.08.
        theta0 (float, optional): Base two-qubit angle scale. Defaults to np.pi/40.
    """

    def __init__(
        self,
        n_qubits: int,
        layers: Optional[int] = None,
        rho: float = 1.0,
        lambda_: float = 0.38,
        epsilon: float = 0.08,
        theta0: float = np.pi / 40.0,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.rho: float = float(rho)
        self.lambda_: float = float(lambda_)
        self.epsilon: float = float(epsilon)
        self.theta0: float = float(theta0)

        # Walsh space size (device-agnostic scaling)
        self.m: int = int(np.ceil(np.log2(max(128, self.n_qubits))))
        self.N: int = 1 << self.m
        self.g1: int = 1 << (self.m - 2)
        self.g2: int = 1 << (self.m - 1)

        # Triad row permutation multiplier Π_m(q) = (a*q) mod 2^m
        self._pi_mul: int = 73  # fixed odd; gcd(73, 2^m)=1 for all m

        # Depth schedule
        if layers is None:
            # L ≈ ceil(rho * |S| / (3 n)) as in design
            L = int(np.ceil(self.rho * 80.0 / max(1.0, 3.0 * self.n_qubits)))
            self.layers: int = max(1, L)
        else:
            self.layers: int = max(1, int(layers))

        # Dyadic entangler Δ schedule: powers of two up to floor(n/4), fallback to [1]
        self.delta_schedule: List[int] = self._default_delta_schedule(self.n_qubits)

        # Precompute transforms for Q_ell
        self._H64: np.ndarray = self._hadamard_sylvester(64)
        self._H16: np.ndarray = self._hadamard_sylvester(16)
        self._Hblock80: np.ndarray = self._block_diag(self._H64, self._H16)  # (64 ⊕ 16)
        self._DCT80: np.ndarray = self._orthonormal_dct2(80)

        # Column selection S (|S|=80) balanced across high-bit classes of H_{2^m}
        self.S: List[int] = self._build_balanced_S(self.N, self.m, total=80)
        self._inv_sqrt_S: float = 1.0 / np.sqrt(len(self.S))

        # Incommensurate frequencies for dithering
        self._alpha_Z: float = np.sqrt(2.0)
        self._alpha_X: float = (1.0 + np.sqrt(5.0)) / 2.0  # golden ratio φ
        self._alpha_Y: float = np.sqrt(3.0)

        # Deterministic pseudo-LFSR (LCG fallback) sequence for layer seeds in [0, N)
        self._row_seeds: List[int] = self._build_layer_seeds(self.layers, self.N)

    # ------------------------ public circuit ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map.
        The input data is a sample compressed to 80 features in [0,1].

        Args:
            x (np.ndarray): input data shape (80,).
        """
        vec = np.asarray(x, dtype=float).reshape(-1)
        if vec.size != 80:
            raise ValueError("Input x must have shape (80,)")

        n = self.n_qubits
        for ell in range(1, self.layers + 1):
            # Orthogonal mixer Q_ell
            y = self._apply_Q(ell=ell, v=vec)

            # Per-layer dither coefficients c_A(ell)
            cZ = self._layer_coeff(ell=ell, alpha=self._alpha_Z)
            cX = self._layer_coeff(ell=ell, alpha=self._alpha_X)
            cY = self._layer_coeff(ell=ell, alpha=self._alpha_Y)

            # Single-qubit rotations using triad rows
            base_seed = self._row_seeds[ell - 1]
            for q in range(n):
                rZ = base_seed ^ self._pi_index(q)
                rX = rZ ^ self.g1
                rY = rZ ^ self.g2

                # Inner products <c_r, y>
                vz = self._codebook_dot(r=rZ, y=y)
                vx = self._codebook_dot(r=rX, y=y)
                vy = self._codebook_dot(r=rY, y=y)

                # Rotation angles
                thZ = cZ * vz
                thX = cX * vx
                thY = cY * vy

                # Apply in Y, X, Z order (orthogonal axes)
                qml.RY(phi=thY, wires=q)
                qml.RX(phi=thX, wires=q)
                qml.RZ(phi=thZ, wires=q)

            # Dyadic entangler with 3-color scheduling + wrap handling
            Delta = self.delta_schedule[(ell - 1) % len(self.delta_schedule)]
            theta_ent = self.theta0 / np.sqrt(1.0 + float(Delta))
            phi_ent = 2.0 * theta_ent  # IsingZZ(phi) = exp(-i phi/2 Z_i Z_j)

            if Delta > 0:
                # Non-wrap edges (matchings by 3-color blocks)
                color_edges = {0: [], 1: [], 2: []}
                for i in range(0, max(0, n - Delta)):
                    j = i + Delta
                    col = (i // (2 * Delta)) % 3
                    color_edges[col].append((i, j))
                # Apply edges per color as parallel matchings
                for col in (0, 1, 2):
                    for (i, j) in color_edges[col]:
                        if col == 1:
                            qml.H(wires=i)
                            qml.IsingZZ(phi=phi_ent, wires=[i, j])
                            qml.H(wires=i)
                        elif col == 2:
                            qml.H(wires=j)
                            qml.IsingZZ(phi=phi_ent, wires=[i, j])
                            qml.H(wires=j)
                        else:
                            qml.IsingZZ(phi=phi_ent, wires=[i, j])

                # Wrap edges handled deterministically in a micro-sublayer
                for i in range(max(0, n - Delta), n):
                    j = (i + Delta) % n
                    col = (i // (2 * Delta)) % 3
                    if col == 1:
                        qml.H(wires=i)
                        qml.IsingZZ(phi=phi_ent, wires=[i, j])
                        qml.H(wires=i)
                    elif col == 2:
                        qml.H(wires=j)
                        qml.IsingZZ(phi=phi_ent, wires=[i, j])
                        qml.H(wires=j)
                    else:
                        qml.IsingZZ(phi=phi_ent, wires=[i, j])

    # ------------------------ helpers: mixers ------------------------
    def _apply_Q(self, ell: int, v: np.ndarray) -> np.ndarray:
        # Q_ell = D_ell P_ell T_ell P'_ell D'_ell, with T alternating between H(64)⊕H(16) and DCT-80
        # Apply right-to-left on the vector
        # D' (sign flips)
        Dp = self._diag_signs(ell=ell, which='post')
        y = Dp * np.asarray(v, dtype=float)
        # P' (permutation)
        Pp = self._perm80(ell=ell, which='post')
        y = y[Pp]
        # T (orthonormal)
        if (ell % 2) == 0:
            y = self._Hblock80 @ y
        else:
            y = self._DCT80 @ y
        # P (permutation)
        P = self._perm80(ell=ell, which='pre')
        y = y[P]
        # D (sign flips)
        D = self._diag_signs(ell=ell, which='pre')
        y = D * y
        return y

    def _diag_signs(self, ell: int, which: str) -> np.ndarray:
        # Deterministic ±1 diagonal based on simple parity rules; orthonormal (involutory)
        rng = 0x9E3779B1 if which == 'pre' else 0x85EBCA77
        idx = np.arange(80, dtype=np.int64)
        val = (idx + 11 * ell + (rng & 63)) * (7 * ell + 3)
        # parity of popcount(val) computed safely for numpy integers
        bits = np.array([int(int(v).bit_count() & 1) for v in val.tolist()], dtype=np.int64)
        signs = 1.0 - 2.0 * bits.astype(float)
        return signs

    def _perm80(self, ell: int, which: str) -> np.ndarray:
        # Multiplicative permutation with additive offset (coprime a with 80)
        a = 33 if which == 'pre' else 49  # gcd(33,80)=gcd(49,80)=1
        b = (17 * ell) % 80 if which == 'pre' else (29 * ell) % 80
        base = np.arange(80, dtype=np.int64)
        return (a * base + b) % 80

    # ------------------------ helpers: codebook ------------------------
    def _build_balanced_S(self, N: int, m: int, total: int = 80) -> List[int]:
        # Partition by two high bits (m-1, m-2); choose total/4 per class via LCS spread
        s_per = total // 4
        S: List[int] = []
        for a in (0, 1):
            for b in (0, 1):
                cls = [j for j in range(N) if (((j >> (m - 1)) & 1) == a) and (((j >> (m - 2)) & 1) == b)]
                m_ab = len(cls)  # = 2^{m-2}
                step = 1 + (m_ab // max(1, s_per))
                if (step % 2) == 0:
                    step += 1  # odd stride
                offset = (5 * (a + 2 * b) + 17) % m_ab
                for k in range(s_per):
                    idx = (offset + k * step) % m_ab
                    S.append(cls[idx])
        return S  # length 80

    def _walsh_entry(self, r: int, j: int) -> int:
        # Sylvester-Walsh entry: (-1)^{popcount(r & j)}
        return 1 if ((r & j).bit_count() % 2 == 0) else -1

    def _codebook_dot(self, r: int, y: np.ndarray) -> float:
        # <c_r, y> with c_r = (1/sqrt(|S|)) * H_N[r, S]
        acc = 0.0
        for pos, j in enumerate(self.S):
            acc += self._walsh_entry(r, j) * float(y[pos])
        return self._inv_sqrt_S * acc

    def _pi_index(self, q: int) -> int:
        return (self._pi_mul * int(q)) % self.N

    def _layer_coeff(self, ell: int, alpha: float) -> float:
        frac = alpha * float(ell)
        frac -= np.floor(frac)
        return self.lambda_ * np.pi * (self.epsilon + (1.0 - 2.0 * self.epsilon) * frac)

    # ------------------------ helpers: transforms ------------------------
    def _hadamard_sylvester(self, n: int) -> np.ndarray:
        H = np.array([[1.0]], dtype=float)
        k = 1
        while k < n:
            H = np.block([[H, H], [H, -H]])
            k *= 2
        return H / np.sqrt(n)

    def _block_diag(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        nA, nB = A.shape[0], B.shape[0]
        M = np.zeros((nA + nB, nA + nB), dtype=float)
        M[:nA, :nA] = A
        M[nA:, nA:] = B
        return M

    def _orthonormal_dct2(self, n: int) -> np.ndarray:
        # Orthonormal DCT-II matrix (rows k=0..n-1)
        k = np.arange(n, dtype=float)[:, None]
        m = np.arange(n, dtype=float)[None, :]
        mat = np.cos(np.pi / n * (m + 0.5) * k)
        mat[0, :] *= np.sqrt(1.0 / n)
        mat[1:, :] *= np.sqrt(2.0 / n)
        return mat

    # ------------------------ helpers: seeds ------------------------
    def _build_layer_seeds(self, L: int, N: int) -> List[int]:
        # Deterministic LCG fallback (acts like an LFSR-style sequencer in Z_{2^m})
        a = 1103515245  # odd multiplier
        c = 12345
        state = 1
        seeds: List[int] = []
        mask = N - 1  # since N=2^m
        for _ in range(L):
            state = (a * state + c) & mask
            seeds.append(state)
        return seeds

    # ------------------------ helpers: Δ schedule ------------------------
    def _default_delta_schedule(self, n: int) -> List[int]:
        max_delta = int(np.floor(n / 4))
        if max_delta <= 0:
            return [1]
        deltas = []
        d = 1
        while d <= max_delta:
            deltas.append(d)
            d <<= 1
        return deltas

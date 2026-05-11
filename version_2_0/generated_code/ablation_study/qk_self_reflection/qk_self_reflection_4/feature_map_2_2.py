import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import gcd
from typing import Dict, List, Tuple


class CWHIPDCT3AECZZFeatureMap(BaseFeatureMap):
    """C‑WHIP‑DCT‑3A with Edge‑Colored ZZ (ECZZ) — QFIM‑Aware, RM‑Ready Refinement.

    Deterministic, non‑trainable feature map:
      - Orthonormal DCT‑II projection with balanced ±1 chirp per layer.
      - Three local axes per qubit (RZ → RY → RX) with small‑phase scales and mild depth decay.
      - Edge‑colored ZZ entanglers (even/odd/skip bonds) with conservative angles and mild decay.

    Args:
        n_qubits (int): number of qubits Q.
        c0 (float, optional): base encoding scale for Z axis. Defaults to 0.06.
        rot_decay (float, optional): per‑layer decay for rotation scales κ_ℓ = rot_decay**(ℓ−1). Defaults to 0.96.
        ent_decay (float, optional): per‑layer decay for entanglers η_ℓ = ent_decay**(ℓ−1). Defaults to 0.98.
        ent_base (float, optional): base ZZ angle for even/odd bonds (radians). Defaults to np.pi/18.
        ent_skip_frac (float, optional): skip‑bond strength as fraction of ent_base. Defaults to 0.5.
        sign_flip (bool, optional): alternate entangler sign every macro‑cycle of 3 layers. Defaults to True.
        s_y (int, optional): DCT row stride for Y axis. Defaults to 37.
        s_x (int, optional): DCT row stride for X axis. Defaults to 53.
        q_chirp (int, optional): coprime multiplier for chirp shift per layer. Defaults to 7.
    """

    def __init__(
        self,
        n_qubits: int,
        c0: float = 0.06,
        rot_decay: float = 0.96,
        ent_decay: float = 0.98,
        ent_base: float = np.pi / 18.0,
        ent_skip_frac: float = 0.5,
        sign_flip: bool = True,
        s_y: int = 37,
        s_x: int = 53,
        q_chirp: int = 7,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.c0: float = float(c0)
        self.rot_decay: float = float(rot_decay)
        self.ent_decay: float = float(ent_decay)
        self.ent_base: float = float(ent_base)
        self.ent_skip_frac: float = float(ent_skip_frac)
        self.sign_flip: bool = bool(sign_flip)
        self.s_y: int = int(s_y)
        self.s_x: int = int(s_x)
        self.q_chirp: int = int(q_chirp)

        # constants
        self.N: int = 80  # PCA-reduced input dimension
        self._two_pi: float = 2.0 * np.pi
        self._inv_sqrt2: float = 1.0 / np.sqrt(2.0)

        # Ensure coprime strides with N=80 for deterministic full coverage
        if gcd(self.s_y, self.N) != 1:
            self.s_y = 37
        if gcd(self.s_x, self.N) != 1:
            self.s_x = 53
        if gcd(self.q_chirp, self.N) != 1:
            self.q_chirp = 7 if gcd(7, self.N) == 1 else 11

        # Orthonormal DCT-II matrix (80x80)
        self.C: np.ndarray = self._dct2_orthonormal(self.N)

        # Chirp block cycle (balanced ±1 patterns)
        self._chirp_cycle: List[int] = [40, 20, 16, 10, 8, 5, 4, 2]
        self._chirp_bases: Dict[int, np.ndarray] = {
            t: self._build_balanced_block_pattern(t) for t in self._chirp_cycle
        }

    # ---------------------
    # Utilities
    # ---------------------
    def _dct2_orthonormal(self, N: int) -> np.ndarray:
        C = np.empty((N, N), dtype=float)
        n = np.arange(N, dtype=float)
        C[0, :] = 1.0 / np.sqrt(N)
        scale = np.sqrt(2.0 / N)
        for k in range(1, N):
            C[k, :] = scale * np.cos(np.pi * (n + 0.5) * (k / N))
        return C

    def _build_balanced_block_pattern(self, t: int) -> np.ndarray:
        # Build a length-N vector with alternating blocks of size up to t,
        # exactly N/2 entries of +1 and N/2 entries of -1.
        N = self.N
        half = N // 2
        out: List[int] = []
        sign = 1
        pos = 0
        neg = 0
        while len(out) < N:
            rem = N - len(out)
            if sign > 0:
                cap = half - pos
            else:
                cap = half - neg
            if cap <= 0:
                sign *= -1
                continue
            blk = min(t, cap, rem)
            out.extend([sign] * blk)
            if sign > 0:
                pos += blk
            else:
                neg += blk
            sign *= -1
        return np.asarray(out, dtype=float)

    def _chirp_vector(self, layer: int) -> np.ndarray:
        # Determine chirp vector d^(ℓ) by cycling base patterns and applying a coprime shift.
        t = self._chirp_cycle[(layer - 1) % len(self._chirp_cycle)]
        base = self._chirp_bases[t]
        r = ((layer - 1) * self.q_chirp) % self.N
        return np.roll(base, r)

    def _rotation_scales(self, layer: int) -> Tuple[float, float, float]:
        # κ_ℓ = rot_decay^(ℓ−1); axis scales: c_z = c0 κ, c_y = (c0/√2) κ, c_x = (c0/2) κ
        kappa = self.rot_decay ** (layer - 1)
        c_z = self.c0 * kappa
        c_y = (self.c0 * self._inv_sqrt2) * kappa
        c_x = (self.c0 * 0.5) * kappa
        return c_z, c_y, c_x

    def _eczz_bonds(self, Q: int, layer: int) -> List[Tuple[int, int]]:
        # Edge-colored bonds per layer: even, odd, or skip.
        bonds: List[Tuple[int, int]] = []
        phase = layer % 3
        if phase in (0, 1):
            # linear nearest-neighbor bonds by parity
            parity = 0 if phase == 0 else 1
            for i in range(Q):
                if (i % 2) == parity:
                    j = (i + 1) % Q
                    a, b = (i, j) if i < j else (j, i)
                    if a != b and (a, b) not in bonds:
                        bonds.append((a, b))
        else:
            # skip bonds: chord across ring
            s = Q // 2
            seen = set()
            for i in range(Q):
                j = (i + s) % Q
                a, b = (i, j) if i < j else (j, i)
                if a != b and (a, b) not in seen:
                    seen.add((a, b))
                    bonds.append((a, b))
        return bonds

    def _eczz_angle(self, layer: int) -> float:
        # ϕ_ℓ with mild decay and optional deterministic sign alternation
        eta = self.ent_decay ** (layer - 1)
        phase = layer % 3
        base = self.ent_base if phase in (0, 1) else (self.ent_base * self.ent_skip_frac)
        phi = base * eta
        if self.sign_flip:
            # flip sign every macro-cycle of 3 layers
            sgn = -1.0 if ((layer - 1) // 3) % 2 == 1 else 1.0
            phi *= sgn
        return phi

    # ---------------------
    # Feature map circuit
    # ---------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Prepare centered input x̃ ∈ R^80
        xv = np.asarray(x, dtype=float).reshape(-1)
        if xv.size < self.N:
            xv = np.pad(xv, (0, self.N - xv.size))
        elif xv.size > self.N:
            xv = xv[: self.N]
        x_tilde = xv - 0.5

        Q = self.n_qubits
        L = int(np.ceil(self.N / max(1, Q)))

        for layer in range(1, L + 1):
            # layer-dependent chirp vector over features (columns)
            d = self._chirp_vector(layer)  # shape (80,)
            c_z, c_y, c_x = self._rotation_scales(layer)

            for q in range(Q):
                # base row index and per-axis strides (0-based)
                base_idx = ((layer - 1) * Q + q) % self.N
                r_z = base_idx
                r_y = (base_idx + self.s_y) % self.N
                r_x = (base_idx + self.s_x) % self.N

                # chirped DCT rows: (C D)_{row,:} -> elementwise multiply by d
                pz = self.C[r_z, :] * d
                py = self.C[r_y, :] * d
                px = self.C[r_x, :] * d

                theta_z = self._two_pi * c_z * float(np.dot(pz, x_tilde))
                theta_y = self._two_pi * c_y * float(np.dot(py, x_tilde))
                theta_x = self._two_pi * c_x * float(np.dot(px, x_tilde))

                # local three-axis block: RZ -> RY -> RX
                qml.RZ(phi=theta_z, wires=q)
                qml.RY(phi=theta_y, wires=q)
                qml.RX(phi=theta_x, wires=q)

            # Edge-colored ZZ entanglers for this layer
            phi = self._eczz_angle(layer)
            bonds = self._eczz_bonds(Q, layer)
            for (i, j) in bonds:
                qml.IsingZZ(phi=phi, wires=[i, j])

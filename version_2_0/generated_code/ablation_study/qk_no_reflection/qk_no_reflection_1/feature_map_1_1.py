import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import List, Optional


class LDPairFeatureMap(BaseFeatureMap):
    """LD-PAIR: Legendre-Dithered Re-Upload with Sparse Data-Pair RZZ Injection.

    - Two-pass, time-separated re-uploads over all features (Pass A: RX,RZ; Pass B: RY,RZ)
    - Deterministic Legendre micro-dither per axis to decorrelate spectra
    - Odd-layer sparse data-dependent RZZ injections via co-prime matchings
    - Odd-layer mixers: circulant-expander CZ with co-prime steps
    - Even-layer mixers: Ising-XY brickwork with iSWAP-family parameter
    - Global Hadamards after mixers, fixed S/T scramblers, co-prime wire permutations

    Args:
        n_qubits (int): number of qubits
        dither_eps (float, optional): Micro-dither strength epsilon. Defaults to 1/8.
        phi_xy (float, optional): IsingXY coupling angle (iSWAP family). Defaults to -pi.
        gamma_rzz (float, optional): ZZ injection strength. Defaults to pi/4.
        permute (bool, optional): Apply co-prime cyclic permutation between layers. Defaults to True.
        use_rzz (bool, optional): Enable sparse RZZ injections on odd layers. Defaults to True.
        odd_steps (Optional[List[int]], optional): Step sizes for odd-layer CZ expander. Defaults to [1, 3, 4] filtered by gcd(step,Q)=1.

    Notes:
        - Designed for inputs normalized to [0,1] with nominal dimensionality F=80, but works for any F=len(x).
        - No trainable parameters; all angles linear in data.
    """

    def __init__(
        self,
        n_qubits: int,
        dither_eps: float = 1.0 / 8.0,
        phi_xy: float = -np.pi,
        gamma_rzz: float = np.pi / 4.0,
        permute: bool = True,
        use_rzz: bool = True,
        odd_steps: Optional[List[int]] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.eps: float = float(dither_eps)
        self.phi_xy: float = float(phi_xy)
        self.gamma: float = float(gamma_rzz)
        self.permute: bool = bool(permute)
        self.use_rzz: bool = bool(use_rzz)

        # constants
        self.P: int = 89  # prime for Legendre micro-dither
        self.alpha_A: float = np.pi / 2.0
        self.beta_A: float = np.pi
        self.alpha_B: float = np.pi / np.sqrt(2.0)
        self.beta_B: float = np.pi / np.sqrt(3.0)

        # co-prime steps w.r.t. Q for matchings/permutations
        coprimes = [s for s in range(1, self.n_qubits) if math.gcd(s, self.n_qubits) == 1]
        self.coprime_steps: List[int] = coprimes if len(coprimes) > 0 else [1]

        # step set for odd-layer CZ expander (filtered to be coprime to Q)
        default_steps = [1, 3, 4] if odd_steps is None else list(odd_steps)
        self.odd_steps: List[int] = [s for s in default_steps if math.gcd(s % self.n_qubits, self.n_qubits) == 1]
        if len(self.odd_steps) == 0:
            self.odd_steps = [self.coprime_steps[0]]

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of LD-PAIR feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (F,), typically F=80 with values in [0,1].
        """
        Q = self.n_qubits
        F = int(x.size)
        L0 = int(math.ceil(F / Q)) if Q > 0 else 0
        L = 2 * L0 if L0 > 0 else 2  # ensure at least two layers even if F=0

        # Helper: Legendre symbol mapped to {+1,-1}; map 0 -> +1 deterministically
        def legendre_pm(n: int, p: int) -> int:
            n_mod = n % p
            if n_mod == 0:
                return 1
            r = pow(n_mod, (p - 1) // 2, p)
            if r == 1:
                return 1
            if r == p - 1:
                return -1
            return 1

        # Axis-specific kappa
        def kappa_x(ell: int) -> int:
            return 2 * ell - 1

        def kappa_y(ell: int) -> int:
            return 3 * ell

        def kappa_z(ell: int) -> int:
            return 5 * ell

        def kappa_zp(ell: int) -> int:
            return 7 * ell

        # Dither coefficient c_a(ell,f) in {+1,-1}
        def c_dither(axis: str, ell_eff: int, f_idx: int) -> int:
            if axis == "x":
                return legendre_pm(f_idx + kappa_x(ell_eff), self.P)
            if axis == "y":
                return legendre_pm(f_idx + kappa_y(ell_eff), self.P)
            if axis == "z":
                return legendre_pm(f_idx + kappa_z(ell_eff), self.P)
            if axis == "zp":
                return legendre_pm(f_idx + kappa_zp(ell_eff), self.P)
            return 1

        # Feature index mapping for a given layer and wire (0-based)
        def feature_index(layer: int, wire: int) -> Optional[int]:
            if layer <= L0:
                idx = (layer - 1) * Q + wire
            else:
                idx = (layer - L0 - 1) * Q + wire
            return idx if 0 <= idx < F else None

        # Build odd-layer co-prime matching pairs using a given step (disjoint)
        def matching_pairs(step: int) -> List[tuple]:
            visited = [False] * Q
            pairs = []
            for u in range(Q):
                if visited[u]:
                    continue
                v = (u + step) % Q
                if u == v or visited[v]:
                    visited[u] = True
                    continue
                pairs.append((u, v))
                visited[u] = True
                visited[v] = True
            return pairs

        # Layer loop
        for ell in range(1, L + 1):
            # E_ell: data upload with micro-dither
            if ell <= L0:
                # Pass A: RX then RZ
                for j in range(Q):
                    f_idx = feature_index(ell, j)
                    if f_idx is None:
                        continue
                    x_f = float(x[f_idx])
                    cx = c_dither("x", ell, f_idx)
                    cz = c_dither("z", ell, f_idx)
                    theta_rx = self.alpha_A * (1.0 + self.eps * cx) * x_f
                    theta_rz = self.beta_A * (1.0 + self.eps * cz) * x_f
                    qml.RX(phi=theta_rx, wires=j)
                    qml.RZ(phi=theta_rz, wires=j)
            else:
                # Pass B: RY then RZ with z'
                ellB = ell - L0
                for j in range(Q):
                    f_idx = feature_index(ell, j)
                    if f_idx is None:
                        continue
                    x_f = float(x[f_idx])
                    cy = c_dither("y", ellB, f_idx)
                    czp = c_dither("zp", ellB, f_idx)
                    theta_ry = self.alpha_B * (1.0 + self.eps * cy) * x_f
                    theta_rz2 = self.beta_B * (1.0 + self.eps * czp) * x_f
                    qml.RY(phi=theta_ry, wires=j)
                    qml.RZ(phi=theta_rz2, wires=j)

            # D_ell: fixed S/T scramblers
            for j in range(Q):
                if (j + ell) % 3 == 0:
                    qml.S(wires=j)
                elif (j + 2 * ell) % 5 == 0:
                    qml.T(wires=j)
                else:
                    pass  # identity

            # J_ell: sparse data-dependent RZZ injection on odd layers
            if self.use_rzz and (ell % 2 == 1) and Q >= 2:
                delta = self.coprime_steps[((ell - 1) // 2) % len(self.coprime_steps)]
                for (u, v) in matching_pairs(delta):
                    fu = feature_index(ell, u)
                    fv = feature_index(ell, v)
                    xu = float(x[fu]) if fu is not None else 0.0
                    xv = float(x[fv]) if fv is not None else 0.0
                    s_uv = legendre_pm(u + ell, self.P)
                    t_uv = legendre_pm(v + 2 * ell, self.P)
                    angle = self.gamma * (s_uv * xu + t_uv * xv)
                    if angle != 0.0:
                        qml.IsingZZ(phi=angle, wires=[u, v])

            # M_ell: mixers
            if ell % 2 == 1:
                # Odd: circulant-expander CZ with co-prime steps
                added = set()
                for step in self.odd_steps:
                    s = step % Q if Q > 0 else 0
                    if s == 0:
                        continue
                    for u in range(Q):
                        v = (u + s) % Q
                        a, b = (u, v) if u < v else (v, u)
                        if a == b:
                            continue
                        if (a, b) in added:
                            continue
                        qml.CZ(wires=[a, b])
                        added.add((a, b))
            else:
                # Even: Ising-XY brickwork, alternating offset
                offset = (ell // 2) % 2
                start = offset if Q > 1 else 0
                for k in range(start, max(Q - 1, 0), 2):
                    qml.IsingXY(phi=self.phi_xy, wires=[k, k + 1])

            # Global H after mixer
            for j in range(Q):
                qml.Hadamard(wires=j)

            # Co-prime permutation between layers (optional)
            if self.permute and Q >= 2:
                step_perm = self.coprime_steps[(ell - 1) % len(self.coprime_steps)]
                permutation = [((j + step_perm) % Q) for j in range(Q)]
                qml.Permute(permutation=permutation, wires=list(range(Q)))

import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from typing import List, Optional


class TriMixZZFeatureMap(BaseFeatureMap):
    """TriMix‑ZZ: Three‑Cycle Parity–Exchange–ZZ Kernel with Micro‑Dithered Re‑Uploads.

    - Two-pass re-upload: Pass A (RX,RZ) then Pass B (RY,RZ) with Legendre micro-dither.
    - Mixer cycle per layer ell: A (CZ expander), B (Ising-XY brickwork), C (ZZ expander).
    - Global H applied after each mixer; fixed S/T scramblers after uploads; optional co-prime permutations.

    Args:
        n_qubits (int): number of qubits
        dither_eps (float, optional): Micro-dither epsilon. Defaults to 1/8.
        phi_xy (float, optional): IsingXY coupling angle. Defaults to -pi (iSWAP family).
        theta_zz (float, optional): ZZ expander angle. Defaults to pi/4.
        permute (bool, optional): Apply co-prime cyclic permutation between layers. Defaults to True.
        cz_steps (Optional[List[int]], optional): Circulant step set for CZ expander. Defaults to first few coprimes.
        zz_steps (Optional[List[int]], optional): Circulant step set for ZZ expander. Defaults to next few coprimes.

    Notes:
        - Works for any number of qubits and any input dimensionality F=len(x).
        - No trainable parameters; all angles linear in data.
    """

    def __init__(
        self,
        n_qubits: int,
        dither_eps: float = 1.0 / 8.0,
        phi_xy: float = -np.pi,
        theta_zz: float = np.pi / 4.0,
        permute: bool = True,
        cz_steps: Optional[List[int]] = None,
        zz_steps: Optional[List[int]] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.eps: float = float(dither_eps)
        self.phi_xy: float = float(phi_xy)
        self.theta_zz: float = float(theta_zz)
        self.permute: bool = bool(permute)

        # constants for uploads
        self.P: int = 89  # prime for Legendre dither
        self.alpha_A: float = np.pi / 2.0
        self.beta_A: float = np.pi
        self.alpha_B: float = np.pi / np.sqrt(2.0)
        self.beta_B: float = np.pi / np.sqrt(3.0)

        # precompute coprime steps with respect to Q
        coprimes = [s for s in range(1, max(1, self.n_qubits)) if math.gcd(s, max(1, self.n_qubits)) == 1]
        self.coprime_steps: List[int] = coprimes if len(coprimes) > 0 else [1]

        # choose expander step sets
        if cz_steps is None:
            # take first up to 3 coprime steps
            self.cz_steps: List[int] = self.coprime_steps[:3]
        else:
            self.cz_steps = [int(s) for s in cz_steps]
        self.cz_steps = [s for s in self.cz_steps if self.n_qubits == 1 or math.gcd(s % self.n_qubits, self.n_qubits) == 1]
        if len(self.cz_steps) == 0:
            self.cz_steps = [self.coprime_steps[0]]

        if zz_steps is None:
            # take next up to 3 coprimes not used by CZ
            remain = [s for s in self.coprime_steps if s not in self.cz_steps]
            self.zz_steps: List[int] = remain[:3] if len(remain) > 0 else [self.coprime_steps[0]]
        else:
            self.zz_steps = [int(s) for s in zz_steps]
        self.zz_steps = [s for s in self.zz_steps if self.n_qubits == 1 or math.gcd(s % self.n_qubits, self.n_qubits) == 1]
        if len(self.zz_steps) == 0:
            # ensure non-empty
            self.zz_steps = [self.coprime_steps[0]]

    def feature_map(self, x: np.ndarray) -> None:
        """Create the TriMix‑ZZ quantum feature map circuit.

        Args:
            x (np.ndarray): input data shape is (F,), typically F=80 with values in [0,1].
        """
        Q = self.n_qubits
        F = int(x.size)
        L0 = int(math.ceil(F / Q)) if Q > 0 else 0
        L = 2 * L0 if L0 > 0 else 2  # ensure at least two layers

        # Legendre symbol mapped to +/-1, map 0 -> +1 deterministically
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

        # axis-dependent kappa schedules
        def kappa_x(ell: int) -> int:
            return 2 * ell - 1

        def kappa_y(ell: int) -> int:
            return 3 * ell

        def kappa_z(ell: int) -> int:
            return 5 * ell

        def kappa_zp(ell: int) -> int:
            return 7 * ell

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

        # feature index for layer (1-based) and wire j (0-based)
        def feature_index(layer: int, wire: int) -> Optional[int]:
            if layer <= L0:
                idx = (layer - 1) * Q + wire
            else:
                idx = (layer - L0 - 1) * Q + wire
            return idx if 0 <= idx < F else None

        def add_circulant_edges(steps: List[int]) -> None:
            if Q < 2:
                return
            added = set()
            for step in steps:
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

        def add_circulant_zz(steps: List[int]) -> None:
            if Q < 2:
                return
            added = set()
            for step in steps:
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
                    qml.IsingZZ(phi=self.theta_zz, wires=[a, b])
                    added.add((a, b))

        # layer loop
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
                    qml.RX(phi=self.alpha_A * (1.0 + self.eps * cx) * x_f, wires=j)
                    qml.RZ(phi=self.beta_A * (1.0 + self.eps * cz) * x_f, wires=j)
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
                    qml.RY(phi=self.alpha_B * (1.0 + self.eps * cy) * x_f, wires=j)
                    qml.RZ(phi=self.beta_B * (1.0 + self.eps * czp) * x_f, wires=j)

            # D_ell: fixed S/T scramblers
            for j in range(Q):
                if (j + ell) % 3 == 0:
                    qml.S(wires=j)
                elif (j + 2 * ell) % 5 == 0:
                    qml.T(wires=j)
                else:
                    pass

            # Mixer cycle: A -> B -> C
            mod3 = ell % 3
            if mod3 == 1:
                # A: CZ expander
                add_circulant_edges(self.cz_steps)
            elif mod3 == 2:
                # B: Ising-XY brickwork
                if Q >= 2:
                    # alternate offset to cover all neighbor pairs over time
                    offset = ell % 2
                    start = offset if Q > 1 else 0
                    for k in range(start, max(Q - 1, 0), 2):
                        qml.IsingXY(phi=self.phi_xy, wires=[k, k + 1])
            else:
                # C: ZZ expander
                add_circulant_zz(self.zz_steps)

            # Global H after mixer
            for j in range(Q):
                qml.Hadamard(wires=j)

            # Co-prime cyclic permutation between layers
            if self.permute and Q >= 2:
                step_perm = self.coprime_steps[(ell - 1) % len(self.coprime_steps)]
                permutation = [((j + step_perm) % Q) for j in range(Q)]
                qml.Permute(permutation=permutation, wires=list(range(Q)))

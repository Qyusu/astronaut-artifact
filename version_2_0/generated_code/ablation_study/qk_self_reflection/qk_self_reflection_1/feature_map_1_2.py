import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import gcd, ceil
from typing import List, Tuple, Optional


class TriMixZZFeatureMap(BaseFeatureMap):
    """TriMix‑ZZ: Three‑Cycle Parity–Exchange–ZZ Kernel with Micro‑Dithered Re‑Uploads.

    Device-agnostic, two-pass linear re-upload with Legendre-symbol micro-dither,
    three-cycle mixers (A: CZ expander, B: Ising-XY brickwork, C: ZZ expander),
    fixed S/T scramblers, global H after each mixer, and modular co-prime wire permutations.
    """

    def __init__(
        self,
        n_qubits: int,
        epsilon: float = 1.0 / 8.0,
        prime_P: int = 101,
        expander_degree: int = 2,
        phi_xy: float = np.pi / 2.0,  # sqrt(iSWAP)-strength IsingXY
        phi_zz: float = np.pi / 4.0,  # ZZ phase per C-mixer edge
    ) -> None:
        """Initialize the TriMix‑ZZ feature map.

        Args:
            n_qubits (int): number of qubits (Q)
            epsilon (float, optional): micro-dither amplitude. Defaults to 1/8.
            prime_P (int, optional): prime modulus for Legendre-symbol dithers (> F). Defaults to 101.
            expander_degree (int, optional): degree (number of circulant steps) for expander mixers. Defaults to 2.
            phi_xy (float, optional): IsingXY angle for B-mixer. Defaults to pi/2.
            phi_zz (float, optional): IsingZZ angle for C-mixer. Defaults to pi/4.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = int(n_qubits)

        # Core hyperparameters
        self.epsilon: float = float(epsilon)
        self.P: int = int(prime_P)
        self.expander_degree: int = int(max(1, expander_degree))
        self.phi_xy: float = float(phi_xy)
        self.phi_zz: float = float(phi_zz)

        # Fixed single-qubit scaling constants (expressive, non-special)
        self.alpha_X: float = np.pi / 2.0
        self.beta_X: float = np.pi
        self.alpha_Y: float = np.pi / np.sqrt(2.0)
        self.beta_Y: float = np.pi / np.sqrt(3.0)

        # Distinct Legendre offsets per axis (κ_a0, κ_a1)
        self.kappa_x0: int = 1
        self.kappa_x1: int = 2
        self.kappa_y0: int = 3
        self.kappa_y1: int = 5
        self.kappa_z0: int = 7
        self.kappa_z1: int = 11

    # ------------------------ helper utilities ------------------------
    def _legendre_char(self, n: int) -> int:
        """Quadratic-residue character modulo prime P with χ_P(0) := +1."""
        p = self.P
        m = n % p
        if m == 0:
            return 1
        val = pow(m, (p - 1) // 2, p)
        return 1 if val == 1 else -1

    def _c_axis(self, axis: str, ell: int, f: int) -> int:
        """Axis-specific micro-dither ±1 via Legendre symbol."""
        if axis == 'x':
            return self._legendre_char(f + self.kappa_x0 + self.kappa_x1 * ell)
        elif axis == 'y':
            return self._legendre_char(f + self.kappa_y0 + self.kappa_y1 * ell)
        else:  # 'z'
            return self._legendre_char(f + self.kappa_z0 + self.kappa_z1 * ell)

    def _coprimes(self, Q: int) -> List[int]:
        return [d for d in range(1, Q) if gcd(d, Q) == 1]

    def _unique_steps(self, steps: List[int], Q: int) -> List[int]:
        """Keep steps in 1..Q-1, folding s ~ Q-s duplicates to canonical form."""
        uniq = set()
        out: List[int] = []
        for s in steps:
            s = s % Q
            if s == 0:
                continue
            s = min(s, Q - s)
            if s not in uniq:
                uniq.add(s)
                out.append(s)
        return out

    def _circulant_steps(self, Q: int, ell: int, degree: int, coprimes: List[int], offset: int) -> List[int]:
        """Arithmetic-progression step set: s_t = s0 + t*Δ (mod Q), t=0..degree-1."""
        if not coprimes:
            coprimes = [1]
        delta = coprimes[(ell + offset) % len(coprimes)]
        s0 = (1 + ell + offset) % Q
        raw = [(s0 + t * delta) % Q for t in range(degree)]
        return self._unique_steps(raw, Q)

    def _apply_expander_cz(self, Q: int, steps: List[int]) -> None:
        for s in steps:
            for j in range(Q):
                k = (j + s) % Q
                if j < k:
                    qml.CZ(wires=[j, k])

    def _apply_expander_zz(self, Q: int, steps: List[int]) -> None:
        for s in steps:
            for j in range(Q):
                k = (j + s) % Q
                if j < k:
                    qml.IsingZZ(phi=self.phi_zz, wires=[j, k])

    def _apply_xy_brickwork(self, Q: int, ell: int) -> None:
        offset = ell % 2
        for j in range(offset, Q - 1, 2):
            qml.IsingXY(phi=self.phi_xy, wires=[j, j + 1])

    def _scrambler_DT(self, Q: int, ell: int) -> None:
        for j in range(Q):
            if (j + ell) % 3 == 0:
                qml.S(wires=j)
            if (j + 2 * ell) % 5 == 0:
                qml.T(wires=j)

    def _permute_between_layers(self, Q: int, ell: int) -> None:
        if Q < 2:
            return
        cop = self._coprimes(Q)
        if not cop:
            return
        a = cop[(ell - 1) % len(cop)]
        b = ell % Q
        permutation = [((a * j + b) % Q) for j in range(Q)]
        qml.Permute(permutation=permutation, wires=list(range(Q)))

    # ------------------------ main feature map ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the TriMix‑ZZ quantum feature map circuit.

        Args:
            x (np.ndarray): input data shape (F,), values in [0,1].
        """
        Q = int(self.n_qubits)
        F = int(x.shape[0])
        L0 = int(ceil(F / Q))
        L = 2 * L0

        # Precompute coprimes for circulant step selection
        cop = self._coprimes(Q)

        for ell in range(1, L + 1):
            # Determine pass (A: X, B: Y) and block index for feature mapping
            pass_block = (ell - 1) // 2  # 0-based block index shared by both passes
            use_axis = 'x' if ell <= (L // 2) else 'y'

            # E_ell(x): linear encoding with micro-dither
            for j in range(Q):
                f = pass_block * Q + j
                if f >= F:
                    f = F - 1  # clip to last available feature
                xf = float(x[f])
                if use_axis == 'x':
                    cx = self._c_axis('x', ell, f)
                    cz = self._c_axis('z', ell, f)
                    qml.RX(phi=self.alpha_X * (1.0 + self.epsilon * cx) * xf, wires=j)
                    qml.RZ(phi=self.beta_X * (1.0 + self.epsilon * cz) * xf, wires=j)
                else:
                    cy = self._c_axis('y', ell, f)
                    cz = self._c_axis('z', ell, f)
                    qml.RY(phi=self.alpha_Y * (1.0 + self.epsilon * cy) * xf, wires=j)
                    qml.RZ(phi=self.beta_Y * (1.0 + self.epsilon * cz) * xf, wires=j)

            # D_ell: fixed S/T scramblers (wire-index masks)
            self._scrambler_DT(Q, ell)

            # M_{tau(ell)}: A -> CZ expander, B -> IsingXY brickwork, C -> ZZ expander
            mod3 = ell % 3
            if mod3 == 1:
                # Mixer A: CZ expander with arithmetic step set
                steps_A = self._circulant_steps(Q, ell, self.expander_degree, cop, offset=0)
                self._apply_expander_cz(Q, steps_A)
            elif mod3 == 2:
                # Mixer B: XY brickwork
                self._apply_xy_brickwork(Q, ell)
            else:
                # Mixer C: ZZ expander with complementary step set
                steps_C = self._circulant_steps(Q, ell, self.expander_degree, cop, offset=1)
                self._apply_expander_zz(Q, steps_C)

            # H^{\otimes Q}: placed after the mixer
            for j in range(Q):
                qml.Hadamard(wires=j)

            # Co-prime modular wire permutation between layers
            if ell < L:
                self._permute_between_layers(Q, ell)

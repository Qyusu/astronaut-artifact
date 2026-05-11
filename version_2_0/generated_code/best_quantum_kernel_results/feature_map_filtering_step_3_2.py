import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import ceil, sqrt
from typing import List, Set, Tuple
from math import gcd


class CHSFMFeatureMap(BaseFeatureMap):
    """CHS-FM: Coprime Harmonic Spreading with Edge-Colored Expanders.

    Implements single-pass tri-axis linear-angle encoding with per-feature incommensurate
    harmonic scales derived from modular exponentiation, followed by edge-colored expander
    mixers (IsingXX/IsingYY) and global Hadamards. Device/topology agnostic and scalable
    to any qubit count.

    Args:
        n_qubits (int): number of qubits.
        passes (int, optional): number of full uploads (depth control). Default: 1.
        expander_degree (int, optional): degree of circulant expander per layer. Default: 4.
        phi_x (float, optional): IsingXX phase (PL convention). Default: np.pi/2 gives e^{-i (pi/4) XX}.
        phi_y (float, optional): IsingYY phase (PL convention). Default: np.pi/2 gives e^{-i (pi/4) YY}.
        prime_p (int, optional): prime modulus for harmonic weights (>= 89 preferred). Default: 89.
        use_permutation (bool, optional): apply co-prime cyclic permutation between layers. Default: True.
        permute_subset (bool, optional): if F < Q, permute only first F wires that carry data. Default: True.

    Example:
        fm = CHSFMFeatureMap(n_qubits=10)
    """

    def __init__(
        self,
        n_qubits: int,
        passes: int = 1,
        expander_degree: int = 4,
        phi_x: float = np.pi / 2,
        phi_y: float = np.pi / 2,
        prime_p: int = 89,
        use_permutation: bool = True,
        permute_subset: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.passes: int = max(1, int(passes))
        self.expander_degree: int = max(1, int(expander_degree))
        self.phi_x: float = float(phi_x)
        self.phi_y: float = float(phi_y)
        self.use_permutation: bool = bool(use_permutation)
        self.permute_subset: bool = bool(permute_subset)

        # Fixed base encoding scales (not trainable)
        self._alpha_z: float = np.pi
        self._alpha_x: float = np.pi / sqrt(2.0)
        self._alpha_y: float = np.pi / sqrt(3.0)

        # Ensure a valid prime modulus >= 5; adjust to next prime if needed
        self.p: int = self._ensure_prime(max(5, int(prime_p)))
        if self.p < 89:
            self.p = self._ensure_prime(89)

        # Precompute a pool of primitive roots modulo p for layer diversity
        self._primitive_roots_list: List[int] = self._primitive_roots(self.p)
        if not self._primitive_roots_list:
            # Fallback (should not happen for prime p)
            self._primitive_roots_list = [2]

    # -------------------- number theory utilities --------------------
    def _is_prime(self, n: int) -> bool:
        if n < 2:
            return False
        if n in (2, 3):
            return True
        if n % 2 == 0:
            return False
        r = int(np.sqrt(n))
        f = 3
        while f <= r:
            if n % f == 0:
                return False
            f += 2
        return True

    def _ensure_prime(self, n: int) -> int:
        m = int(n)
        while not self._is_prime(m):
            m += 1
        return m

    def _prime_factors(self, n: int) -> List[int]:
        factors: List[int] = []
        d = 2
        x = n
        while d * d <= x:
            if x % d == 0:
                factors.append(d)
                while x % d == 0:
                    x //= d
            d += 1 if d == 2 else 2  # skip even numbers after 2
        if x > 1:
            factors.append(x)
        return factors

    def _primitive_roots(self, p: int) -> List[int]:
        # For prime p, g is primitive iff g^((p-1)/q) != 1 mod p for all prime q|p-1
        phi_factors = self._prime_factors(p - 1)
        roots: List[int] = []
        for g in range(2, p):
            is_primitive = True
            for q in phi_factors:
                if pow(g, (p - 1) // q, p) == 1:
                    is_primitive = False
                    break
            if is_primitive:
                roots.append(g)
        return roots

    # -------------------- graph/mixing utilities --------------------
    def _circulant_steps(self, q: int, degree: int) -> List[int]:
        steps: List[int] = []
        s = 1
        while len(steps) < min(degree, max(1, q - 1)):
            if gcd(s, q) == 1:
                steps.append(s)
            s += 1
            if s >= q:
                s = 1
                if q <= 1:
                    break
            if len(steps) >= q - 1:
                break
        return steps

    def _apply_edge_colored_expander(self) -> None:
        q = self.n_qubits
        if q < 2:
            return
        steps = self._circulant_steps(q=q, degree=self.expander_degree)
        edges_odd: Set[Tuple[int, int]] = set()
        edges_even: Set[Tuple[int, int]] = set()
        for s in steps:
            is_even = (s % 2 == 0)
            for i in range(q):
                j = (i + s) % q
                if j == i:
                    continue
                u, v = (i, j) if i < j else (j, i)
                if is_even:
                    edges_even.add((u, v))
                else:
                    edges_odd.add((u, v))
        # Apply XX on odd-colored edges, YY on even-colored edges
        for (u, v) in sorted(list(edges_odd)):
            qml.IsingXX(phi=self.phi_x, wires=[u, v])
        for (u, v) in sorted(list(edges_even)):
            qml.IsingYY(phi=self.phi_y, wires=[u, v])

    def _apply_global_H(self) -> None:
        for j in range(self.n_qubits):
            qml.H(wires=j)

    def _apply_permutation(self, layer_idx_1b: int, F: int) -> None:
        if not self.use_permutation:
            return
        if self.permute_subset and F < self.n_qubits:
            W = F
            wires = list(range(F))
        else:
            W = self.n_qubits
            wires = list(range(self.n_qubits))
        if W < 2:
            return
        step = layer_idx_1b % W
        if step == 0:
            step = 1
        tries = 0
        while gcd(step, W) != 1 and tries < W:
            step = (step + 1) % W
            if step == 0:
                step = 1
            tries += 1
        if gcd(step, W) != 1:
            return
        permutation = wires[-step:] + wires[:-step]
        qml.Permute(permutation=permutation, wires=wires)

    # -------------------- main circuit --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of CHS-FM feature map.

        Args:
            x (np.ndarray): input data shape is (F,), with values in [0, 1].
        """
        x = np.asarray(x).ravel()
        F: int = int(x.shape[0])
        Q: int = self.n_qubits
        if Q <= 0:
            return
        L0: int = int(ceil(F / Q)) if F > 0 else 1
        L: int = self.passes * L0

        for l in range(1, L + 1):  # 1-based layer index
            # Determine layer-local base index to re-upload features per pass
            l_in_pass = ((l - 1) % L0) + 1
            base = (l_in_pass - 1) * Q

            # Select primitive root for this layer
            r_l = self._primitive_roots_list[(l - 1) % len(self._primitive_roots_list)]

            # Tri-axis encoding with harmonic weights
            for j in range(Q):
                f_idx = base + j
                if 0 <= f_idx < F:
                    val = float(x[f_idx])
                    w = float(pow(r_l, f_idx, self.p)) / float(self.p)
                    qml.RZ(phi=self._alpha_z * w * val, wires=j)
                    qml.RX(phi=self._alpha_x * w * val, wires=j)
                    qml.RY(phi=self._alpha_y * w * val, wires=j)

            # Edge-colored expander mixers
            self._apply_edge_colored_expander()

            # Global Hadamards
            self._apply_global_H()

            # Between-layer permutations
            if l < L:
                self._apply_permutation(layer_idx_1b=l, F=F)

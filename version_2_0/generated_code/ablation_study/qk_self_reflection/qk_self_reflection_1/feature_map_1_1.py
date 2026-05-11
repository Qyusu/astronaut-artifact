import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import gcd, ceil
from typing import List, Tuple


class LDPairFeatureMap(BaseFeatureMap):
    """LD-PAIR: Legendre‑Dithered Re‑Upload with Sparse Data‑Pair RZZ Injection.

    Two-pass re-upload (A then B) with axis-specific Legendre-symbol micro-dither,
    alternating mixers (odd: circulant CZ expander, even: iSWAP-family brickwork),
    sparse RZZ injections on odd layers using cycling co-prime matchings, feature-index
    conditioned S/T scramblers, and co-prime wire permutations between layers.

    Defaults target expressivity for kernel methods on noiseless simulators.
    """

    def __init__(
        self,
        n_qubits: int,
        epsilon: float = 1.0 / 8.0,
        gamma: float = np.pi / 6.0,
        prime_P: int = 101,
        rzz_K: int | None = None,
        sim_accelerated: bool = False,
    ) -> None:
        """Initialize the LD-PAIR feature map.

        Args:
            n_qubits (int): number of qubits (Q)
            epsilon (float, optional): micro-dither amplitude. Defaults to 1/8.
            gamma (float, optional): RZZ angle scaling. Defaults to pi/6.
            prime_P (int, optional): prime modulus for Legendre-symbol dithers. Defaults to 101.
            rzz_K (int | None, optional): number of distinct coprime steps used for RZZ matchings.
                If None, set to min(ceil(Q/2), number of odd layers). Defaults to None.
            sim_accelerated (bool, optional): if True, quantize some angles to stabilizer-friendly
                values for faster exploratory simulation. Defaults to False.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # core hyperparameters
        self.epsilon: float = float(epsilon)
        self.gamma: float = float(gamma)
        self.P: int = int(prime_P)
        self.rzz_K: int | None = rzz_K
        self.sim_accelerated: bool = bool(sim_accelerated)

        # rotation constants (expressivity defaults)
        self.alpha_A: float = np.pi / 2.0
        self.beta_A: float = np.pi
        self.alpha_B: float = np.pi / np.sqrt(2.0)
        self.beta_B: float = np.pi / np.sqrt(3.0)

        # optional simulator-accelerated quantization (coarser angles)
        if self.sim_accelerated:
            self.alpha_A = np.pi / 2.0
            self.beta_A = np.pi / 2.0
            self.alpha_B = np.pi / 2.0
            self.beta_B = np.pi / 2.0
            self.gamma = np.pi / 4.0

        # small fixed choices for mixers
        self._expander_generators_max = 2  # number of circulant steps for odd-layer CZ mixer

    # ------------------------ helper utilities ------------------------
    def _legendre_char(self, n: int) -> int:
        """Quadratic-residue character modulo prime P with χ_P(0) := +1.
        Returns +1 or -1 deterministically.
        """
        p = self.P
        m = n % p
        if m == 0:
            return 1
        v = pow(m, (p - 1) // 2, p)
        return 1 if v == 1 else -1

    def _coprime_steps(self, Q: int) -> List[int]:
        """Ascending list of positive integers < Q that are coprime with Q."""
        return [d for d in range(1, Q) if gcd(d, Q) == 1]

    def _odd_layer_matching(self, Q: int, delta: int, idle: int | None = None) -> List[Tuple[int, int]]:
        """Disjoint (near-)perfect matching using step 'delta'. If Q is odd, exclude 'idle'."""
        visited = [False] * Q
        pairs: List[Tuple[int, int]] = []
        for j in range(Q):
            if idle is not None and j == idle:
                visited[j] = True
                continue
            if visited[j]:
                continue
            v = (j + delta) % Q
            if idle is not None and v == idle:
                # choose the alternative partner that keeps disjointness
                v = (v + delta) % Q
            if j == v:
                continue
            if not visited[j] and not visited[v]:
                pairs.append((j, v))
                visited[j] = True
                visited[v] = True
        return pairs

    def _apply_mixer_odd(self, Q: int) -> None:
        """Circulant-expander CZ mixer with a small set of co-prime steps."""
        steps_all = self._coprime_steps(Q)
        gens = steps_all[: max(1, min(self._expander_generators_max, len(steps_all)))]
        for s in gens:
            for j in range(Q):
                k = (j + s) % Q
                if j < k:
                    qml.CZ(wires=[j, k])

    def _apply_mixer_even(self, Q: int, layer_idx: int) -> None:
        """iSWAP-family brickwork mixer (use SQISW). Offset alternates with layer parity."""
        offset = layer_idx % 2
        for j in range(offset, Q - 1, 2):
            qml.SQISW(wires=[j, j + 1])

    def _axis_dither(self, axis: str, layer: int, f: int) -> int:
        """Legendre-symbol micro-dither for given axis and feature index."""
        if axis == 'x':
            kappa = 2 * layer - 1
        elif axis == 'y':
            kappa = 3 * layer
        elif axis == 'z':
            kappa = 5 * layer
        else:  # z'
            kappa = 7 * layer
        return self._legendre_char(f + kappa)

    def _scrambler(self, f: int, layer: int, wire: int) -> None:
        """Feature-index conditioned S/T scrambler."""
        if (f + layer) % 3 == 0:
            qml.S(wires=wire)
        elif (f + 2 * layer) % 5 == 0:
            qml.T(wires=wire)
        # else: identity (no-op)

    # ------------------------ main feature map ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of LD-PAIR feature map.
        The input data is a sample decomposed into F features by PCA (default F=80), values in [0,1].

        Args:
            x (np.ndarray): input data shape is (F,).
        """
        Q = int(self.n_qubits)
        F = int(x.shape[0])
        L0 = int(ceil(F / Q))
        L = 2 * L0

        # precompute coprime steps for matchings and permutations
        coprimes = self._coprime_steps(Q)
        num_odd_layers = (L + 1) // 2
        K_default = min(int(ceil(Q / 2)), num_odd_layers)
        K_use = min(len(coprimes), self.rzz_K if self.rzz_K is not None else K_default)
        rzz_steps = coprimes[: max(1, K_use)] if len(coprimes) > 0 else [1]
        perm_steps = coprimes if len(coprimes) > 0 else [1]

        odd_count = 0
        # layer loop
        for ell in range(1, L + 1):
            # 1) global Hadamards
            for j in range(Q):
                qml.Hadamard(wires=j)

            # 2) mixer M_ell
            if ell % 2 == 1:
                self._apply_mixer_odd(Q)
            else:
                self._apply_mixer_even(Q, ell)

            # 3) J_ell(x): sparse RZZ on odd layers
            if ell % 2 == 1:
                delta = rzz_steps[odd_count % len(rzz_steps)]
                idle = None
                if Q % 2 == 1:
                    idle = odd_count % Q  # rotating idle wire
                pairs = self._odd_layer_matching(Q, delta, idle)
                # feature index mapping for this layer
                def f_of_wire(w: int) -> int:
                    return ((ell - 1) * Q + w) % F
                lam = ell
                mu = 2 * ell
                for (u, v) in pairs:
                    fu = f_of_wire(u)
                    fv = f_of_wire(v)
                    s_uv = self._legendre_char(fu + lam)
                    t_uv = self._legendre_char(fv + mu)
                    angle = self.gamma * (s_uv * float(x[fu]) + t_uv * float(x[fv]))
                    qml.IsingZZ(phi=angle, wires=[u, v])
                odd_count += 1

            # 4) scrambler D_ell (feature-index conditioned S/T)
            for j in range(Q):
                f = ((ell - 1) * Q + j) % F
                self._scrambler(f, ell, j)

            # 5) data re-upload E_ell(x)
            if ell <= L0:
                # Pass A: RX then RZ with Legendre micro-dither
                for j in range(Q):
                    f = ((ell - 1) * Q + j) % F
                    xfj = float(x[f])
                    cx = self._axis_dither('x', ell, f)
                    cz = self._axis_dither('z', ell, f)
                    qml.RX(phi=self.alpha_A * (1.0 + self.epsilon * cx) * xfj, wires=j)
                    qml.RZ(phi=self.beta_A * (1.0 + self.epsilon * cz) * xfj, wires=j)
            else:
                # Pass B: RY then RZ (z') with Legendre micro-dither
                for j in range(Q):
                    f = ((ell - 1) * Q + j) % F
                    xfj = float(x[f])
                    cy = self._axis_dither('y', ell, f)
                    czp = self._axis_dither('zprime', ell, f)
                    qml.RY(phi=self.alpha_B * (1.0 + self.epsilon * cy) * xfj, wires=j)
                    qml.RZ(phi=self.beta_B * (1.0 + self.epsilon * czp) * xfj, wires=j)

            # 6) co-prime cyclic wire permutation between layers (device-agnostic)
            if ell < L:
                pstep = perm_steps[(ell - 1) % len(perm_steps)]
                permutation = [((j + pstep) % Q) for j in range(Q)]
                qml.Permute(permutation=permutation, wires=list(range(Q)))

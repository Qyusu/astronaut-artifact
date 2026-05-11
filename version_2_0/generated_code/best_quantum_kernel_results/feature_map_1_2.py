import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import ceil, gcd
from typing import Dict, List, Tuple


class TriMixZZNonCliffV2FeatureMap(BaseFeatureMap):
    """TriMix‑ZZ‑NonCliff (v2): Three‑Cycle Parity–Exchange–ZZ Kernel with deterministic A/B pass separation.

    Design highlights:
    - Deterministic two‑pass upload schedule: every feature appears once in Pass A (RX/RZ) and once in Pass B (RY/RZ).
    - Three-cycle mixers per layer: CZ parity (M_A), XY exchange at angle π/4 (M_B), and ZZ at non-Clifford θ (M_C).
    - Lightweight diagonal phases per layer D_ℓ using S and T-like phases (via PhaseShift π/4) to break symmetries.

    Defaults target high accuracy on 10‑qubit noiseless simulation.
    """

    def __init__(
        self,
        n_qubits: int,
        epsilon: float = 1 / 8,
        theta_zz: float = np.pi / 5,
    ) -> None:
        """Initialize TriMix‑ZZ‑NonCliff v2 feature map.

        Args:
            n_qubits (int): number of qubits
            epsilon (float, optional): micro‑dither strength in {0, 1/32, 1/16, 1/8, 1/4}. Default: 1/8.
            theta_zz (float, optional): ZZ interaction angle θ in M_C. Default: π/5 (non‑Clifford).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits

        # micro‑dither strength (clamped to allowed set for determinism)
        allowed_eps = {0.0, 1 / 32, 1 / 16, 1 / 8, 1 / 4}
        self.epsilon: float = epsilon if float(epsilon) in allowed_eps else 1 / 8

        # ZZ angle (θ) used in M_C; IsingZZ expects phi = 2θ
        self.theta_zz: float = float(theta_zz) if theta_zz is not None else (np.pi / 5)

        # global scaling of raw features (keeps rotations in a good numeric range)
        self._scale_s: float = np.pi / 6

        # axis coefficients
        self._alpha_A: float = np.pi / 2
        self._beta_A: float = np.pi
        self._alpha_B: float = np.pi / np.sqrt(2.0)
        self._beta_B: float = np.pi / np.sqrt(3.0)

        # deterministic primes per axis for ±1 Legendre micro‑dither
        self._P_x: int = 41
        self._P_y: int = 67
        self._P_z: int = 89
        self._P_zp: int = 131

    # ------------------------------ helpers ------------------------------
    def _required_layers(self, F: int, Q: int) -> int:
        """Compute minimal L such that both passes have at least F slots."""
        L = ceil(2 * F / Q)
        while True:
            a_layers = (L + 1) // 2
            b_layers = L - a_layers
            a_slots = Q * a_layers
            b_slots = Q * b_layers
            if min(a_slots, b_slots) >= F:
                return L
            L += 1

    def _build_pass_slot_maps(self, F: int, Q: int, L: int) -> Tuple[Dict[Tuple[int, int], int], Dict[Tuple[int, int], int]]:
        """Build dictionaries mapping (layer, wire) → feature index for Pass A and Pass B.
        Layers are 1-based; wires are 0-based.
        """
        a_layers = (L + 1) // 2
        # Pass A: layers 1..a_layers, Pass B: a_layers+1..L
        passA_slots: List[Tuple[int, int]] = []
        for ell in range(1, a_layers + 1):
            for q in range(Q):
                passA_slots.append((ell, q))
        passB_slots: List[Tuple[int, int]] = []
        for ell in range(a_layers + 1, L + 1):
            for q in range(Q):
                passB_slots.append((ell, q))

        A_map: Dict[Tuple[int, int], int] = {}
        B_map: Dict[Tuple[int, int], int] = {}
        for f in range(F):
            A_map[passA_slots[f]] = f
            B_map[passB_slots[f]] = f
        return A_map, B_map

    def _kappa(self, axis: str, layer: int) -> int:
        if axis == "x":
            return 2 * layer - 1
        if axis == "y":
            return 3 * layer
        if axis == "z":
            return 5 * layer
        if axis == "zp":
            return 7 * layer
        return layer

    def _legendre_sign(self, a: int, p: int) -> int:
        a_mod = a % p
        if a_mod == 0:
            return 1  # treat 0 as +1 (neutral)
        # Euler's criterion: a^((p-1)/2) mod p ∈ {1, p-1}
        val = pow(a_mod, (p - 1) // 2, p)
        return 1 if val == 1 else -1

    def _c_axis(self, axis: str, layer_eff: int, f_idx: int) -> int:
        # feature index f is 1-based in formula
        f1 = f_idx + 1
        kappa = self._kappa(axis, layer_eff)
        if axis == "x":
            return self._legendre_sign(f1 + kappa, self._P_x)
        if axis == "y":
            return self._legendre_sign(f1 + kappa, self._P_y)
        if axis == "z":
            return self._legendre_sign(f1 + kappa, self._P_z)
        if axis == "zp":
            return self._legendre_sign(f1 + kappa, self._P_zp)
        return 1

    def _coprime_list(self, Q: int) -> List[int]:
        return [d for d in range(1, Q) if gcd(d, Q) == 1]

    def _pairs_for_stride(self, Q: int, d: int) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        for j in range(Q):
            k = (j + d) % Q
            if j < k:
                pairs.append((j, k))
        return pairs

    # ---------------------------- main circuit ----------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        F = int(x.shape[0])
        if Q <= 0:
            return

        # scale features globally
        x_scaled = self._scale_s * x

        # schedule passes
        L = self._required_layers(F=F, Q=Q)
        A_map, B_map = self._build_pass_slot_maps(F=F, Q=Q, L=L)
        a_layers = (L + 1) // 2

        # precompute coprime strides for entanglers
        coprimes = self._coprime_list(Q) if Q > 1 else [1]
        n_copr = max(1, len(coprimes))

        for ell in range(1, L + 1):
            # H^{⊗Q}
            for w in range(Q):
                qml.Hadamard(wires=w)

            # Mixer selection τ(ℓ): cycle A → B → C → A ...
            if Q > 1:
                stride = coprimes[(ell - 1) % n_copr]
                pairs = self._pairs_for_stride(Q, stride)
                sel = (ell - 1) % 3
                if sel == 0:
                    # M_A: CZ on ring/stride graph
                    for u, v in pairs:
                        qml.CZ(wires=[u, v])
                elif sel == 1:
                    # M_B: e^{-i π/4 (XX+YY)} via commuting factors
                    for u, v in pairs:
                        qml.IsingXX(phi=np.pi / 2, wires=[u, v])
                        qml.IsingYY(phi=np.pi / 2, wires=[u, v])
                else:
                    # M_C: e^{-i θ ZZ} → IsingZZ(phi=2θ)
                    for u, v in pairs:
                        qml.IsingZZ(phi=2.0 * self.theta_zz, wires=[u, v])

            # D_ℓ: diagonal phases S and T-like (T implemented as PhaseShift π/4)
            for j in range(Q):
                if ((j + ell) % 3) == 0:
                    qml.S(wires=j)
                if ((j + 2 * ell) % 5) == 0:
                    qml.PhaseShift(phi=np.pi / 4, wires=j)

            # E_ℓ(x): data upload with deterministic A/B separation
            in_pass_A = ell <= a_layers
            layer_eff = ell if in_pass_A else (ell - a_layers)
            for j in range(Q):
                key = (ell, j)
                if in_pass_A:
                    if key not in A_map:
                        continue
                    f = A_map[key]
                    x_f = x_scaled[f]
                    # RX then RZ with micro‑dither ±1
                    cx = self._c_axis(axis="x", layer_eff=layer_eff, f_idx=f)
                    cz = self._c_axis(axis="z", layer_eff=layer_eff, f_idx=f)
                    ax = self._alpha_A * (1.0 + self.epsilon * cx) * x_f
                    az = self._beta_A * (1.0 + self.epsilon * cz) * x_f
                    qml.RX(phi=ax, wires=j)
                    qml.RZ(phi=az, wires=j)
                else:
                    if key not in B_map:
                        continue
                    f = B_map[key]
                    x_f = x_scaled[f]
                    cy = self._c_axis(axis="y", layer_eff=layer_eff, f_idx=f)
                    czp = self._c_axis(axis="zp", layer_eff=layer_eff, f_idx=f)
                    ay = self._alpha_B * (1.0 + self.epsilon * cy) * x_f
                    azp = self._beta_B * (1.0 + self.epsilon * czp) * x_f
                    qml.RY(phi=ay, wires=j)
                    qml.RZ(phi=azp, wires=j)

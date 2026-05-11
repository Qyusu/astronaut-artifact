import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import pennylane as qml
from math import gcd


class OGPSxP235CZRSAXMinFeatureMap(BaseFeatureMap):
    """OGP-Sx-P235-CZ-RS-AX-Min feature map (final refinement).

    Implements a strictly linear, non-trainable encoding with block structure:
      per block: Q_b -> [⊗ RY(α_y * s^y * L)] -> [⊗ RZ(α_z * s^z * L)] ->
      parity phase gadget on a sparse group -> CZ brickwork with a light Clifford scrambler.

    - Inputs are scaled by a fixed diagonal D (optional, provided via scaling_vector), then
      transformed by an orthonormal DCT-II matrix S.
    - Angles are linear in the transformed coordinates y = S (D x).
    - Design is independent of n_qubits and scales automatically.

    Args:
        n_qubits (int): Number of qubits (Q).
        depth_blocks (int | None): Number of encoding blocks B. If None, a minimal B
            is chosen to reach feature coverage under the defined modular schedules.
        scale_ry (float): Global scale for RY angles α_y. Default π/2.
        scale_rz (float): Global scale for RZ angles α_z. Default π/(2√2).
        scale_parity (float): Global scale for parity gadget RZ angles α_p. Default π/φ.
        delta_sigma (int): Feature index stride Δ used in modular schedules; enforced coprime with F.
        r_shift (int): Ring shift r for parity group start; enforced coprime with Q.
        delta_w (int): Feature shift δ_w for parity indexing; enforced coprime with F.
        min_multiplicity (int): Minimal required feature coverage multiplicity across indices used by
            σ, τ, and parity indices. If not achievable within a small cap on B, a relaxed value is used.
        scaling_vector (np.ndarray | None): Optional length-80 vector r_f = 1/σ_f for statistics-informed
            linear preprocessing (whitening). If None, identity scaling is used.
        seed (int): Seed for deterministic sign masks (+1/-1).
    """

    def __init__(
        self,
        n_qubits: int,
        depth_blocks: int | None = None,
        scale_ry: float = math.pi / 2.0,
        scale_rz: float = math.pi / (2.0 * math.sqrt(2.0)),
        scale_parity: float = math.pi / ((1.0 + math.sqrt(5.0)) / 2.0),
        delta_sigma: int = 13,
        r_shift: int = 3,
        delta_w: int = 17,
        min_multiplicity: int = 2,
        scaling_vector: np.ndarray | None = None,
        seed: int = 1,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits

        # Fixed input feature dimension after PCA
        self.F: int = 80

        # Global scales
        self.scale_ry: float = float(scale_ry)
        self.scale_rz: float = float(scale_rz)
        self.scale_parity: float = float(scale_parity)

        # Deterministic sign seed
        self._seed: int = int(seed) & 0x7FFFFFFF

        # Ensure coprime choices
        self.delta_sigma: int = int(self._nearest_coprime(delta_sigma, self.F))
        self.delta_w: int = int(self._nearest_coprime(delta_w, self.F))
        self.r_shift: int = int(self._nearest_coprime(r_shift, max(2, self.n_qubits)))

        # Parity spacings cycle; device-size independent choice
        base_spacings = [2, 3, 5]
        self.parity_spacings: list[int] = [w for w in base_spacings if w < max(2, self.n_qubits)]
        if not self.parity_spacings:
            self.parity_spacings = [1]

        # Simple feature index multiplier (injective mod F); fixed constant, not exposed
        # Keep it coprime to F for good spread
        self._r_feature: int = self._nearest_coprime(7, self.F)

        # Orthonormal DCT-II matrix S (computed once)
        self.S: np.ndarray = self._compute_dct2_matrix(self.F)

        # Optional diagonal preprocessing D = diag(r_f)
        if scaling_vector is None:
            self.r_vec: np.ndarray = np.ones(self.F, dtype=float)
        else:
            rv = np.asarray(scaling_vector, dtype=float)
            if rv.shape != (self.F,):
                # Coerce or fallback to identity if shape mismatch
                self.r_vec = np.ones(self.F, dtype=float)
            else:
                self.r_vec = rv

        # Determine B (depth blocks) with coverage; fallbacks if unachievable quickly
        self.min_multiplicity: int = int(max(1, min_multiplicity))
        if depth_blocks is None:
            self.B: int = self._choose_min_blocks(self.min_multiplicity)
        else:
            self.B: int = int(max(1, depth_blocks))

        # Precompute modular maps and sign masks for speed
        self._precompute_maps_and_signs()

    # ----------------- Core helpers: algebra and schedules -----------------
    @staticmethod
    def _compute_dct2_matrix(F: int) -> np.ndarray:
        # Orthonormal DCT-II
        n = np.arange(F)
        k = n.reshape(-1, 1)
        S = np.sqrt(2.0 / F) * np.cos((math.pi / F) * (n + 0.5) * k)
        S[0, :] = S[0, :] / math.sqrt(2.0)
        return S

    @staticmethod
    def _nearest_coprime(start: int, mod: int) -> int:
        v = max(1, int(start))
        for _ in range(mod + 10):
            if gcd(v, mod) == 1:
                return v
            v += 1
        return 1 if gcd(1, mod) == 1 else 2

    def _sigma(self, b: int, q: int) -> int:
        # σ_b(q) = (q * r_feature + b * Δ) mod F
        return int((q * self._r_feature + b * self.delta_sigma) % self.F)

    def _tau(self, b: int, q: int) -> int:
        # τ_b(q) = (σ_b((q+1) mod Q) + d_b) mod F, with d_b = b * Δ
        qb1 = (q + 1) % self.n_qubits
        return int((self._sigma(b, qb1) + (b * self.delta_sigma)) % self.F)

    def _parity_group(self, b: int) -> list[int]:
        # Group T_b based on stride w_b and start s_b = (b * r_shift) mod Q
        if self.n_qubits == 1:
            return [0]
        w_b = self.parity_spacings[b % len(self.parity_spacings)]
        s_b = (b * self.r_shift) % self.n_qubits
        group = []
        seen = set()
        k = 0
        # Generate until wrap or pass over all qubits with step w_b
        while True:
            idx = (s_b + k * w_b) % self.n_qubits
            if idx in seen:
                break
            seen.add(idx)
            group.append(idx)
            k += 1
            if k > self.n_qubits:
                break
        group.sort()
        return group

    def _parity_indices(self, b: int, group: list[int]) -> list[int]:
        # τ^S indices for parity linear form: (σ_b(q) + d_b^(w)) mod F with d_b^(w) = b * δ_w
        shift = (b * self.delta_w) % self.F
        return [int((self._sigma(b, q) + shift) % self.F) for q in group]

    def _sign(self, op_code: int, b: int, t: int) -> int:
        # Deterministic pseudo-random sign mask in {+1, -1} from a small LCG/xorshift-style mix
        # op_code: 0=RY, 1=RZ, 2=PARITY
        u = (op_code * 73856093) ^ (b * 19349663) ^ (t * 83492791) ^ self._seed
        u &= 0xFFFFFFFF
        # Xorshift
        u ^= (u << 13) & 0xFFFFFFFF
        u ^= (u >> 17) & 0xFFFFFFFF
        u ^= (u << 5) & 0xFFFFFFFF
        return 1 if (u & 1) == 0 else -1

    def _choose_min_blocks(self, m_min: int) -> int:
        # Search a small B to satisfy coverage multiplicity across all F features
        max_B_cap = 12
        for B in range(2, max_B_cap + 1):
            counts = np.zeros(self.F, dtype=int)
            for b in range(B):
                # local maps
                for q in range(self.n_qubits):
                    counts[self._sigma(b, q)] += 1
                    counts[self._tau(b, q)] += 1
                # parity indices
                g = self._parity_group(b)
                p_idx = self._parity_indices(b, g)
                for idx in p_idx:
                    counts[idx] += 1
            if np.min(counts) >= m_min:
                return B
        # Fallback: relax to single coverage if not reached
        if m_min > 1:
            for B in range(2, max_B_cap + 1):
                counts = np.zeros(self.F, dtype=int)
                for b in range(B):
                    for q in range(self.n_qubits):
                        counts[self._sigma(b, q)] += 1
                        counts[self._tau(b, q)] += 1
                    g = self._parity_group(b)
                    for idx in self._parity_indices(b, g):
                        counts[idx] += 1
                if np.min(counts) >= 1:
                    return B
        # Final conservative default
        return 6

    def _precompute_maps_and_signs(self) -> None:
        # Precompute indices and signs for all blocks and qubits
        self._sigma_idx: list[list[int]] = []
        self._tau_idx: list[list[int]] = []
        self._group_wires: list[list[int]] = []
        self._group_parity_idx: list[list[int]] = []
        self._signs_ry: list[list[int]] = []
        self._signs_rz: list[list[int]] = []
        self._signs_parity: list[list[int]] = []
        for b in range(self.B):
            sig_b = [self._sigma(b, q) for q in range(self.n_qubits)]
            tau_b = [self._tau(b, q) for q in range(self.n_qubits)]
            grp = self._parity_group(b)
            pidx = self._parity_indices(b, grp)
            sry = [self._sign(0, b, q) for q in range(self.n_qubits)]
            srz = [self._sign(1, b, q) for q in range(self.n_qubits)]
            sp = [self._sign(2, b, j) for j in range(len(grp))]

            self._sigma_idx.append(sig_b)
            self._tau_idx.append(tau_b)
            self._group_wires.append(grp)
            self._group_parity_idx.append(pidx)
            self._signs_ry.append(sry)
            self._signs_rz.append(srz)
            self._signs_parity.append(sp)

    # ----------------- Circuit building subroutines -----------------
    def _apply_Qb(self, b: int) -> None:
        # Q_b alternating: even -> H; odd -> S then H
        if (b % 2) == 0:
            for q in range(self.n_qubits):
                qml.Hadamard(wires=q)
        else:
            for q in range(self.n_qubits):
                qml.S(wires=q)
                qml.Hadamard(wires=q)

    def _apply_scrambled_cz(self, b: int) -> None:
        # Pre-scrambler C_b: alternating Hadamards on a subset (self-inverse)
        for q in range(self.n_qubits):
            if (q % 2) == (b % 2):
                qml.Hadamard(wires=q)
        # CZ brickwork with stagger
        if self.n_qubits >= 2:
            if (b % 2) == 0:
                # Pairs: (0,1), (2,3), ...
                for q in range(0, self.n_qubits - 1, 2):
                    qml.CZ(wires=[q, q + 1])
            else:
                # Pairs: (1,2), (3,4), ... and ring close (Q-1,0)
                for q in range(1, self.n_qubits - 1, 2):
                    qml.CZ(wires=[q, q + 1])
                # Ring edge for mixing
                qml.CZ(wires=[self.n_qubits - 1, 0])
        # Post-scrambler C_b^† (Hadamard is its own inverse)
        for q in range(self.n_qubits):
            if (q % 2) == (b % 2):
                qml.Hadamard(wires=q)

    def _apply_parity_gadget(self, b: int, y: np.ndarray) -> None:
        # Build parity linear form over group and apply as a phase gadget
        group = self._group_wires[b]
        if not group:
            return
        pidx = self._group_parity_idx[b]
        sp = self._signs_parity[b]
        # Linear form (sparse signed sum of DCT features)
        val = 0.0
        for j, idx in enumerate(pidx):
            val += sp[j] * float(y[idx])
        angle = self.scale_parity * val
        target = group[-1]
        # CNOT ladder to collect Z-parity onto target
        for ctrl in group[:-1]:
            qml.CNOT(wires=[ctrl, target])
        qml.RZ(phi=angle, wires=target)
        # Uncompute
        for ctrl in reversed(group[:-1]):
            qml.CNOT(wires=[ctrl, target])

    # ----------------- Public API -----------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the OGP-Sx-P235-CZ-RS-AX-Min feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Linear preprocessing: x̃ = D x, then DCT-II: y = S x̃
        x = np.asarray(x, dtype=float)
        if x.shape != (self.F,):
            # Coerce or truncate/pad as a defensive fallback
            if x.size < self.F:
                xx = np.zeros(self.F, dtype=float)
                xx[: x.size] = x.ravel()
                x = xx
            else:
                x = x.ravel()[: self.F]
        xt = self.r_vec * x
        y = self.S @ xt

        # Blocks
        for b in range(self.B):
            # Basis-alternating Clifford layer
            self._apply_Qb(b)

            # Local encoders: RY then neighbor-aligned RZ
            sig = self._sigma_idx[b]
            tau = self._tau_idx[b]
            sry = self._signs_ry[b]
            srz = self._signs_rz[b]

            for q in range(self.n_qubits):
                phi_y = self.scale_ry * sry[q] * float(y[sig[q]])
                qml.RY(phi=phi_y, wires=q)

            for q in range(self.n_qubits):
                phi_z = self.scale_rz * srz[q] * float(y[tau[q]])
                qml.RZ(phi=phi_z, wires=q)

            # Phase gadget (sparse parity lift)
            self._apply_parity_gadget(b, y)

            # Conservative CZ entangler sandwiched by a light scrambler
            self._apply_scrambled_cz(b)

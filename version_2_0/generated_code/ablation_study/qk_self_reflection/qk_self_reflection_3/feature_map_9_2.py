import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from math import gcd
import pennylane as qml


class OGPSxP235CZRSTailAXFeatureMap(BaseFeatureMap):
    """OGP-Sx-P235-CZ-RS-TailAX feature map (final refined).

    Block structure (device-size independent):
      - Local single-qubit uploads: RY(α_y * s_y * x[σ_b(q)]) then RZ(α_z * s_z * x[τ_b(q)]).
      - Tail-only axis rotation Q_b on T_b (H for even blocks, S H for odd) to rotate Z-parities to X/Y.
      - Single conjugated parity insertion on tails using a per-block orthonormal transform y_b = S_b x.
      - Conservative scrambler C_b enclosing a CZ brickwork.
      - Lightweight odd/even SWAP layer at block boundaries (and its inverse) to diversify adjacency.

    All angles are linear, non-trainable functions of input x; schedules are modular and Q-independent.

    Args:
        n_qubits (int): number of qubits (Q).
        depth_blocks (int | None): number of blocks B; if None, chosen for coverage with min_multiplicity.
        transform_count (int): number of orthonormal transforms cycled for parity inputs (S_b). Default 2.
        scale_ry (float): α_y global scale for RY. Default π/2.
        scale_rz (float): α_z global scale for local RZ. Default π/(2√2).
        scale_parity (float): α_p global scale for parity RZ. Default π/φ with φ=(1+√5)/2.
        delta_sigma (int): Δ feature stride for σ_b, coprime to F. Default 17.
        delta_tau (int): δ feature stride for τ_b additive block shift, coprime to F. Default 23.
        delta_w (int): δ_w feature stride for parity indices, coprime to F. Default 19.
        r_shift (int): ring step r for tail start s_b, coprime to Q. Default 3.
        min_multiplicity (int): minimal feature coverage multiplicity across σ/τ/parity. Default 2.
        seed (int): seed for deterministic sign masks and orthonormal transforms.
    """

    def __init__(
        self,
        n_qubits: int,
        depth_blocks: int | None = None,
        transform_count: int = 2,
        scale_ry: float = math.pi / 2.0,
        scale_rz: float = math.pi / (2.0 * math.sqrt(2.0)),
        scale_parity: float = math.pi / ((1.0 + math.sqrt(5.0)) / 2.0),
        delta_sigma: int = 17,
        delta_tau: int = 23,
        delta_w: int = 19,
        r_shift: int = 3,
        min_multiplicity: int = 2,
        seed: int = 7,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits

        # Fixed input feature dimension
        self.F: int = 80

        # Scales
        self.scale_ry: float = float(scale_ry)
        self.scale_rz: float = float(scale_rz)
        self.scale_parity: float = float(scale_parity)

        # Seeds and coprimality-enforced strides
        self._seed: int = int(seed) & 0x7FFFFFFF
        self.delta_sigma: int = int(self._nearest_coprime(delta_sigma, self.F))
        self.delta_tau: int = int(self._nearest_coprime(delta_tau, self.F))
        self.delta_w: int = int(self._nearest_coprime(delta_w, self.F))
        self.r_shift: int = int(self._nearest_coprime(r_shift, max(2, self.n_qubits)))

        # Feature multiplier to mix q across features (injective mod F)
        self._r_feature: int = self._nearest_coprime(7, self.F)
        self._t_offset: int = 0  # fixed offset t

        # Tail spacing cycle (use only feasible spacings for given Q)
        base_spacings = [2, 3, 5]
        self.tail_spacings: list[int] = [w for w in base_spacings if w <= max(2, self.n_qubits) and w > 1]
        if not self.tail_spacings:
            self.tail_spacings = [2] if self.n_qubits >= 2 else [1]

        # Transform cycle
        self.transform_count: int = max(1, int(transform_count))
        self._S_list: list[np.ndarray] = self._build_orthonormal_transforms(self.transform_count)

        # Coverage target
        self.min_multiplicity: int = int(max(1, min_multiplicity))

        # Choose B for coverage if not given
        if depth_blocks is None:
            self.B: int = self._choose_min_blocks(self.min_multiplicity)
        else:
            self.B: int = int(max(1, depth_blocks))

        # Precompute schedules and masks
        self._precompute_schedule()

    # ----------------- Math helpers -----------------
    @staticmethod
    def _nearest_coprime(start: int, mod: int) -> int:
        v = max(1, int(start))
        for _ in range(mod + 10):
            if gcd(v, mod) == 1:
                return v
            v += 1
        return 1 if gcd(1, mod) == 1 else 2

    @staticmethod
    def _dct2_orthonormal(F: int) -> np.ndarray:
        n = np.arange(F)
        k = n.reshape(-1, 1)
        S = np.sqrt(2.0 / F) * np.cos((math.pi / F) * (n + 0.5) * k)
        S[0, :] = S[0, :] / math.sqrt(2.0)
        return S

    def _seeded_orthonormal(self, F: int, salt: int) -> np.ndarray:
        # Deterministic orthonormal matrix via QR of seeded Gaussian
        rs = np.random.RandomState((self._seed ^ (0x9E3779B1 + salt)) & 0xFFFFFFFF)
        A = rs.normal(loc=0.0, scale=1.0, size=(F, F))
        Q, R = np.linalg.qr(A)
        # Fix signs for determinism
        d = np.sign(np.diag(R))
        d[d == 0] = 1.0
        Q = Q * d
        return Q.astype(float)

    def _build_orthonormal_transforms(self, M: int) -> list[np.ndarray]:
        trans: list[np.ndarray] = []
        if M >= 1:
            trans.append(self._dct2_orthonormal(self.F))
        for m in range(1, M):
            trans.append(self._seeded_orthonormal(self.F, salt=m))
        return trans

    # ----------------- Index schedules -----------------
    def _sigma(self, b: int, q: int) -> int:
        return int((self._r_feature * q + self._t_offset + b * self.delta_sigma) % self.F)

    def _tau(self, b: int, q: int) -> int:
        qb1 = (q + 1) % self.n_qubits
        d_b = (b * self.delta_tau) % self.F
        return int((self._sigma(b, qb1) + d_b) % self.F)

    def _choose_w_b(self, b: int) -> int:
        # Pick a spacing from the feasible cycle
        if len(self.tail_spacings) == 1:
            return self.tail_spacings[0]
        # Rotate the cycle by b for diversity
        return self.tail_spacings[b % len(self.tail_spacings)]

    def _tails(self, b: int, w_b: int) -> list[int]:
        if self.n_qubits == 1:
            return [0]
        s_b = (b * self.r_shift) % self.n_qubits
        tails: list[int] = []
        k = 0
        seen = set()
        while True:
            q = (s_b + k * w_b) % self.n_qubits
            if q in seen:
                break
            seen.add(q)
            tails.append(q)
            k += 1
            if k > self.n_qubits:
                break
        tails.sort()
        return tails

    def _parity_feature_index(self, b: int, q: int, w_b: int) -> int:
        d_w = (b * self.delta_w) % self.F
        if w_b == 2:
            base = self._sigma(b, (q + 1) % self.n_qubits)
        elif w_b == 3:
            base = self._sigma(b, q)
        elif w_b == 5:
            base = self._sigma(b, (q + 2) % self.n_qubits)
        else:
            base = self._sigma(b, q)
        return int((base + d_w) % self.F)

    # ----------------- Sign masks -----------------
    def _sign_mask(self, op_code: int, b: int, t: int) -> int:
        # op_code: 0=RY, 1=RZ, 2=PARITY. Deterministic pseudo-random ±1
        u = (op_code * 0x1F123BB5) ^ (b * 0x6C8E9CF5) ^ (t * 0x27D4EB2F) ^ self._seed
        u &= 0xFFFFFFFF
        u ^= (u << 13) & 0xFFFFFFFF
        u ^= (u >> 17) & 0xFFFFFFFF
        u ^= (u << 5) & 0xFFFFFFFF
        return 1 if (u & 1) == 0 else -1

    # ----------------- Coverage-driven depth selection -----------------
    def _choose_min_blocks(self, m_min: int) -> int:
        max_cap = 24
        for B in range(3, max_cap + 1):
            counts = np.zeros(self.F, dtype=int)
            for b in range(B):
                # Local uploads
                for q in range(self.n_qubits):
                    counts[self._sigma(b, q)] += 1
                    counts[self._tau(b, q)] += 1
                # Parity uploads on tails
                w_b = self._choose_w_b(b)
                tails = self._tails(b, w_b)
                for q in tails:
                    fidx = self._parity_feature_index(b, q, w_b)
                    counts[fidx] += 1
            if int(np.min(counts)) >= m_min:
                return B
        # Relaxed coverage if strict target not met
        if m_min > 1:
            for B in range(3, max_cap + 1):
                counts = np.zeros(self.F, dtype=int)
                for b in range(B):
                    for q in range(self.n_qubits):
                        counts[self._sigma(b, q)] += 1
                        counts[self._tau(b, q)] += 1
                    w_b = self._choose_w_b(b)
                    tails = self._tails(b, w_b)
                    for q in tails:
                        counts[self._parity_feature_index(b, q, w_b)] += 1
                if int(np.min(counts)) >= 1:
                    return B
        return 12

    # ----------------- Precompute schedules -----------------
    def _precompute_schedule(self) -> None:
        self._sigma_idx: list[list[int]] = []
        self._tau_idx: list[list[int]] = []
        self._tails_list: list[list[int]] = []
        self._parity_fidx: list[list[int]] = []
        self._signs_ry: list[list[int]] = []
        self._signs_rz: list[list[int]] = []
        self._signs_parity: list[list[int]] = []
        self._wb_list: list[int] = []

        for b in range(self.B):
            sig_b = [self._sigma(b, q) for q in range(self.n_qubits)]
            tau_b = [self._tau(b, q) for q in range(self.n_qubits)]
            w_b = self._choose_w_b(b)
            tails = self._tails(b, w_b)
            pfidx = [self._parity_feature_index(b, q, w_b) for q in tails]
            sry = [self._sign_mask(0, b, q) for q in range(self.n_qubits)]
            srz = [self._sign_mask(1, b, q) for q in range(self.n_qubits)]
            sp = [self._sign_mask(2, b, j) for j in range(len(tails))]

            self._sigma_idx.append(sig_b)
            self._tau_idx.append(tau_b)
            self._tails_list.append(tails)
            self._parity_fidx.append(pfidx)
            self._signs_ry.append(sry)
            self._signs_rz.append(srz)
            self._signs_parity.append(sp)
            self._wb_list.append(w_b)

    # ----------------- Gate templates -----------------
    def _apply_swap_layer(self, b: int) -> None:
        if self.n_qubits < 2:
            return
        if (b % 2) == 0:
            # odd-level swaps: (1,2), (3,4), ...
            for i in range(1, self.n_qubits - 1, 2):
                qml.SWAP(wires=[i, i + 1])
        else:
            # even-level swaps: (0,1), (2,3), ...
            for i in range(0, self.n_qubits - 1, 2):
                qml.SWAP(wires=[i, i + 1])

    def _apply_tail_basis(self, b: int, tails: list[int], inverse: bool = False) -> None:
        # Q_b on tails only: even -> H; odd -> S then H. Inverse accordingly.
        if (b % 2) == 0:
            # H is self-inverse
            for q in tails:
                qml.Hadamard(wires=q)
        else:
            if not inverse:
                for q in tails:
                    qml.S(wires=q)
                    qml.Hadamard(wires=q)
            else:
                for q in tails:
                    qml.Hadamard(wires=q)
                    qml.adjoint(qml.S)(wires=q)

    def _apply_parity_cluster(self, b: int, y_b: np.ndarray) -> None:
        # Apply parity gadgets per tail using local CNOT ladders of length w_b
        tails = self._tails_list[b]
        if len(tails) == 0:
            return
        sp = self._signs_parity[b]
        pfidx = self._parity_fidx[b]
        w_b = self._wb_list[b]
        L = max(1, min(w_b, self.n_qubits))
        for j, q in enumerate(tails):
            angle = self.scale_parity * sp[j] * float(y_b[pfidx[j]])
            # Collect parity from L-1 preceding neighbors onto target q
            ctrls = [((q - k - 1) % self.n_qubits) for k in range(L - 1)]
            for c in ctrls:
                qml.CNOT(wires=[c, q])
            qml.RZ(phi=angle, wires=q)
            for c in reversed(ctrls):
                qml.CNOT(wires=[c, q])

    def _apply_scrambled_cz(self, b: int) -> None:
        # Conservative scrambler: alternate H on a parity of wires, sandwiching CZ brickwork
        # Pre-scramble (self-inverse pattern)
        parity = b % 2
        for q in range(self.n_qubits):
            if (q % 2) == parity:
                qml.Hadamard(wires=q)
        # CZ brickwork
        if self.n_qubits >= 2:
            if (b % 2) == 0:
                for q in range(0, self.n_qubits - 1, 2):
                    qml.CZ(wires=[q, q + 1])
            else:
                for q in range(1, self.n_qubits - 1, 2):
                    qml.CZ(wires=[q, q + 1])
                # ring closure for mixing
                qml.CZ(wires=[self.n_qubits - 1, 0])
        # Post-scramble (undo)
        for q in range(self.n_qubits):
            if (q % 2) == parity:
                qml.Hadamard(wires=q)

    # ----------------- Public API -----------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the OGP-Sx-P235-CZ-RS-TailAX feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Ensure correct length
        x = np.asarray(x, dtype=float).ravel()
        if x.size != self.F:
            if x.size < self.F:
                xx = np.zeros(self.F, dtype=float)
                xx[: x.size] = x
                x = xx
            else:
                x = x[: self.F]

        # Build blocks
        for b in range(self.B):
            # Block boundary swap layer
            self._apply_swap_layer(b)

            # Local uploads (linear in raw x)
            sig = self._sigma_idx[b]
            tau = self._tau_idx[b]
            sry = self._signs_ry[b]
            srz = self._signs_rz[b]
            for q in range(self.n_qubits):
                phi_y = self.scale_ry * sry[q] * float(x[sig[q]])
                qml.RY(phi=phi_y, wires=q)
            for q in range(self.n_qubits):
                phi_z = self.scale_rz * srz[q] * float(x[tau[q]])
                qml.RZ(phi=phi_z, wires=q)

            # Tail-only basis rotation, parity gadget on S_b x, then undo basis
            tails = self._tails_list[b]
            self._apply_tail_basis(b, tails, inverse=False)
            S_b = self._S_list[b % len(self._S_list)]
            y_b = S_b @ x
            self._apply_parity_cluster(b, y_b)
            self._apply_tail_basis(b, tails, inverse=True)

            # Conservative scrambler enclosing CZ brickwork
            self._apply_scrambled_cz(b)

            # Inverse swap layer (same as forward since SWAP is self-inverse)
            self._apply_swap_layer(b)

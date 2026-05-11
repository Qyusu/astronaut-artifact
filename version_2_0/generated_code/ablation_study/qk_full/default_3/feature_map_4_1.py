import math
from typing import List, Optional, Tuple

import numpy as np

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap


class LeanPaMHISv4R2FeatureMap(BaseFeatureMap):
    """Lean-PaM-HIS-v4-R2 feature map.

    Implements a balanced-block, role-rotating, HIS-style feature map with
    deterministic scaling and parity mixers. It is independent of the number of qubits.

    Args:
        n_qubits (int): Number of qubits.
        blocks (int, optional): Number of encoding blocks B. Controls depth and pair coverage.
            Defaults to 10 (good default for Q=10 and F=80).
        kappa (float, optional): Global encoding strength (alpha = beta = kappa).
            Defaults to np.pi/4 to avoid angle wrap with normalized inputs.
        s_base (float, optional): Deterministic scale for features in [0,1]:
            theta = kappa * (x - 0.5) / s_base. Defaults to 0.3 to target ~pi/4 typical spread.
        diffuser_every (int, optional): Place the HIS diffuser every N blocks. Defaults to 1.
        mixer_sequence (Optional[List[str]], optional): Optional per-block mixer types from
            {"local", "butterfly", "seeded"}. If None, uses a deterministic repeating pattern
            ensuring at least one long-chord mixer every few blocks. Defaults to None.

    Notes:
        - The input x must have shape (F,), with F=80 for MNIST-PCA in this project.
        - No measurements are included.
        - The implementation dynamically adapts to any n_qubits and any feature length.
    """

    def __init__(
        self,
        n_qubits: int,
        blocks: int = 10,
        kappa: float = float(np.pi / 4),
        s_base: float = 0.3,
        diffuser_every: int = 1,
        mixer_sequence: Optional[List[str]] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.blocks: int = int(blocks)
        self.kappa: float = float(kappa)
        self.s_base: float = float(s_base)
        self.diffuser_every: int = max(1, int(diffuser_every))

        # Deterministic mixer schedule: alternate local, butterfly, seeded
        if mixer_sequence is None:
            base = ["local", "butterfly", "seeded", "local"]
            seq = [base[i % len(base)] for i in range(self.blocks)]
            self.mixer_sequence: List[str] = seq
        else:
            # sanitize entries
            allowed = {"local", "butterfly", "seeded"}
            self.mixer_sequence = [m if m in allowed else "local" for m in mixer_sequence]
            if len(self.mixer_sequence) < self.blocks:
                # repeat deterministically if shorter than blocks
                fill = [self.mixer_sequence[i % len(self.mixer_sequence)] for i in range(self.blocks)]
                self.mixer_sequence = fill

    # -------------------------------
    # Helpers (deterministic mixers)
    # -------------------------------
    @staticmethod
    def _gcd(a: int, b: int) -> int:
        while b:
            a, b = b, a % b
        return a

    def _lin_perm(self, q: int, a: int, o: int, Q: int) -> int:
        # Linear congruential permutation on [0, Q)
        return (a * q + o) % Q

    def _block_permutation(self, b: int, Q: int) -> List[int]:
        # Choose a_b coprime with Q; o_b an offset
        a_b = 2 * b + 1
        if self._gcd(a_b, Q) != 1:
            a_b = 1
        o_b = (b * (b + 1) // 2) % Q
        return [self._lin_perm(q=q, a=a_b, o=o_b, Q=Q) for q in range(Q)]

    def _mixer_pairs_local(self, Q: int) -> List[Tuple[int, int]]:
        # Nearest-neighbor chain 0->1->...->Q-1
        if Q <= 1:
            return []
        return [(i, i + 1) for i in range(Q - 1)]

    def _mixer_pairs_butterfly(self, Q: int) -> List[Tuple[int, int]]:
        # Multi-scale matching distances 1,2,4,... using ring wrap to ensure long chords
        pairs: List[Tuple[int, int]] = []
        if Q <= 1:
            return pairs
        # distances up to floor(Q/2)
        max_d = max(1, Q // 2)
        seen = set()
        d = 1
        while d <= max_d:
            for i in range(Q):
                j = (i + d) % Q
                a, c = (i, j) if i < j else (j, i)
                key = (a, c)
                if a != c and key not in seen:
                    pairs.append((a, c))
                    seen.add(key)
            d *= 2
        return pairs

    def _mixer_pairs_seeded(self, Q: int, b: int) -> List[Tuple[int, int]]:
        # Deterministic seeded long-range matching via step s coprime-ish with Q
        pairs: List[Tuple[int, int]] = []
        if Q <= 1:
            return pairs
        s = (2 * b + 3) % Q
        if s == 0:
            s = 1
        # collect unique undirected pairs (i, (i+s) mod Q)
        seen = set()
        for i in range(Q):
            j = (i + s) % Q
            a, c = (i, j) if i < j else (j, i)
            if a != c and (a, c) not in seen:
                pairs.append((a, c))
                seen.add((a, c))
        return pairs

    def _mixer_pairs(self, kind: str, Q: int, b: int) -> List[Tuple[int, int]]:
        if kind == "local":
            return self._mixer_pairs_local(Q)
        if kind == "butterfly":
            return self._mixer_pairs_butterfly(Q)
        if kind == "seeded":
            return self._mixer_pairs_seeded(Q, b)
        # fallback
        return self._mixer_pairs_local(Q)

    def _apply_mixer(self, pairs: List[Tuple[int, int]]) -> None:
        # Apply compute U_M via sequence of CNOTs
        for c, t in pairs:
            qml.CNOT(wires=[c, t])

    def _uncompute_mixer(self, pairs: List[Tuple[int, int]]) -> None:
        # Apply U_M^\dagger (same CNOTs reversed since CNOT is self-inverse)
        for c, t in reversed(pairs):
            qml.CNOT(wires=[c, t])

    def _his_diffuser(self, Q: int, depth: int) -> None:
        # H^\otimes Q E H^\otimes Q with E = ring of CZ layers with shifts
        for w in range(Q):
            qml.Hadamard(wires=w)
        if Q >= 2:
            for d in range(depth):
                shift = d % Q
                for i in range(Q):
                    j = (i + 1 + shift) % Q
                    if i != j:
                        qml.CZ(wires=[i, j])
        for w in range(Q):
            qml.Hadamard(wires=w)

    # -------------------------------
    # Core feature map
    # -------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q: int = int(self.n_qubits)
        F: int = int(x.shape[0])
        if Q <= 0:
            return

        # Deterministic per-feature scaling and encoding angles
        # theta = kappa * (x - 0.5) / s_base
        # Will be computed on-the-fly per role assignment
        kappa = self.kappa
        s = self.s_base if self.s_base != 0.0 else 1.0

        for b in range(self.blocks):
            # Optionally place diffuser at this block (H E H with depth alternating 1/2)
            if (b % self.diffuser_every) == 0:
                d_b = 1 + (b % 2)  # controlled parity-weight histogram spread
                self._his_diffuser(Q=Q, depth=d_b)

            # Role-rotating feature-to-qubit assignments
            # Build a block permutation of qubits and block-local feature indices
            perm_q = self._block_permutation(b=b, Q=Q)
            base_start = (3 * Q * b) % max(1, F)
            # Using modulo to allow collisions if 3Q > F
            feats_block = [int((base_start + i) % F) for i in range(3 * Q)]

            # Prepare angles for each qubit under permutation
            theta_y: List[float] = [0.0] * Q
            phi_z1: List[float] = [0.0] * Q
            phi_z2: List[float] = [0.0] * Q
            for q in range(Q):
                fq_sigma = feats_block[perm_q[q] % (3 * Q)]
                fq_tau = feats_block[(Q + perm_q[q]) % (3 * Q)]
                fq_tau2 = feats_block[(2 * Q + perm_q[q]) % (3 * Q)]
                # Deterministic scaling
                theta_y[q] = kappa * ((float(x[fq_sigma]) - 0.5) / s)
                phi_z1[q] = kappa * ((float(x[fq_tau]) - 0.5) / s)
                phi_z2[q] = kappa * ((float(x[fq_tau2]) - 0.5) / s)

            # Parity mixer U_M,b (compute), RZ layer on all qubits, uncompute
            mixer_kind = self.mixer_sequence[b % len(self.mixer_sequence)]
            pairs = self._mixer_pairs(kind=mixer_kind, Q=Q, b=b)
            if pairs:
                self._apply_mixer(pairs)
            # Apply U_M,b^\dagger RZ(...) U_M,b by ordering: U_M, RZ, U_M^\dagger
            for q in range(Q):
                qml.RZ(phi=phi_z2[q], wires=q)
            if pairs:
                self._uncompute_mixer(pairs)

            # Local upload: product over qubits of RZ(phi_z1) then RY(theta_y)
            for q in range(Q):
                qml.RZ(phi=phi_z1[q], wires=q)
                qml.RY(phi=theta_y[q], wires=q)

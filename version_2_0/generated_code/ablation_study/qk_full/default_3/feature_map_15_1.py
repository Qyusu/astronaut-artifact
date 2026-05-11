import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional


class CanonHISLCGTreeMixV17FeatureMap(BaseFeatureMap):
    """Canon-HIS-LCG-TreeMix v17 feature map (noiseless-sim friendly, Q-agnostic).

    Design highlights
    - Blocked HIS upload with fixed linear encodings.
    - Butterfly U_tree mixer (radix-2), padded to next power-of-two, with alternating control orientation across blocks.
    - Deterministic Berger (round-robin) schedules for feature permutations (\sigma, \tau, \tau2) to guarantee uniform exposure.
    - Optional low-cost E_b mixers (round-robin/expander) between global H-layers.

    Args:
        n_qubits (int): number of qubits (Q)
        blocks (int, optional): number of HIS blocks B. Defaults to 4.
        kappa (float, optional): rotation scaling in {pi/8, pi/4, pi/2}. Defaults to np.pi/4.
        gamma (Optional[float], optional): per-fold scaling. If None, set to 1.0. Defaults to None.
        e_mixer (str, optional): E_b mixer: 'identity' | 'rr' | 'expander'. Defaults to 'rr'.
        expander_degree (int, optional): degree d for 'expander' mixer (number of RR rounds per block). Defaults to 3.
        seed (int, optional): RNG seed for sign masks M_{b,q}. Defaults to 42.
    """

    def __init__(
        self,
        n_qubits: int,
        blocks: int = 4,
        kappa: float = float(np.pi / 4.0),
        gamma: Optional[float] = None,
        e_mixer: str = "rr",
        expander_degree: int = 3,
        seed: int = 42,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.blocks: int = max(1, int(blocks))
        self.kappa: float = float(kappa)
        self.gamma: float = 1.0 if gamma is None else float(gamma)
        self.e_mixer: str = e_mixer.lower()
        if self.e_mixer not in {"identity", "rr", "expander"}:
            self.e_mixer = "rr"
        self.expander_degree: int = max(1, int(expander_degree))
        self.seed: int = int(seed)

        # constants
        self.n_features: int = 80  # PCA-compressed MNIST features

        # precompute schedules and masks
        self._rng = np.random.default_rng(self.seed)
        self._M = self._build_sign_mask(self.blocks, self.n_qubits, self._rng)
        self._s_block = np.array([1 if (b % 2 == 0) else -1 for b in range(self.blocks)], dtype=float)

        # feature index schedules using Berger round-robin tables over N=80
        self._sigma, self._tau, self._tau2 = self._build_feature_permutations(
            N=self.n_features, Q=self.n_qubits, B=self.blocks
        )

        # U_tree pair lists per stage (forward order); will be reversed for adjoint
        self._utree_pairs_per_stage = self._build_utree_pairs(self.n_qubits)

        # E_b mixer (on the qubit wires) precomputed RR rounds
        self._rr_rounds_qubits = self._build_rr_rounds(self.n_qubits)

    # -------------------- helpers (deterministic schedules) --------------------
    @staticmethod
    def _build_sign_mask(B: int, Q: int, rng: np.random.Generator) -> np.ndarray:
        # Rademacher ±1 mask M_{b,q}
        return rng.choice([-1.0, 1.0], size=(B, Q))

    @staticmethod
    def _build_rr_rounds(N: int) -> List[List[Tuple[int, int]]]:
        # Berger (round-robin) perfect matchings over N items.
        # For N odd, we add a ghost and remove pairs involving the ghost.
        if N <= 1:
            return [[]]
        ghost = False
        if N % 2 == 1:
            ghost = True
            L = list(range(N)) + [N]
            NN = N + 1
        else:
            L = list(range(N))
            NN = N
        rounds: List[List[Tuple[int, int]]] = []
        R = NN - 1
        for _ in range(R):
            pairs = []
            for i in range(NN // 2):
                a = L[i]
                b = L[NN - 1 - i]
                if ghost and (a == N or b == N):
                    continue
                pairs.append((a, b))
            rounds.append(pairs)
            # rotate all but first element
            L = [L[0]] + [L[-1]] + L[1:-1]
        return rounds

    @staticmethod
    def _flatten_pairs(pairs: List[Tuple[int, int]]) -> List[int]:
        out: List[int] = []
        for a, b in pairs:
            out.append(a)
            out.append(b)
        return out

    def _build_feature_permutations(
        self, N: int, Q: int, B: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Build three independent deterministic permutations per block using Berger rounds over N features.
        rounds = self._build_rr_rounds(N)
        R = max(1, len(rounds))  # R = N-1 for even N

        sigma = np.zeros((B, Q), dtype=int)
        tau = np.zeros((B, Q), dtype=int)
        tau2 = np.zeros((B, Q), dtype=int)

        # distinct offsets to diversify the three sequences
        offsets = (0, 7 % R, 23 % R)
        shifts = (0, (N // 3), (2 * N // 3))

        for b in range(B):
            for perm_arr, off, sh in ((sigma, offsets[0], shifts[0]), (tau, offsets[1], shifts[1]), (tau2, offsets[2], shifts[2])):
                rnd = rounds[(b + off) % R]
                flat = self._flatten_pairs(rnd)  # length N
                start = (b * Q + sh) % N
                for q in range(Q):
                    perm_arr[b, q] = flat[(start + q) % N]
        return sigma, tau, tau2

    def _build_utree_pairs(self, Q: int) -> List[List[Tuple[int, int, int]]]:
        # Build radix-2 butterfly stages on n=2^m, paired as (i, i ^ 2^t) grouped into blocks.
        # Only emit pairs with both indices < Q (physical wires only).
        if Q <= 1:
            return []
        m = int(np.ceil(np.log2(Q)))
        n = 1 << m
        stages: List[List[Tuple[int, int, int]]] = []
        for t in range(m):
            stride = 1 << t
            blk = 1 << (t + 1)
            pairs: List[Tuple[int, int, int]] = []
            for k in range(0, n, blk):
                for off in range(stride):
                    i = k + off
                    j = i + stride
                    if i < Q and j < Q:
                        # bucket index for alternating control within stage
                        bucket = k // blk
                        pairs.append((i, j, bucket))
            stages.append(pairs)
        return stages

    # -------------------- mixers --------------------
    def _apply_E_b(self, b: int) -> None:
        # E_b mixer: applied between H^⊗Q sandwiches
        if self.e_mixer == "identity" or self.n_qubits <= 1:
            return
        rounds = self._rr_rounds_qubits
        R = max(1, len(rounds))
        orient = (b % 2 == 0)  # alternate control direction across blocks

        if self.e_mixer == "rr":
            r = b % R
            for a, c in rounds[r]:
                if orient:
                    qml.CNOT(wires=[a, c])
                else:
                    qml.CNOT(wires=[c, a])
            return

        if self.e_mixer == "expander":
            r0 = (b * (self.expander_degree + 1)) % R
            for k in range(self.expander_degree):
                r = (r0 + k) % R
                for a, c in rounds[r]:
                    if orient:
                        qml.CNOT(wires=[a, c])
                    else:
                        qml.CNOT(wires=[c, a])
            return

    # -------------------- U_tree --------------------
    def _apply_utree(self, b: int, reverse: bool = False) -> None:
        # Apply U_tree stages; reverse=True applies adjoint (reverse stage order).
        if not self._utree_pairs_per_stage:
            return
        stages = self._utree_pairs_per_stage[::-1] if reverse else self._utree_pairs_per_stage
        for t, pairs in enumerate(stages):
            # alternate control across buckets within stage and across blocks
            for (i, j, bucket) in pairs:
                # orientation toggles by (b + bucket) parity, providing mirrored symmetry
                orient = ((b + bucket) % 2 == 0)
                if orient:
                    qml.CNOT(wires=[i, j])
                else:
                    qml.CNOT(wires=[j, i])

    # -------------------- main feature map --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the Canon-HIS-LCG-TreeMix v17 circuit.

        Args:
            x (np.ndarray): input data shape is (80,). Values are assumed in [0,1].
        """
        Q = self.n_qubits
        if Q == 0:
            return
        # Safe access to features
        # Ensure 1D contiguous float array
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size < self.n_features:
            # wrap if fewer provided, though expected is 80
            xin = np.pad(x, (0, self.n_features - x.size), mode="wrap")
        else:
            xin = x[: self.n_features]

        for b in range(self.blocks):
            # Global H, low-cost mixer E_b, then H back (basis change sandwich)
            for q in range(Q):
                qml.H(wires=q)
            self._apply_E_b(b)
            for q in range(Q):
                qml.H(wires=q)

            # Set per-block scalar and per-qubit sign
            s_b = self._s_block[b]
            # A_{b,q} upload (RX/RY), then two phase uploads with U_tree between them
            for q in range(Q):
                idx_sigma = int(self._sigma[b, q]) % self.n_features
                coeff = self.kappa * self.gamma * s_b * self._M[b, q]
                theta = coeff * float(xin[idx_sigma])
                if ((b + q) % 2) == 0:
                    qml.RX(phi=theta, wires=q)
                else:
                    qml.RY(phi=theta, wires=q)

            # First RZ layer
            for q in range(Q):
                idx_tau = int(self._tau[b, q]) % self.n_features
                phi = self.kappa * self.gamma * s_b * self._M[b, q] * float(xin[idx_tau])
                qml.RZ(phi=phi, wires=q)

            # U_tree dagger
            self._apply_utree(b, reverse=True)

            # Second RZ layer (after U_tree^†)
            for q in range(Q):
                idx_tau2 = int(self._tau2[b, q]) % self.n_features
                phi2 = self.kappa * self.gamma * s_b * self._M[b, q] * float(xin[idx_tau2])
                qml.RZ(phi=phi2, wires=q)

            # U_tree forward
            self._apply_utree(b, reverse=False)

import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional


class EDGEPLEXv2FeatureMap(BaseFeatureMap):
    """EDGE‑PLEX v2.0: Robust Parity‑Echo Multi‑Scale Map with Prime‑Step Tiling.

    - Linear, non-trainable angles in x.
    - Device-agnostic and dynamic in n_qubits.
    - Deterministic prime-step tiling for uniform coordinate coverage.
    - Parity-echo blocks (CNOT fan-in to block roots) with {I, H, HS} root twirls.
    - HS-twirled per-wire Z-rotations on non-root wires.

    Defaults target good accuracy on n_qubits = 10 noiseless simulators.
    """

    # non-init constants
    _BANK_MULTIPLIER: int = 6  # number of rows in bank ≈ _BANK_MULTIPLIER * d

    def __init__(
        self,
        n_qubits: int,
        L: int = 8,
        alpha_y: float = float(np.pi),
        beta: float = float(0.55 * np.pi),
        gamma: float = float(0.28 * np.pi),
        seed: int = 7,
        block_sizes: Optional[List[int]] = None,
        use_entanglers: bool = True,
    ) -> None:
        """Initialize the EDGE-PLEX v2.0 feature map.

        Args:
            n_qubits (int): number of qubits
            L (int, optional): number of layers. Defaults to 8.
            alpha_y (float, optional): scaling for RY angles. Defaults to pi.
            beta (float, optional): scaling for parity-echo angles. Defaults to 0.55*pi.
            gamma (float, optional): scaling for HS-twirled per-wire RZ angles. Defaults to 0.28*pi.
            seed (int, optional): deterministic seed for offsets. Defaults to 7.
            block_sizes (List[int], optional): block-size schedule; if None, uses [3,4,3,2].
            use_entanglers (bool, optional): include CZ ring entanglers (dist=1,2) per layer. Defaults to True.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.L: int = int(L)
        self.alpha_y: float = float(alpha_y)
        self.beta: float = float(beta)
        self.gamma: float = float(gamma)
        self.seed: int = int(seed)
        self.use_entanglers: bool = bool(use_entanglers)
        self.block_sizes: List[int] = block_sizes if block_sizes is not None else [3, 4, 3, 2]

        # internals (lazy init per input dimension d)
        self._d: int = -1
        self._M: int = 0
        self._RB: Optional[np.ndarray] = None  # (M, d) row bank
        self._base_W: int = 0
        self._base_A: int = 0
        self._pW: int = 0
        self._pA: int = 0
        self._initialized: bool = False

        # parity root twirl basis cycle
        self._parity_bases: List[str] = ["I", "H", "HS"]

    # -------------- prime helpers --------------
    def _is_prime(self, k: int) -> bool:
        if k <= 1:
            return False
        if k <= 3:
            return True
        if k % 2 == 0 or k % 3 == 0:
            return False
        i = 5
        while i * i <= k:
            if k % i == 0 or k % (i + 2) == 0:
                return False
            i += 6
        return True

    def _next_prime_ge(self, k: int) -> int:
        p = max(2, int(k))
        while not self._is_prime(p):
            p += 1
        return p

    def _coprime_prime_ge(self, k: int, d: int) -> int:
        p = self._next_prime_ge(k)
        while np.gcd(p, d) != 1:
            p = self._next_prime_ge(p + 1)
        return p

    # -------------- row bank construction --------------
    def _normalize_l1(self, v: np.ndarray) -> np.ndarray:
        n1 = float(np.sum(np.abs(v)))
        if n1 < 1e-12:
            v = v + 1e-6
            n1 = float(np.sum(np.abs(v)))
        return v / n1

    def _build_bank(self, M: int, d: int) -> np.ndarray:
        rows: List[np.ndarray] = []
        # 1) Identity spikes e_j for guaranteed coverage
        for j in range(d):
            v = np.zeros(d, dtype=float)
            v[j] = 1.0
            rows.append(self._normalize_l1(v))
            if len(rows) >= M:
                break
        if len(rows) >= M:
            return np.stack(rows, axis=0)

        # 2) Cosine/DCT-like rows
        Kc = max(10, min(d // 2, d - 1))
        for k in range(1, Kc + 1):
            j = np.arange(d, dtype=float)
            v = np.cos(2.0 * np.pi * k * j / float(d))
            v -= np.mean(v)
            rows.append(self._normalize_l1(v))
            if len(rows) >= M:
                break
        if len(rows) >= M:
            return np.stack(rows, axis=0)

        # 3) Local boxcar windows at multi-scales via prime-stepped anchors
        scales = [max(2, d // 20), max(3, d // 10), max(5, d // 5)]
        for s in scales:
            step = self._coprime_prime_ge(max(2, d // max(1, s)), d)
            for t in range(d):
                anchor = (t * step + 11 * s + 7 * self.seed) % d
                v = np.zeros(d, dtype=float)
                end = (anchor + s) % d
                if anchor < end:
                    v[anchor:end] = 1.0
                else:
                    v[anchor:] = 1.0
                    v[:end] = 1.0
                rows.append(self._normalize_l1(v))
                if len(rows) >= M:
                    break
            if len(rows) >= M:
                break
        if len(rows) >= M:
            return np.stack(rows, axis=0)

        # 4) Rademacher/stripe patterns from sinusoid signs with prime frequencies
        freq_start = self._next_prime_ge(3)
        freqs = []
        f = freq_start
        while len(freqs) < max(10, d // 2):
            if self._is_prime(f) and (f % d) != 0:
                freqs.append(f)
            f += 1
        phases = [0.0, np.pi / 7.0, np.pi / 5.0, np.pi / 3.0]
        jj = np.arange(d, dtype=float)
        for m in freqs:
            for ph in phases:
                v = np.sign(np.sin(2.0 * np.pi * m * jj / float(d) + ph))
                rows.append(self._normalize_l1(v))
                if len(rows) >= M:
                    break
            if len(rows) >= M:
                break

        # truncate/pad
        if len(rows) < M:
            # deterministic filler: small random-like with seed
            rng = np.random.RandomState(123456 + self.seed)
            while len(rows) < M:
                v = rng.randn(d)
                rows.append(self._normalize_l1(v))
        return np.stack(rows[:M], axis=0)

    # -------------- schedule helpers --------------
    def _lazy_build(self, d: int) -> None:
        self._d = int(d)
        self._M = int(max(self._BANK_MULTIPLIER * d, self.L * self.n_qubits * 4))
        self._RB = self._build_bank(M=self._M, d=self._d)

        # base offsets derived from seed
        self._base_W = (97 * self.seed + 17) % self._M
        self._base_A = (193 * self.seed + 31) % self._M

        # prime-steps (coprime with d)
        step_hint = int(np.ceil(d / max(1, self.n_qubits)))
        self._pW = self._coprime_prime_ge(step_hint, d)
        self._pA = self._coprime_prime_ge(step_hint + 1, d)

        self._initialized = True

    def _idx_W(self, l: int, q: int) -> int:
        # idx_W(l,q) = (base_W + l*n + q*pW) mod M
        return (self._base_W + l * self.n_qubits + q * self._pW) % self._M

    def _idx_A(self, l: int, q: int) -> int:
        # idx_A(l,q) = (base_A + l*floor(M/4) + q*pA) mod M
        return (self._base_A + l * (self._M // 4) + q * self._pA) % self._M

    def _parity_row_idx(self, l: int, k: int, bs: int, root: int) -> int:
        # idx_a(l,k) = (17l + 31k + 13|B| + 7r(B)) mod M
        return (17 * l + 31 * k + 13 * bs + 7 * root) % self._M

    def _apply_basis_single(self, wire: int, basis: str, dagger: bool) -> None:
        if basis == "I":
            return
        if basis == "H":
            qml.Hadamard(wires=wire)
            return
        if basis == "HS":
            if dagger:
                qml.adjoint(qml.S)(wires=wire)
                qml.Hadamard(wires=wire)
            else:
                qml.Hadamard(wires=wire)
                qml.S(wires=wire)
            return
        # default fallback
        qml.Hadamard(wires=wire)

    def _apply_basis_all(self, basis: str, dagger: bool) -> None:
        if basis == "I":
            return
        for w in range(self.n_qubits):
            self._apply_basis_single(wire=w, basis=basis, dagger=dagger)

    def _blocks_for_layer(self, l: int) -> List[List[int]]:
        n = self.n_qubits
        if n <= 0:
            return []
        # choose block size for this layer
        bs = max(1, min(self.block_sizes[l % len(self.block_sizes)], n))
        # prime offsets for start index
        p1 = self._coprime_prime_ge(3, n)
        p2 = self._coprime_prime_ge(5, n)
        start0 = (l * p1 + bs * p2 + self.seed) % n
        blocks: List[List[int]] = []
        covered = set()
        # create disjoint contiguous blocks covering all wires once
        for k in range(int(np.ceil(n / bs))):
            st = (start0 + k * bs) % n
            B: List[int] = []
            for t in range(bs):
                q = (st + t) % n
                if q not in covered:
                    B.append(q)
                    covered.add(q)
            if len(B) > 0:
                blocks.append(B)
        # if any leftover (shouldn't), add singleton blocks
        for q in range(n):
            if q not in covered:
                blocks.append([q])
        return blocks

    def _entangler_ring(self, distance: int) -> None:
        if self.n_qubits < 2:
            return
        d = max(1, min(distance, self.n_qubits // 2 if self.n_qubits > 2 else 1))
        for i in range(self.n_qubits):
            j = (i + d) % self.n_qubits
            qml.CZ(wires=[i, j])

    def _permutation_layer(self, l: int) -> None:
        # nearest-neighbor swaps alternating
        if self.n_qubits < 2:
            return
        if (l % 2) == 0:
            pairs = [(i, i + 1) for i in range(0, self.n_qubits - 1, 2)]
        else:
            pairs = [(i, i + 1) for i in range(1, self.n_qubits - 1, 2)]
        for a, b in pairs:
            qml.SWAP(wires=[a, b])

    # -------------- circuit --------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the EDGE‑PLEX v2.0 feature map circuit.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        d = int(x.shape[0])
        if (not self._initialized) or (self._d != d):
            self._lazy_build(d=d)
        assert self._RB is not None

        # precompute all linear projections r_i · x
        RBx = self._RB @ x  # shape (M,)

        for l in range(self.L):
            # 1) RY block with prime-stepped rows
            for q in range(self.n_qubits):
                idx = self._idx_W(l=l, q=q)
                theta_y = float(self.alpha_y * RBx[idx])
                qml.RY(phi=theta_y, wires=q)

            # 2) Determine blocks and roots for this layer
            blocks = self._blocks_for_layer(l=l)
            roots = [B[len(B) // 2] for B in blocks] if len(blocks) > 0 else []
            roots_set = set(roots)

            # 3) HS-twirled per-wire Z rotations on non-root wires
            self._apply_basis_all(basis="HS", dagger=False)
            for q in range(self.n_qubits):
                if q in roots_set:
                    continue
                idx = self._idx_A(l=l, q=q)
                theta_z = float(self.gamma * RBx[idx])
                qml.RZ(phi=theta_z, wires=q)
            self._apply_basis_all(basis="HS", dagger=True)

            # 4) Parity-echo blocks
            for k, B in enumerate(blocks):
                if len(B) == 0:
                    continue
                root = B[len(B) // 2]
                bs = len(B)
                idxp = self._parity_row_idx(l=l, k=k, bs=bs, root=root)
                pB = float(RBx[idxp])
                theta_echo = float(self.beta * pB)

                # CNOT fan-in to root
                for q in B:
                    if q == root:
                        continue
                    qml.CNOT(wires=[q, root])

                # root twirl and RZ
                basis = self._parity_bases[(l + k) % len(self._parity_bases)]
                self._apply_basis_single(wire=root, basis=basis, dagger=True)
                qml.RZ(phi=theta_echo, wires=root)
                self._apply_basis_single(wire=root, basis=basis, dagger=False)

                # uncompute
                for q in reversed(B):
                    if q == root:
                        continue
                    qml.CNOT(wires=[q, root])

            # 5) Optional entanglers (local and expanded rings)
            if self.use_entanglers:
                self._entangler_ring(distance=1)
                if self.n_qubits >= 4:
                    self._entangler_ring(distance=2)

            # 6) Wire permutation layer
            self._permutation_layer(l=l)

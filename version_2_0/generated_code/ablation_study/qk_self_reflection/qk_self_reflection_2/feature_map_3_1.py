import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import List, Optional, Tuple
import pennylane as qml


class H2CascadeHISFeatureMap(BaseFeatureMap):
    """H2Cascade‑HIS: Two‑Tap Hadamard‑Phase Mixer with Head‑Indexed Sparse Encoders.

    Deterministic, linear-in-data feature map with ancilla two-tap mixing and
    PCA-order-aware sparse encoder banks. Works for any number of qubits.

    Args:
        n_qubits (int): total number of qubits (ancilla + work)
        layers (int, optional): number of encoder layers L. Defaults to 3.
        ancilla_qubits (Optional[int], optional): number of ancilla m. If None,
            chosen deterministically from n_qubits. Defaults to None.
        bank_size (int, optional): number of rows B per axis bank. Defaults to 16.
        f_local (int, optional): local sparsity (contiguous window width). Defaults to 6.
        f_global (int, optional): global sparsity (uniformly spaced count). Defaults to 8.
        mu_target (float, optional): incoherence threshold for greedy selection. Defaults to 0.35.
        t_min (int, optional): minimum coverage multiplicity per PCA coordinate across axes. Defaults to 2.

    Notes:
        - Input x is assumed already PCA-ordered and normalized to [0, 1].
        - No trainable parameters; all choices deterministic.
    """

    def __init__(
        self,
        n_qubits: int,
        layers: int = 3,
        ancilla_qubits: Optional[int] = None,
        bank_size: int = 16,
        f_local: int = 6,
        f_global: int = 8,
        mu_target: float = 0.35,
        t_min: int = 2,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # core hyperparameters
        self.n_qubits: int = n_qubits
        self.layers: int = max(1, int(layers))
        self.bank_size: int = max(4, int(bank_size))
        self.f_local: int = max(2, int(f_local))
        self.f_global: int = max(2, int(f_global))
        self.mu_target: float = float(mu_target)
        self.t_min: int = max(1, int(t_min))

        # choose ancilla m deterministically from n_qubits if not provided
        if ancilla_qubits is None:
            if n_qubits >= 10:
                m = 3
            elif n_qubits >= 6:
                m = 2
            else:
                m = 1
        else:
            m = max(1, int(ancilla_qubits))
        # ensure at least 2 work qubits
        if m >= n_qubits - 1:
            m = max(1, n_qubits - 2)
        self.m: int = m
        self.Q: int = self.n_qubits - self.m  # work qubits

        # two-tap ancilla scales (incommensurate, within bounds)
        self.delta1: float = np.pi * (3.0 / 8.0)
        self.delta2: float = np.pi * (2.0 / 7.0)

        # layer scaling constants (rationally independent set)
        self._C_cycle: Tuple[float, ...] = (1.0, np.sqrt(2) / 2.0, np.sqrt(3) / 2.0, np.sqrt(5) / 3.0)
        self._eta: List[float] = []   # for RX
        self._gamma: List[float] = [] # for RZ
        self._kappa: List[float] = [] # for RY
        for l in range(self.layers):
            c_l = self._C_cycle[l % len(self._C_cycle)]
            c_lp1 = self._C_cycle[(l + 1) % len(self._C_cycle)]
            c_lp2 = self._C_cycle[(l + 2) % len(self._C_cycle)]
            self._eta.append((np.pi / 2.0) * c_l)
            self._gamma.append(np.pi * c_lp1)
            self._kappa.append((np.pi / np.sqrt(2.0)) * c_lp2)
        # scale down per-head if multiple ancilla controls to remain within (−π, π)
        self._head_scale: float = 1.0 / float(max(1, self.m))

        # entangler stride parameter co-prime with Q (for distance r_l)
        self._p_stride: int = self._smallest_odd_coprime(self.Q)

        # ancilla permutation parameter r0 for full m-cycle (rotate by 1 always co-prime)
        self._r0: int = 1 if self.m > 1 else 0

        # head stride Δ co-prime with B
        self._Delta: int = self._smallest_coprime(self.bank_size)

        # layer partition for local/global mapping
        self._L_local: int = max(1, self.layers // 2)

        # banks prepared flag and storage
        self._prepared: bool = False
        self._D: Optional[int] = None  # feature dimension
        # encoder banks for axes: t->X, s->Z, u->Y
        self._bank_t: Optional[np.ndarray] = None
        self._bank_s: Optional[np.ndarray] = None
        self._bank_u: Optional[np.ndarray] = None
        # ancilla banks for two taps
        self._anc_bank1: Optional[np.ndarray] = None  # shape (m, D)
        self._anc_bank2: Optional[np.ndarray] = None  # shape (m, D)

    # ------------------------------ helpers ------------------------------
    @staticmethod
    def _next_pow2(n: int) -> int:
        p = 1
        while p < n:
            p <<= 1
        return p

    @staticmethod
    def _hadamard(n: int) -> np.ndarray:
        # Sylvester construction, n is power of 2
        H = np.array([[1.0]])
        k = 1
        while k < n:
            H = np.block([[H, H], [H, -H]])
            k <<= 1
        return H

    @staticmethod
    def _l1_normalize(v: np.ndarray) -> np.ndarray:
        s = np.sum(np.abs(v))
        if s == 0.0:
            return v
        return v / s

    @staticmethod
    def _coherence_ok(S: List[np.ndarray], cand: np.ndarray, mu: float) -> bool:
        if not S:
            return True
        vals = [abs(float(np.dot(s, cand))) for s in S]
        return (max(vals) if vals else 0.0) <= mu

    @staticmethod
    def _smallest_coprime(B: int) -> int:
        for d in range(1, max(2, B)):
            if np.gcd(d, B) == 1:
                return d
        return 1

    @staticmethod
    def _smallest_odd_coprime(Q: int) -> int:
        for p in range(3, max(4, Q + 2), 2):
            if np.gcd(p, Q) == 1:
                return p
        return 1 if np.gcd(1, Q) == 1 else 3

    def _build_banks(self, D: int) -> None:
        """Deterministically build sparse encoder banks and ancilla banks."""
        B = self.bank_size
        B_local = max(2, B // 2)
        B_global = B - B_local
        self._B_local = B_local
        self._B_global = B_global

        N = self._next_pow2(D)
        H = self._hadamard(N)  # (+/- 1) entries
        # Deterministic candidate order (skip all-ones row at index 0 to avoid bias)
        cand_order = list(range(1, N))

        def build_local_bank() -> List[np.ndarray]:
            S: List[np.ndarray] = []
            # sliding contiguous windows over PCA order
            stride = max(1, D // max(1, B_local))
            for r_idx in cand_order:
                had_row = H[r_idx, :D]
                for w_start in range(0, D - self.f_local + 1, stride):
                    row = np.zeros(D, dtype=float)
                    inds = list(range(w_start, w_start + self.f_local))
                    signs = np.sign(had_row[inds])
                    # ensure non-zero signs (hadamard entries are non-zero)
                    row[inds] = signs
                    row = self._l1_normalize(row)
                    if self._coherence_ok(S, row, self.mu_target):
                        S.append(row)
                        if len(S) >= B_local:
                            return S
            # fallback: fill deterministically if not enough
            i = 0
            while len(S) < B_local:
                row = np.zeros(D, dtype=float)
                start = (i * self.f_local) % max(1, D - self.f_local + 1)
                inds = list(range(start, start + self.f_local))
                row[inds] = 1.0
                row = self._l1_normalize(row)
                S.append(row)
                i += 1
            return S

        def build_global_bank() -> List[np.ndarray]:
            S: List[np.ndarray] = []
            # uniformly spaced supports with deterministic offsets
            base_stride = max(1, D // self.f_global)
            for r_idx in cand_order:
                had_row = H[r_idx, :D]
                for off in range(0, base_stride):
                    row = np.zeros(D, dtype=float)
                    inds = [((off + t * base_stride) % D) for t in range(self.f_global)]
                    # ensure unique indices
                    inds = list(dict.fromkeys(inds))
                    while len(inds) < self.f_global:
                        inds.append((inds[-1] + 1) % D)
                    signs = np.sign(had_row[inds])
                    row[inds] = signs
                    row = self._l1_normalize(row)
                    if self._coherence_ok(S, row, self.mu_target):
                        S.append(row)
                        if len(S) >= B_global:
                            return S
            # fallback
            i = 0
            while len(S) < B_global:
                row = np.zeros(D, dtype=float)
                inds = [((i + t * base_stride) % D) for t in range(self.f_global)]
                inds = list(dict.fromkeys(inds))
                while len(inds) < self.f_global:
                    inds.append((inds[-1] + 1) % D)
                row[inds] = 1.0
                row = self._l1_normalize(row)
                S.append(row)
                i += 1
            return S

        # Build axis banks
        local_bank = build_local_bank()
        global_bank = build_global_bank()
        bank_full = np.vstack(local_bank + global_bank)  # shape (B, D)

        # derive slightly rotated versions for different axes for diversity
        def roll_rows(mat: np.ndarray, k: int) -> np.ndarray:
            return np.roll(mat, shift=k, axis=0)

        bank_t = bank_full.copy()
        bank_s = roll_rows(bank_full, k=(B // 3))
        bank_u = roll_rows(bank_full, k=(2 * B // 3))

        # Coverage augmentation across axes
        coverage = np.zeros(D, dtype=int)
        for i in range(B):
            coverage += (bank_t[i] != 0).astype(int)
            coverage += (bank_s[i] != 0).astype(int)
            coverage += (bank_u[i] != 0).astype(int)
        deficits = [idx for idx in range(D) if coverage[idx] < self.t_min]
        if deficits:
            # deterministically add missing indices by editing rows near the end
            for c_idx, feat in enumerate(deficits):
                for bank in (bank_t, bank_s, bank_u):
                    if coverage[feat] >= self.t_min:
                        continue
                    row_idx = (B - 1 - (c_idx % B))
                    row = bank[row_idx].copy()
                    nz = list(np.nonzero(row)[0])
                    if feat not in nz:
                        if nz:
                            # replace last nonzero index with feat
                            replace_idx = nz[-1]
                            row[replace_idx] = 0.0
                        # set sign deterministically by base bank_full
                        sign = 1.0
                        row[feat] = sign
                        row = self._l1_normalize(row)
                        bank[row_idx] = row
                        coverage[feat] += 1
                        if coverage[feat] >= self.t_min:
                            break

        self._bank_t = bank_t
        self._bank_s = bank_s
        self._bank_u = bank_u

        # Ancilla banks (two taps), simple global-style supports with different offsets
        anc1 = np.zeros((self.m, D), dtype=float)
        anc2 = np.zeros((self.m, D), dtype=float)
        base_stride = max(1, D // max(3, min(D, 12)))
        for a in range(self.m):
            # bank 1
            inds1 = [((a + 1) * 3 + t * base_stride) % D for t in range(min(12, D))]
            vec1 = np.zeros(D, dtype=float)
            vec1[inds1] = 1.0
            anc1[a] = self._l1_normalize(vec1)
            # bank 2 with different offset
            inds2 = [((a + 2) * 5 + t * (base_stride + 1)) % D for t in range(min(10, D))]
            vec2 = np.zeros(D, dtype=float)
            vec2[inds2] = 1.0
            anc2[a] = self._l1_normalize(vec2)
        self._anc_bank1 = anc1
        self._anc_bank2 = anc2

        self._prepared = True
        self._D = D

    # ------------------------------ circuit ------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # prepare banks on first call with observed dimensionality
        D = int(x.shape[0])
        if not self._prepared or (self._D is not None and self._D != D):
            self._build_banks(D)
        assert self._bank_t is not None and self._bank_s is not None and self._bank_u is not None
        assert self._anc_bank1 is not None and self._anc_bank2 is not None

        # wires partition
        anc_wires = list(range(self.m))
        work_wires = list(range(self.m, self.n_qubits))
        Q = len(work_wires)
        B = self.bank_size
        B_local = self._B_local
        B_global = self._B_global

        # Two-tap ancilla Hadamard-phase mixer M_2tap(x)
        for a in anc_wires:
            qml.Hadamard(wires=a)
        for a in anc_wires:
            theta = float(self.delta1 * np.dot(self._anc_bank1[a], x))
            qml.RZ(theta, wires=a)
        for a in anc_wires:
            qml.Hadamard(wires=a)
        # ancilla permutation Π_A: rotate wires by r0 using SWAPs
        if self._r0 % max(1, self.m) != 0 and self.m > 1:
            shift = self._r0 % self.m
            # rotate-right by 'shift'
            for _ in range(shift):
                # move last wire to front by adjacent swaps
                for i in range(self.m - 1):
                    qml.SWAP(wires=[anc_wires[-1 - i], anc_wires[-2 - i]])
                anc_wires = [anc_wires[-1]] + anc_wires[:-1]
        for a in anc_wires:
            qml.Hadamard(wires=a)
        for a in anc_wires:
            theta = float(self.delta2 * np.dot(self._anc_bank2[a], x))
            qml.RZ(theta, wires=a)
        for a in anc_wires:
            qml.Hadamard(wires=a)

        # Encoder layers on work qubits with circulant entanglers and ancilla-controlled sparse encoders
        for l in range(self.layers):
            # Entanglers: CZ at distances 1, 2, r_l
            distances = [1]
            if Q > 2:
                distances.append(2)
            r_l = (int((l + 1) * self._p_stride)) % max(1, Q)
            if Q >= 2 and r_l not in (0, 1, 2) and r_l < Q:
                distances.append(r_l)
            # apply CZs
            for d in distances:
                for j in range(Q):
                    a = work_wires[j]
                    b = work_wires[(j + d) % Q]
                    if a != b:
                        qml.CZ(wires=[a, b])

            # Axis-wise controlled encoders
            eta = self._head_scale * self._eta[l]
            gamma = self._head_scale * self._gamma[l]
            kappa = self._head_scale * self._kappa[l]

            for j, wq in enumerate(work_wires):
                # base index mapping (local for early layers, global for deeper)
                if l < self._L_local:
                    base_idx = (j + l) % max(1, B_local)
                    base_idx += 0  # offset for local portion
                else:
                    base_idx = ((j * 3 + l * 5) % max(1, B_global)) + B_local

                # apply one set of controlled rotations per ancilla bit with co-prime head shifts
                for a_i, a_wire in enumerate(anc_wires):
                    sigma = (a_i * self._Delta) % B
                    row_idx = (base_idx + sigma) % B
                    # compute angles (all linear in x)
                    thx = float(eta * np.dot(self._bank_t[row_idx], x))
                    thz = float(gamma * np.dot(self._bank_s[row_idx], x))
                    thy = float(kappa * np.dot(self._bank_u[row_idx], x))

                    # controlled rotations
                    qml.ctrl(qml.RY, control=a_wire)(thy, wires=wq)
                    qml.ctrl(qml.RZ, control=a_wire)(thz, wires=wq)
                    qml.ctrl(qml.RX, control=a_wire)(thx, wires=wq)

    # ------------------------------ end class ------------------------------

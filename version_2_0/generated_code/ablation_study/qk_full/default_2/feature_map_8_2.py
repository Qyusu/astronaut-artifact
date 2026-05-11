import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from math import ceil, pi, sqrt, gcd
from typing import List, Tuple


class PH2HSplitAxisDualBasePB3ZXZFeatureMap(BaseFeatureMap):
    """PH2H‑SplitAxis‑DualBase‑PB3‑ZXZ feature map.

    - Two head passes with ZXZ (RZ-RX-RZ) microblocks per slot.
    - Dual banks: Z-bank from DCT-II, X-bank from DST-II, both L2-normalized.
    - In-band (block) Gram-Schmidt remediation over B=8 bands, with sparsify threshold.
    - Latin PB3 slotting via prime strides; fixed numeric angle sequences; ancilla mixer between head passes.
    - Entanglers per layer: ring / distance-2 / coprime-step patterns (low-SWAP option uses ring only).

    Args:
        n_qubits (int): total device qubits (work + ancilla).
        L (int | None): layers per head pass; if None, set to min(ceil(80/(2Q)), 10). Default: None.
        ancilla_qubits (int): number of ancilla qubits (uses first ancilla as head control if >0). Default: 1.
        f_support (int): per-slot f-sparse support size for PB3 mixing. Default: 5.
        low_swap (bool): if True, use low-SWAP entangler (ring only). Default: True.
        sparsify_eps (float): threshold for in-band sparse GS remediation. Default: 1e-3.
    """

    def __init__(
        self,
        n_qubits: int,
        L: int | None = None,
        ancilla_qubits: int = 1,
        f_support: int = 5,
        low_swap: bool = True,
        sparsify_eps: float = 1e-3,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.f_support: int = int(max(1, f_support))
        self.low_swap: bool = bool(low_swap)
        self.sparsify_eps: float = float(sparsify_eps)

        # wiring
        max_anc = max(0, self.n_qubits - 1)
        self.ancilla_qubits: int = int(max(0, min(ancilla_qubits, max_anc)))
        self.work_qubits: int = int(self.n_qubits - self.ancilla_qubits)

        # dynamic layers
        self._N_feat: int = 80
        Q = max(1, self.work_qubits)
        self.L: int = int(min(ceil(self._N_feat / (2 * Q)), 10)) if L is None else int(L)
        self.L = max(1, self.L)

        # fixed numeric sequences for scales (length 10; slice to L)
        self._gamma_seq_all = np.array(
            [
                3.141592653589793,
                2.221441469079183,
                3.141592653589793,
                2.221441469079183,
                3.141592653589793,
                2.221441469079183,
                3.141592653589793,
                2.221441469079183,
                3.141592653589793,
                2.221441469079183,
            ],
            dtype=float,
        )
        self._eta_seq_all = np.array(
            [
                1.570796326794897,
                1.8849555921538759,
                1.570796326794897,
                1.8849555921538759,
                1.570796326794897,
                1.8849555921538759,
                1.570796326794897,
                1.8849555921538759,
                1.570796326794897,
                1.8849555921538759,
            ],
            dtype=float,
        )
        self._delta_seq_all = np.array(
            [
                0.7853981633974483,
                0.5235987755982988,
                0.39269908169872414,
                0.2617993877991494,
                0.19634954084936207,
                0.7853981633974483,
                0.5235987755982988,
                0.39269908169872414,
                0.2617993877991494,
                0.19634954084936207,
            ],
            dtype=float,
        )
        self.gamma_seq = self._gamma_seq_all[: self.L]
        self.eta_seq = self._eta_seq_all[: self.L]
        self.delta_seq = self._delta_seq_all[: self.L]

        # build dual banks per head with in-band remediation
        self.B: int = 8  # bands
        self.band_size: int = self._N_feat // self.B  # 10
        self.bankZ = self._build_head_banks(kind="Z")  # shape (2, 80, 80)
        self.bankX = self._build_head_banks(kind="X")  # shape (2, 80, 80)

        # ancilla mixer vectors (first L DCT columns)
        self._w_cols: List[np.ndarray] = [self._dct_col(self._N_feat, k + 1) for k in range(self.L)]

        # PB3 constants (Latin strides & row indexers)
        self._stride_p: int = 31
        self._offset_q0: int = 7
        self._row_stride_z1: int = 13
        self._row_stride_x: int = 17
        self._row_stride_z2: int = 19
        self._row_off_z1: int = 1
        self._row_off_x: int = 3
        self._row_off_z2: int = 5

    # ============== public circuit ==============
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.work_qubits
        m = self.ancilla_qubits
        if Q <= 0:
            return

        # wire mapping: work [0..Q-1], ancilla [Q..Q+m-1]
        work = list(range(Q))
        anc = list(range(Q, Q + m))

        # initialize superposition
        for w in work:
            qml.Hadamard(wires=w)
        for a in anc:
            qml.Hadamard(wires=a)

        # sanitize and center features
        x = np.asarray(x).reshape(-1)
        if x.size != self._N_feat:
            if x.size < self._N_feat:
                x = np.pad(x, (0, self._N_feat - x.size))
            else:
                x = x[: self._N_feat]
        xt = x - 0.5

        # precompute base sums per slot (unscaled), shapes (2, L, Q)
        base_z1, base_x, base_z2 = self._compute_slot_bases(xt, Q, self.L)

        # ZXZ microblock
        def microblock_zxz(w: int, phi_z1: float, phi_x: float, phi_z2: float) -> None:
            qml.RZ(phi=phi_z1, wires=w)
            qml.RX(phi=phi_x, wires=w)
            qml.RZ(phi=phi_z2, wires=w)

        # controlled heads on first ancilla if available
        ctrl0 = None
        ctrl1 = None
        if m > 0:
            ctrl0 = qml.ctrl(microblock_zxz, control=anc[0], control_values=False)
            ctrl1 = qml.ctrl(microblock_zxz, control=anc[0], control_values=True)

        # first head pass
        self._apply_head_pass(work, base_z1, base_x, base_z2, pass_index=0, ctrl0=ctrl0, ctrl1=ctrl1, microblock=microblock_zxz)

        # ancilla mixer between passes
        if m > 0:
            for ell in range(self.L):
                wv = self._w_cols[ell]
                val = float(np.dot(wv, xt))
                phi = float(self.delta_seq[ell] * val)
                for a in anc:
                    qml.Hadamard(wires=a)
                    qml.RZ(phi=phi, wires=a)
                    qml.Hadamard(wires=a)

        # second head pass
        self._apply_head_pass(work, base_z1, base_x, base_z2, pass_index=1, ctrl0=ctrl0, ctrl1=ctrl1, microblock=microblock_zxz)

    # ============== head pass and entanglers ==============
    def _apply_head_pass(
        self,
        work: List[int],
        base_z1: np.ndarray,
        base_x: np.ndarray,
        base_z2: np.ndarray,
        pass_index: int,
        ctrl0,
        ctrl1,
        microblock,
    ) -> None:
        Q = len(work)
        for ell in range(self.L):
            # entangler layer
            self._entangler_layer(ell, work)
            g = float(self.gamma_seq[ell])
            e = float(self.eta_seq[ell])
            for q in range(Q):
                phi0_z1 = g * base_z1[0, ell, q]
                phi0_x = e * base_x[0, ell, q]
                phi0_z2 = g * base_z2[0, ell, q]
                phi1_z1 = g * base_z1[1, ell, q]
                phi1_x = e * base_x[1, ell, q]
                phi1_z2 = g * base_z2[1, ell, q]

                if ctrl0 is not None and ctrl1 is not None:
                    ctrl0(work[q], phi0_z1, phi0_x, phi0_z2)
                    ctrl1(work[q], phi1_z1, phi1_x, phi1_z2)
                else:
                    microblock(work[q], phi0_z1, phi0_x, phi0_z2)
                    microblock(work[q], phi1_z1, phi1_x, phi1_z2)

    def _entangler_layer(self, ell: int, work: List[int]) -> None:
        Q = len(work)
        if Q <= 1:
            return
        if self.low_swap:
            # ring only (low-SWAP)
            for i in range(Q - 1):
                qml.CZ(wires=[work[i], work[i + 1]])
            qml.CZ(wires=[work[Q - 1], work[0]])
            return
        # mix of ring, distance-2, and coprime-step patterns
        pat = ell % 3
        if pat == 0:
            for i in range(Q - 1):
                qml.CZ(wires=[work[i], work[i + 1]])
            qml.CZ(wires=[work[Q - 1], work[0]])
        elif pat == 1:
            used = set()
            for i in range(Q):
                j = (i + 2) % Q
                a, b = sorted((i, j))
                if a != b and (a, b) not in used:
                    qml.CZ(wires=[work[a], work[b]])
                    used.add((a, b))
        else:
            step = 3 if gcd(Q, 3) == 1 else (5 if gcd(Q, 5) == 1 else (7 if gcd(Q, 7) == 1 else 2))
            used = set()
            for i in range(Q):
                j = (i + step) % Q
                a, b = sorted((i, j))
                if a != b and (a, b) not in used:
                    qml.CZ(wires=[work[a], work[b]])
                    used.add((a, b))

    # ============== slot bases (PB3 Latin mapping) ==============
    def _compute_slot_bases(self, xt: np.ndarray, Q: int, L: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # allocate (2 heads, L layers, Q qubits)
        bz1 = np.zeros((2, L, Q), dtype=float)
        bx = np.zeros((2, L, Q), dtype=float)
        bz2 = np.zeros((2, L, Q), dtype=float)

        S = 2 * Q * L  # total slots
        if S <= 0:
            return bz1, bx, bz2

        inv_sqrt_f = 1.0 / sqrt(float(self.f_support))
        N = self._N_feat

        for s in range(S):
            ell = s // (2 * Q)
            rem = s % (2 * Q)
            h = rem // Q
            q = rem % Q

            # deterministic bank row indices per slot
            r_z1 = (self._row_stride_z1 * s + self._row_off_z1) % N
            r_x = (self._row_stride_x * s + self._row_off_x) % N
            r_z2 = (self._row_stride_z2 * s + self._row_off_z2) % N

            # f-sparse supports with signs
            accum_z1 = 0.0
            accum_x = 0.0
            accum_z2 = 0.0
            for k in range(self.f_support):
                idx = ((s * self._stride_p + k * self._offset_q0) % N)
                sign = self._sign_from_hash(s, k)
                xval = xt[idx]
                accum_z1 += sign * self.bankZ[h, r_z1, idx] * xval
                accum_x += sign * self.bankX[h, r_x, idx] * xval
                accum_z2 += sign * self.bankZ[h, r_z2, idx] * xval

            bz1[h, ell, q] = inv_sqrt_f * accum_z1
            bx[h, ell, q] = inv_sqrt_f * accum_x
            bz2[h, ell, q] = inv_sqrt_f * accum_z2

        return bz1, bx, bz2

    # ============== banks (DCT/DST with in-band GS) ==============
    def _build_head_banks(self, kind: str) -> np.ndarray:
        # base matrices (rows): 80x80, orthonormal-ish by construction
        if kind == "Z":
            base = self._dct_matrix(self._N_feat)  # rows are DCT-II basis
        else:
            base = self._dst_matrix(self._N_feat)  # rows are DST-II basis

        # head 0: as-is per band GS; head 1: cyclic shift in each band, then GS
        bank0 = self._in_band_gs(base, self.B, self.sparsify_eps)
        bank1 = self._in_band_gs(self._band_cyclic_shift(base, self.B, shift=1), self.B, self.sparsify_eps)

        # stack heads -> shape (2, 80, 80)
        out = np.stack([bank0, bank1], axis=0)
        return out

    def _in_band_gs(self, M: np.ndarray, B: int, eps: float) -> np.ndarray:
        M = np.array(M, dtype=float, copy=True)
        N = M.shape[0]
        band_size = N // B
        out = np.zeros_like(M)
        for b in range(B):
            si = b * band_size
            ei = si + band_size
            R = M[si:ei, :].copy()
            # classical GS with sparsify
            orth = []
            for i in range(R.shape[0]):
                v = R[i].copy()
                for u in orth:
                    v -= np.dot(v, u) * u
                # sparsify small entries
                v[np.abs(v) < eps] = 0.0
                nrm = np.linalg.norm(v)
                if nrm < 1e-9:
                    # fallback to original row, normalized
                    v = R[i].copy()
                    v[np.abs(v) < eps] = 0.0
                    nrm = np.linalg.norm(v) + 1e-12
                v = v / nrm
                orth.append(v)
            out[si:ei, :] = np.vstack(orth)
        return out

    def _band_cyclic_shift(self, M: np.ndarray, B: int, shift: int = 1) -> np.ndarray:
        N = M.shape[0]
        band_size = N // B
        out = np.zeros_like(M)
        for b in range(B):
            si = b * band_size
            ei = si + band_size
            blk = M[si:ei, :]
            s = shift % band_size
            if s == 0:
                out[si:ei, :] = blk
            else:
                out[si:ei, :] = np.vstack([blk[-s:, :], blk[:-s, :]])
        return out

    # ============== transforms (DCT/DST rows, DCT cols) ==============
    def _dct_matrix(self, N: int) -> np.ndarray:
        # rows: k=0..N-1 of DCT-II; L2-normalized
        n = np.arange(N, dtype=float)
        M = np.zeros((N, N), dtype=float)
        for k in range(N):
            c = sqrt(1.0 / N) if k == 0 else sqrt(2.0 / N)
            M[k, :] = c * np.cos(np.pi / N * (n + 0.5) * k)
            # normalize for numerical safety
            M[k, :] /= (np.linalg.norm(M[k, :]) + 1e-12)
        return M

    def _dst_matrix(self, N: int) -> np.ndarray:
        # rows: k=1..N of DST-II style mapped to 0..N-1; L2-normalized
        n = np.arange(N, dtype=float)
        M = np.zeros((N, N), dtype=float)
        for k in range(N):
            kk = k + 1  # DST-II index starts at 1
            c = sqrt(2.0 / (N + 1))
            M[k, :] = c * np.sin(np.pi / (N + 1) * kk * (n + 1))
            M[k, :] /= (np.linalg.norm(M[k, :]) + 1e-12)
        return M

    def _dct_col(self, N: int, k: int) -> np.ndarray:
        n = np.arange(N, dtype=float)
        c = sqrt(1.0 / N) if k == 0 else sqrt(2.0 / N)
        v = c * np.cos(np.pi / N * (n + 0.5) * k)
        v /= (np.linalg.norm(v) + 1e-12)
        return v

    # ============== hashing for deterministic signs ==============
    @staticmethod
    def _bitmix(a: int, b: int) -> int:
        x = (a & 0xFFFFFFFF) * 0x9E3779B1
        x ^= ((b & 0xFFFFFFFF) * 0x85EBCA77) & 0xFFFFFFFF
        x ^= (x >> 13)
        x = (x * 0xC2B2AE35) & 0xFFFFFFFF
        x ^= (x >> 16)
        return x & 0xFFFFFFFF

    def _sign_from_hash(self, s: int, k: int) -> float:
        h = self._bitmix(s, (k << 16) ^ 0xBADC0FFE)
        return -1.0 if (h & 1) else 1.0

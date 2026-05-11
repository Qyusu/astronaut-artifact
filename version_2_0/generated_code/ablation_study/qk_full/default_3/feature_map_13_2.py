import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import List, Dict, Optional, Tuple
import pennylane as qml


class CanonHISLCGsySignV13r2(BaseFeatureMap):
    """Canon‑HIS‑LCG‑sY‑Sign v13r2 feature map.

    Deterministic, coverage‑guaranteed data re‑uploading with full‑period
    LCG index streams modulo L=2^k, a fixed 3‑round Feistel bijection π on k bits,
    parity‑based balanced sign masks, and sparse Y‑gadgets.

    Args:
        n_qubits (int): number of qubits
        n_blocks (Optional[int], optional): base circuit depth. If None, it will be
            set at first call to satisfy the coverage bound B >= ceil(r_min*L/(3Q)). Defaults to None.
        r_min (int, optional): required minimum coverage per feature index (lower bound used for B). Defaults to 2.
        gamma (Optional[float], optional): encoding strength. If None, set to 0.8/max(palette). Defaults to None.
        palette (Optional[List[float]], optional): s_b palette per block; cycles if B > len(palette).
            Defaults to [1.0, 1/sqrt(2), 0.5, 1/phi].
        mix_cycle_step (int, optional): wire-cycle step per block for U_M. Defaults to 1.
        m_gadget (int, optional): number of qubits included in each Y‑gadget subset. Defaults to 3.
        gadgets_per_block (Optional[int], optional): number of Y‑gadgets per block. If None, set to 1 when
            resolved B >= 8 else 0. Defaults to None.
    """

    # Fixed constants (design choices, not hyperparameters)
    _K1: int = 0x5A5A
    _K2: int = 0x3C3C
    _K3: int = 0xA33A
    _LCG_A1: int = 5
    _LCG_A2: int = 13
    _LCG_AY: int = 17
    _LCG_C: int = 1
    _SEED1: int = 1
    _SEED2: int = 7
    _SEEDY: int = 13
    _SALT_BASE: int = 0x3F
    _S1: int = 3   # odd strides across wires for τ
    _S2: int = 5   # odd strides across wires for σ
    _S3: int = 7   # odd strides across wires for τ2
    _SY: int = 9   # odd stride for Y-gadget

    def __init__(
        self,
        n_qubits: int,
        n_blocks: Optional[int] = None,
        r_min: int = 2,
        gamma: Optional[float] = None,
        palette: Optional[List[float]] = None,
        mix_cycle_step: int = 1,
        m_gadget: int = 3,
        gadgets_per_block: Optional[int] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_blocks: Optional[int] = None if n_blocks is None else int(n_blocks)
        self.r_min: int = int(r_min)
        self.gamma: Optional[float] = None if gamma is None else float(gamma)
        if palette is None:
            phi = (1 + 5 ** 0.5) / 2.0
            self.palette: List[float] = [1.0, 1.0 / np.sqrt(2.0), 0.5, 1.0 / phi]
        else:
            self.palette = [float(v) for v in palette]
        self.mix_cycle_step: int = int(mix_cycle_step)
        self.m_gadget: int = max(1, int(m_gadget))
        self.gadgets_per_block: Optional[int] = None if gadgets_per_block is None else max(0, int(gadgets_per_block))

        # internals
        self.kappa: float = np.pi / 2.0
        self._resolved_blocks_for_L: Dict[int, int] = {}

    # ---------- helpers: arithmetic ----------
    @staticmethod
    def _next_pow2(n: int) -> int:
        if n <= 1:
            return 1
        return 1 << (int(n - 1).bit_length())

    @staticmethod
    def _rotate_right(x: int, r: int, width: int) -> int:
        if width <= 0:
            return 0
        r = r % width
        mask = (1 << width) - 1
        return ((x >> r) | ((x << (width - r)) & mask)) & mask

    def _feistel_pi(self, u: int, k: int) -> int:
        # 3-round Feistel on k bits; allow uneven split
        if k <= 1:
            return u & ((1 << k) - 1)
        h1 = k // 2
        h2 = k - h1
        maskL = (1 << h1) - 1
        maskR = (1 << h2) - 1
        # split: u = [L (h1 bits) | R (h2 bits)]
        uL = (u >> h2) & maskL
        uR = u & maskR
        Ks = [self._K1, self._K2, self._K3]
        for r, K in enumerate(Ks, start=1):
            newL = uR
            rot = self._rotate_right(x=uR, r=r * 3, width=h2) if h2 > 0 else 0
            fR = (rot + (K & maskR)) & maskR
            # map fR (h2 bits) to h1 bits deterministically
            if h1 > 0:
                shrink = (fR ^ (fR >> max(0, h2 - h1))) & maskL
                newR = uL ^ shrink
            else:
                newR = 0
            uL, uR = newL, newR
        return ((uL & maskL) << h2) | (uR & maskR)

    def _sign_mask(self, idx_pi: int, k: int) -> int:
        salt = self._SALT_BASE & ((1 << k) - 1) if k > 0 else 0
        v = idx_pi ^ salt
        # popcount parity
        try:
            pc = int(v).bit_count()
        except AttributeError:
            pc = bin(int(v)).count("1")
        return 1 if (pc % 2) == 0 else -1

    @staticmethod
    def _brickwork_cnot(wires: List[int], start: int) -> None:
        Q = len(wires)
        for i in range(start, Q - 1, 2):
            qml.CNOT(wires=[wires[i], wires[i + 1]])

    @staticmethod
    def _cz_ring(wires: List[int]) -> None:
        Q = len(wires)
        if Q < 2:
            return
        for i in range(Q):
            qml.CZ(wires=[wires[i], wires[(i + 1) % Q]])

    @staticmethod
    def _cycle_permutation(wires: List[int], step: int) -> List[int]:
        if len(wires) == 0:
            return []
        step = step % len(wires)
        return list(wires[step:] + wires[:step])

    @staticmethod
    def _inverse_permutation(wires: List[int], permuted: List[int]) -> List[int]:
        pos = {w: i for i, w in enumerate(permuted)}
        return [wires[pos[w]] for w in wires]

    # ---------- core mapping ----------
    def _resolve_blocks_and_gamma(self, D: int) -> Tuple[int, float, int]:
        # compute L, k, and resolve B and gamma
        L = self._next_pow2(D)
        k = int(np.log2(L)) if L > 0 else 0
        # resolve B via coverage bound
        if L not in self._resolved_blocks_for_L:
            Q = self.n_qubits
            B_min = int(np.ceil(self.r_min * L / (3.0 * max(1, Q))))
            if self.n_blocks is None:
                B0 = 10  # base fallback depth
            else:
                B0 = int(self.n_blocks)
            B = max(B0, B_min)
            self._resolved_blocks_for_L[L] = B
        else:
            B = self._resolved_blocks_for_L[L]
        # resolve gamma
        if self.gamma is None:
            smax = max(self.palette) if len(self.palette) > 0 else 1.0
            gamma = 0.8 / smax
        else:
            gamma = float(self.gamma)
        return B, gamma, k

    # ------------------------ main feature map ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # input handling and padding to L=2^k
        x = np.asarray(x, dtype=float)
        D = int(x.shape[0])
        L = self._next_pow2(D)
        kbits = int(np.log2(L)) if L > 0 else 0
        x_pad = np.zeros(L, dtype=float)
        x_pad[:D] = x

        # resolve depth and gamma
        B, gamma, k = self._resolve_blocks_and_gamma(D=D)
        wires = list(range(self.n_qubits))

        # determine gadgets per block
        if self.gadgets_per_block is None:
            Gpb = 1 if B >= 8 else 0
        else:
            Gpb = int(self.gadgets_per_block)

        # LCG states
        d1 = self._SEED1 % L
        d2 = self._SEED2 % L
        dY = self._SEEDY % L

        # per block loop
        for b in range(B):
            s_b = float(self.palette[b % len(self.palette)]) if len(self.palette) > 0 else 1.0
            angle_scale = self.kappa * gamma * s_b

            # Entangler: H — brickwork — CZ ring — H
            for w in wires:
                qml.Hadamard(wires=w)
            self._brickwork_cnot(wires=wires, start=b % 2)
            self._brickwork_cnot(wires=wires, start=1 - (b % 2))
            self._cz_ring(wires=wires)
            for w in wires:
                qml.Hadamard(wires=w)

            # First upload layer: for each wire, RZ(τ) then A in {RX, RY} with σ
            for q in range(self.n_qubits):
                # τ index
                idx_tau_raw = (d1 + self._S1 * q) % L
                idx_tau_pi = self._feistel_pi(u=idx_tau_raw, k=kbits)
                sign_tau = self._sign_mask(idx_pi=idx_tau_pi, k=kbits)
                theta_tau = angle_scale * sign_tau * float(x_pad[idx_tau_pi])
                qml.RZ(phi=theta_tau, wires=wires[q])

                # σ index
                idx_sig_raw = (d2 + self._S2 * q) % L
                idx_sig_pi = self._feistel_pi(u=idx_sig_raw, k=kbits)
                sign_sig = self._sign_mask(idx_pi=idx_sig_pi, k=kbits)
                theta_sig = angle_scale * sign_sig * float(x_pad[idx_sig_pi])

                if ((b + q) % 2) == 0:
                    qml.RX(phi=theta_sig, wires=wires[q])
                else:
                    qml.RY(phi=theta_sig, wires=wires[q])

            # U_M: cyclic wire permutation, apply, second RZ layer (τ2), then undo
            if self.n_qubits >= 2:
                step = ((b + 1) * self.mix_cycle_step) % self.n_qubits
                permuted = self._cycle_permutation(wires=wires, step=step)
                qml.Permute(permutation=permuted, wires=wires)

            for q in range(self.n_qubits):
                idx_t2_raw = (d1 + d2 + self._S3 * q) % L
                idx_t2_pi = self._feistel_pi(u=idx_t2_raw, k=kbits)
                sign_t2 = self._sign_mask(idx_pi=idx_t2_pi, k=kbits)
                theta_t2 = angle_scale * sign_t2 * float(x_pad[idx_t2_pi])
                qml.RZ(phi=theta_t2, wires=wires[q])

            if self.n_qubits >= 2:
                inv = self._inverse_permutation(wires=wires, permuted=permuted)
                qml.Permute(permutation=inv, wires=wires)

            # Sparse Y‑gadgets (optional)
            for g in range(Gpb):
                if self.n_qubits == 0:
                    break
                # leader and subset selection (wrap-around)
                q_lead = (b + 3 * g) % self.n_qubits
                subset = [(q_lead + j) % self.n_qubits for j in range(self.m_gadget)]
                others = [qq for qq in subset if qq != q_lead]

                # update and index for Y
                dY = (self._LCG_AY * dY + self._LCG_C) % L
                idxY_raw = (dY + self._SY * q_lead) % L
                idxY_pi = self._feistel_pi(u=idxY_raw, k=kbits)
                signY = self._sign_mask(idx_pi=idxY_pi, k=kbits)
                thetaY = angle_scale * signY * float(x_pad[idxY_pi])

                # parity compute into leader, apply RY, uncompute
                for qq in others:
                    qml.CNOT(wires=[wires[qq], wires[q_lead]])
                qml.RY(phi=thetaY, wires=wires[q_lead])
                for qq in reversed(others):
                    qml.CNOT(wires=[wires[qq], wires[q_lead]])

            # advance LCGs for next block
            d1 = (self._LCG_A1 * d1 + self._LCG_C) % L
            d2 = (self._LCG_A2 * d2 + self._LCG_C) % L

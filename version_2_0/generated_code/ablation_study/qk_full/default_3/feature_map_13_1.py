import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import List, Dict, Optional
import pennylane as qml


class CanonHISPermuteSignV15(BaseFeatureMap):
    """Canon‑HIS‑Permute‑Sign v15 feature map.

    Deterministic, non-trainable data re-uploading with permutation-corrected
    scheduling, balanced sign mask, cross-tile entanglement mixing, and fixed
    linear angle scaling.

    Args:
        n_qubits (int): number of qubits
        n_blocks (int, optional): circuit depth (number of data-reupload blocks). Defaults to 6.
        gamma (Optional[float], optional): encoding strength. If None, set to 0.9/sqrt(n_blocks). Defaults to None.
        stride (int, optional): index stride used in feature scheduling. Defaults to 7.
        o_stride (int, optional): per-block index offset stride. Defaults to 11.
        palette (Optional[List[float]], optional): s_b palette. If None, uses [1.0, 1/sqrt(2), 0.5, 1/phi]. Defaults to None.
        kappa (float, optional): base coefficient, fixed to pi/2 by design. Defaults to np.pi/2.
        g (int, optional): multiplicative generator for permutation modulo p. Defaults to 2.
        p (Optional[int], optional): prime for permutation modulo p (p>=F). If None, chosen adaptively (defaults to 83 when F<=83). Defaults to None.
        mix_cycle_step (int, optional): wire-cycle step for U_M permutation per block. Defaults to 1.
        T_cross (int, optional): cross-tile CZ frequency (every T_cross blocks). Defaults to 4.
        ftile (Optional[int], optional): tile size for Q>F cross-tile mixing. If None, set to F at runtime. Defaults to None.
        cross_mode (str, optional): cross-tile schedule; only 'periodic' implemented. Defaults to 'periodic'.
    """

    def __init__(
        self,
        n_qubits: int,
        n_blocks: int = 6,
        gamma: Optional[float] = None,
        stride: int = 7,
        o_stride: int = 11,
        palette: Optional[List[float]] = None,
        kappa: float = np.pi / 2,
        g: int = 2,
        p: Optional[int] = None,
        mix_cycle_step: int = 1,
        T_cross: int = 4,
        ftile: Optional[int] = None,
        cross_mode: str = "periodic",
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_blocks: int = int(n_blocks)
        self.kappa: float = float(kappa)
        self.gamma: float = (0.9 / np.sqrt(self.n_blocks)) if gamma is None else float(gamma)
        self.stride: int = int(stride)
        self.o_stride: int = int(o_stride)
        # palette S = {1, 1/sqrt(2), 1/2, 1/phi}
        if palette is None:
            phi = (1 + 5 ** 0.5) / 2
            self.palette: List[float] = [1.0, 1.0 / np.sqrt(2.0), 0.5, 1.0 / phi]
        else:
            self.palette = [float(v) for v in palette]
        self.g: int = int(g)
        self.p: Optional[int] = None if p is None else int(p)
        self.mix_cycle_step: int = int(mix_cycle_step)
        self.T_cross: int = max(1, int(T_cross))
        self.ftile: Optional[int] = None if ftile is None else int(ftile)
        self.cross_mode: str = str(cross_mode)

        # internal caches keyed by feature dimension F
        self._perm_cache: Dict[int, List[int]] = {}
        self._p1_cache: Dict[int, Dict[int, int]] = {}
        self._p2_cache: Dict[int, Dict[int, int]] = {}
        self._prime_cache: Dict[int, int] = {}

    # ------------------------ helper utilities ------------------------
    @staticmethod
    def _next_prime(n: int) -> int:
        def is_prime(k: int) -> bool:
            if k < 2:
                return False
            if k % 2 == 0:
                return k == 2
            r = int(k ** 0.5) + 1
            for d in range(3, r, 2):
                if k % d == 0:
                    return False
            return True

        p = max(2, n)
        while not is_prime(p):
            p += 1
        return p

    def _build_perm(self, F: int) -> List[int]:
        # return cached if exists
        if F in self._perm_cache:
            return self._perm_cache[F]
        # choose prime p >= F (default 83 for F<=83 if p not set)
        if self.p is not None and self.p >= F:
            p = self.p
        else:
            p = 83 if F <= 83 else self._next_prime(F + 3)
        self._prime_cache[F] = p
        g = self.g
        # multiplicative sequence r_k = g^k mod p, k=0..p-2
        seen = set()
        P: List[int] = []
        val = 1
        for k in range(p - 1):
            # val = g^k mod p; iterative multiply to avoid pow each step
            if k == 0:
                val = 1 % p
            else:
                val = (val * g) % p
            if 1 <= val <= F and val not in seen:
                P.append(val)
                seen.add(val)
                if len(P) == F:
                    break
        # safety fallback to Fisher–Yates if somehow underfilled (shouldn't happen for primitive root)
        if len(P) < F:
            rng = np.random.default_rng(12345)
            arr = list(range(1, F + 1))
            rng.shuffle(arr)
            P = arr
        self._perm_cache[F] = P
        return P

    @staticmethod
    def _build_shift_maps(P: List[int], shift1: int, shift2: int) -> (Dict[int, int], Dict[int, int]):
        # maps a value v in {1..F} to P[(rank(v)+shift) % F]
        F = len(P)
        rank = {v: i for i, v in enumerate(P)}
        P1: Dict[int, int] = {}
        P2: Dict[int, int] = {}
        for v in P:
            r = rank[v]
            P1[v] = P[(r + shift1) % F]
            P2[v] = P[(r + shift2) % F]
        return P1, P2

    @staticmethod
    def _sign_from_pos(pos: int, F: int) -> int:
        # balanced sign: +1 for first ceil(F/2) ranks else -1
        half = (F + 1) // 2
        return 1 if pos < half else -1

    def _hadamards(self, wires: List[int]) -> None:
        for w in wires:
            qml.Hadamard(wires=w)

    def _brickwork_cnot(self, wires: List[int], start: int) -> None:
        # CNOT pairs starting at index `start` with step 2: (start,start+1), (start+2,start+3), ...
        Q = len(wires)
        for i in range(start, Q - 1, 2):
            qml.CNOT(wires=[wires[i], wires[i + 1]])

    def _diffuser_cz_ring(self, wires: List[int]) -> None:
        Q = len(wires)
        if Q < 2:
            return
        for i in range(Q):
            qml.CZ(wires=[wires[i], wires[(i + 1) % Q]])

    def _entangler_layer(self, wires: List[int], block_index: int) -> None:
        # H — brickwork (even then odd) — CZ ring — H
        self._hadamards(wires=wires)
        # brickwork layers; alternate starting parity with block index
        start0 = block_index % 2
        self._brickwork_cnot(wires=wires, start=start0)
        self._brickwork_cnot(wires=wires, start=1 - start0)
        self._diffuser_cz_ring(wires=wires)
        self._hadamards(wires=wires)

    @staticmethod
    def _cycle_permutation(wires: List[int], step: int) -> List[int]:
        # left-rotate the list by `step`
        step = step % len(wires) if len(wires) > 0 else 0
        return list(wires[step:] + wires[:step])

    @staticmethod
    def _inverse_permutation(wires: List[int], permuted: List[int]) -> List[int]:
        # return permutation list that maps `permuted` back to `wires`
        pos = {w: i for i, w in enumerate(permuted)}
        return [wires[pos[w]] for w in wires]

    def _cross_tile_cz(self, wires: List[int], F: int, block_index: int) -> None:
        # apply cross-tile CZs periodically if Q>F
        Q = len(wires)
        if Q <= F:
            return
        if (block_index + 1) % self.T_cross != 0:
            return
        if self.cross_mode != "periodic":
            return
        Ftile = F if self.ftile is None else min(self.ftile, F)
        T_tiles = (Q + Ftile - 1) // Ftile
        for t in range(T_tiles):
            base = t * Ftile
            next_t = (t + 1) % T_tiles
            base_next = next_t * Ftile
            size_t = min(Ftile, Q - base)
            size_next = min(Ftile, Q - base_next)
            width = min(size_t, size_next)
            for j in range(width):
                i = base + j
                k = base_next + j
                if i < Q and k < Q and i != k:
                    qml.CZ(wires=[wires[i], wires[k]])

    # ------------------------ main feature map ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # basic checks and setup
        assert x is not None, "Input x must not be None"
        x = np.asarray(x, dtype=float)
        F = int(x.shape[0])
        wires = list(range(self.n_qubits))

        # build deterministic permutation P and shifted maps P1, P2
        P = self._build_perm(F)
        # choose shifts based on o_stride
        shift1 = int(self.o_stride) % F
        shift2 = (2 * int(self.o_stride)) % F
        if F not in self._p1_cache:
            P1, P2 = self._build_shift_maps(P=P, shift1=shift1, shift2=shift2)
            self._p1_cache[F] = P1
            self._p2_cache[F] = P2
        else:
            P1 = self._p1_cache[F]
            P2 = self._p2_cache[F]

        # per-block processing
        for b in range(self.n_blocks):
            s_b = float(self.palette[b % len(self.palette)])
            # entangler E_b with H wrappers
            self._entangler_layer(wires=wires, block_index=b)

            # index offset for this block
            o_b = (b * self.o_stride) % F

            # A_{b,q} and first RZ layer using sigma_b and tau_b
            for q in range(self.n_qubits):
                pos = (o_b + self.stride * q) % F  # rank position in P
                sigma_val = P[pos]                 # in 1..F
                sign = self._sign_from_pos(pos=pos, F=F)
                angle_base = self.kappa * self.gamma * s_b * sign

                # A_{b,q} in {RX, RY} with sigma index
                idx_sigma = sigma_val - 1
                theta_a = angle_base * float(x[idx_sigma])
                if ((b + q) % 2) == 0:
                    qml.RX(phi=theta_a, wires=wires[q])
                else:
                    qml.RY(phi=theta_a, wires=wires[q])

                # tau_b(q) via P1 mapping
                tau_val = P1[sigma_val]  # still in 1..F
                idx_tau = tau_val - 1
                theta_rz1 = angle_base * float(x[idx_tau])
                qml.RZ(phi=theta_rz1, wires=wires[q])

            # U_M sandwich around second RZ layer (tau2_b). Use a cyclic wire permutation.
            if self.n_qubits >= 2:
                step = ((b + 1) * self.mix_cycle_step) % self.n_qubits
                permuted = self._cycle_permutation(wires=wires, step=step)
                qml.Permute(permutation=permuted, wires=wires)

            # second RZ layer in the permuted frame
            for q in range(self.n_qubits):
                pos = (o_b + self.stride * q) % F
                sigma_val = P[pos]
                sign = self._sign_from_pos(pos=pos, F=F)
                angle_base = self.kappa * self.gamma * s_b * sign
                tau2_val = P2[sigma_val]
                idx_tau2 = tau2_val - 1
                theta_rz2 = angle_base * float(x[idx_tau2])
                qml.RZ(phi=theta_rz2, wires=wires[q])

            # uncompute U_M
            if self.n_qubits >= 2:
                inv = self._inverse_permutation(wires=wires, permuted=permuted)
                qml.Permute(permutation=inv, wires=wires)

            # optional cross-tile CZs for Q>F
            self._cross_tile_cz(wires=wires, F=F, block_index=b)

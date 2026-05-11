import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple
import math


class SixPauliDitherQCalV2FeatureMap(BaseFeatureMap):
    """SixPauli-Dither-QCal v2.0 feature map.

    Block-mirrored palindromic pairs (XX-YY-XX tri-echo), n-aware stride index mapping
    over PCA-80 inputs, optional sparse ZZZ triads (staggered), global RX/RY mixers,
    and deterministic scale calibration via q95 aggregation (CV-safe).

    Angles are linear functionals of x and no trainable parameters are used.
    The construction is independent of the number of qubits.

    Args:
        n_qubits (int): number of qubits.
        n_layers (int, optional): number of logical layers. Defaults to 4.
        triad_density (float, optional): fraction of disjoint triads per triad layer in [0,1]. Defaults to 0.25.
        c95 (float, optional): target per-layer 95th percentile angle constant before tri-echo segmentation.
            Effective per-segment target is c95/3. Defaults to 0.25.
        s_min (float, optional): lower clamp on scales. Defaults to 1e-6.
        s_max (float, optional): upper clamp on scales. Defaults to 10.0.
        alpha (float, optional): RX mixer angle per layer. Defaults to 0.55.
        beta (float, optional): RY mixer angle per layer. Defaults to 0.85.
        use_post_h_on_even (bool, optional): apply H^⊗n after even-indexed layers (1-based). Defaults to True.
        enable_nonclifford (bool, optional): insert fixed RZ(pi/8) on qubit (l % n) every r_nc layers. Defaults to True.
        r_nc (int, optional): non-Clifford cadence in layers. Defaults to 4.
        seed (int, optional): RNG seed for deterministic calibration sampling and schedules. Defaults to 1234.
    """

    # constants
    _DIM_X: int = 80
    _RA: int = 27
    _RB: int = 27
    _RC: int = 26
    _CALIB_M: int = 512  # unlabeled synthetic calibration samples

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 4,
        triad_density: float = 0.25,
        c95: float = 0.25,
        s_min: float = 1e-6,
        s_max: float = 10.0,
        alpha: float = 0.55,
        beta: float = 0.85,
        use_post_h_on_even: bool = True,
        enable_nonclifford: bool = True,
        r_nc: int = 4,
        seed: int = 1234,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_layers: int = int(max(1, n_layers))
        self.triad_density: float = float(np.clip(triad_density, 0.0, 1.0))
        self.c95: float = float(c95)
        self.s_min: float = float(s_min)
        self.s_max: float = float(s_max)
        self.alpha_base: float = float(alpha)
        self.beta_base: float = float(beta)
        self.use_post_h_on_even: bool = bool(use_post_h_on_even)
        self.enable_nonclifford: bool = bool(enable_nonclifford)
        self.r_nc: int = max(1, int(r_nc))
        self.seed: int = int(seed)

        self._rng = np.random.default_rng(self.seed)

        # per-layer mixers (small deterministic diversity)
        self.alpha_l: List[float] = [self.alpha_base * (1.0 + 0.05 * l) for l in range(self.n_layers)]
        self.beta_l: List[float] = [self.beta_base * (1.0 - 0.04 * l) for l in range(self.n_layers)]

        # n-aware coprime strides for banks A/B/C
        self.sA, self.sB, self.sC = self._coprime_strides(self.n_qubits)

        # offsets and layer rotation stride (coprime with 80)
        self.offsetA, self.offsetB, self.offsetC = 0, 13, 26
        self.layer_rot_stride: int = 7  # gcd(7,80)=1

        # precompute sign patterns (block-constant per qubit, layer-invariant)
        self.signA = self._sign_pattern(size_block=self._RA, offset=self.offsetA, stride=self.sA)
        self.signB = self._sign_pattern(size_block=self._RB, offset=self.offsetB, stride=self.sB)
        self.signC = self._sign_pattern(size_block=self._RC, offset=self.offsetC, stride=self.sC)

        # per-layer index maps (block-granular, no intra-block reordering)
        self.idxA = self._build_index_map(bank='A')  # shape (L, n)
        self.idxB = self._build_index_map(bank='B')
        self.idxC = self._build_index_map(bank='C')

        # disjoint pairs and staged triads (stagger triads on odd layers)
        self.pairs, self.parity_bits = self._build_pairs()
        self.triads = self._build_triads()

        # deterministic calibration of s_phi, s_gamma, s_3 via q95 aggregation
        self.s_phi: List[float]
        self.s_gamma: List[float]
        self.s_3: List[float]
        self._calibrate_scales_by_sampling()

    # ---------- helpers ----------
    def _coprime_strides(self, n: int) -> Tuple[int, int, int]:
        # choose the smallest three integers >1, coprime with n, strictly increasing
        strides: List[int] = []
        cand = 2
        while len(strides) < 3 and cand < 200:
            if math.gcd(cand, max(1, n)) == 1:
                strides.append(cand)
            cand += 1
        if len(strides) < 3:
            # fallback to fixed primes
            primes = [3, 5, 7, 11, 13, 17]
            for p in primes:
                if math.gcd(p, max(1, n)) == 1 and p not in strides:
                    strides.append(p)
                if len(strides) >= 3:
                    break
        return strides[0], strides[1], strides[2]

    def _layer_offset(self, l: int) -> int:
        return (l * self.layer_rot_stride) % self._DIM_X

    def _sign_pattern(self, size_block: int, offset: int, stride: int) -> np.ndarray:
        # (-1)^{floor((offset + q*stride)/R)} per qubit q
        signs = np.empty(self.n_qubits, dtype=int)
        for q in range(self.n_qubits):
            val = (offset + q * stride) // size_block
            signs[q] = -1 if (val % 2 == 1) else 1
        return signs

    def _build_index_map(self, bank: str) -> np.ndarray:
        idx = np.zeros((self.n_layers, self.n_qubits), dtype=int)
        if bank == 'A':
            off, s = self.offsetA, self.sA
        elif bank == 'B':
            off, s = self.offsetB, self.sB
        else:
            off, s = self.offsetC, self.sC
        for l in range(self.n_layers):
            base = (off + self._layer_offset(l)) % self._DIM_X
            for q in range(self.n_qubits):
                idx[l, q] = (base + q * s) % self._DIM_X
        return idx

    def _build_pairs(self) -> Tuple[List[List[Tuple[int, int]]], List[List[int]]]:
        pairs_all: List[List[Tuple[int, int]]] = []
        parity_all: List[List[int]] = []
        n = self.n_qubits
        for l in range(self.n_layers):
            # block-level permutation by cyclic shift, ensure disjoint nearest-neighbor pairs
            start = (2 * l) % max(1, n)
            layer_pairs: List[Tuple[int, int]] = []
            parity: List[int] = []
            used = set()
            k = 0
            while len(layer_pairs) < (n // 2) and k < 2 * n:
                i = (start + 2 * k) % n
                j = (i + 1) % n
                if i not in used and j not in used:
                    layer_pairs.append((i, j))
                    parity.append(((i + j + l) & 1))
                    used.add(i)
                    used.add(j)
                k += 1
            pairs_all.append(layer_pairs)
            parity_all.append(parity)
        return pairs_all, parity_all

    def _build_triads(self) -> List[List[Tuple[int, int, int]]]:
        triads_all: List[List[Tuple[int, int, int]]] = []
        n = self.n_qubits
        max_tr = n // 3
        K = int(np.floor(self.triad_density * max_tr))
        for l in range(self.n_layers):
            # stagger triads: only on odd layers (1-based indexing)
            if ((l + 1) % 2 == 1) and K > 0:
                start = (3 * l) % max(1, n)
                layer_tri: List[Tuple[int, int, int]] = []
                for t in range(K):
                    i = (start + 3 * t) % n
                    j = (start + 3 * t + 1) % n
                    kq = (start + 3 * t + 2) % n
                    layer_tri.append((i, j, kq))
                triads_all.append(layer_tri)
            else:
                triads_all.append([])
        return triads_all

    def _q95(self, arr: np.ndarray) -> float:
        return float(np.quantile(arr, 0.95))

    def _aggregate(self, arr: np.ndarray) -> float:
        return float(np.median(arr))

    def _calibrate_scales_by_sampling(self) -> None:
        # unlabeled deterministic sampler in [0,1]^80
        rng = np.random.default_rng(self.seed + 4242)
        Xs = rng.uniform(low=0.0, high=1.0, size=(self._CALIB_M, self._DIM_X))

        # per-segment target from tri-echo (3 segments)
        theta_sub = self.c95 / 3.0

        self.s_phi = []
        self.s_gamma = []
        self.s_3 = []

        for l in range(self.n_layers):
            # singles: phi_l per qubit
            q95_list = []
            for q in range(self.n_qubits):
                idx = self.idxA[l, q]
                vals = np.abs(self.signA[q] * Xs[:, idx])
                q95_list.append(self._q95(vals))
            aggA = self._aggregate(np.asarray(q95_list) + 1e-12)
            s_phi_l = np.clip(theta_sub / aggA, self.s_min, self.s_max)
            self.s_phi.append(float(s_phi_l))

            # pairs: gamma_l per block (use B indices)
            pair_q95 = []
            if len(self.pairs[l]) > 0:
                Bi = self.idxB[l]
                for pidx, (i, j) in enumerate(self.pairs[l]):
                    pbit = self.parity_bits[l][pidx]
                    vi = self.signB[i] * Xs[:, Bi[i]]
                    vj = self.signB[j] * Xs[:, Bi[j]]
                    comb = (vi + ((-1) ** pbit) * vj) / np.sqrt(2.0)
                    pair_q95.append(self._q95(np.abs(comb)))
                aggB = self._aggregate(np.asarray(pair_q95) + 1e-12)
            else:
                aggB = 1.0
            s_g_l = np.clip(theta_sub / aggB, self.s_min, self.s_max)
            self.s_gamma.append(float(s_g_l))

            # triads: eta_l per triad (use C indices)
            tri_q95 = []
            if len(self.triads[l]) > 0:
                Ci = self.idxC[l]
                for (i, j, kq) in self.triads[l]:
                    vi = self.signC[i] * Xs[:, Ci[i]]
                    vj = self.signC[j] * Xs[:, Ci[j]]
                    vk = self.signC[kq] * Xs[:, Ci[kq]]
                    comb = (vi + vj + vk) / np.sqrt(3.0)
                    tri_q95.append(self._q95(np.abs(comb)))
                aggC = self._aggregate(np.asarray(tri_q95) + 1e-12)
            else:
                aggC = 1.0
            s3_l = np.clip(theta_sub / aggC, self.s_min, self.s_max)
            self.s_3.append(float(s3_l))

    # ---------- feature map ----------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        if x.ndim != 1 or x.shape[0] != self._DIM_X:
            raise ValueError(f"Expected x shape ({self._DIM_X},), got {x.shape}.")

        n = self.n_qubits
        wires = list(range(n))

        # initial superposition
        for q in wires:
            qml.Hadamard(wires=q)

        for l in range(self.n_layers):
            # global pre-mixers (block-compatible, identical across qubits)
            alpha_l = float(self.alpha_l[l])
            beta_l = float(self.beta_l[l])
            for q in wires:
                qml.RY(phi=beta_l, wires=q)
                qml.RX(phi=alpha_l, wires=q)

            # singles U_Z^{(l)}(x)
            sphi = float(self.s_phi[l])
            for q in range(n):
                idx = int(self.idxA[l, q])
                angle = sphi * float(self.signA[q]) * float(x[idx])
                qml.RZ(phi=angle, wires=q)

            # palindromic tri-echo pairs: XX(γ/3), YY(γ/3), XX(γ/3)
            sg = float(self.s_gamma[l])
            for pidx, (i, j) in enumerate(self.pairs[l]):
                b_i = float(self.signB[i]) * float(x[int(self.idxB[l, i])])
                b_j = float(self.signB[j]) * float(x[int(self.idxB[l, j])])
                pbit = self.parity_bits[l][pidx]
                gamma = sg * (b_i + ((-1) ** pbit) * b_j) / np.sqrt(2.0)
                seg_phi = 2.0 * (gamma / 3.0)  # IsingXX/YY implements exp(-i phi/2 XX/YY)
                qml.IsingXX(phi=seg_phi, wires=[i, j])
                qml.IsingYY(phi=seg_phi, wires=[i, j])
                qml.IsingXX(phi=seg_phi, wires=[i, j])

            # sparse ZZZ triads (staggered)
            s3 = float(self.s_3[l])
            for (i, j, kq) in self.triads[l]:
                ci = float(self.signC[i]) * float(x[int(self.idxC[l, i])])
                cj = float(self.signC[j]) * float(x[int(self.idxC[l, j])])
                ck = float(self.signC[kq]) * float(x[int(self.idxC[l, kq])])
                eta = s3 * (ci + cj + ck) / np.sqrt(3.0)
                # MultiRZ(theta) = exp(i theta/2 Z...Z); choose theta = -2*eta for exp(-i eta ZZZ)
                qml.MultiRZ(theta=float(-2.0 * eta), wires=[i, j, kq])

            # optional deterministic non-Clifford cadence
            if self.enable_nonclifford and ((l + 1) % self.r_nc == 0):
                q_nc = l % n
                qml.RZ(phi=float(np.pi / 8.0), wires=q_nc)

            # post-layer mirror on even layers
            if self.use_post_h_on_even and ((l + 1) % 2 == 0):
                for q in wires:
                    qml.Hadamard(wires=q)

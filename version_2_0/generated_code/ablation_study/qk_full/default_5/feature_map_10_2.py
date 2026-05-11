import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import List, Tuple
import pennylane as qml


class RISTEPGLIDEParFeatureMap(BaseFeatureMap):
    """RI‑STEP‑GLIDE‑Par (stabilized v3 — conditioned).

    Deterministic, rotation‑equivariant feature map with:
    - Coverage‑guaranteed logical projection with patching
    - L1 sign‑preserving reweighted DCT / difference banks
    - Circuit‑aware cap selection via n_eff and µ_target inversion
    - Merged micro‑schedule with global twirls and parity fan‑in/uncompute

    Works for any n_qubits (designed for n_qubits=10) with d=80 features.
    """

    def __init__(
        self,
        n_qubits: int,
        L_init: int | None = None,
        a: int = 1,
        include_parity: bool = True,
        group_size: int = 3,
        N_target: int = 200,
        c_geom: float = 1.0,
    ) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): number of qubits.
            L_init (int | None, optional): initial layer count before patching. Defaults to ceil(d/n_qubits).
            a (int, optional): affine slope for logical projection (must be coprime to d). Defaults to 1.
            include_parity (bool, optional): whether to include parity fan‑in blocks. Defaults to True.
            group_size (int, optional): parity group size (fan‑in size). Defaults to 3.
            N_target (int, optional): target sample count for µ_target = 1/sqrt(N). Defaults to 200.
            c_geom (float, optional): geometric constant in σ_target inversion. Defaults to 1.0.
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # basic settings
        self.n_qubits: int = int(n_qubits)
        self.d: int = 80  # PCA-compressed input dimension

        # projection params
        self.a: int = a if math.gcd(a, self.d) == 1 else 1
        self.L_init: int = (
            int(L_init) if L_init is not None else int(math.ceil(self.d / max(1, self.n_qubits)))
        )

        # parity controls
        self.include_parity: bool = bool(include_parity)
        self.group_size: int = max(2, int(group_size))

        # target overlap model
        self.N_target: int = max(2, int(N_target))
        self.c_geom: float = float(c_geom)

        # deterministic basis twirl pool per layer
        self._basis_pool: List[str] = ["H", "HS"]  # global, merged micro-schedule

        # entangler hop schedule (primes)
        self._prime_hops: List[int] = [3, 5, 7, 11, 13, 17, 19, 23]

        # coverage offsets with deterministic patching
        self.offsets: List[int] = self._compute_layer_offsets()

        # layer multipliers m_l = min(1 + 0.1 l, 1.3)
        self.m_l: List[float] = [min(1.0 + 0.1 * l, 1.3) for l in range(len(self.offsets))]

        # build banks (sign-preserving L1 reweight); rows are length-d numpy arrays
        (
            self.y_bank,
            self.z1_bank,
            self.z2_bank,
            self.e_bank,
            self.u_par,
            self.parity_shifts,
        ) = self._build_banks()

        # circuit-aware cap selection via σ_target inversion
        self.theta_y, self.theta_z1, self.theta_z2, self.theta_e, self.theta_par = self._compute_theta_caps()

    # --------------------- utilities: banks and normalization ---------------------
    def _dct_row(self, k: int) -> np.ndarray:
        # DCT-II like row (zero-mean for k>0); not normalized. Length d.
        t = np.arange(self.d, dtype=float)
        v = np.cos(np.pi * (t + 0.5) * k / float(self.d))
        return v

    @staticmethod
    def _l1_sign_preserve(v: np.ndarray) -> np.ndarray:
        # sign-preserving L1 reweight: sign(v)*|v| / ||v||_1
        av = np.abs(v)
        s = np.sign(v)
        l1 = float(np.sum(av))
        if l1 <= 0.0:
            # fallback to small uniform
            n = v.size
            return np.ones(n) / float(n)
        return s * (av / l1)

    def _laplacian_row(self, stride: int) -> np.ndarray:
        v = np.zeros(self.d)
        v[0] = 2.0
        v[stride % self.d] = -1.0
        v[(-stride) % self.d] = -1.0
        return v

    def _build_banks(self) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray], np.ndarray, List[int]]:
        d = self.d
        # candidate DCT indices (spread over spectrum)
        dct_idx = [1, 2, 3, 5, 8, 13, 21, 29, 37, 45, 53, 61, 69, 77]
        dct_rows = [self._l1_sign_preserve(self._dct_row(k)) for k in dct_idx]

        # difference / Laplacian motifs (small strides)
        diff_strides = [1, 2, 3, 4]
        lap_rows = [self._l1_sign_preserve(self._laplacian_row(s)) for s in diff_strides]

        # Banks: deterministic hybrid
        y_bank = dct_rows[:6] + lap_rows[:2]  # lighter bank for RY uploads
        z1_bank = dct_rows  # contrast bank 1 (spectral)
        z2_bank = lap_rows + dct_rows[::2]  # contrast bank 2 (spatial + spectral)
        e_bank = lap_rows  # echo bank (compact)

        # parity base vector: choose a mid-frequency DCT with smoothness (k=13)
        u_par = self._l1_sign_preserve(self._dct_row(13))

        # parity orbit shifts for M roots (rotation-equivariant)
        roots = list(range(0, self.n_qubits, self.group_size))
        M = max(1, len(roots))
        parity_shifts = [int(round(j * d / M)) % d for j in range(M)]

        return y_bank, z1_bank, z2_bank, e_bank, u_par, parity_shifts

    # --------------------- coverage policy ---------------------
    def _compute_layer_offsets(self) -> List[int]:
        n = self.n_qubits
        d = self.d
        a = self.a
        L = self.L_init

        offsets: List[int] = []
        used: set[int] = set()

        # constructive offsets b_l = (l * n) mod d
        for l in range(L):
            b = (l * n) % d
            offsets.append(b)
            for q in range(n):
                j = (a * q + b) % d
                used.add(j)

        # deterministic patching if needed
        if len(used) < d:
            missing = [j for j in range(d) if j not in used]
            r = 0
            while r < len(missing):
                b = int(missing[r])
                offsets.append(b)
                for q in range(n):
                    j = (a * q + b) % d
                    used.add(j)
                r += n
        return offsets

    # --------------------- cap selection via σ_target inversion ---------------------
    def _estimate_n_eff(self) -> float:
        # heuristic: support grows with two CZ rings and optional parity
        base = 1.0
        add_e1 = 1.0  # CZ hop=1
        add_e2 = 1.0 if self.n_qubits > 2 else 0.0  # secondary hop
        add_par = 1.0 if self.include_parity else 0.0
        n_eff = min(self.n_qubits, base + add_e1 + add_e2 + add_par)
        return float(n_eff)

    def _bank_theta_from_sigma(self, bank: List[np.ndarray], sigma_target: float, cap_min: float, cap_max: float) -> float:
        # For x ~ U[0,1]^d and L1-normalized rows r, Var(r^T x) = ||r||_2^2 / 12
        if not bank:
            return 0.0
        vars_ = [float(np.linalg.norm(r) ** 2) / 12.0 for r in bank]
        # avoid degenerate
        vars_ = [max(v, 1e-10) for v in vars_]
        theta_rows = [float(sigma_target) / math.sqrt(v) for v in vars_]
        theta_med = float(np.median(theta_rows))
        theta_clipped = float(min(cap_max, max(cap_min, theta_med)))
        return theta_clipped

    def _compute_theta_caps(self) -> Tuple[float, float, float, float, float]:
        mu_target = 1.0 / math.sqrt(float(self.N_target))
        n_eff = max(1e-6, self._estimate_n_eff())
        sigma_target = math.sqrt(max(1e-9, -math.log(mu_target) / (self.c_geom * n_eff)))

        # practical caps
        cap_min = 0.02 * math.pi
        cap_max_y = 0.75 * math.pi
        cap_max_z = 0.90 * math.pi
        cap_max_e = 0.50 * math.pi
        cap_max_p = 0.50 * math.pi

        theta_y = self._bank_theta_from_sigma(self.y_bank, sigma_target, cap_min, cap_max_y)
        theta_z1 = self._bank_theta_from_sigma(self.z1_bank, sigma_target, cap_min, cap_max_z)
        theta_z2 = self._bank_theta_from_sigma(self.z2_bank, sigma_target, cap_min, cap_max_z)
        theta_e = self._bank_theta_from_sigma(self.e_bank, sigma_target, cap_min, cap_max_e)
        theta_par = self._bank_theta_from_sigma([self.u_par], sigma_target, cap_min, cap_max_p)
        return theta_y, theta_z1, theta_z2, theta_e, theta_par

    # --------------------- basis twirls ---------------------
    def _apply_basis(self, tag: str) -> None:
        for w in range(self.n_qubits):
            if tag == "H":
                qml.Hadamard(wires=w)
            elif tag == "HS":
                qml.Hadamard(wires=w)
                qml.S(wires=w)
            else:
                pass

    def _undo_basis(self, tag: str) -> None:
        for w in range(self.n_qubits):
            if tag == "H":
                qml.Hadamard(wires=w)
            elif tag == "HS":
                qml.adjoint(qml.S)(wires=w)
                qml.Hadamard(wires=w)
            else:
                pass

    # --------------------- entanglers ---------------------
    def _cz_ring(self, hop: int) -> None:
        n = self.n_qubits
        hop = int(hop) % n
        if hop == 0:
            hop = 1
        seen = set()
        for i in range(n):
            j = (i + hop) % n
            a, b = (i, j) if i < j else (j, i)
            if (a, b) in seen:
                continue
            seen.add((a, b))
            qml.CZ(wires=[a, b])

    def _hop_for_layer(self, l: int) -> int:
        if self.n_qubits <= 2:
            return 1
        h = self._prime_hops[l % len(self._prime_hops)] % self.n_qubits
        return h if h != 0 else 1

    # --------------------- helpers ---------------------
    @staticmethod
    def _rolled_dot(u: np.ndarray, shift: int, x: np.ndarray) -> float:
        return float(np.dot(np.roll(u, int(shift)), x))

    # --------------------- main circuit ---------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x, dtype=float)
        if x.size != self.d:
            raise ValueError(f"Expected input of length {self.d}, got {x.size}.")
        x = np.clip(x, 0.0, 1.0)

        n = self.n_qubits
        d = self.d
        a = self.a

        roots = list(range(0, n, self.group_size))
        M = max(1, len(roots))

        for l, b in enumerate(self.offsets):
            m_l = self.m_l[l]
            j_list = [int((a * q + b) % d) for q in range(n)]

            # 1) RY uploads (micro-layer A)
            for q in range(n):
                j = j_list[q]
                idx = (j + l) % len(self.y_bank)
                ang = m_l * self.theta_y * self._rolled_dot(self.y_bank[idx], j, x)
                qml.RY(phi=float(ang), wires=q)

            # 2) B1† RZ B1 (micro-layers B1 + C1)
            b1 = self._basis_pool[l % len(self._basis_pool)]
            self._apply_basis(b1)
            for q in range(n):
                j = j_list[q]
                idx = (j + 2 * l) % len(self.z1_bank)
                ang = m_l * self.theta_z1 * self._rolled_dot(self.z1_bank[idx], j, x)
                qml.RZ(phi=float(ang), wires=q)
            self._undo_basis(b1)

            # 3) E1 CZ ring hop=1, then echo RX_e (micro-layers E1 + RX_e1)
            self._cz_ring(hop=1)
            for q in range(n):
                j = j_list[q]
                idx = (j + 3 * l) % len(self.e_bank)
                ang = m_l * self.theta_e * self._rolled_dot(self.e_bank[idx], j, x)
                qml.RX(phi=float(ang), wires=q)

            # 4) E2 CZ ring hop=h2
            h2 = self._hop_for_layer(l)
            self._cz_ring(hop=h2)

            # 5) B2† RZ B2 (micro-layers B2 + C2)
            b2 = self._basis_pool[(l + 1) % len(self._basis_pool)]
            self._apply_basis(b2)
            for q in range(n):
                j = j_list[q]
                idx = (j + l) % len(self.z2_bank)
                ang = m_l * self.theta_z2 * self._rolled_dot(self.z2_bank[idx], j, x)
                qml.RZ(phi=float(ang), wires=q)
            self._undo_basis(b2)

            # 6) Parity fan-in/uncompute (merged with global Hs)
            if self.include_parity and M > 0:
                # global H to realize CNOT via H·CZ·H
                for q in range(n):
                    qml.Hadamard(wires=q)
                # fan-in per root (disjoint groups)
                for r_id, root in enumerate(roots):
                    partners = [((root + t) % n) for t in range(1, self.group_size)]
                    for p in partners:
                        qml.CZ(wires=[p, root])
                    # parity angle on root using orbit-shifted u_par
                    shift_par = self.parity_shifts[r_id % len(self.parity_shifts)]
                    ang_par = m_l * self.theta_par * self._rolled_dot(self.u_par, shift_par, x)
                    qml.RZ(phi=float(ang_par), wires=root)
                    # uncompute
                    for p in partners:
                        qml.CZ(wires=[p, root])
                # close CNOT synthesis
                for q in range(n):
                    qml.Hadamard(wires=q)

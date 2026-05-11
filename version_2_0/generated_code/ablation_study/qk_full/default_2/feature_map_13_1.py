import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Optional, Tuple


class NCMOPS2HLatinPB3FeatureMap(BaseFeatureMap):
    """NCM-OPS-2H-Latin-PB3 (Rx–Rz–Rx) — Ancilla-Per-Unit, Q-Agnostic Template (Resource-Hardened).

    A dynamic, qubit-agnostic feature map implementing:
    - per-work-qubit micro-block: RX–RZ–RX with data-dependent linear angles,
    - ancilla mixer per unit (H–RZ(x)–RX(gamma)–RZ(x)–H),
    - multiplexed controlled head via a single controlled-Δ per unit (approximate via angle differences),
    - ring CZ entanglers across work qubits.

    Defaults target n_qubits=10, but works for arbitrary qubit counts (time-folded ancilla pool when needed).

    Args:
        n_qubits (int): total number of available qubits.
        depth (int, optional): number of template layers (L0). Default: 40.
        mix_support (int, optional): size of mixed-support sets f for non-singleton slots. Default: 4.
        eta (float, optional): scale for RX data angles (first slot). Default: pi/8.
        zeta (float, optional): scale for RZ data angles. Default: pi/8.
        eta2 (float, optional): scale for RX data angles (third slot). If None, equals eta. Default: None.
        gamma (float, optional): ancilla RX mixer angle. Default: pi/32 (capped at 0.2 rad).
        ancilla_pool (Optional[int], optional): number of ancillas reused across units (time-folded pool).
            If None, set adaptively from n_qubits. Default: None.
        use_ring_entangler (bool, optional): apply a ring CZ entangler each layer. Default: True.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int = 40,
        mix_support: int = 4,
        eta: float = np.pi / 8,
        zeta: float = np.pi / 8,
        eta2: Optional[float] = None,
        gamma: float = np.pi / 32,
        ancilla_pool: Optional[int] = None,
        use_ring_entangler: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = int(depth)
        self.mix_support: int = int(max(1, mix_support))
        self.eta: float = float(eta)
        self.zeta: float = float(zeta)
        self.eta2: float = float(eta if eta2 is None else eta2)
        # cap gamma conservatively to keep BCH corrections <= ~10%
        self.gamma: float = float(min(gamma, 0.2))
        self.use_ring_entangler: bool = bool(use_ring_entangler)

        # data spec
        self.n_features: int = 80  # PCA-compressed input dimension

        # ancilla pool heuristic
        if n_qubits >= 6:
            default_pool = max(1, n_qubits // 5)
        elif n_qubits >= 3:
            default_pool = 1
        else:
            default_pool = 0
        self.ancilla_pool: int = int(default_pool if ancilla_pool is None else max(0, ancilla_pool))
        self.ancilla_pool = min(self.ancilla_pool, max(0, n_qubits - 2))  # leave at least 2 for work if possible

        # fixed mixer scales for ancilla RZ projections (kept modest)
        self._alpha_scale: float = np.pi / 4
        self._beta_scale: float = -np.pi / 4

        # small numerical floor to avoid division by zero
        self._eps: float = 1e-9

    # ------------------------ helpers ------------------------
    def _tilde_x(self, x: np.ndarray) -> np.ndarray:
        return x.astype(float) - 0.5

    def _dct_col(self, N: int, k: int) -> np.ndarray:
        j = np.arange(N)
        v = np.cos(np.pi * k * (j + 0.5) / float(N))
        nrm = np.linalg.norm(v) + self._eps
        return v / nrm

    def _rademacher(self, idx: int) -> int:
        # simple deterministic sign from idx
        return 1 if ((idx * 1315423911) & 1) == 0 else -1

    def _singleton_index(self, layer: int, unit: int, q_in_unit: int, U: int) -> int:
        # round-robin coverage of 80 features
        return (layer * (2 * max(1, U)) + (2 * unit + q_in_unit)) % self.n_features

    def _mixed_support(self, start: int, f: int) -> List[int]:
        # prime strides for Latin-like dispersion
        primes = [13, 17, 19, 23, 29, 31, 37, 41]
        f = max(1, min(f, len(primes)))
        return [((start + sum(primes[:t + 1])) % self.n_features) for t in range(f)]

    def _lin_angle(self, x_tilde: np.ndarray, support: List[int], bank_vec: np.ndarray, scale: float, ctx: int) -> float:
        if len(support) == 0:
            return 0.0
        acc = 0.0
        for j in support:
            s = self._rademacher(j + 97 * ctx)
            acc += bank_vec[j] * s * x_tilde[j]
        return scale * acc / np.sqrt(float(len(support)))

    def _microblock(self, theta_x1: float, theta_z: float, theta_x2: float, wire: int) -> None:
        qml.RX(phi=theta_x1, wires=wire)
        qml.RZ(phi=theta_z, wires=wire)
        qml.RX(phi=theta_x2, wires=wire)

    def _ancilla_mixer(self, anc: int, layer: int, x_tilde: np.ndarray) -> None:
        # a_l and b_l from DCT columns (orthogonal choices across layers)
        a = self._dct_col(self.n_features, (3 * layer) % self.n_features)
        b = self._dct_col(self.n_features, (3 * layer + 1) % self.n_features)
        denom_a = np.sum(np.abs(a)) + self._eps
        denom_b = np.sum(np.abs(b)) + self._eps
        phi_a = self._alpha_scale * float(np.dot(a, x_tilde)) / denom_a
        phi_b = self._beta_scale * float(np.dot(b, x_tilde)) / denom_b
        qml.H(wires=anc)
        qml.RZ(phi=phi_a, wires=anc)
        qml.RX(phi=self.gamma, wires=anc)
        qml.RZ(phi=phi_b, wires=anc)
        qml.H(wires=anc)

    def _entangler_ring(self, work_wires: List[int], layer: int) -> None:
        if not self.use_ring_entangler:
            return
        W = len(work_wires)
        if W < 2:
            return
        # rotate start to promote Latin-like variation
        rot = layer % W
        ww = work_wires[rot:] + work_wires[:rot]
        for i in range(W):
            a = ww[i]
            b = ww[(i + 1) % W]
            qml.CZ(wires=(a, b))

    # ------------------------ main feature map ------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # normalize features to centered range [-0.5, 0.5]
        x_t = self._tilde_x(x)

        N = self.n_qubits
        if N <= 0:
            return

        # allocate ancilla pool and work wires
        A = min(self.ancilla_pool, N)
        if N >= 3 and A == 0:
            A = 1  # ensure at least one ancilla when possible
        if N - A < 2:
            # fallback: no ancilla path, simple Rx-Rz-Rx + entangler
            work_wires = list(range(N))
            for w in work_wires:
                qml.H(wires=w)
            for l in range(self.depth):
                W = len(work_wires)
                for idx, w in enumerate(work_wires):
                    U_eff = max(1, W // 2)
                    # banks and supports
                    kx = (3 * l + 7 * idx) % self.n_features
                    kz = (13 * l + 2 * idx) % self.n_features
                    vx = self._dct_col(self.n_features, kx)
                    vz = self._dct_col(self.n_features, kz)
                    s1 = [self._singleton_index(l, idx % U_eff, 0, U_eff)]
                    s2 = self._mixed_support((19 * l + 11 * idx) % self.n_features, self.mix_support)
                    s3 = [self._singleton_index(l, idx % U_eff, 1, U_eff)]
                    th1 = self._lin_angle(x_t, s1, vx, self.eta, 1000 + idx)
                    thz = self._lin_angle(x_t, s2, vz, self.zeta, 2000 + idx)
                    th2 = self._lin_angle(x_t, s3, vx, self.eta2, 3000 + idx)
                    self._microblock(th1, thz, th2, w)
                self._entangler_ring(work_wires, l)
            return

        # standard path: ancilla pool + work units
        work_wires = list(range(N - A))
        anc_wires = list(range(N - A, N))

        # initialize all qubits into superposition
        for w in work_wires:
            qml.H(wires=w)
        for a in anc_wires:
            qml.H(wires=a)

        # number of units (two work qubits per unit)
        U = max(0, len(work_wires) // 2)
        if U == 0:
            # not enough work qubits; nothing further to do
            return

        for l in range(self.depth):
            # per-layer per-unit ancilla-controlled head with mixer
            for u in range(U):
                q0 = work_wires[2 * u]
                q1 = work_wires[2 * u + 1]
                anc = anc_wires[(l + u) % max(1, len(anc_wires))]

                # ancilla mixer
                self._ancilla_mixer(anc, l, x_t)

                # banks for head 0/1 (distinct) and supports
                # head h=0
                kx0_q0 = (3 * l + 7 * u + 5 * 0 + 11 * 0) % self.n_features
                kz0_q0 = (13 * l + 2 * u + 3 * 0 + 17 * 0) % self.n_features
                kx0_q1 = (3 * l + 7 * u + 5 * 1 + 11 * 0) % self.n_features
                kz0_q1 = (13 * l + 2 * u + 3 * 1 + 17 * 0) % self.n_features
                vx0_q0 = self._dct_col(self.n_features, kx0_q0)
                vz0_q0 = self._dct_col(self.n_features, kz0_q0)
                vx0_q1 = self._dct_col(self.n_features, kx0_q1)
                vz0_q1 = self._dct_col(self.n_features, kz0_q1)

                # head h=1
                kx1_q0 = (3 * l + 7 * u + 5 * 0 + 11 * 1) % self.n_features
                kz1_q0 = (13 * l + 2 * u + 3 * 0 + 17 * 1) % self.n_features
                kx1_q1 = (3 * l + 7 * u + 5 * 1 + 11 * 1) % self.n_features
                kz1_q1 = (13 * l + 2 * u + 3 * 1 + 17 * 1) % self.n_features
                vx1_q0 = self._dct_col(self.n_features, kx1_q0)
                vz1_q0 = self._dct_col(self.n_features, kz1_q0)
                vx1_q1 = self._dct_col(self.n_features, kx1_q1)
                vz1_q1 = self._dct_col(self.n_features, kz1_q1)

                # supports (x1 and x2 singleton; z mixed)
                s1_q0 = [self._singleton_index(l, u, 0, U)]
                s1_q1 = [self._singleton_index(l, u, 1, U)]
                sZ_q0 = self._mixed_support((19 * l + 13 * u + 11 * 0 + 29) % self.n_features, self.mix_support)
                sZ_q1 = self._mixed_support((19 * l + 13 * u + 11 * 1 + 29) % self.n_features, self.mix_support)
                s2_q0 = [((self._singleton_index(l, u, 0, U) + 40) % self.n_features)]
                s2_q1 = [((self._singleton_index(l, u, 1, U) + 40) % self.n_features)]

                # head 0 angles (unconditional U0)
                thx1_0_q0 = self._lin_angle(x_t, s1_q0, vx0_q0, self.eta, 101)
                thz_0_q0 = self._lin_angle(x_t, sZ_q0, vz0_q0, self.zeta, 102)
                thx2_0_q0 = self._lin_angle(x_t, s2_q0, vx0_q0, self.eta2, 103)
                thx1_0_q1 = self._lin_angle(x_t, s1_q1, vx0_q1, self.eta, 111)
                thz_0_q1 = self._lin_angle(x_t, sZ_q1, vz0_q1, self.zeta, 112)
                thx2_0_q1 = self._lin_angle(x_t, s2_q1, vx0_q1, self.eta2, 113)

                # head 1 angles
                thx1_1_q0 = self._lin_angle(x_t, s1_q0, vx1_q0, self.eta, 201)
                thz_1_q0 = self._lin_angle(x_t, sZ_q0, vz1_q0, self.zeta, 202)
                thx2_1_q0 = self._lin_angle(x_t, s2_q0, vx1_q0, self.eta2, 203)
                thx1_1_q1 = self._lin_angle(x_t, s1_q1, vx1_q1, self.eta, 211)
                thz_1_q1 = self._lin_angle(x_t, sZ_q1, vz1_q1, self.zeta, 212)
                thx2_1_q1 = self._lin_angle(x_t, s2_q1, vx1_q1, self.eta2, 213)

                # unconditional U0 on both work qubits
                self._microblock(thx1_0_q0, thz_0_q0, thx2_0_q0, q0)
                self._microblock(thx1_0_q1, thz_0_q1, thx2_0_q1, q1)

                # controlled Δ ≈ Rx(Δx1) Rz(Δz) Rx(Δx2) (multiplexed, small-angle safe)
                dx1_q0 = thx1_1_q0 - thx1_0_q0
                dz_q0 = thz_1_q0 - thz_0_q0
                dx2_q0 = thx2_1_q0 - thx2_0_q0
                dx1_q1 = thx1_1_q1 - thx1_0_q1
                dz_q1 = thz_1_q1 - thz_0_q1
                dx2_q1 = thx2_1_q1 - thx2_0_q1

                def delta_unit() -> None:
                    # apply Δ on both work qubits
                    self._microblock(dx1_q0, dz_q0, dx2_q0, q0)
                    self._microblock(dx1_q1, dz_q1, dx2_q1, q1)

                qml.ctrl(delta_unit, control=anc)()

            # entangle work qubits across units
            self._entangler_ring(work_wires, l)

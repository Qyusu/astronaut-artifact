import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import Optional, Sequence
import pennylane as qml


class CWHIP_Haar_XY_EdgeZZ_FeatureMap(BaseFeatureMap):
    """C‑WHIP‑Haar‑XY+EdgeZZ (2‑Axis, Haar Y, Axis‑Specific Chirps) feature map.

    Linear, non-trainable embedding:
      - Bases: B_z = DCT-II, B_y = periodized Haar (deterministic via SVD orthonormalization), B_e = DCT-III.
      - Axis-specific balanced chirps with coprime layer shifts.
      - Local block per qubit: RX(pi/2) -> RZ(theta_z) -> RY(theta_y).
      - Entanglement: ring IsingXY with fixed strength; optional skip links; small data-dependent ZZ on ring edges.

    Args:
        n_qubits (int): number of qubits.
        use_skip (bool, optional): include skip-distance XY entanglers of distance floor(Q/2). Defaults to False.
        theta_ring (float, optional): mixing angle for XY ring (theta). Effective IsingXY phi=2*theta. Defaults to np.pi/4.
        theta_skip (float, optional): mixing angle for XY skip links (theta). Defaults to np.pi/8.
        alpha_z (float, optional): target RMS (rad) for Z-channel. Defaults to 0.20.
        alpha_y (float, optional): target RMS (rad) for Y-channel. Defaults to 0.14.
        alpha_e (float, optional): target RMS (rad) for edge ZZ phases. Defaults to 0.12.
        input_dim (int, optional): input dimensionality (PCA size). Defaults to 80.
        L_max (int, optional): deterministic cap on layers. Defaults to 12.
        sigma_proj (Optional[float], optional): RMS of linear projections; if None uses sqrt(1/12). Defaults to None.
        permutation (Optional[Sequence[int]], optional): optional length-N index permutation to reorder columns (correlation-informed). Defaults to None.
        y_basis (str, optional): 'haar' (default) or 'dst' to use DST-II instead of Haar for Y axis.
        include_edge_zz (bool, optional): whether to include ZZ edge phases. Defaults to True.
    """

    def __init__(
        self,
        n_qubits: int,
        use_skip: bool = False,
        theta_ring: float = np.pi / 4,
        theta_skip: float = np.pi / 8,
        alpha_z: float = 0.20,
        alpha_y: float = 0.14,
        alpha_e: float = 0.12,
        input_dim: int = 80,
        L_max: int = 12,
        sigma_proj: Optional[float] = None,
        permutation: Optional[Sequence[int]] = None,
        y_basis: str = "haar",
        include_edge_zz: bool = True,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = int(n_qubits)
        self.N: int = int(input_dim)
        self.use_skip: bool = bool(use_skip)
        self.theta_ring: float = float(theta_ring)
        self.theta_skip: float = float(theta_skip)
        self.alpha_z: float = float(alpha_z)
        self.alpha_y: float = float(alpha_y)
        self.alpha_e: float = float(alpha_e)
        self.L_max: int = int(L_max)
        self.include_edge_zz: bool = bool(include_edge_zz)
        # projection RMS (centered x in [-0.5,0.5], uncorrelated) default
        self.sigma_proj: float = float(np.sqrt(1.0 / 12.0) if sigma_proj is None else sigma_proj)
        # linear scale constants (frozen, non-trainable)
        self.c_z: float = self.alpha_z / (2.0 * np.pi * self.sigma_proj)
        self.c_y: float = self.alpha_y / (2.0 * np.pi * self.sigma_proj)
        self.c_e: float = self.alpha_e / (2.0 * np.pi * self.sigma_proj)
        # Optional column permutation (deterministic)
        if permutation is not None:
            perm = np.asarray(permutation, dtype=int)
            assert perm.ndim == 1 and perm.size == self.N, "permutation must be length-N sequence"
            self.perm: Optional[np.ndarray] = perm
        else:
            self.perm = None
        # Bases
        self.B_z: np.ndarray = self._dct_ii(self.N)
        if y_basis.lower() == "dst":
            self.B_y: np.ndarray = self._dst_ii(self.N)
        else:
            self.B_y: np.ndarray = self._periodized_haar_basis(self.N)
        # DCT-III orthonormal equals transpose of DCT-II (orthonormal form)
        self.B_e: np.ndarray = self.B_z.T
        # Apply optional column permutation to align locality with correlations
        if self.perm is not None:
            P = self.perm
            self.B_z = self.B_z[:, P]
            self.B_y = self.B_y[:, P]
            self.B_e = self.B_e[:, P]
        # Chirp base patterns (balanced ±1)
        self.s_z: np.ndarray = self._block_cycle_pattern(self.N, cycle=[40, 20, 10, 5, 4, 1])
        self.s_y: np.ndarray = self._quarter_pattern(self.N)
        self.s_e: np.ndarray = self._alternating_pattern(self.N)
        # Coprime layer shifts (mod N)
        self.shift_z: int = 29
        self.shift_y: int = 33
        self.shift_e: int = 37
        # Row offsets (mod N)
        self.off_z: int = 0
        self.off_y: int = 43
        self.off_e: int = 53

    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of the feature map (no measurements).

        Args:
            x (np.ndarray): input data shape is (80,), values in [0,1].
        """
        N = self.N
        Q = self.n_qubits
        # layers (with deterministic cap)
        L_nom = int(np.ceil(N / Q))
        L = int(min(L_nom, self.L_max))

        # center and optionally permute features
        x = np.asarray(x, dtype=float).reshape(-1)
        x_tilde = x - 0.5
        if self.perm is not None:
            x_tilde = x_tilde[self.perm]

        # precompute fixed IsingXY phases from theta
        phi_ring = 2.0 * self.theta_ring
        phi_skip = 2.0 * self.theta_skip

        for ell in range(L):
            # layer-specific chirps via cyclic shifts
            chirp_z = np.roll(self.s_z, (ell * self.shift_z) % N)
            chirp_y = np.roll(self.s_y, (ell * self.shift_y) % N)
            chirp_e = np.roll(self.s_e, (ell * self.shift_e) % N)

            # local single-qubit blocks
            thetas_z = np.zeros(Q)
            thetas_y = np.zeros(Q)
            phis_edge = np.zeros(Q)

            for q in range(Q):
                # row selection (0-based)
                r_z = ((ell) * Q + q + self.off_z) % N
                r_y = ((ell) * Q + q + self.off_y) % N
                r_e = ((ell) * Q + q + self.off_e) % N

                # projection rows with axis chirps (column-wise ±1)
                p_z = self.B_z[r_z, :] * chirp_z
                p_y = self.B_y[r_y, :] * chirp_y
                p_e = self.B_e[r_e, :] * chirp_e

                # linear angles (frozen scales)
                theta_z = 2.0 * np.pi * self.c_z * float(np.dot(p_z, x_tilde))
                theta_y = 2.0 * np.pi * self.c_y * float(np.dot(p_y, x_tilde))
                phi_edge = 2.0 * np.pi * self.c_e * float(np.dot(p_e, x_tilde))

                thetas_z[q] = theta_z
                thetas_y[q] = theta_y
                phis_edge[q] = phi_edge

                # Apply local 2-axis block with fixed RX pre-rotation
                qml.RX(phi=np.pi / 2.0, wires=q)
                qml.RZ(phi=theta_z, wires=q)
                qml.RY(phi=theta_y, wires=q)

            # XY ring entanglers (IsingXY)
            for q in range(Q):
                nbh = (q + 1) % Q
                qml.IsingXY(phi=phi_ring, wires=[q, nbh])

            # optional skip-distance entanglers
            if self.use_skip and Q >= 4:
                skip = Q // 2
                if skip not in (0, 1):
                    for q in range(Q):
                        nbh = (q + skip) % Q
                        qml.IsingXY(phi=phi_skip, wires=[q, nbh])

            # small ZZ phases on ring edges
            if self.include_edge_zz:
                for q in range(Q):
                    nbh = (q + 1) % Q
                    qml.IsingZZ(phi=phis_edge[q], wires=[q, nbh])

    # -------------------- helpers --------------------
    @staticmethod
    def _dct_ii(N: int) -> np.ndarray:
        n = np.arange(N, dtype=float)
        k = np.arange(N, dtype=float)[:, None]
        scale = np.sqrt(2.0 / N) * np.ones((N, 1))
        scale[0, 0] = np.sqrt(1.0 / N)
        C = scale * np.cos(np.pi / N * (n + 0.5) * k)
        return C

    @staticmethod
    def _dst_ii(N: int) -> np.ndarray:
        n = np.arange(N, dtype=float)
        k = np.arange(N, dtype=float)[:, None]
        S = np.sqrt(2.0 / (N + 1.0)) * np.sin(np.pi / (N + 1.0) * (n + 1.0) * (k + 1.0))
        return S

    @staticmethod
    def _periodized_haar_basis(N: int) -> np.ndarray:
        """Construct a deterministic, orthonormal periodized-Haar-like basis via SVD.

        Build K >= N square-wave candidate rows (±1 step functions with different frequencies/phases),
        then orthonormalize deterministically using SVD to obtain an N x N orthonormal matrix.
        """
        # Build candidates: DC + square waves at multiple harmonics with two phases
        max_freq = max(1, N // 2)
        cands = []
        # DC
        cands.append(np.ones(N, dtype=float))
        # square waves (periodized step-like functions)
        idx = np.arange(N, dtype=float)
        for s in range(1, max_freq + 1):
            phase_list = [0.0, 0.5]  # 0 and pi phase shifts
            for ph in phase_list:
                # avoid duplicates when N small
                v = np.sign(np.sin(2.0 * np.pi * s * (idx / N) + 2.0 * np.pi * ph))
                # replace zeros from sign(0) with +1 deterministically
                v[v == 0.0] = 1.0
                cands.append(v)
                if len(cands) >= 2 * N:
                    break
            if len(cands) >= 2 * N:
                break
        A = np.stack(cands, axis=0)  # (K x N)
        # Center candidates to remove DC leakage
        A = A - A.mean(axis=1, keepdims=True)
        # SVD-based orthonormalization: A = U S Vh -> Vh is N x N orthonormal rows
        # If rank < N, augment with identity-like rows for completion
        U, S, Vh = np.linalg.svd(A, full_matrices=False)
        # ensure shape N x N
        if Vh.shape[0] < N:
            # fallback deterministic completion
            extra = np.eye(N, dtype=float)[: N - Vh.shape[0], :]
            Vh = np.concatenate([Vh, extra], axis=0)
            # re-orthonormalize via QR on Vh.T
            Q, _ = np.linalg.qr(Vh.T, mode="reduced")
            Vh = Q.T
        return Vh

    @staticmethod
    def _block_cycle_pattern(N: int, cycle: Sequence[int]) -> np.ndarray:
        """Deterministic alternating-sign block cycle pattern with exact balance of ±1.
        The cycle of block lengths repeats until length N is filled.
        """
        pat = np.empty(N, dtype=float)
        sign = 1.0
        i = 0
        cidx = 0
        while i < N:
            blk = int(cycle[cidx % len(cycle)])
            take = min(blk, N - i)
            pat[i : i + take] = sign
            sign = -sign
            i += take
            cidx += 1
        # balance to have exactly N/2 positives and N/2 negatives when N even
        if N % 2 == 0:
            pos = int(np.sum(pat > 0))
            target = N // 2
            if pos > target:
                # flip from the end deterministically
                idxs = np.where(pat > 0)[0][::-1]
                for k in range(pos - target):
                    pat[idxs[k]] = -1.0
            elif pos < target:
                idxs = np.where(pat < 0)[0][::-1]
                for k in range(target - pos):
                    pat[idxs[k]] = 1.0
        return pat

    @staticmethod
    def _quarter_pattern(N: int) -> np.ndarray:
        q = N // 4
        pat = np.ones(N, dtype=float)
        pat[q : 2 * q] = -1.0
        pat[2 * q : 3 * q] = 1.0
        pat[3 * q :] = -1.0
        # balance correction if N not divisible by 4
        if N % 4 != 0:
            # flip trailing entries to enforce near balance
            diff = int(np.sum(pat))
            # flip sign of last |diff| entries
            sgn = 1.0 if diff > 0 else -1.0
            for i in range(abs(diff)):
                idx = N - 1 - i
                if pat[idx] == sgn:
                    pat[idx] = -sgn
        return pat

    @staticmethod
    def _alternating_pattern(N: int) -> np.ndarray:
        pat = np.ones(N, dtype=float)
        pat[1::2] = -1.0
        return pat

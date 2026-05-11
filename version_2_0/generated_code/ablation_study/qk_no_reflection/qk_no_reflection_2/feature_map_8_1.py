import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Dict, List, Tuple


class RCycleDLFusedCZChordQFM(BaseFeatureMap):
    """R-Cycle DL-Fused CZChord QFM: Rotating D/L Mixers + Alternating Ortho Pre‑Transforms + Dual‑Chirplet Y.

    Shallow, linear-in-x feature map with rotating scale mixers, alternating orthogonal
    pre-transforms, CZ-echoed stacks with coprime chords, and dual-chirplet fusion for Y.

    Args:
        n_qubits (int): number of qubits
        n_layers (int, optional): number of layers (depth). Defaults to 6.
        stack_gain (float, optional): global gain for axis-twirled stacks. Defaults to 0.9.
        echo_gain (float, optional): global gain for echoed small-scale stacks. Defaults to 0.7.
        parity_gain (float, optional): global gain for parity microblocks. Defaults to 0.8.
        amplitude_gain (float, optional): amplitude upload gain. Defaults to 0.9.
    """

    # fixed constants (not exposed)
    _N_FEATS: int = 80
    _SCALES_DL: Tuple[int, ...] = (1, 2, 4, 8, 16)  # 16 gated to stacks only
    _SCALES_ECHO: Tuple[int, ...] = (1, 2, 4)
    _BETA_S: Dict[int, float] = {1: 1.0, 2: 0.7, 4: 0.5, 8: 0.35, 16: 0.15}
    _RHO_AA: Dict[int, float] = {8: 0.30, 16: 0.25}  # half-shift anti-alias weights
    _MIXER_PARAMS: Dict[int, Tuple[int, int, int]] = {
        1: (1, 2, 0),  # (a_s, b_s, c_s)
        2: (1, 1, 1),
        4: (2, 1, 0),
        8: (1, 2, 2),
        16: (2, 2, 1),
    }
    _CHORD_SET_Z: Tuple[int, ...] = (3, 5, 7)
    _CHORD_SET_X: Tuple[int, ...] = (5, 7, 9)
    _CHORD_SET_Y: Tuple[int, ...] = (7, 9, 11)
    _GOLDEN_FRAC: float = (np.sqrt(5.0) - 1.0) / 2.0

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 6,
        stack_gain: float = 0.9,
        echo_gain: float = 0.7,
        parity_gain: float = 0.8,
        amplitude_gain: float = 0.9,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = int(n_layers)
        self.stack_gain: float = float(stack_gain)
        self.echo_gain: float = float(echo_gain)
        self.parity_gain: float = float(parity_gain)
        self.amplitude_gain: float = float(amplitude_gain)

        # Precompute alternating orthogonal transforms
        self._SRHT_A: np.ndarray
        self._SRHT_B: np.ndarray
        self._SRHT_A, self._SRHT_B = self._build_srht_pair(self._N_FEATS)
        self._DCT2: np.ndarray = self._build_dct(self._N_FEATS, kind=2)
        self._DCT4: np.ndarray = self._build_dct(self._N_FEATS, kind=4)

        # Precompute chirplet dictionaries (only s=8 needs dual fusion, but provide 1/2/4 small sets)
        self._chirp_dict: Dict[int, np.ndarray] = self._build_chirplet_bank(self._N_FEATS)
        self._T8: int = self._chirp_dict[8].shape[0]
        # coprime parameters for tile hopping and delta
        self._tile_hop_8: int = 7 if np.gcd(7, self._T8) == 1 else 5
        self._tile_delta_8: int = 5 if np.gcd(5, self._T8) == 1 else 3

        # 2x2 mixers
        r = 1.0 / np.sqrt(2.0)
        self._R_plus: np.ndarray = np.array([[1.0, 1.0], [-1.0, 1.0]]) * r
        self._R_minus: np.ndarray = np.array([[1.0, -1.0], [1.0, 1.0]]) * r
        self._R_swap: np.ndarray = np.array([[0.0, 1.0], [1.0, 0.0]])

    # ---------------------- Transforms ----------------------
    def _hadamard(self, n: int) -> np.ndarray:
        H = np.array([[1.0]])
        k = 1
        while k < n:
            H = np.block([[H, H], [H, -H]])
            H = H / np.sqrt(2.0)
            k *= 2
        return H

    def _build_srht_pair(self, N: int) -> Tuple[np.ndarray, np.ndarray]:
        # Build two SRHT-like orthonormal matrices (80x80), re-orthonormalized via QR
        M = 128  # power-of-two >= 80
        H = self._hadamard(M)
        mats = []
        for seed in (12345, 67890):
            rng = np.random.default_rng(seed)
            D = np.diag(rng.choice([-1.0, 1.0], size=M))
            P_cols = rng.permutation(M)
            P = np.eye(M)[:, P_cols]
            row_idx = rng.choice(M, size=N, replace=False)
            R = np.eye(M)[row_idx]
            col_idx = rng.choice(M, size=N, replace=False)
            C = np.eye(M)[:, col_idx]
            M_raw = R @ D @ H @ P @ C  # shape (N,N)
            Q, _ = np.linalg.qr(M_raw)
            mats.append(Q)
        return mats[0], mats[1]

    def _build_dct(self, N: int, kind: int = 2) -> np.ndarray:
        n = np.arange(N)
        k = np.arange(N)[:, None]
        if kind == 2:
            mat = np.cos(np.pi * (n + 0.5) * k / N)
            mat[0, :] = mat[0, :] * np.sqrt(1.0 / N)
            mat[1:, :] = mat[1:, :] * np.sqrt(2.0 / N)
        elif kind == 4:
            mat = np.cos(np.pi * (n + 0.5) * (k + 0.5) / N) * np.sqrt(2.0 / N)
        else:
            raise ValueError("Unsupported DCT kind")
        # Re-orthonormalize to guard numerical drift
        Q, _ = np.linalg.qr(mat.T)
        return Q.T

    def _build_chirplet_bank(self, N: int) -> Dict[int, np.ndarray]:
        # Build chirplet-like atoms for s=1,2,4,8 as normalized row vectors
        t = np.linspace(0.0, 1.0, N, endpoint=False)
        bank: Dict[int, np.ndarray] = {}
        # Small-scale: use windowed sinusoids with few tiles
        for s in (1, 2, 4):
            T_s = max(4, 2 * s)
            atoms = []
            for m in range(T_s):
                f0 = 2.0 * s + 0.25 * m
                win = np.exp(-0.5 * ((t - (m + 0.5) / T_s) / (0.25 + 0.02 * s)) ** 2)
                sig = win * np.cos(2 * np.pi * f0 * t)
                nrm = np.linalg.norm(sig) + 1e-9
                atoms.append((sig / nrm).astype(float))
            bank[s] = np.stack(atoms, axis=0)
        # s=8: dual-chirplet tiles with mild chirp
        s = 8
        T8 = 16
        atoms = []
        for m in range(T8):
            c = (m + 0.5) / T8
            sigma = 0.12
            win = np.exp(-0.5 * ((t - c) / sigma) ** 2)
            f0 = 6.0 + 0.5 * (m % 4)
            mu = 3.0 * ((m % 2) * 2 - 1)  # chirp sign alt
            phase = 2 * np.pi * (f0 * t + 0.5 * mu * (t - c) ** 2)
            sig = win * np.cos(phase)
            nrm = np.linalg.norm(sig) + 1e-9
            atoms.append((sig / nrm).astype(float))
        bank[s] = np.stack(atoms, axis=0)
        return bank

    # ---------------------- Utility helpers ----------------------
    def _layer_scale(self, l: int) -> float:
        # mild layer attenuation
        return 1.0 / np.sqrt(l + 1.0)

    def _choose_SRHT(self, l: int) -> np.ndarray:
        return self._SRHT_A if (l % 2 == 0) else self._SRHT_B

    def _choose_DCT(self, l: int) -> np.ndarray:
        return self._DCT2 if (l % 2 == 0) else self._DCT4

    def _axis_basis_B(self, axis_offset: int, q: int, l: int) -> int:
        # 0 => H, 1 => HS
        return 0 if ((q + l + axis_offset) % 2 == 0) else 1

    def _apply_B(self, kind: int, wire: int, inverse: bool = False) -> None:
        # kind=0: H; kind=1: HS
        if not inverse:
            if kind == 0:
                qml.H(wires=wire)
            else:
                qml.H(wires=wire)
                qml.S(wires=wire)
        else:
            if kind == 0:
                qml.H(wires=wire)
            else:
                # (HS)^ = S^ H; implement S^ as S^3
                for _ in range(3):
                    qml.S(wires=wire)
                qml.H(wires=wire)

    def _chunk_pool(self, x: np.ndarray, s: int, anti_alias: bool) -> np.ndarray:
        # average-pool with stride s over circular domain
        N = x.size
        L = int(np.ceil(N / s))
        def pool_shift(shift: int) -> np.ndarray:
            xs = np.roll(x, -shift)
            pooled = []
            for i in range(L):
                start = i * s
                end = min((i + 1) * s, N)
                seg = xs[start:end]
                if seg.size < s:
                    # wrap remainder
                    wrap = xs[: (s - seg.size)]
                    seg = np.concatenate([seg, wrap], axis=0)
                pooled.append(np.mean(seg))
            return np.array(pooled, dtype=float)
        y_main = pool_shift(0)
        c_main = np.sqrt(np.mean(y_main ** 2)) + 1e-9
        y_tilde = y_main / c_main
        if anti_alias and s in self._RHO_AA:
            half = s // 2
            y_half = pool_shift(half)
            c_half = np.sqrt(np.mean(y_half ** 2)) + 1e-9
            y_half_tilde = y_half / c_half
            rho = self._RHO_AA[s]
            return y_tilde + rho * y_half_tilde
        return y_tilde

    def _ring_index(self, length: int, l: int, q: int, hop: int, offset: int) -> int:
        hop_eff = hop if np.gcd(hop, length) == 1 else (hop + 1)
        return (hop_eff * q + offset * l) % length

    def _select_mixer(self, s: int, l: int) -> np.ndarray:
        a_s, b_s, c_s = self._MIXER_PARAMS[s]
        kappa = (a_s * s + b_s * l + c_s) % 3
        if kappa == 0:
            return self._R_plus
        elif kappa == 1:
            return self._R_minus
        else:
            return self._R_swap

    def _select_mixer_Y(self, l: int) -> np.ndarray:
        # same 3-cycle schedule as others but coupled to layer only
        kappa = (2 * l + 1) % 3
        if kappa == 0:
            return self._R_plus
        elif kappa == 1:
            return self._R_minus
        else:
            return self._R_swap

    def _basis_toggles_for_echo(self, alpha: str, pre: bool) -> None:
        # toggles applied on odd wires only (index % 2 == 1)
        for q in range(self.n_qubits):
            if (q % 2) == 1:
                if alpha == 'X':
                    qml.H(wires=q)
                elif alpha == 'Y':
                    qml.H(wires=q)
                    if pre:
                        qml.S(wires=q)
                    else:
                        # S^ as S^3
                        for _ in range(3):
                            qml.S(wires=q)
                # 'Z' has no basis toggle

    def _apply_EZ(self, sigma: int) -> None:
        # build unique CZ pairs for distances 1,2,sigma on ring
        pairs = set()
        n = self.n_qubits
        dists = [1, 2, sigma % n]
        for q in range(n):
            for d in dists:
                r = (q + d) % n
                i, j = (q, r) if q < r else (r, q)
                if i != j:
                    pairs.add((i, j))
        for i, j in sorted(pairs):
            qml.CZ(wires=(i, j))

    def _apply_echo(self, alpha: str, angles: np.ndarray, sigma: int) -> None:
        # E_alpha [prod R_alpha] E_alpha
        # E_alpha
        if alpha == 'Z':
            self._apply_EZ(sigma=sigma)
        elif alpha == 'X':
            self._basis_toggles_for_echo(alpha='X', pre=True)
            self._apply_EZ(sigma=sigma)
            self._basis_toggles_for_echo(alpha='X', pre=False)
        elif alpha == 'Y':
            self._basis_toggles_for_echo(alpha='Y', pre=True)
            self._apply_EZ(sigma=sigma)
            self._basis_toggles_for_echo(alpha='Y', pre=False)
        # local rotations
        for q, ang in enumerate(angles):
            if ang == 0.0:
                continue
            if alpha == 'Z':
                qml.RZ(phi=ang, wires=q)
            elif alpha == 'X':
                qml.RX(phi=ang, wires=q)
            else:
                qml.RY(phi=ang, wires=q)
        # E_alpha again
        if alpha == 'Z':
            self._apply_EZ(sigma=sigma)
        elif alpha == 'X':
            self._basis_toggles_for_echo(alpha='X', pre=True)
            self._apply_EZ(sigma=sigma)
            self._basis_toggles_for_echo(alpha='X', pre=False)
        elif alpha == 'Y':
            self._basis_toggles_for_echo(alpha='Y', pre=True)
            self._apply_EZ(sigma=sigma)
            self._basis_toggles_for_echo(alpha='Y', pre=False)

    def _blue_noise_masks(self, l: int) -> Dict[str, np.ndarray]:
        # three-layer cycle: (Z+X), (X+Y), (Y+Z)
        n = self.n_qubits
        base = (l * 37 + 17) % 1000
        scores = np.mod((np.arange(n) * self._GOLDEN_FRAC + 0.123 * base), 1.0)
        order = np.argsort(scores)
        k1 = max(1, n // 3)
        k2 = max(1, n // 4)
        maskZ = np.zeros(n, dtype=bool)
        maskX = np.zeros(n, dtype=bool)
        maskY = np.zeros(n, dtype=bool)
        cyc = l % 3
        if cyc == 0:  # Z+X active, disjoint
            idxZ = order[:k1]
            idxX = order[k1 : k1 + k2]
            maskZ[idxZ] = True
            maskX[idxX] = True
        elif cyc == 1:  # X+Y active
            idxX = order[:k1]
            idxY = order[k1 : k1 + k2]
            maskX[idxX] = True
            maskY[idxY] = True
        else:  # Y+Z active
            idxY = order[:k1]
            idxZ = order[k1 : k1 + k2]
            maskY[idxY] = True
            maskZ[idxZ] = True
        return {'Z': maskZ, 'X': maskX, 'Y': maskY}

    # ---------------------- Main feature map ----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # safety
        x = np.asarray(x, dtype=float).reshape(-1)
        assert x.size == self._N_FEATS, "Input feature dimension must be 80."

        n = self.n_qubits
        # decays per scale
        beta = self._BETA_S

        for l in range(self.n_layers):
            alpha_l = self._layer_scale(l)

            # Alternating orthogonal pre-transforms
            SRHT = self._choose_SRHT(l)
            DCT = self._choose_DCT(l)
            x_D = SRHT @ x
            x_G = SRHT @ x
            x_amp = SRHT @ x
            x_L = DCT @ x

            # Build DL channels per scale (energy-balanced, anti-aliased for s>=8)
            yD: Dict[int, np.ndarray] = {}
            yL: Dict[int, np.ndarray] = {}
            for s in self._SCALES_DL:
                aa = (s >= 8)
                yD[s] = self._chunk_pool(x_D, s=s, anti_alias=aa)
                yL[s] = self._chunk_pool(x_L, s=s, anti_alias=aa)

            # Mixers per scale for DL -> route to Z (comp1) and X (comp2)
            # Prepare per-qubit phase accumulators
            phiZ_stack = np.zeros(n, dtype=float)
            phiX_stack = np.zeros(n, dtype=float)

            for s in self._SCALES_DL:
                R = self._select_mixer(s, l)
                # hops (coprime with length heuristically)
                lenD = yD[s].size
                lenL = yL[s].size
                hopD = 2 * s + 3
                hopL = 3 * s + 5
                for q in range(n):
                    iD = self._ring_index(lenD, l=l, q=q, hop=hopD, offset=2)
                    iL = self._ring_index(lenL, l=l, q=q, hop=hopL, offset=3)
                    u = np.array([yD[s][iD], yL[s][iL]])
                    zeta = R @ u
                    # s=16 gated only to stacks
                    w = beta[s]
                    phiZ_stack[q] += w * zeta[0]
                    phiX_stack[q] += w * zeta[1]

            # Y-stack from G channels (s in {1,2,4,8}, with s=8 dual-chirplet fusion)
            yG_small: Dict[int, np.ndarray] = {}
            for s in self._SCALES_ECHO:
                yG_small[s] = self._chunk_pool(x_G, s=s, anti_alias=False)
            # s=8 dual chirplet fusion per qubit
            atoms8 = self._chirp_dict[8]
            T8 = self._T8
            RY_mixer = self._select_mixer_Y(l)
            zetaG8_fused = np.zeros(n, dtype=float)
            base_m = (l * (n + 3)) % T8
            for q in range(n):
                m = (base_m + self._tile_hop_8 * q) % T8
                mp = (m + self._tile_delta_8) % T8
                y_m = float(atoms8[m] @ x_G)
                y_mp = float(atoms8[mp] @ x_G)
                z = RY_mixer @ np.array([y_m, y_mp])
                zetaG8_fused[q] = z[0]
            # normalize fused Y for stability
            cY = np.sqrt(np.mean(zetaG8_fused ** 2)) + 1e-9
            zetaG8_fused = zetaG8_fused / cY

            phiY_stack = np.zeros(n, dtype=float)
            for q in range(n):
                # map small-scale G channels to qubits via ring indices
                acc = 0.0
                for s in self._SCALES_ECHO:
                    v = yG_small[s]
                    idx = self._ring_index(v.size, l=l, q=q, hop=(2 * s + 1), offset=1)
                    acc += beta[s] * v[idx]
                acc += beta[8] * zetaG8_fused[q]
                phiY_stack[q] = acc

            # Axis-twirled stacks S_l: apply RZ under B in {H, HS}
            # sector-specific basis offsets to increase isotropy
            offZ, offX, offY = 0, 1, 2
            for q in range(n):
                # Z sector
                Bz = self._axis_basis_B(axis_offset=offZ, q=q, l=l)
                self._apply_B(Bz, wire=q, inverse=False)
                qml.RZ(phi=np.pi * self.stack_gain * alpha_l * phiZ_stack[q], wires=q)
                self._apply_B(Bz, wire=q, inverse=True)
                # X sector
                Bx = self._axis_basis_B(axis_offset=offX, q=q, l=l)
                self._apply_B(Bx, wire=q, inverse=False)
                qml.RZ(phi=np.pi * self.stack_gain * alpha_l * phiX_stack[q], wires=q)
                self._apply_B(Bx, wire=q, inverse=True)
                # Y sector
                By = self._axis_basis_B(axis_offset=offY, q=q, l=l)
                self._apply_B(By, wire=q, inverse=False)
                qml.RZ(phi=np.pi * self.stack_gain * alpha_l * phiY_stack[q], wires=q)
                self._apply_B(By, wire=q, inverse=True)

            # Echoed small-scale stacks M_Z, M_X, M_Y (s in {1,2,4})
            # Angles derived from D->Z, L->X, G->Y
            angZ = np.zeros(n, dtype=float)
            angX = np.zeros(n, dtype=float)
            angY = np.zeros(n, dtype=float)
            for s in self._SCALES_ECHO:
                w = beta[s]
                vD = yD[s]
                vL = yL[s]
                vG = yG_small[s]
                for q in range(n):
                    iD = self._ring_index(vD.size, l=l, q=q, hop=(2 * s + 3), offset=2)
                    iL = self._ring_index(vL.size, l=l, q=q, hop=(3 * s + 5), offset=3)
                    iG = self._ring_index(vG.size, l=l, q=q, hop=(2 * s + 1), offset=1)
                    angZ[q] += w * vD[iD]
                    angX[q] += w * vL[iL]
                    angY[q] += w * vG[iG]
            angZ = np.pi * self.echo_gain * alpha_l * angZ
            angX = np.pi * self.echo_gain * alpha_l * angX
            angY = np.pi * self.echo_gain * alpha_l * angY

            # select coprime chords per axis and layer
            def choose_sigma(chords: Tuple[int, ...]) -> int:
                sgm = chords[l % len(chords)]
                sgm = sgm % n
                if sgm == 0:
                    sgm = 1
                if np.gcd(sgm, n) != 1:
                    sgm = (sgm + 1) % n or 1
                return sgm

            sigZ = choose_sigma(self._CHORD_SET_Z)
            sigX = choose_sigma(self._CHORD_SET_X)
            sigY = choose_sigma(self._CHORD_SET_Y)

            self._apply_echo(alpha='Z', angles=angZ, sigma=sigZ)
            self._apply_echo(alpha='X', angles=angX, sigma=sigX)
            self._apply_echo(alpha='Y', angles=angY, sigma=sigY)

            # Rotating dual-parity microblocks with blue-noise masks
            masks = self._blue_noise_masks(l)

            # Parity inputs at s=8: Z/X from same R_8(l) over D8/L8; Y from fused chirplet
            R8 = self._select_mixer(8, l)
            vD8 = yD[8]
            vL8 = yL[8]
            # normalize D8/L8 for parity balance
            cD8 = np.sqrt(np.mean(vD8 ** 2)) + 1e-9
            cL8 = np.sqrt(np.mean(vL8 ** 2)) + 1e-9
            vD8n = vD8 / cD8
            vL8n = vL8 / cL8

            nuZ = np.zeros(n, dtype=float)
            nuX = np.zeros(n, dtype=float)
            nuY = zetaG8_fused.copy()
            for q in range(n):
                iD8 = self._ring_index(vD8n.size, l=l, q=q, hop=19, offset=2)
                iL8 = self._ring_index(vL8n.size, l=l, q=q, hop=17, offset=3)
                z = R8 @ np.array([vD8n[iD8], vL8n[iL8]])
                nuZ[q] = z[0]
                nuX[q] = z[1]

            # apply echoed parity on active sectors in cycle
            cyc = l % 3
            if cyc == 0:  # Z + X
                self._apply_echo(
                    alpha='Z',
                    angles=np.pi * self.parity_gain * alpha_l * (nuZ * masks['Z'].astype(float)),
                    sigma=sigZ,
                )
                self._apply_echo(
                    alpha='X',
                    angles=np.pi * self.parity_gain * alpha_l * (nuX * masks['X'].astype(float)),
                    sigma=sigX,
                )
            elif cyc == 1:  # X + Y
                self._apply_echo(
                    alpha='X',
                    angles=np.pi * self.parity_gain * alpha_l * (nuX * masks['X'].astype(float)),
                    sigma=sigX,
                )
                self._apply_echo(
                    alpha='Y',
                    angles=np.pi * self.parity_gain * alpha_l * (nuY * masks['Y'].astype(float)),
                    sigma=sigY,
                )
            else:  # Y + Z
                self._apply_echo(
                    alpha='Y',
                    angles=np.pi * self.parity_gain * alpha_l * (nuY * masks['Y'].astype(float)),
                    sigma=sigY,
                )
                self._apply_echo(
                    alpha='Z',
                    angles=np.pi * self.parity_gain * alpha_l * (nuZ * masks['Z'].astype(float)),
                    sigma=sigZ,
                )

            # Amplitude upload: local RY with L1-normalized tile weights
            tile_len = int(np.ceil(self._N_FEATS / self.n_qubits))
            hopA = 11
            for q in range(n):
                start = (q * tile_len + l * hopA) % self._N_FEATS
                idxs = [(start + j) % self._N_FEATS for j in range(tile_len)]
                w = np.hanning(tile_len + 2)[1:-1]  # smooth
                if w.size == 0:
                    w = np.ones(tile_len)
                w = w / (np.sum(np.abs(w)) + 1e-9)
                amp_val = float(np.sum(w * x_amp[idxs]))
                qml.RY(phi=np.pi * self.amplitude_gain * alpha_l * amp_val, wires=q)

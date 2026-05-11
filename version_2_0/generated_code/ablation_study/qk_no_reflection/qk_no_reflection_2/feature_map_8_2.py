import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Dict, Tuple


class OrthoSweepXFMParseQFM(BaseFeatureMap):
    """OrthoSweep XFM-PARSE QFM: Scale‑Phased Mixer Cycling + Pre‑Transform Rotation + Y‑Overlap Fusion.

    Shallow, linear-in-x feature map with scale-phased mixer cycling coherent across stacks and parity,
    alternating orthogonal pre-transforms, CZ-echoed stacks with coprime chords, and Y-overlap chirplet fusion.

    Args:
        n_qubits (int): number of qubits
        n_layers (int, optional): circuit depth. Defaults to 6.
        stack_gain (float, optional): gain for axis-twirled stacks. Defaults to 0.9.
        echo_gain (float, optional): gain for echoed small-scale stacks. Defaults to 0.7.
        parity_gain (float, optional): gain for parity microblocks. Defaults to 0.85.
        amplitude_gain (float, optional): gain for amplitude upload. Defaults to 0.9.
        beta1_mix (int, optional): mixer schedule coefficient β1 in κ_s(l)=(β1 s+β2 l) mod 3. Defaults to 1.
        beta2_mix (int, optional): mixer schedule coefficient β2 in κ_s(l)=(β1 s+β2 l) mod 3. Defaults to 2.
    """

    # fixed constants (do not expose)
    _N_FEATS: int = 80
    _SCALES_DL: Tuple[int, ...] = (1, 2, 4, 8, 16)  # 16 used for stacks only
    _SCALES_ECHO: Tuple[int, ...] = (1, 2, 4)
    _BETA_S: Dict[int, float] = {1: 1.0, 2: 0.7, 4: 0.5, 8: 0.35, 16: 0.15}
    _RHO_AA: Dict[int, float] = {8: 0.30, 16: 0.25}
    _HOPS_F: Dict[str, int] = {'D': 7, 'L': 13, 'G': 17}  # coprime hops for indexing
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
        parity_gain: float = 0.85,
        amplitude_gain: float = 0.9,
        beta1_mix: int = 1,
        beta2_mix: int = 2,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_layers: int = int(n_layers)
        self.stack_gain: float = float(stack_gain)
        self.echo_gain: float = float(echo_gain)
        self.parity_gain: float = float(parity_gain)
        self.amplitude_gain: float = float(amplitude_gain)
        self.beta1_mix: int = int(beta1_mix)
        self.beta2_mix: int = int(beta2_mix)

        # Precompute alternating orthogonal transforms
        self._SRHT_A, self._SRHT_B = self._build_srht_pair(self._N_FEATS)
        self._DCT2: np.ndarray = self._build_dct(self._N_FEATS, kind=2)
        self._DCT4: np.ndarray = self._build_dct(self._N_FEATS, kind=4)

        # Chirplet bank (s=1,2,4 small; s=8 overlap fusion)
        self._chirp_dict: Dict[int, np.ndarray] = self._build_chirplet_bank(self._N_FEATS)
        self._T8: int = self._chirp_dict[8].shape[0]
        # coprime tile hop and delta for s=8
        self._tile_hop_8: int = 7 if np.gcd(7, self._T8) == 1 else 5
        self._tile_delta_8: int = 5 if np.gcd(5, self._T8) == 1 else 3

        # 2x2 orthogonal mixers
        r = 1.0 / np.sqrt(2.0)
        self._R_plus: np.ndarray = np.array([[1.0, 1.0], [-1.0, 1.0]]) * r
        self._R_minus: np.ndarray = np.array([[1.0, -1.0], [1.0, 1.0]]) * r
        self._R_swap: np.ndarray = np.array([[0.0, 1.0], [1.0, 0.0]])

    # ---------------------- Linear transforms ----------------------
    def _hadamard(self, n: int) -> np.ndarray:
        H = np.array([[1.0]])
        k = 1
        while k < n:
            H = np.block([[H, H], [H, -H]]) / np.sqrt(2.0)
            k *= 2
        return H

    def _build_srht_pair(self, N: int) -> Tuple[np.ndarray, np.ndarray]:
        # Two SRHT-like orthonormal 80x80 matrices with fixed seeds
        M = 128
        H = self._hadamard(M)
        mats = []
        for seed in (12345, 67890):
            rng = np.random.default_rng(seed)
            D = np.diag(rng.choice([-1.0, 1.0], size=M))
            P = np.eye(M)[:, rng.permutation(M)]
            rows = rng.choice(M, size=N, replace=False)
            cols = rng.choice(M, size=N, replace=False)
            R = np.eye(M)[rows]
            C = np.eye(M)[:, cols]
            M_raw = R @ D @ H @ P @ C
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
        Q, _ = np.linalg.qr(mat.T)
        return Q.T

    def _build_chirplet_bank(self, N: int) -> Dict[int, np.ndarray]:
        t = np.linspace(0.0, 1.0, N, endpoint=False)
        bank: Dict[int, np.ndarray] = {}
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
        # s=8: overlapping, mildly chirped atoms
        s = 8
        T8 = 16
        atoms = []
        for m in range(T8):
            c = (m + 0.5) / T8
            sigma = 0.12
            win = np.exp(-0.5 * ((t - c) / sigma) ** 2)
            f0 = 6.0 + 0.5 * (m % 4)
            mu = 3.0 * ((m % 2) * 2 - 1)
            phase = 2 * np.pi * (f0 * t + 0.5 * mu * (t - c) ** 2)
            sig = win * np.cos(phase)
            nrm = np.linalg.norm(sig) + 1e-9
            atoms.append((sig / nrm).astype(float))
        bank[s] = np.stack(atoms, axis=0)
        return bank

    # ---------------------- Utilities ----------------------
    def _layer_scale(self, l: int) -> float:
        return 1.0 / np.sqrt(l + 1.0)

    def _choose_SRHT(self, l: int) -> np.ndarray:
        return self._SRHT_A if (l % 2 == 0) else self._SRHT_B

    def _choose_DCT(self, l: int) -> np.ndarray:
        return self._DCT2 if (l % 2 == 0) else self._DCT4

    def _chunk_pool(self, x: np.ndarray, s: int, anti_alias: bool) -> np.ndarray:
        # Circular average pooling with stride s; anti-aliased blend at half shift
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
                    wrap = xs[: (s - seg.size)]
                    seg = np.concatenate([seg, wrap], axis=0)
                pooled.append(np.mean(seg))
            return np.array(pooled, dtype=float)

        y0 = pool_shift(0)
        c0 = np.sqrt(np.mean(y0 ** 2)) + 1e-9
        yt = y0 / c0
        if anti_alias and s in self._RHO_AA:
            half = s // 2
            y1 = pool_shift(half)
            c1 = np.sqrt(np.mean(y1 ** 2)) + 1e-9
            y1t = y1 / c1
            return yt + self._RHO_AA[s] * y1t
        return yt

    def _mixer_by_scale(self, s: int, l: int) -> np.ndarray:
        kappa = (self.beta1_mix * s + self.beta2_mix * l) % 3
        if kappa == 0:
            return self._R_plus
        elif kappa == 1:
            return self._R_minus
        else:
            return self._R_swap

    def _axis_basis_flag(self, axis_offset: int, q: int, l: int) -> int:
        # 0 => H, 1 => HS
        return 0 if ((q + l + axis_offset) % 2 == 0) else 1

    def _apply_B(self, kind: int, wire: int, inverse: bool = False) -> None:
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
                for _ in range(3):
                    qml.S(wires=wire)
                qml.H(wires=wire)

    def _apply_EZ(self, sigma: int) -> None:
        n = self.n_qubits
        pairs = set()
        for q in range(n):
            for d in (1, 2, sigma % n):
                r = (q + d) % n
                i, j = (q, r) if q < r else (r, q)
                if i != j:
                    pairs.add((i, j))
        for i, j in sorted(pairs):
            qml.CZ(wires=(i, j))

    def _apply_echo(self, alpha: str, angles: np.ndarray, sigma: int) -> None:
        # Pre toggles + CZ graph
        if alpha == 'Z':
            self._apply_EZ(sigma=sigma)
        elif alpha == 'X':
            for q in range(self.n_qubits):
                if (q % 2) == 1:
                    qml.H(wires=q)
            self._apply_EZ(sigma=sigma)
            for q in range(self.n_qubits):
                if (q % 2) == 1:
                    qml.H(wires=q)
        elif alpha == 'Y':
            for q in range(self.n_qubits):
                if (q % 2) == 1:
                    qml.H(wires=q)
                    qml.S(wires=q)
            self._apply_EZ(sigma=sigma)
            for q in range(self.n_qubits):
                if (q % 2) == 1:
                    for _ in range(3):
                        qml.S(wires=q)
                    qml.H(wires=q)
        # local rot
        for q, ang in enumerate(angles):
            if ang == 0.0:
                continue
            if alpha == 'Z':
                qml.RZ(phi=ang, wires=q)
            elif alpha == 'X':
                qml.RX(phi=ang, wires=q)
            else:
                qml.RY(phi=ang, wires=q)
        # Post toggles + CZ graph (echo)
        if alpha == 'Z':
            self._apply_EZ(sigma=sigma)
        elif alpha == 'X':
            for q in range(self.n_qubits):
                if (q % 2) == 1:
                    qml.H(wires=q)
            self._apply_EZ(sigma=sigma)
            for q in range(self.n_qubits):
                if (q % 2) == 1:
                    qml.H(wires=q)
        elif alpha == 'Y':
            for q in range(self.n_qubits):
                if (q % 2) == 1:
                    qml.H(wires=q)
                    qml.S(wires=q)
            self._apply_EZ(sigma=sigma)
            for q in range(self.n_qubits):
                if (q % 2) == 1:
                    for _ in range(3):
                        qml.S(wires=q)
                    qml.H(wires=q)

    def _blue_noise_masks(self, l: int) -> Dict[str, np.ndarray]:
        n = self.n_qubits
        base = (l * 41 + 29) % 997
        scores = np.mod((np.arange(n) * self._GOLDEN_FRAC + 0.137 * base), 1.0)
        order = np.argsort(scores)
        k1 = max(1, n // 3)
        k2 = max(1, n // 4)
        maskZ = np.zeros(n, dtype=bool)
        maskX = np.zeros(n, dtype=bool)
        maskY = np.zeros(n, dtype=bool)
        cyc = l % 3
        if cyc == 0:  # Z+X
            maskZ[order[:k1]] = True
            maskX[order[k1 : k1 + k2]] = True
        elif cyc == 1:  # X+Y
            maskX[order[:k1]] = True
            maskY[order[k1 : k1 + k2]] = True
        else:  # Y+Z
            maskY[order[:k1]] = True
            maskZ[order[k1 : k1 + k2]] = True
        return {'Z': maskZ, 'X': maskX, 'Y': maskY}

    # ---------------------- Main feature map ----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        x = np.asarray(x, dtype=float).reshape(-1)
        assert x.size == self._N_FEATS, "Input feature dimension must be 80."

        n = self.n_qubits
        beta = self._BETA_S

        for l in range(self.n_layers):
            alpha_l = self._layer_scale(l)

            # Rotating orthogonal pre-transforms (deterministic)
            SRHT = self._choose_SRHT(l)
            DCT = self._choose_DCT(l)
            x_D = SRHT @ x
            x_G = SRHT @ x
            x_amp = SRHT @ x
            x_L = DCT @ x

            # Channels: D and L at scales with anti-aliasing for >=8
            yD: Dict[int, np.ndarray] = {}
            yL: Dict[int, np.ndarray] = {}
            for s in self._SCALES_DL:
                aa = (s >= 8)
                yD[s] = self._chunk_pool(x_D, s=s, anti_alias=aa)
                yL[s] = self._chunk_pool(x_L, s=s, anti_alias=aa)

            # Stack phases via scale-phased mixer cycling (shared with parity at s=8)
            phiZ_stack = np.zeros(n, dtype=float)
            phiX_stack = np.zeros(n, dtype=float)

            for s in self._SCALES_DL:
                R = self._mixer_by_scale(s, l)
                lenD = yD[s].size
                lenL = yL[s].size
                for q in range(n):
                    # r^{(f)}_{l,q} = (q + h_f l) mod d
                    iD = (q + self._HOPS_F['D'] * l) % lenD
                    iL = (q + self._HOPS_F['L'] * l) % lenL
                    u = np.array([yD[s][iD], yL[s][iL]])
                    z = R @ u
                    phiZ_stack[q] += beta[s] * z[0]
                    phiX_stack[q] += beta[s] * z[1]

            # Y-stack: G channels at s=1,2,4 pooled + s=8 overlap fusion with R_Y(l)=R_8(l)
            yG_small: Dict[int, np.ndarray] = {}
            for s in self._SCALES_ECHO:
                yG_small[s] = self._chunk_pool(x_G, s=s, anti_alias=False)

            atoms8 = self._chirp_dict[8]
            T8 = self._T8
            R8 = self._mixer_by_scale(8, l)
            zetaG8_fused = np.zeros(n, dtype=float)
            base_m = (l * (n + 5)) % T8
            for q in range(n):
                m = (base_m + self._tile_hop_8 * q) % T8
                mp = (m + self._tile_delta_8) % T8
                y_m = float(atoms8[m] @ x_G)
                y_mp = float(atoms8[mp] @ x_G)
                z = R8 @ np.array([y_m, y_mp])
                zetaG8_fused[q] = z[0]
            cY = np.sqrt(np.mean(zetaG8_fused ** 2)) + 1e-9
            zetaG8_fused = zetaG8_fused / cY

            phiY_stack = np.zeros(n, dtype=float)
            for q in range(n):
                acc = 0.0
                for s in self._SCALES_ECHO:
                    v = yG_small[s]
                    idx = (q + self._HOPS_F['G'] * l) % v.size
                    acc += beta[s] * v[idx]
                acc += beta[8] * zetaG8_fused[q]
                phiY_stack[q] = acc

            # Axis-twirled stacks with B in {H, HS}
            offZ, offX, offY = 0, 1, 2
            for q in range(n):
                Bz = self._axis_basis_flag(axis_offset=offZ, q=q, l=l)
                self._apply_B(kind=Bz, wire=q, inverse=False)
                qml.RZ(phi=np.pi * self.stack_gain * alpha_l * phiZ_stack[q], wires=q)
                self._apply_B(kind=Bz, wire=q, inverse=True)

                Bx = self._axis_basis_flag(axis_offset=offX, q=q, l=l)
                self._apply_B(kind=Bx, wire=q, inverse=False)
                qml.RZ(phi=np.pi * self.stack_gain * alpha_l * phiX_stack[q], wires=q)
                self._apply_B(kind=Bx, wire=q, inverse=True)

                By = self._axis_basis_flag(axis_offset=offY, q=q, l=l)
                self._apply_B(kind=By, wire=q, inverse=False)
                qml.RZ(phi=np.pi * self.stack_gain * alpha_l * phiY_stack[q], wires=q)
                self._apply_B(kind=By, wire=q, inverse=True)

            # Echoed small-scale stacks (s in {1,2,4}): angles from D->Z, L->X, G->Y
            angZ = np.zeros(n, dtype=float)
            angX = np.zeros(n, dtype=float)
            angY = np.zeros(n, dtype=float)
            for s in self._SCALES_ECHO:
                w = beta[s]
                vD = yD[s]
                vL = yL[s]
                vG = yG_small[s]
                for q in range(n):
                    iD = (q + self._HOPS_F['D'] * l) % vD.size
                    iL = (q + self._HOPS_F['L'] * l) % vL.size
                    iG = (q + self._HOPS_F['G'] * l) % vG.size
                    angZ[q] += w * vD[iD]
                    angX[q] += w * vL[iL]
                    angY[q] += w * vG[iG]
            angZ = np.pi * self.echo_gain * alpha_l * angZ
            angX = np.pi * self.echo_gain * alpha_l * angX
            angY = np.pi * self.echo_gain * alpha_l * angY

            # coprime chords per axis
            def choose_sigma(chords: Tuple[int, ...]) -> int:
                sgm = chords[l % len(chords)] % n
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

            # Rotating dual-parity microblocks (two sectors per layer) on blue-noise masks
            masks = self._blue_noise_masks(l)

            # Parity sources at s=8: shared R_8(l) for Z/X; Y uses fused zetaG8
            vD8 = yD[8]
            vL8 = yL[8]
            cD8 = np.sqrt(np.mean(vD8 ** 2)) + 1e-9
            cL8 = np.sqrt(np.mean(vL8 ** 2)) + 1e-9
            vD8n = vD8 / cD8
            vL8n = vL8 / cL8

            nuZ = np.zeros(n, dtype=float)
            nuX = np.zeros(n, dtype=float)
            nuY = zetaG8_fused.copy()
            for q in range(n):
                iD8 = (q + self._HOPS_F['D'] * l) % vD8n.size
                iL8 = (q + self._HOPS_F['L'] * l) % vL8n.size
                z = R8 @ np.array([vD8n[iD8], vL8n[iL8]])
                nuZ[q] = z[0]
                nuX[q] = z[1]

            cyc = l % 3
            if cyc == 0:  # Z + X active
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
            elif cyc == 1:  # X + Y active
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
            else:  # Y + Z active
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

            # Amplitude upload: L1-balanced local RY
            tile_len = int(np.ceil(self._N_FEATS / self.n_qubits))
            for q in range(n):
                start = (q * tile_len + 11 * l) % self._N_FEATS
                idxs = [(start + j) % self._N_FEATS for j in range(tile_len)]
                w = np.hanning(tile_len + 2)[1:-1]
                if w.size == 0:
                    w = np.ones(tile_len)
                w = w / (np.sum(np.abs(w)) + 1e-9)
                amp_val = float(np.sum(w * x_amp[idxs]))
                qml.RY(phi=np.pi * self.amplitude_gain * alpha_l * amp_val, wires=q)

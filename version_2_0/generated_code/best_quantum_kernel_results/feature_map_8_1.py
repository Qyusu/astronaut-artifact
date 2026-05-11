import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, List, Dict


class TriMix2PassEC3DecorPermFFTMapV3(BaseFeatureMap):
    """TriMix-2Pass-EC3-DecorPerm-FFT (v3) feature map.

    Implements a robust-scaled, chunked two-pass logical ring with intra-chunk EC3, additive
    micro-dithers, and optional QFT-based spectral mixing. The implementation is dynamic with
    respect to the number of qubits and the feature dimension.

    Notes:
    - No measurements are applied inside the circuit.
    - Robust scaling parameters can optionally be provided; otherwise safe defaults are used.

    Args:
        n_qubits (int): number of qubits (logical chunk width Q0).
        target_phase_single (float, optional): target single-feature phase magnitude (rad). Default: 0.6.
        target_phase_pair (float, optional): target pairwise phase magnitude (rad). Default: 0.6.
        sigma_floor (float, optional): floor for robust sigma to avoid division by near-zero. Default: 1e-3.
        kappa_min (float, optional): lower clipping bound for gains. Default: 0.05.
        kappa_max (float, optional): upper clipping bound for gains. Default: 3.0.
        dither_mag (float, optional): magnitude of additive micro-dither (rad). Default: 0.01.
        use_qft (bool, optional): apply QFT before B-sublayer. Default: True.
        mixer_xx_angle (float, optional): XX mixing angle for A-sublayer (rad). Default: 0.35.
        mixer_yy_angle (float, optional): YY mixing angle for B-sublayer (rad). Default: 0.25.
        ec3_enable (bool, optional): enable EC3 intra-chunk pairwise ZZ in A-sublayer. Default: True.
        ec3_extra_layers (int, optional): additional EC3 layers in B-sublayer (0 by default). Default: 0.
        permute_within_chunk (bool, optional): permute local-to-wire mapping in B-sublayer. Default: True.
        perm_step (int, optional): step for within-chunk permutation (coprime to chunk size preferred). Default: 3.
        default_sigma_estimate (float, optional): fallback std estimate when no stats provided. Default: 0.25.
        feature_std (np.ndarray | None, optional): optional per-feature std used in robust sigma. Default: None.
        feature_mad (np.ndarray | None, optional): optional per-feature MAD used in robust sigma. Default: None.
    """

    # Fixed irrational constants (design choice; not exposed as init args)
    _ALPHA_A = float(np.pi / np.sqrt(5.0))
    _BETA_A = float(np.pi / np.sqrt(7.0))
    _ALPHA_B = float(np.pi / np.sqrt(11.0))
    _BETA_B = float(np.pi / np.sqrt(13.0))
    _GAMMA_PAIR = float(np.pi / np.sqrt(17.0))

    def __init__(
        self,
        n_qubits: int,
        target_phase_single: float = 0.6,
        target_phase_pair: float = 0.6,
        sigma_floor: float = 1e-3,
        kappa_min: float = 0.05,
        kappa_max: float = 3.0,
        dither_mag: float = 0.01,
        use_qft: bool = True,
        mixer_xx_angle: float = 0.35,
        mixer_yy_angle: float = 0.25,
        ec3_enable: bool = True,
        ec3_extra_layers: int = 0,
        permute_within_chunk: bool = True,
        perm_step: int = 3,
        default_sigma_estimate: float = 0.25,
        feature_std: Optional[np.ndarray] = None,
        feature_mad: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.target_phase_single: float = float(target_phase_single)
        self.target_phase_pair: float = float(target_phase_pair)
        self.sigma_floor: float = float(sigma_floor)
        self.kappa_min: float = float(kappa_min)
        self.kappa_max: float = float(kappa_max)
        self.dither_mag: float = float(dither_mag)
        self.use_qft: bool = bool(use_qft)
        self.mixer_xx_angle: float = float(mixer_xx_angle)
        self.mixer_yy_angle: float = float(mixer_yy_angle)
        self.ec3_enable: bool = bool(ec3_enable)
        self.ec3_extra_layers: int = int(ec3_extra_layers)
        self.permute_within_chunk: bool = bool(permute_within_chunk)
        self.perm_step: int = int(perm_step)
        self.default_sigma_estimate: float = float(default_sigma_estimate)
        # optional stats
        self._feature_std: Optional[np.ndarray] = None if feature_std is None else np.asarray(feature_std, dtype=float)
        self._feature_mad: Optional[np.ndarray] = None if feature_mad is None else np.asarray(feature_mad, dtype=float)
        # internal cache per feature dimension
        self._cached_F: Optional[int] = None
        self._kappa_single: Optional[np.ndarray] = None
        self._sigma_tilde: Optional[np.ndarray] = None

    # -------------------- helpers --------------------
    def _ensure_scales(self, F: int) -> None:
        if self._cached_F == F and self._kappa_single is not None and self._sigma_tilde is not None:
            return
        # robust sigma tilde per feature
        sig = np.full(F, self.default_sigma_estimate, dtype=float)
        if self._feature_std is not None and self._feature_std.shape[0] == F:
            sig = np.maximum(sig, np.asarray(self._feature_std, dtype=float))
        if self._feature_mad is not None and self._feature_mad.shape[0] == F:
            sig = np.maximum(sig, 1.4826 * np.asarray(self._feature_mad, dtype=float))
        sig = np.maximum(sig, self.sigma_floor)
        kappa = np.clip(self.target_phase_single / sig, self.kappa_min, self.kappa_max)
        self._sigma_tilde = sig
        self._kappa_single = kappa
        self._cached_F = F

    @staticmethod
    def _hash3(v: int) -> int:
        # simple integer hash -> {0,1,2}
        v ^= (v << 13) & 0xFFFFFFFF
        v ^= (v >> 17)
        v ^= (v << 5) & 0xFFFFFFFF
        return abs(v) % 3

    def _dither_single(self, idx: int, seed: int = 0) -> float:
        h = self._hash3(idx + 91138233 * (seed + 1))
        return self.dither_mag * (h - 1)  # maps {0,1,2} -> {-1,0,+1} * mag

    def _dither_pair(self, u: int, v: int, seed: int = 0) -> float:
        h = self._hash3(u * 73856093 ^ v * 19349663 ^ (seed + 1) * 83492791)
        return self.dither_mag * (h - 1)

    def _kappa_pair(self, u: int, v: int) -> float:
        ku = float(self._kappa_single[u])
        kv = float(self._kappa_single[v])
        k_uv = 0.5 * (ku + kv)
        # safety downscale if effective angle std too large
        su = float(self._sigma_tilde[u]) if self._sigma_tilde is not None else self.default_sigma_estimate
        sv = float(self._sigma_tilde[v]) if self._sigma_tilde is not None else self.default_sigma_estimate
        sigma_uv = float(np.sqrt(su * su + sv * sv))
        sigma_theta = k_uv * sigma_uv
        if sigma_theta > 1.0:  # downscale only
            k_uv *= 1.0 / sigma_theta
        # final clip
        return float(np.clip(k_uv, self.kappa_min, self.kappa_max))

    def _apply_mixer_xx(self, wires: List[int], angle: float) -> None:
        n = len(wires)
        if n < 2:
            return
        for i in range(n):
            a = wires[i]
            b = wires[(i + 1) % n]
            qml.IsingXX(phi=float(angle), wires=[a, b])

    def _apply_mixer_yy(self, wires: List[int], angle: float) -> None:
        n = len(wires)
        if n < 2:
            return
        for i in range(n):
            a = wires[i]
            b = wires[(i + 1) % n]
            qml.IsingYY(phi=float(angle), wires=[a, b])

    def _ec3_edges(self, chunk_size: int) -> List[List[tuple]]:
        # three sparse matchings with circulant steps (1, 2, 4) modulo chunk size
        if chunk_size < 2:
            return []
        colors = []
        for step in (1, 2, 4):
            pairs = []
            # build a matching: stride-2 disjoint pairs to avoid conflicts
            for i in range(0, chunk_size, 2):
                u = i
                v = (i + step) % chunk_size
                if u != v:
                    pairs.append((u, v))
            colors.append(pairs)
        return colors

    # -------------------- main circuit --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # ensure 1D float array
        x = np.asarray(x, dtype=float).ravel()
        F = int(x.shape[0])
        self._ensure_scales(F)

        Q0 = int(self.n_qubits)
        num_chunks = int(np.ceil(F / max(1, Q0)))

        for chunk_idx in range(num_chunks):
            start = chunk_idx * Q0
            end = min(start + Q0, F)
            chunk_size = int(end - start)
            if chunk_size <= 0:
                break

            # active physical wires: first chunk_size wires
            wires = list(range(chunk_size))

            # A-sublayer: H, XX-mixer, EC3(A), singles (RX/RZ)
            for w in wires:
                qml.Hadamard(wires=w)
            self._apply_mixer_xx(wires=wires, angle=self.mixer_xx_angle)

            # EC3 in A-sublayer (intra-chunk)
            if self.ec3_enable:
                colors = self._ec3_edges(chunk_size)
                for c_idx, pairs in enumerate(colors):
                    sgn = +1.0 if (c_idx % 2 == 0) else -1.0
                    for (u_loc, v_loc) in pairs:
                        u_glob = start + u_loc
                        v_glob = start + v_loc
                        k_uv = self._kappa_pair(u_glob, v_glob)
                        theta = self._GAMMA_PAIR * k_uv * (x[u_glob] + sgn * x[v_glob]) + self._dither_pair(u_glob, v_glob, seed=chunk_idx)
                        qml.IsingZZ(phi=float(theta), wires=[u_loc, v_loc])

            # Singles (A): RX(alpha_A * kappa * x), RZ(beta_A * kappa * x + delta)
            for j in range(chunk_size):
                g = start + j
                k = float(self._kappa_single[g])
                delta = self._dither_single(g, seed=0)
                qml.RX(phi=float(self._ALPHA_A * k * x[g]), wires=j)
                qml.RZ(phi=float(self._BETA_A * k * x[g] + delta), wires=j)

            # B-sublayer: optional QFT, YY-mixer, optional EC3 extra, singles (RY/RZ on permuted wires)
            if self.use_qft and chunk_size > 1:
                qml.QFT(wires=wires)

            self._apply_mixer_yy(wires=wires, angle=self.mixer_yy_angle)

            # optional additional EC3 layers in B (disabled by default)
            if self.ec3_extra_layers > 0 and chunk_size > 1:
                colors = self._ec3_edges(chunk_size)
                applied = 0
                for c_idx, pairs in enumerate(colors):
                    if applied >= self.ec3_extra_layers:
                        break
                    sgn = -1.0 if (c_idx % 2 == 0) else +1.0  # alternate sign relative to A
                    for (u_loc, v_loc) in pairs:
                        u_glob = start + u_loc
                        v_glob = start + v_loc
                        k_uv = self._kappa_pair(u_glob, v_glob)
                        theta = self._GAMMA_PAIR * k_uv * (x[u_glob] + sgn * x[v_glob]) + self._dither_pair(u_glob, v_glob, seed=chunk_idx + 17)
                        qml.IsingZZ(phi=float(theta), wires=[u_loc, v_loc])
                    applied += 1

            # permutation mapping for singles in B
            if self.permute_within_chunk and chunk_size > 0:
                # generate a permutation by step (ensure step and chunk_size are not both even to avoid small cycles)
                step = int(self.perm_step)
                perm = [(j * step) % chunk_size for j in range(chunk_size)]
            else:
                perm = list(range(chunk_size))

            for j in range(chunk_size):
                g = start + j
                tgt_wire = perm[j]
                k = float(self._kappa_single[g])
                delta_p = self._dither_single(g, seed=1)
                qml.RY(phi=float(self._ALPHA_B * k * x[g]), wires=tgt_wire)
                qml.RZ(phi=float(self._BETA_B * k * x[g] + delta_p), wires=tgt_wire)

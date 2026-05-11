import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, List


class TriMix2PassEC4SplitMap(BaseFeatureMap):
    """TriMix-2Pass-EC4-Split feature map (validated, W-aware).

    - Two-pass per chunk of features mapped onto the available qubits.
    - A-pass applies EC4-split entanglers (ZZ, ZX, XZ, ZY) on a ring partitioned into 4 disjoint
      color classes, plus RX/RZ uploads.
    - B-pass optionally applies a light subset of EC4 and RY/RZ uploads with a within-chunk
      permutation to improve frequency diversity.
    - Robust scaling for single and pairwise phases with floor and clipping; deterministic
      additive micro-dithers break exact harmonic coincidences.

    Args:
        n_qubits (int): number of qubits (logical chunk width Q0).
        target_phase_single (float, optional): target single-feature phase magnitude (rad). Default: 0.6.
        target_phase_pair (float, optional): target pairwise phase magnitude (rad). Default: 0.6.
        sigma_floor (float, optional): min robust sigma to avoid division by near-zero. Default: 1e-3.
        kappa_min (float, optional): lower clipping bound for phase gains. Default: 0.05.
        kappa_max (float, optional): upper clipping bound for phase gains. Default: 3.0.
        dither_mag (float, optional): additive micro-dither magnitude (rad). Default: 0.01.
        mixer_xx_angle (float, optional): A-pass XX ring mixer angle (rad). Default: 0.3.
        mixer_yy_angle (float, optional): B-pass YY ring mixer angle (rad). Default: 0.25.
        use_ec4_in_B_fraction (float, optional): fraction (0..1) of B-pass edges to entangle with EC4. Default: 0.25.
        permute_within_chunk (bool, optional): apply within-chunk permutation in B-pass. Default: True.
        perm_step (int, optional): step for within-chunk permutation (coprime to chunk size preferred). Default: 3.
        default_sigma_estimate (float, optional): fallback std estimate when stats are not provided. Default: 0.25.
        feature_std (np.ndarray | None, optional): optional per-feature std for robust scaling. Default: None.
        feature_mad (np.ndarray | None, optional): optional per-feature MAD for robust scaling. Default: None.
    """

    # Irrational constants for axis mixes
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
        mixer_xx_angle: float = 0.3,
        mixer_yy_angle: float = 0.25,
        use_ec4_in_B_fraction: float = 0.25,
        permute_within_chunk: bool = True,
        perm_step: int = 3,
        default_sigma_estimate: float = 0.25,
        feature_std: Optional[np.ndarray] = None,
        feature_mad: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.target_phase_single: float = float(target_phase_single)
        self.target_phase_pair: float = float(target_phase_pair)
        self.sigma_floor: float = float(sigma_floor)
        self.kappa_min: float = float(kappa_min)
        self.kappa_max: float = float(kappa_max)
        self.dither_mag: float = float(dither_mag)
        self.mixer_xx_angle: float = float(mixer_xx_angle)
        self.mixer_yy_angle: float = float(mixer_yy_angle)
        self.use_ec4_in_B_fraction: float = float(np.clip(use_ec4_in_B_fraction, 0.0, 1.0))
        self.permute_within_chunk: bool = bool(permute_within_chunk)
        self.perm_step: int = int(perm_step)
        self.default_sigma_estimate: float = float(default_sigma_estimate)
        # optional stats
        self._feature_std: Optional[np.ndarray] = None if feature_std is None else np.asarray(feature_std, dtype=float)
        self._feature_mad: Optional[np.ndarray] = None if feature_mad is None else np.asarray(feature_mad, dtype=float)
        # caches per feature dimension
        self._cached_F: Optional[int] = None
        self._sigma_tilde: Optional[np.ndarray] = None
        self._kappa_single: Optional[np.ndarray] = None

    # -------- utilities --------
    @staticmethod
    def _hash3(v: int) -> int:
        v ^= (v << 13) & 0xFFFFFFFF
        v ^= (v >> 17)
        v ^= (v << 5) & 0xFFFFFFFF
        return abs(v) % 3

    def _dither_single(self, idx: int, seed: int) -> float:
        h = self._hash3(idx * 91138233 ^ (seed + 1) * 83492791)
        return self.dither_mag * (h - 1)

    def _dither_pair(self, u: int, v: int, seed: int) -> float:
        h = self._hash3(u * 73856093 ^ v * 19349663 ^ (seed + 1) * 2971215073)
        return self.dither_mag * (h - 1)

    def _ensure_scales(self, F: int) -> None:
        if self._cached_F == F and self._sigma_tilde is not None and self._kappa_single is not None:
            return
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

    def _kappa_pair(self, u: int, v: int) -> float:
        # initial average of singles
        ku = float(self._kappa_single[u])
        kv = float(self._kappa_single[v])
        k_uv = 0.5 * (ku + kv)
        # safety band adjustment using sigma estimate of sum/diff (sqrt(su^2+sv^2))
        su = float(self._sigma_tilde[u])
        sv = float(self._sigma_tilde[v])
        sigma_uv = float(np.sqrt(su * su + sv * sv))
        if sigma_uv <= 0.0:
            sigma_uv = self.default_sigma_estimate
        sigma_theta = k_uv * sigma_uv
        # bring into [0.2, 1.0] rad if necessary
        if sigma_theta < 0.2 and sigma_theta > 0.0:
            k_uv *= 0.2 / sigma_theta
        elif sigma_theta > 1.0:
            k_uv *= 1.0 / sigma_theta
        return float(np.clip(k_uv, self.kappa_min, self.kappa_max))

    # EC4 primitives via ZZ conjugations
    @staticmethod
    def _apply_ZZ(u: int, v: int, theta: float) -> None:
        qml.IsingZZ(phi=float(theta), wires=[u, v])

    @staticmethod
    def _apply_ZX(u: int, v: int, theta: float) -> None:
        qml.Hadamard(wires=v)
        qml.IsingZZ(phi=float(theta), wires=[u, v])
        qml.Hadamard(wires=v)

    @staticmethod
    def _apply_XZ(u: int, v: int, theta: float) -> None:
        qml.Hadamard(wires=u)
        qml.IsingZZ(phi=float(theta), wires=[u, v])
        qml.Hadamard(wires=u)

    @staticmethod
    def _apply_ZY(u: int, v: int, theta: float) -> None:
        qml.RX(phi=float(np.pi / 2.0), wires=v)
        qml.IsingZZ(phi=float(theta), wires=[u, v])
        qml.RX(phi=float(-np.pi / 2.0), wires=v)

    @staticmethod
    def _ring_edges(chunk_size: int) -> List[tuple]:
        return [(i, (i + 1) % chunk_size) for i in range(chunk_size)]

    def _apply_ring_mixer_xx(self, wires: List[int], angle: float) -> None:
        n = len(wires)
        if n < 2:
            return
        for i in range(n):
            a = wires[i]
            b = wires[(i + 1) % n]
            qml.IsingXX(phi=float(angle), wires=[a, b])

    def _apply_ring_mixer_yy(self, wires: List[int], angle: float) -> None:
        n = len(wires)
        if n < 2:
            return
        for i in range(n):
            a = wires[i]
            b = wires[(i + 1) % n]
            qml.IsingYY(phi=float(angle), wires=[a, b])

    # -------- main circuit --------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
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

            # active local wires for this chunk: [0..chunk_size-1]
            wires = list(range(chunk_size))

            # ---------------- A-pass ----------------
            for w in wires:
                qml.Hadamard(wires=w)
            self._apply_ring_mixer_xx(wires=wires, angle=self.mixer_xx_angle)

            if chunk_size > 1:
                edges = self._ring_edges(chunk_size)
                # EC4-split: partition ring edges into 4 matchings by edge index mod 4
                for i, (u_loc, v_loc) in enumerate(edges):
                    u_glob = start + u_loc
                    v_glob = start + v_loc
                    # signs: even classes use SUM (+,+), odd classes use DIFF (+,-)
                    cls = i % 4
                    is_sum = (cls % 2 == 0)
                    s_u = +1.0
                    s_v = +1.0 if is_sum else -1.0
                    k_uv = self._kappa_pair(u_glob, v_glob)
                    theta = self._GAMMA_PAIR * k_uv * (s_u * x[u_glob] + s_v * x[v_glob]) + self._dither_pair(u_glob, v_glob, seed=chunk_idx)
                    if cls == 0:
                        self._apply_ZZ(u=u_loc, v=v_loc, theta=theta)
                    elif cls == 1:
                        self._apply_ZX(u=u_loc, v=v_loc, theta=theta)
                    elif cls == 2:
                        self._apply_XZ(u=u_loc, v=v_loc, theta=theta)
                    else:  # cls == 3
                        self._apply_ZY(u=u_loc, v=v_loc, theta=theta)

            # Single-qubit uploads (A): RX then RZ with additive dither
            for j in range(chunk_size):
                g = start + j
                k = float(self._kappa_single[g])
                dlt = self._dither_single(g, seed=0)
                qml.RX(phi=float(self._ALPHA_A * k * x[g]), wires=j)
                qml.RZ(phi=float(self._BETA_A * k * x[g] + dlt), wires=j)

            # ---------------- B-pass ----------------
            self._apply_ring_mixer_yy(wires=wires, angle=self.mixer_yy_angle)

            # Optional light EC4 subset in B (first fraction of edges by deterministic rule)
            if chunk_size > 1 and self.use_ec4_in_B_fraction > 0.0:
                edges = self._ring_edges(chunk_size)
                m = max(1, int(np.floor(self.use_ec4_in_B_fraction * len(edges))))
                for i, (u_loc, v_loc) in enumerate(edges[:m]):
                    u_glob = start + u_loc
                    v_glob = start + v_loc
                    cls = (i + 1) % 4  # rotate classes in B to avoid duplicating A
                    is_sum = (cls % 2 == 1)  # invert sum/diff parity vs A for diversity
                    s_u = +1.0
                    s_v = +1.0 if is_sum else -1.0
                    k_uv = self._kappa_pair(u_glob, v_glob)
                    theta = self._GAMMA_PAIR * k_uv * (s_u * x[u_glob] + s_v * x[v_glob]) + self._dither_pair(u_glob, v_glob, seed=chunk_idx + 17)
                    if cls == 0:
                        self._apply_ZZ(u=u_loc, v=v_loc, theta=theta)
                    elif cls == 1:
                        self._apply_ZX(u=u_loc, v=v_loc, theta=theta)
                    elif cls == 2:
                        self._apply_XZ(u=u_loc, v=v_loc, theta=theta)
                    else:
                        self._apply_ZY(u=u_loc, v=v_loc, theta=theta)

            # Within-chunk permutation for B singles
            if self.permute_within_chunk and chunk_size > 0:
                step = int(self.perm_step)
                perm = [(j * step) % chunk_size for j in range(chunk_size)]
            else:
                perm = list(range(chunk_size))

            # Single-qubit uploads (B): RY then RZ with additive dither on permuted wires
            for j in range(chunk_size):
                g = start + j
                tgt = perm[j]
                k = float(self._kappa_single[g])
                dlt = self._dither_single(g, seed=1)
                qml.RY(phi=float(self._ALPHA_B * k * x[g]), wires=tgt)
                qml.RZ(phi=float(self._BETA_B * k * x[g] + dlt), wires=tgt)

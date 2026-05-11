import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import List, Tuple, Dict
import pennylane as qml


class TriAXYOBP_X3M_FeatureMap(BaseFeatureMap):
    """TriAXY-OBP X3M — Phase-Safe & Low-Coherence feature map (Refined).

    This implementation follows the design goals in the Idea: diagonal, phase-based encoders (RZ/ZZ/ZZZ),
    deterministic low-coherence row banks via Sylvester-Hadamard rows, hashed amplifier assignments,
    global phase safety via a deterministic rescale, and conservative per-row tempering.

    The circuit is independent of the number of qubits and scales dynamically with n_qubits.

    Args:
        n_qubits (int): number of qubits
        n_layers (int, optional): circuit depth (repetitions). Defaults to 12.
        triad_density (float, optional): fraction of triads per layer relative to n_qubits. Defaults to 0.5.
        seed (int, optional): deterministic seed controlling hashes/row selection. Defaults to 42.
        phi_thresh (float, optional): phase safety threshold for worst-case clipping. Defaults to math.pi/2.
        s_phi (float, optional): base scale for single-qubit RZ encoders. Defaults to 1.2.
        s_gamma (float, optional): base scale for ZZ encoders. Defaults to 0.9.
        s_triad (float, optional): base scale for ZZZ encoders. Defaults to 0.6.
        mixer_angle (float, optional): fixed mixer angle per layer. Defaults to 0.15.

    Notes:
        - Input x must be shape (80,) with entries in [0,1].
        - No measurements are applied here (feature map state preparation only).
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 12,
        triad_density: float = 0.5,
        seed: int = 42,
        phi_thresh: float = math.pi / 2,
        s_phi: float = 1.2,
        s_gamma: float = 0.9,
        s_triad: float = 0.6,
        mixer_angle: float = 0.15,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_layers: int = int(n_layers)
        self.triad_density: float = float(triad_density)
        self.seed: int = int(seed)
        self.phi_thresh: float = float(phi_thresh)
        self.s_phi: float = float(s_phi)
        self.s_gamma: float = float(s_gamma)
        self.s_triad: float = float(s_triad)
        self.mixer_angle: float = float(mixer_angle)

        # deterministic stride and rho cycle selections
        self._stride_s: int = self._select_stride(self.seed)
        self._rho_seq: List[int] = self._make_rho_sequence(self.n_layers, self.n_qubits, self.seed)

        # build Sylvester-Hadamard rows, order >= 80
        self._feat_dim: int = 80
        self._had_order: int = 1
        while self._had_order < self._feat_dim:
            self._had_order *= 2
        # smallest power of two >= 80 is 128
        self._H: np.ndarray = self._build_hadamard(self._had_order)
        # normalize columns for linear forms (each row scaled so L2 over first 80 entries is 1)
        self._norm = math.sqrt(self._feat_dim)

        # banks and hashed amplifier sets
        self._singles_set: List[float] = [1.0, 1.1, 1.2]
        self._pairs_set: List[float] = [1.0, 1.05, 1.1, 1.2, 1.5]
        self._triad_set: List[float] = [1.0, 1.15, 1.35]

        # Precompute banks: row coefficients for RZ, pairs, and triads
        (
            self._A_rows,  # shape (L, n, 80)
            self._amp_row_orig,  # shape (L, n)
            self._pairs_per_layer,  # List[List[Tuple[int,int]]]
            self._B_pairs,  # List[np.ndarray] each (num_pairs_l, 80)
            self._amp_pairs,  # List[np.ndarray] each (num_pairs_l,)
            self._triads_per_layer,  # List[List[Tuple[int,int,int]]]
            self._C_triads,  # List[np.ndarray] each (num_triads_l, 80)
            self._amp_triads,  # List[np.ndarray] each (num_triads_l,)
        ) = self._precompute_banks_and_connectivity()

        # Phase-safety scaling (global alpha) computed from worst-case bound
        self._apply_global_phase_rescale()

        # Per-row conservative tempering for RZ channels only
        self._amp_row: np.ndarray = self._temper_row_amplitudes()

    # -------------------- helpers (deterministic) --------------------
    def _select_stride(self, seed: int) -> int:
        # choose coprime stride with 80 from a small prime set
        P_s = [3, 7, 11, 17, 23, 31]
        return P_s[seed % len(P_s)]

    def _make_rho_sequence(self, L: int, n: int, seed: int) -> List[int]:
        base = [1, 3, 7]
        # rotate base by seed to add determinism
        shift = seed % len(base)
        rotated = base[shift:] + base[:shift]
        seq: List[int] = []
        ptr = 0
        while len(seq) < L:
            rho = rotated[ptr % len(rotated)]
            # ensure gcd(rho,n)==1; if not, try next
            tried = 0
            while math.gcd(rho, n) != 1 and tried < len(rotated):
                ptr += 1
                rho = rotated[ptr % len(rotated)]
                tried += 1
            seq.append(rho)
            ptr += 1
        return seq

    def _build_hadamard(self, order: int) -> np.ndarray:
        # Sylvester construction (order is power of 2)
        H = np.array([[1, 1], [1, -1]], dtype=np.int8)
        if order == 1:
            return np.array([[1]], dtype=np.int8)
        cur = 2
        while cur < order:
            H = np.block([[H, H], [H, -H]])
            cur *= 2
        return H

    def _hash(self, *vals: int) -> int:
        # simple mixed linear hash modulo a prime
        acc = 0
        for v in vals:
            acc = (acc * 1315423911 + int(v) + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        # compress to a positive int
        return int((acc >> 1) % 997)

    def _had_row_vec(self, idx: int) -> np.ndarray:
        # return normalized row of length 80
        idx_mod = idx % self._had_order
        row = self._H[idx_mod, : self._feat_dim].astype(float)
        # Normalize L2 over first 80 entries to 1
        return row / self._norm

    def _precompute_banks_and_connectivity(self):
        L = self.n_layers
        n = self.n_qubits
        A_rows = np.zeros((L, n, self._feat_dim), dtype=float)
        amp_row_orig = np.zeros((L, n), dtype=float)

        pairs_per_layer: List[List[Tuple[int, int]]] = []
        B_pairs: List[np.ndarray] = []
        amp_pairs: List[np.ndarray] = []

        triads_per_layer: List[List[Tuple[int, int, int]]] = []
        C_triads: List[np.ndarray] = []
        amp_triads: List[np.ndarray] = []

        # build row banks and original per-row amplitudes
        for l in range(L):
            for q in range(n):
                idx_row = self._hash(31 * l, 17 * q, self.seed)
                A_rows[l, q] = self._had_row_vec(idx_row)
                amp_row_orig[l, q] = self._singles_set[self._hash(13 * l + 7, 29 * q + 3, self.seed) % len(self._singles_set)]

        # connectivity and coefficient rows for pairs and triads per layer
        for l in range(L):
            # pairs: use rho shift per layer to avoid coherence
            rho = self._rho_seq[l]
            layer_pairs: List[Tuple[int, int]] = []
            for q in range(n):
                p = (q + rho) % n
                if q < p:
                    layer_pairs.append((q, p))
            pairs_per_layer.append(layer_pairs)

            # coefficients and amps for pairs
            num_pairs = len(layer_pairs)
            B_mat = np.zeros((num_pairs, self._feat_dim), dtype=float)
            amp_p = np.zeros((num_pairs,), dtype=float)
            for idx, (q1, q2) in enumerate(layer_pairs):
                hidx = self._hash(53 * l + 11, 19 * q1 + 23 * q2, self.seed)
                B_mat[idx] = self._had_row_vec(hidx)
                amp_p[idx] = self._pairs_set[self._hash(5 * l + 1, 7 * q1 + 3 * q2, self.seed) % len(self._pairs_set)]
            B_pairs.append(B_mat)
            amp_pairs.append(amp_p)

            # triads: deterministic selection based on stride and rho to reduce aliasing
            target_triads = max(1, int(round(self.triad_density * n)))
            triad_set: Dict[Tuple[int, int, int], None] = {}
            # use two deterministic steps that vary per layer
            d1 = 2 + (l % 2)
            d2 = 5 + ((2 * l + 1) % max(2, n - 1))
            # ensure d1 and d2 are distinct and non-zero mod n
            if d1 % n == 0:
                d1 = 1
            if d2 % n == 0 or d2 == d1:
                d2 = (d1 + 3) % n or 1
            q_ptr = 0
            tried = 0
            while len(triad_set) < target_triads and tried < 10 * n:
                a = q_ptr % n
                b = (a + d1) % n
                c = (a + d2) % n
                triad = tuple(sorted({a, b, c}))
                if len(triad) == 3:
                    triad_set[triad] = None
                q_ptr += (self._stride_s % n) + 1
                tried += 1
            layer_triads = list(triad_set.keys())
            triads_per_layer.append(layer_triads)

            # coefficients and amps for triads
            num_tri = len(layer_triads)
            C_mat = np.zeros((num_tri, self._feat_dim), dtype=float)
            amp_t = np.zeros((num_tri,), dtype=float)
            for tidx, (a, b, c) in enumerate(layer_triads):
                hidx = self._hash(97 * l + 17, 13 * a + 23 * b + 31 * c, self.seed)
                C_mat[tidx] = self._had_row_vec(hidx)
                amp_t[tidx] = self._triad_set[self._hash(37 * l + 9, 41 * a + 43 * b + 47 * c, self.seed) % len(self._triad_set)]
            C_triads.append(C_mat)
            amp_triads.append(amp_t)

        return (
            A_rows,
            amp_row_orig,
            pairs_per_layer,
            B_pairs,
            amp_pairs,
            triads_per_layer,
            C_triads,
            amp_triads,
        )

    def _apply_global_phase_rescale(self) -> None:
        # Worst-case feature contribution MaxPhase across j in [0,1]^80 under |c| L1 bound
        # Since Hadamard rows have entries ±1/sqrt(80), abs is 1/sqrt(80) for all features.
        # Therefore S_j identical across j.
        one_over_sqrt80 = 1.0 / math.sqrt(self._feat_dim)
        total = 0.0
        # singles
        total += float(np.sum(self._amp_row_orig)) * self.s_phi
        # pairs
        for l in range(self.n_layers):
            total += float(np.sum(self._amp_pairs[l])) * self.s_gamma
        # triads
        for l in range(self.n_layers):
            total += float(np.sum(self._amp_triads[l])) * self.s_triad
        max_phase = total * one_over_sqrt80
        if max_phase <= 0:
            self._alpha = 1.0
        else:
            self._alpha = min(1.0, float(self.phi_thresh) / float(max_phase))
        # apply scaling
        self.s_phi *= self._alpha
        self.s_gamma *= self._alpha
        self.s_triad *= self._alpha

    def _temper_row_amplitudes(self) -> np.ndarray:
        # Conservative per-row clipping: cap RZ per-row worst-case to <= phi_thresh/2
        # Worst-case |theta_row| <= s_phi * amp_row * sum |a_t|, and sum |a_t| = 80 * (1/sqrt(80)) = sqrt(80)
        denom = self.s_phi * math.sqrt(self._feat_dim)
        if denom <= 0:
            bound = float("inf")
        else:
            bound = (self.phi_thresh / 2.0) / denom
        return np.minimum(self._amp_row_orig, bound)

    # -------------------- circuit --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Safety: ensure x is 1D length 80 (best-effort; do not raise hard errors inside QNode)
        x = np.asarray(x).reshape(-1)
        if x.shape[0] != self._feat_dim:
            # pad or truncate deterministically
            if x.shape[0] < self._feat_dim:
                pad = np.zeros((self._feat_dim - x.shape[0],), dtype=float)
                x = np.concatenate([x, pad], axis=0)
            else:
                x = x[: self._feat_dim]

        n = self.n_qubits
        L = self.n_layers

        # initial layer: Hadamards to create superposition
        for q in range(n):
            qml.Hadamard(wires=q)

        # layered map
        for l in range(L):
            # lightweight mixing pre-encoding
            ang_pre = self.mixer_angle * (1.0 + (l % 3) * 0.25)
            for q in range(n):
                qml.RX(ang_pre, wires=q)

            # RZ encoders (diagonal, phase-based)
            A_l = self._A_rows[l]
            amp_row = self._amp_row[l]
            for q in range(n):
                theta = self.s_phi * amp_row[q] * float(np.dot(A_l[q], x))
                if theta != 0.0:
                    qml.RZ(theta, wires=q)

            # pair ZZ encoders
            pairs_l = self._pairs_per_layer[l]
            B_l = self._B_pairs[l]
            amp_p = self._amp_pairs[l]
            for idx, (q1, q2) in enumerate(pairs_l):
                phi = self.s_gamma * amp_p[idx] * float(np.dot(B_l[idx], x))
                if phi != 0.0:
                    qml.IsingZZ(phi, wires=[q1, q2])

            # triad ZZZ encoders via MultiRZ on 3 wires
            triads_l = self._triads_per_layer[l]
            C_l = self._C_triads[l]
            amp_t = self._amp_triads[l]
            for tidx, triad in enumerate(triads_l):
                phi3 = self.s_triad * amp_t[tidx] * float(np.dot(C_l[tidx], x))
                if phi3 != 0.0:
                    qml.MultiRZ(phi3, wires=list(triad))

            # lightweight mixing post-encoding (entangling CZ ring + RY)
            ang_post = self.mixer_angle * (1.0 + ((l + 1) % 3) * 0.25)
            for q in range(n):
                qml.RY(ang_post, wires=q)
            for q in range(n):
                qml.CZ(wires=[q, (q + 1) % n])

    # -------------------- properties for potential external diagnostics --------------------
    @property
    def alpha_rescale(self) -> float:
        return getattr(self, "_alpha", 1.0)

    @property
    def stride_s(self) -> int:
        return self._stride_s

    @property
    def rho_sequence(self) -> List[int]:
        return list(self._rho_seq)

    @property
    def row_amplitudes(self) -> np.ndarray:
        return self._amp_row.copy()

    @property
    def pairs_layout(self) -> List[List[Tuple[int, int]]]:
        return [list(layer) for layer in self._pairs_per_layer]

    @property
    def triads_layout(self) -> List[List[Tuple[int, int, int]]]:
        return [list(layer) for layer in self._triads_per_layer]

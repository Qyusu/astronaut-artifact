import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional


class TriAxisEPEV14PyrSumDiffFeatureMap(BaseFeatureMap):
    """TriAxis‑EPE v14‑Pyr‑SumDiff (v14r2) feature map (Q-agnostic, dynamic wires).

    - Tri-axial singles per layer: RZ, RX, RY using three fixed Haar bases C, U, V.
    - Echoed palindromic ZZ blocks with ring-friendly perfect-match schedules.
    - Sum/Diff ZZ mixing with grouped shrinkage (deterministic fallback heuristic).
    - Pyramid per-wire amplitude profile for stability and expressivity.

    Args:
        n_qubits (int): number of qubits (logical slots)
        n_layers (int, optional): number of echoed blocks (canonical T*=5). Defaults to 5.
        single_strength (float, optional): global singles strength (Λ_B). Defaults to 3.2.
        zz_strength (float, optional): global ZZ strength (Θ_ZZ). Defaults to 1.6.
        rounds_budget (Optional[int], optional): max pairing rounds per layer. If None, set to min(floor(n/2), 4). Defaults to None.
        basis_seed (int, optional): RNG seed for Haar bases. Defaults to 145923.
        hadamard_first (bool, optional): apply initial Hadamards. Defaults to True.
        sumdiff_mix (float, optional): weight in [0,1] for sum vs. diff in ZZ angles; 1=sum only, 0=diff only. Defaults to 0.7.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 5,
        single_strength: float = 3.2,
        zz_strength: float = 1.6,
        rounds_budget: Optional[int] = None,
        basis_seed: int = 145923,
        hadamard_first: bool = True,
        sumdiff_mix: float = 0.7,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.n_layers: int = int(max(1, n_layers))
        self.single_strength: float = float(single_strength)
        self.zz_strength: float = float(zz_strength)
        self.rounds_budget: Optional[int] = rounds_budget
        self.basis_seed: int = int(basis_seed)
        self.hadamard_first: bool = bool(hadamard_first)
        self.sumdiff_mix: float = float(np.clip(sumdiff_mix, 0.0, 1.0))

        # constants (frozen, not exposed)
        self.input_dim: int = 80
        self._eps: float = 1e-8
        self._clip_rms: float = 4.0  # winsorization multiplier
        self._scale_global: float = float(np.sqrt(self.input_dim) / 2.0)  # robust global scale
        # axis weights
        self._wz: float = 1.0
        self._wx: float = 0.85
        self._wy: float = 0.85
        # per-layer singles/zz coefficients (α_t), gently decaying/ramping
        self._alpha_singles: np.ndarray = self._alpha_schedule(self.n_layers, start=1.00, decay=0.92)
        self._alpha_zz: np.ndarray = self._alpha_schedule(self.n_layers, start=0.55, decay=1.08, clamp_max=0.9)
        # per-wire pyramid profile (edges slightly weaker than center)
        self._pyr: np.ndarray = self._pyramid_profile(self.n_qubits, edge=0.9, center=1.1)

        # build deterministic bases C, U, V (80x80 orthonormal)
        self._B_C, self._B_U, self._B_V = self._make_bases(self.input_dim, self.basis_seed)

        # ring-friendly perfect matchings by offsets 1..floor(n/2)
        self._pair_rounds: List[List[Tuple[int, int]]] = self._ring_matchings(self.n_qubits)
        self._max_rounds: int = len(self._pair_rounds)
        if self.rounds_budget is None:
            self._R: int = min(self._max_rounds, max(1, min(self.n_qubits // 2, 4)))
        else:
            self._R: int = int(max(1, min(self._max_rounds, self.rounds_budget)))

        # deterministic index schedule constants
        self._pC: int = 17
        self._pU: int = 19
        self._pV: int = 23
        self._oC: int = 11
        self._oU: int = 31
        self._oV: int = 47
        self._kCU: int = 7
        self._kV: int = 13

        # grouped shrinkage fallback parameters
        self._F_groups: int = 5  # pyramidal contiguous groups over 80 indices
        self._lambda_shrink: float = 0.4  # fallback shrinkage weight
        self._sigma_floor: float = 0.05   # floor to avoid division by small

    def _alpha_schedule(self, L: int, start: float, decay: float, clamp_max: Optional[float] = None) -> np.ndarray:
        vals = np.array([start * (decay ** t) for t in range(L)], dtype=float)
        if clamp_max is not None:
            vals = np.minimum(vals, clamp_max)
        return vals

    def _pyramid_profile(self, n: int, edge: float, center: float) -> np.ndarray:
        if n <= 1:
            return np.array([1.0], dtype=float)
        idx = np.arange(n, dtype=float)
        mid = (n - 1) / 2.0
        # triangular distance normalized to [0,1]
        d = 1.0 - np.abs(idx - mid) / max(mid, 1.0)
        return edge + (center - edge) * d

    def _make_bases(self, d: int, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        M = rng.standard_normal((d, d))
        Q, _ = np.linalg.qr(M)
        if np.linalg.det(Q) < 0:
            Q[:, 0] = -Q[:, 0]
        def permute_cols(A: np.ndarray, shift: int) -> np.ndarray:
            idx = np.roll(np.arange(A.shape[1]), shift)
            return A[:, idx]
        C = Q.copy()
        U = permute_cols(Q, 13)
        V = permute_cols(Q, 37)
        return C.astype(float), U.astype(float), V.astype(float)

    def _ring_matchings(self, n: int) -> List[List[Tuple[int, int]]]:
        rounds: List[List[Tuple[int, int]]] = []
        if n <= 1:
            return rounds
        max_offset = n // 2
        for d in range(1, max_offset + 1):
            seen = set()
            pairs: List[Tuple[int, int]] = []
            for q in range(n):
                i = q
                j = (q + d) % n
                a, b = (i, j) if i < j else (j, i)
                if (a, b) in seen or a == b:
                    continue
                seen.add((a, b))
                pairs.append((a, b))
            rounds.append(pairs)
        return rounds

    def _winsorize_rms(self, v: np.ndarray) -> np.ndarray:
        rms = float(np.sqrt(np.mean(v * v) + self._eps))
        limit = self._clip_rms * rms
        return np.clip(v, a_min=-limit, a_max=limit)

    def _zz_rotation(self, phi: float, i: int, j: int) -> None:
        # Implements exp(-i phi/2 Z_i Z_j) via CNOT-RZ-CNOT
        qml.CNOT(wires=[i, j])
        qml.RZ(phi=phi, wires=j)
        qml.CNOT(wires=[i, j])

    def _select_indices(self, t: int, q: int) -> Tuple[int, int, int]:
        # Deterministic feature indices (C, U, V) given layer t and qubit q
        m = self.input_dim
        idx_c = (self._oC * (t + 1) + self._pC * q) % m
        idx_u = (self._oU * (t + 1) + self._pU * q + self._kCU) % m
        idx_v = (self._oV * (t + 1) + self._pV * q + self._kV) % m
        return idx_c, idx_u, idx_v

    def _group_id(self, idx: int) -> int:
        # contiguous groups over 80 features
        g = int((idx * self._F_groups) // self.input_dim)
        return max(0, min(self._F_groups - 1, g))

    def _grouped_shrinkage(self, sA: np.ndarray, sB: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Compute per-group RMS per axis and pairwise shrunk scales; return (mu_CU, mu_UV, mu_VC)
        F = self._F_groups
        rmsC = np.zeros(F, dtype=float)
        rmsU = np.zeros(F, dtype=float)
        rmsV = np.zeros(F, dtype=float)
        # axis arrays are sC= sA[0], sU= sA[1], sV= sA[2]
        sC, sU, sV = sA, sB, None  # placeholder to satisfy linter; real values computed below
        # Overwrite with correct mapping
        sC = sA
        sU = sB
        # sV will be injected where needed elsewhere
        # Build per-axis group RMS for C and U now; V handled on demand
        idxs = np.arange(self.input_dim)
        for g in range(F):
            mask = (self._group_id_array(idxs) == g)
            # guard for empty mask (should not happen with contiguous partition)
            if not np.any(mask):
                rmsC[g] = 1.0
                rmsU[g] = 1.0
                rmsV[g] = 1.0
            else:
                rmsC[g] = float(np.sqrt(np.mean(sC[mask] ** 2) + self._eps))
                rmsU[g] = float(np.sqrt(np.mean(sU[mask] ** 2) + self._eps))
                # rmsV left for later; not used here directly
        # return placeholders not used directly; kept for API completeness
        return rmsC, rmsU, np.zeros_like(rmsC)

    def _compute_sigma_shrunk(self,
                              axis_pair: str,
                              g1: int,
                              g2: int,
                              rmsC: np.ndarray,
                              rmsU: np.ndarray,
                              rmsV: np.ndarray) -> float:
        # Empirical RMS for the group pair
        if axis_pair == 'CU':
            sigma_emp = float(np.sqrt(0.5 * (rmsC[g1] ** 2 + rmsU[g2] ** 2)))
            mu_axis = float(np.median([np.sqrt(0.5 * (rmsC[a] ** 2 + rmsU[b] ** 2)) for a in range(self._F_groups) for b in range(self._F_groups)]))
        elif axis_pair == 'UV':
            sigma_emp = float(np.sqrt(0.5 * (rmsU[g1] ** 2 + rmsV[g2] ** 2)))
            mu_axis = float(np.median([np.sqrt(0.5 * (rmsU[a] ** 2 + rmsV[b] ** 2)) for a in range(self._F_groups) for b in range(self._F_groups)]))
        else:  # 'VC'
            sigma_emp = float(np.sqrt(0.5 * (rmsV[g1] ** 2 + rmsC[g2] ** 2)))
            mu_axis = float(np.median([np.sqrt(0.5 * (rmsV[a] ** 2 + rmsC[b] ** 2)) for a in range(self._F_groups) for b in range(self._F_groups)]))
        sigma = self._lambda_shrink * mu_axis + (1.0 - self._lambda_shrink) * sigma_emp
        return max(self._sigma_floor, sigma)

    def _group_id_array(self, idxs: np.ndarray) -> np.ndarray:
        return np.clip((idxs * self._F_groups) // self.input_dim, 0, self._F_groups - 1).astype(int)

    def feature_map(self, x: np.ndarray) -> None:
        """Create the TriAxis‑EPE v14‑Pyr‑SumDiff feature map circuit.
        The input data is a sample of MNIST-like image data compressed to 80 features.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Optional initial superposition
        if self.hadamard_first:
            for q in range(self.n_qubits):
                qml.H(wires=q)

        # Center and linear projections in fixed bases
        x_centered = (x.astype(float) - 0.5)
        yC = self._B_C @ x_centered
        yU = self._B_U @ x_centered
        yV = self._B_V @ x_centered

        # Standardize and winsorize (RMS-based) with global robust scale
        sC = self._winsorize_rms(yC / self._scale_global)
        sU = self._winsorize_rms(yU / self._scale_global)
        sV = self._winsorize_rms(yV / self._scale_global)

        # Precompute per-group RMS for each axis
        F = self._F_groups
        idxs = np.arange(self.input_dim)
        gid = self._group_id_array(idxs)
        rmsC = np.zeros(F, dtype=float)
        rmsU = np.zeros(F, dtype=float)
        rmsV = np.zeros(F, dtype=float)
        for g in range(F):
            msk = gid == g
            rmsC[g] = float(np.sqrt(np.mean(sC[msk] ** 2) + self._eps))
            rmsU[g] = float(np.sqrt(np.mean(sU[msk] ** 2) + self._eps))
            rmsV[g] = float(np.sqrt(np.mean(sV[msk] ** 2) + self._eps))

        # Palindromic echoed blocks
        R = self._R
        m = self.input_dim
        mix = self.sumdiff_mix
        inv_sqrt2 = 1.0 / np.sqrt(2.0)

        for t in range(self.n_layers):
            a_s = float(self._alpha_singles[t])
            a_z = float(self._alpha_zz[t])

            # Singles (tri-axial) with pyramid scaling
            for q in range(self.n_qubits):
                pq = float(self._pyr[q])
                idx_c, idx_u, idx_v = self._select_indices(t, q)
                qml.RZ(phi=pq * a_s * self.single_strength * self._wz * float(sC[idx_c % m]), wires=q)
                qml.RX(phi=pq * a_s * self.single_strength * self._wx * float(sU[idx_u % m]), wires=q)
                qml.RY(phi=pq * a_s * self.single_strength * self._wy * float(sV[idx_v % m]), wires=q)

            # Forward ZZ half (palindrome prefix)
            for r in range(R):
                pairs = self._pair_rounds[r]
                for (i, j) in pairs:
                    sel = (t + r) % 3  # rotate axis pairs across layers/rounds
                    if sel == 0:
                        # C-U pair
                        ai = float(sC[self._select_indices(t, i)[0] % m])
                        aj = float(sU[self._select_indices(t, j)[1] % m])
                        g1 = self._group_id(self._select_indices(t, i)[0] % m)
                        g2 = self._group_id(self._select_indices(t, j)[1] % m)
                        sigma = self._compute_sigma_shrunk('CU', g1, g2, rmsC, rmsU, rmsV)
                    elif sel == 1:
                        # U-V pair
                        ai = float(sU[self._select_indices(t, i)[1] % m])
                        aj = float(sV[self._select_indices(t, j)[2] % m])
                        g1 = self._group_id(self._select_indices(t, i)[1] % m)
                        g2 = self._group_id(self._select_indices(t, j)[2] % m)
                        sigma = self._compute_sigma_shrunk('UV', g1, g2, rmsC, rmsU, rmsV)
                    else:
                        # V-C pair
                        ai = float(sV[self._select_indices(t, i)[2] % m])
                        aj = float(sC[self._select_indices(t, j)[0] % m])
                        g1 = self._group_id(self._select_indices(t, i)[2] % m)
                        g2 = self._group_id(self._select_indices(t, j)[0] % m)
                        sigma = self._compute_sigma_shrunk('VC', g1, g2, rmsC, rmsU, rmsV)

                    # Sum-Diff mixing with deterministic sign pattern
                    sign = 1.0 if ((i + j + t + r) % 2 == 0) else -1.0
                    lin = mix * (ai + aj) + (1.0 - mix) * (ai - aj) * sign
                    theta = a_z * self.zz_strength * (lin * inv_sqrt2) / sigma
                    self._zz_rotation(phi=theta, i=i, j=j)

            # Mid echo singles (lighter amplitude)
            echo_coef = 0.5 * a_s
            for q in range(self.n_qubits):
                pq = float(self._pyr[q])
                idx_c = (self._select_indices(t, q)[0] + 3) % m
                idx_u = (self._select_indices(t, q)[1] + 5) % m
                idx_v = (self._select_indices(t, q)[2] + 7) % m
                qml.RZ(phi=pq * echo_coef * self.single_strength * self._wz * float(sC[idx_c]), wires=q)
                qml.RX(phi=pq * echo_coef * self.single_strength * self._wx * float(sU[idx_u]), wires=q)
                qml.RY(phi=pq * echo_coef * self.single_strength * self._wy * float(sV[idx_v]), wires=q)

            # Reverse ZZ half (palindrome suffix)
            for r in reversed(range(R)):
                pairs = self._pair_rounds[r]
                for (i, j) in pairs:
                    sel = (t + r) % 3
                    if sel == 0:
                        ai = float(sC[self._select_indices(t, i)[0] % m])
                        aj = float(sU[self._select_indices(t, j)[1] % m])
                        g1 = self._group_id(self._select_indices(t, i)[0] % m)
                        g2 = self._group_id(self._select_indices(t, j)[1] % m)
                        sigma = self._compute_sigma_shrunk('CU', g1, g2, rmsC, rmsU, rmsV)
                    elif sel == 1:
                        ai = float(sU[self._select_indices(t, i)[1] % m])
                        aj = float(sV[self._select_indices(t, j)[2] % m])
                        g1 = self._group_id(self._select_indices(t, i)[1] % m)
                        g2 = self._group_id(self._select_indices(t, j)[2] % m)
                        sigma = self._compute_sigma_shrunk('UV', g1, g2, rmsC, rmsU, rmsV)
                    else:
                        ai = float(sV[self._select_indices(t, i)[2] % m])
                        aj = float(sC[self._select_indices(t, j)[0] % m])
                        g1 = self._group_id(self._select_indices(t, i)[2] % m)
                        g2 = self._group_id(self._select_indices(t, j)[0] % m)
                        sigma = self._compute_sigma_shrunk('VC', g1, g2, rmsC, rmsU, rmsV)

                    sign = 1.0 if ((i + j + t + r) % 2 == 0) else -1.0
                    lin = mix * (ai + aj) + (1.0 - mix) * (ai - aj) * sign
                    theta = a_z * self.zz_strength * (lin * inv_sqrt2) / sigma
                    self._zz_rotation(phi=theta, i=i, j=j)

            # Closing singles (mirror of the start, modest amplitude)
            tail_coef = 0.7 * a_s
            for q in range(self.n_qubits):
                pq = float(self._pyr[q])
                idx_c, idx_u, idx_v = self._select_indices(t, q)
                qml.RZ(phi=pq * tail_coef * self.single_strength * self._wz * float(sC[idx_c % m]), wires=q)
                qml.RX(phi=pq * tail_coef * self.single_strength * self._wx * float(sU[idx_u % m]), wires=q)
                qml.RY(phi=pq * tail_coef * self.single_strength * self._wy * float(sV[idx_v % m]), wires=q)

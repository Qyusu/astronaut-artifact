import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, Tuple, List
import math


class ABShiftQRMSVRMK99FeatureMap(BaseFeatureMap):
    """AB‑Shift‑QR‑MSV‑RMK99 feature map.

    Alternating dual‑echo architecture with stride‑locked uploads, pivoted‑QR row
    selection, post‑mask minimum singular value (MSV) screening, and capped linear
    percentile scaling at p=99.5. Runtime angles are strictly linear in x.

    Args:
        n_qubits (int): number of qubits (device‑agnostic; any n>=2). Target eval n=10.
        depth (int, optional): number of encoding layers. Defaults to 3.
        angle_scale (Optional[float], optional): base angle budget in radians. If None,
            set to 0.5*pi/sqrt(depth). Defaults to None.
        seed (int, optional): RNG seed for deterministic bank/mask/schedules. Defaults to 42.
    """

    # Fixed constants (not exposed)
    _d_input: int = 80
    _theta_cap: float = 0.95 * np.pi
    _percentile_p: float = 99.5
    _eps_coord: float = 1e-12
    _eps_row: float = 1e-8
    _s_min: float = 0.08
    _s_max: float = 10.0
    _m_rows_default: int = 512
    _m_masks_default: int = 256

    def __init__(self, n_qubits: int, depth: int = 3, angle_scale: Optional[float] = None, seed: int = 42) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = int(max(1, depth))
        self.seed: int = int(seed)
        if angle_scale is None:
            self.angle_scale: float = 0.5 * np.pi / max(np.sqrt(self.depth), 1.0)
        else:
            self.angle_scale = float(angle_scale)

        # input dimension and RNG
        self.d: int = self._d_input
        self._rng = np.random.default_rng(self.seed)

        # Linear preprocessing (frozen after optional calibrate)
        self._coord_scale: np.ndarray = np.ones(self.d, dtype=float)  # per‑coordinate S_j

        # Build deterministic row and mask banks
        self._rows: np.ndarray = self._build_row_bank(m_target=self._m_rows_default)
        self._m: int = self._rows.shape[0]
        self._row_l1: np.ndarray = np.sum(np.abs(self._rows), axis=1)

        self._masks: np.ndarray = self._build_mask_bank(masks_target=self._m_masks_default)
        self._M: int = self._masks.shape[0]

        # Per‑row scales (frozen). Defaults use conservative heuristic; calibrate() can refine
        base = self._default_row_scales(angle_budget=self.angle_scale)
        self._row_scale_pre: np.ndarray = base.copy()
        self._row_scale_cenA: np.ndarray = base.copy()
        self._row_scale_cenB: np.ndarray = base.copy()
        self._row_scale_post: np.ndarray = base.copy()

        # Class budgets (relative multipliers)
        self._c_pre: float = 1.00
        self._c_cenA: float = 0.90
        self._c_cenB: float = 0.90
        self._c_post: float = 0.70

        # Device‑agnostic tiling (co‑prime schedules)
        self._a, self._b, self._c = self._choose_coprime_triplet(self._m, base=self.seed)
        self._t_shift = self._choose_coprime(self.d, start=5)
        self._layer_shifts = [(self.seed * 19 + 29 * l) % self.d for l in range(self.depth)]

        # Mask schedules per gate class
        self._Ag, self._Bg, self._Cg = self._choose_coprime_triplet(self._M, base=self.seed + 101)  # pre
        self._Ah, self._Bh, self._Ch = self._choose_coprime_triplet(self._M, base=self.seed + 202)  # cenA
        self._Ak, self._Bk, self._Ck = self._choose_coprime_triplet(self._M, base=self.seed + 303)  # cenB
        self._Ap, self._Bp, self._Cp = self._choose_coprime_triplet(self._M, base=self.seed + 404)  # post

    # ----------------------- Optional deterministic calibration -----------------------
    def calibrate(self, X_cal: np.ndarray) -> None:
        """Optional offline calibration from a calibration set X_cal of shape (N, 80).
        Computes coordinate percentile scalings and mask‑aware per‑row percentiles, frozen afterwards.
        """
        if X_cal is None or X_cal.ndim != 2 or X_cal.shape[1] != self.d:
            return
        X = np.asarray(X_cal, dtype=float)
        N = X.shape[0]
        if N == 0:
            return

        # Coordinate‑wise scaling at p=99.5
        absX = np.abs(X)
        p = self._percentile_p
        rawp = np.percentile(absX, q=p, axis=0)
        S = 1.0 / np.maximum(rawp, self._eps_coord)
        self._coord_scale = S

        # Mask‑aware per‑row percentiles using a small pool of masks for stability
        Xtilde = X * S[None, :]
        Km = min(16, self._M)  # number of masks to aggregate
        sel_masks = self._masks[:Km]
        # For each row, compute abs projections across samples and masks
        # Shape: (N, m) per mask -> aggregate across masks, then percentile
        denom = np.zeros(self._m, dtype=float)
        for i in range(self._m):
            r = self._rows[i]
            # stack masked rows (Km, d)
            MR = sel_masks * r[None, :]
            # projections (Km, N)
            Pkm = MR @ Xtilde.T
            vals = np.abs(Pkm).ravel()
            rp = np.percentile(vals, q=p)
            denom[i] = max(rp, self._eps_row)
        base = np.clip(self.angle_scale / denom, self._s_min, self._s_max)
        self._row_scale_pre = base.copy()
        self._row_scale_cenA = base.copy()
        self._row_scale_cenB = base.copy()
        self._row_scale_post = base.copy()

    # --------------------------------- Circuit ---------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create AB‑Shift‑QR‑MSV‑RMK99 feature map circuit.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Linear preprocessing (coordinate scaling only; frozen)
        x = np.asarray(x, dtype=float)
        if x.shape[0] != self.d:
            if x.shape[0] > self.d:
                x = x[: self.d]
            else:
                pad = np.zeros(self.d, dtype=float)
                pad[: x.shape[0]] = x
                x = pad
        x_tilde = x * self._coord_scale

        n = self.n_qubits
        wires = list(range(n))

        # Axis schedules (alternating Gray‑like sequences for diversity)
        pre_axes = ['X', 'Y', 'Z', 'Y']
        cenA_axis = 'Y'
        cenB_axis = 'Z'
        post_axes = ['Z', 'Y', 'X', 'Y']

        def apply_rot(axis: str, angle: float, wire: int) -> None:
            angle = float(np.clip(angle, -self._theta_cap, self._theta_cap))
            if axis == 'X':
                qml.RX(phi=angle, wires=wire)
            elif axis == 'Y':
                qml.RY(phi=angle, wires=wire)
            else:
                qml.RZ(phi=angle, wires=wire)

        # Schedules
        def mask_index(A: int, B: int, C: int, l: int, q: int) -> int:
            return int((A * l + B * q + C) % self._M)

        def row_index(l: int, q: int) -> int:
            return int((self._a * l + self._b * q + self._c) % self._m)

        def circshift(v: np.ndarray, s: int) -> np.ndarray:
            return np.roll(v, s)

        def proj_value(l: int, q: int, A: int, B: int, C: int) -> Tuple[int, float]:
            ridx = row_index(l, q)
            sh = (self._layer_shifts[l] + self._t_shift * q) % self.d
            r = circshift(self._rows[ridx], sh)
            midx = mask_index(A, B, C, l, q)
            m = self._masks[midx]
            val = float((r * m) @ x_tilde)
            return ridx, val

        for l in range(self.depth):
            # Pre single‑qubit uploads
            for q in wires:
                ridx, proj = proj_value(l, q, self._Ag, self._Bg, self._Cg)
                theta = self._c_pre * self._row_scale_pre[ridx] * proj
                apply_rot(pre_axes[(l + q) % len(pre_axes)], theta, q)

            # Echo A: CZ windows (stride 1 and 2), local, echo back
            # CZ window s=1
            for q in range(n):
                qml.CZ(wires=[q, (q + 1) % n])
            # CZ window s=2 (if n>2)
            if n > 2:
                for q in range(n):
                    qml.CZ(wires=[q, (q + 2) % n])
            # Local center A
            for q in wires:
                ridx, proj = proj_value(l, q, self._Ah, self._Bh, self._Ch)
                theta = self._c_cenA * self._row_scale_cenA[ridx] * proj
                apply_rot(cenA_axis, theta, q)
            # Echo back
            if n > 2:
                for q in range(n):
                    qml.CZ(wires=[q, (q + 2) % n])
            for q in range(n):
                qml.CZ(wires=[q, (q + 1) % n])

            # Echo B: shifted CNOT ladder – local – inverse ladder
            shift = (l % (n - 1)) + 1 if n > 1 else 1
            for q in range(n):
                qml.CNOT(wires=[q, (q + shift) % n])
            for q in wires:
                ridx, proj = proj_value(l, q, self._Ak, self._Bk, self._Ck)
                theta = self._c_cenB * self._row_scale_cenB[ridx] * proj
                apply_rot(cenB_axis, theta, q)
            for q in range(n - 1, -1, -1):
                qml.CNOT(wires=[(q + shift) % n, q])

            # Post uploads
            for q in wires:
                ridx, proj = proj_value(l, q, self._Ap, self._Bp, self._Cp)
                theta = self._c_post * self._row_scale_post[ridx] * proj
                apply_rot(post_axes[(l + 2 * q + 1) % len(post_axes)], theta, q)

    # ------------------------------ Bank builders ------------------------------
    def _build_row_bank(self, m_target: int) -> np.ndarray:
        # Generate finite‑difference triads; mean‑center and L2 normalize
        d = self.d
        cands: List[np.ndarray] = []
        # triad filters: 3‑tap and 5‑tap variations
        triads = {
            ('D', 3): np.array([1.0, -2.0, 1.0], dtype=float),
            ('L', 5): np.array([-1.0, -0.5, 3.0, -0.5, -1.0], dtype=float),
            ('G', 5): np.array([-1.0, 0.0, 2.0, 0.0, -1.0], dtype=float),
        }
        dilations = (1, 2, 4, 8)
        for s in dilations:
            for (name, w), filt in triads.items():
                half = (w - 1) // 2
                for center in range(0, d, s):
                    idxs = [center + (i - half) * s for i in range(w)]
                    if min(idxs) < 0 or max(idxs) >= d:
                        continue
                    v = np.zeros(d, dtype=float)
                    v[idxs] = filt
                    v = v - v.mean()
                    nrm = np.linalg.norm(v)
                    if nrm < 1e-12:
                        continue
                    v = v / nrm
                    cands.append(v)
        if len(cands) == 0:
            cands.append(np.eye(d)[0])
        C = np.stack(cands, axis=0)

        # Determine coherence threshold from candidate statistics (deterministic)
        mu_pre = self._coherence_quantile(C, q=0.75) - 0.05
        mu_pre = float(np.clip(mu_pre, 0.12, 0.30))

        # Pivoted order via SVD proxy
        order = self._pivot_order(C)
        selected: List[np.ndarray] = []
        for idx in order:
            v = C[idx]
            if len(selected) == 0:
                selected.append(v)
            else:
                S = np.stack(selected, axis=0)
                coh = float(np.max(np.abs(S @ v)))
                if coh <= mu_pre:
                    selected.append(v)
            if len(selected) >= m_target:
                break
        # Backfill if needed with relaxed threshold
        if len(selected) < m_target:
            relax = min(0.5, mu_pre + 0.15)
            for idx in order:
                if len(selected) >= m_target:
                    break
                v = C[idx]
                S = np.stack(selected, axis=0)
                coh = float(np.max(np.abs(S @ v)))
                if coh <= relax:
                    selected.append(v)
        R = np.stack(selected, axis=0)

        # Post‑mask MSV screening on a small mask set; if MSV too small, prune last elements deterministically
        M_tmp = self._build_mask_bank(masks_target=min(8, self._m_masks_default))
        Rm = (M_tmp[:, None, :] * R[None, :, :]).reshape(-1, self.d)  # (8*m, d)
        G = Rm @ Rm.T
        # add tiny ridge for numeric safety during check
        evals = np.linalg.eigvalsh(G + 1e-9 * np.eye(G.shape[0]))
        if float(np.min(evals)) < 1e-6 and R.shape[0] > 64:
            # prune weakest tail by 10%
            keep = int(0.9 * R.shape[0])
            R = R[:keep]
        return R

    def _pivot_order(self, C: np.ndarray) -> np.ndarray:
        try:
            U, s, Vt = np.linalg.svd(C, full_matrices=False)
            leverage = np.sum((Vt.T * (s[None, :] ** 2)), axis=1)
            order = np.argsort(-leverage)
        except Exception:
            energy = np.sum(C ** 2, axis=1)
            order = np.argsort(-energy)
        return order

    def _coherence_quantile(self, C: np.ndarray, q: float = 0.75) -> float:
        m = C.shape[0]
        # sample a subset of pairs for efficiency, deterministic with seed
        self._rng = np.random.default_rng(self.seed + 555)
        S = min(4096, m * (m - 1) // 2)
        vals = []
        for _ in range(S):
            i = int(self._rng.integers(0, m))
            j = int(self._rng.integers(0, m))
            if i == j:
                continue
            vals.append(abs(float(C[i] @ C[j])))
        if len(vals) == 0:
            return 0.25
        return float(np.quantile(np.array(vals), q=q))

    def _build_mask_bank(self, masks_target: int) -> np.ndarray:
        d = self.d
        # Build Walsh‑Hadamard masks via Sylvester construction, then truncate and shift
        k = int(math.ceil(math.log2(max(2, d))))
        n2 = 1 << k
        H = self._hadamard(n2)
        cands: List[np.ndarray] = []
        # deterministic row picks and cyclic shifts
        step = max(1, n2 // 64)
        for r in range(0, n2, step):
            base = H[r, :d].astype(float)
            for sh in (0, 1, 3, 5, 7):
                cands.append(np.roll(base, sh))
        # add a few pseudorandom rows (deterministic)
        self._rng = np.random.default_rng(self.seed + 777)
        for _ in range(min(4 * d, 1024)):
            r = int(self._rng.integers(0, n2))
            cands.append(H[r, :d].astype(float))
        # Greedy Hamming‑diverse selection
        def hamm(a: np.ndarray, b: np.ndarray) -> float:
            return 0.5 * (d - float(np.sum(a * b)))
        selected: List[np.ndarray] = []
        if len(cands) == 0:
            selected.append(np.ones(d, dtype=float))
        else:
            selected.append(cands[0])
            tau = 0.35 * d
            for v in cands[1:]:
                mind = min(hamm(v, s) for s in selected)
                if mind >= tau:
                    selected.append(v)
                if len(selected) >= masks_target:
                    break
            if len(selected) < masks_target:
                for v in cands:
                    selected.append(v)
                    if len(selected) >= masks_target:
                        break
        M = np.stack(selected, axis=0)
        M[M >= 0] = 1.0
        M[M < 0] = -1.0
        return M

    def _hadamard(self, n: int) -> np.ndarray:
        H = np.array([[1.0]], dtype=float)
        while H.shape[0] < n:
            H = np.block([[H, H], [H, -H]])
        return H

    def _default_row_scales(self, angle_budget: float) -> np.ndarray:
        # Heuristic: typical |r^T x| ~ 0.5 * ||r||_1 for x in [0,1]
        denom = 0.5 * np.maximum(self._row_l1, self._eps_row)
        s = angle_budget / denom
        s = np.clip(s, self._s_min, self._s_max)
        return s.astype(float)

    # ---------------------------- Number theory utils ----------------------------
    def _gcd(self, a: int, b: int) -> int:
        while b:
            a, b = b, a % b
            return abs(a) if b == 0 else self._gcd(a, b)
        return abs(a)

    def _choose_coprime(self, m: int, start: int = 3) -> int:
        x = max(2, start)
        for k in range(x, x + 5 * max(2, m)):
            if self._gcd(k, m) == 1:
                return k
        return 1

    def _choose_coprime_triplet(self, m: int, base: int = 1) -> Tuple[int, int, int]:
        if m <= 1:
            return 1, 1, 0
        a = self._choose_coprime(m, start=(base % m) + 3)
        b = self._choose_coprime(m, start=(base % m) + 7)
        c = (base * 17 + 23) % m
        return int(a), int(b), int(c)

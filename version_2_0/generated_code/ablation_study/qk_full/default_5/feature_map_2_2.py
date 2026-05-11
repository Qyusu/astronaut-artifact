import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Optional, List, Dict, Tuple


class DAXCEv3FeatureMap(BaseFeatureMap):
    """DAX-CE (v3): Conditioned Selector Frames with Measured Pauli Coverage and Operational Rules.

    Linear embedding with selector uploads, contrast twirls, and dual asymmetric echoes.
    Builds a canonical coefficient matrix A_total (C here) and applies low-intrusion
    SVD-based corrective interventions if the singular spectrum is ill-conditioned.

    Args:
        n_qubits (int): number of qubits
        n_layers (int, optional): number of encoding layers. Default: 3
        n_phase_slots (int, optional): contrast upload slots per wire per layer. Default: 2
        alpha_sel (float, optional): coefficient for selector (RY) uploads. Default: 0.35 * pi
        betas (Optional[List[float]], optional): per-slot coefficients for contrast (twirled RZ) uploads.
            If None, a deterministic palette is generated. Default: None
        gamma (float, optional): coefficient for echo uploads (both echo-1 and echo-2). Default: 0.15 * pi
        m_slope (float, optional): slope in the per-layer schedule m_l = min(1 + m_slope*l, m_cap). Default: 0.10
        m_cap (float, optional): cap for m_l schedule. Default: 3.0
        kappa_max (float, optional): maximum acceptable condition number for A_total. Default: 1e4
        sigma_min_rel (float, optional): minimum acceptable relative smallest singular value. Default: 1e-6

    Notes:
        - No mid-circuit or terminal measurements are performed here; the circuit only prepares a state.
        - The coefficient matrix C is constructed lazily on the first call to feature_map(x) and cached.
        - Corrective Option A appends a small tail of identity (delta) rows realized as RZ gates; Options B/C
          modify existing rows while preserving linearity and non-trainability.
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 3,
        n_phase_slots: int = 2,
        alpha_sel: float = 0.35 * np.pi,
        betas: Optional[List[float]] = None,
        gamma: float = 0.15 * np.pi,
        m_slope: float = 0.10,
        m_cap: float = 3.0,
        kappa_max: float = 1e4,
        sigma_min_rel: float = 1e-6,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.n_layers: int = int(n_layers)
        self.n_phase_slots: int = int(n_phase_slots)
        self.alpha_sel: float = float(alpha_sel)
        self.gamma: float = float(gamma)
        self.m_slope: float = float(m_slope)
        self.m_cap: float = float(m_cap)
        self.kappa_max: float = float(kappa_max)
        self.sigma_min_rel: float = float(sigma_min_rel)

        # betas palette generation (deterministic) if not provided
        if betas is None or len(betas) == 0:
            base = [0.50 * np.pi, 0.35 * np.pi, 0.45 * np.pi]
            self.betas: List[float] = [float(base[i % len(base)]) for i in range(self.n_phase_slots)]
        else:
            b = list(betas)
            if len(b) < self.n_phase_slots:
                b = [b[i % len(b)] for i in range(self.n_phase_slots)]
            elif len(b) > self.n_phase_slots:
                b = b[: self.n_phase_slots]
            self.betas = [float(v) for v in b]

        # deterministic structural constants
        self._g_stride: int = 7  # for selector index coverage (coprime to 80)

        # lazy-built canonical encoder
        self._built: bool = False
        self._d: Optional[int] = None
        self._C: Optional[np.ndarray] = None  # shape (M, d)
        self._row_info: Optional[List[Dict]] = None  # rows mapped to circuit gates
        self._corr_rows: Optional[List[Dict]] = None  # Option A tail rows
        self._m_schedule: Optional[List[float]] = None

    # -------------------- helpers: entanglers and basic gates --------------------
    def _E1_CZ_ring(self) -> None:
        n = self.n_qubits
        for q in range(n):
            qml.CZ(wires=[q, (q + 1) % n])

    def _E2_CNOT_ring(self, reverse: bool) -> None:
        n = self.n_qubits
        if not reverse:
            for q in range(n):
                qml.CNOT(wires=[q, (q + 1) % n])
        else:
            for q in range(n):
                qml.CNOT(wires=[(q + 1) % n, q])

    @staticmethod
    def _HS_twirled_RZ(theta: float, wire: int, label: str) -> None:
        """Apply B^\u2020 RZ(theta) B with B in {I, H, HS}, HS := H · S^\u2020."""
        if label == "I":
            qml.RZ(phi=theta, wires=wire)
            return
        if label == "H":
            qml.Hadamard(wires=wire)
            qml.RZ(phi=theta, wires=wire)
            qml.Hadamard(wires=wire)
            return
        # HS: B = H S^\u2020, so B^\u2020 = S H
        qml.Hadamard(wires=wire)
        qml.S(wires=wire)
        qml.RZ(phi=theta, wires=wire)
        qml.adjoint(qml.S)(wires=wire)
        qml.Hadamard(wires=wire)

    @staticmethod
    def _RX_via_conjugation(theta: float, wire: int) -> None:
        qml.Hadamard(wires=wire)
        qml.RZ(phi=theta, wires=wire)
        qml.Hadamard(wires=wire)

    # -------------------- helpers: schedules and palettes --------------------
    def _layer_m(self, L: int) -> List[float]:
        return [min(1.0 + self.m_slope * l, self.m_cap) for l in range(L)]

    @staticmethod
    def _palette_label(l: int, s: int, q: int) -> str:
        # deterministic checkerboard across layers, slots, and wires
        return ["I", "H", "HS"][((l + 2 * s + q) % 3)]

    # -------------------- helpers: row patterns (R^d) --------------------
    def _selector_index(self, l: int, q: int, d: int) -> int:
        return (self._g_stride * (l * self.n_qubits + q) + 13 * (l + 1) + 5) % d

    @staticmethod
    def _l1_normalize(v: np.ndarray) -> np.ndarray:
        s = float(np.sum(np.abs(v)))
        if s <= 0.0:
            return np.zeros_like(v)
        return v / s

    def _pattern_selector(self, l: int, q: int, d: int) -> np.ndarray:
        v = np.zeros(d, dtype=float)
        v[self._selector_index(l, q, d)] = 1.0
        return v  # already L1 norm = 1

    def _pattern_contrast(self, l: int, q: int, s: int, d: int) -> np.ndarray:
        # alternating signs over a strided window
        v = np.zeros(d, dtype=float)
        stride = 3 + ((q + s + 2 * l) % 5)
        width = max(1, d // (5 + (l % 3)))
        start = (7 * (l + 1) + 11 * (q + 1) + 5 * (s + 1)) % d
        for k in range(width):
            idx = (start + k * stride) % d
            v[idx] += 1.0 if (k % 2 == 0) else -1.0
        return self._l1_normalize(v)

    def _pattern_echo(self, l: int, q: int, which: int, d: int) -> np.ndarray:
        # which=1 for echo-1, which=2 for echo-2; use different modular masks
        v = np.zeros(d, dtype=float)
        base = (19 * (l + 1) + 3 * (q + 1) + 2 * which) % d
        period = 4 + ((q + which + l) % 7)
        for j in range(d):
            if (j - base) % period == 0:
                v[j] += 1.0
        return self._l1_normalize(v)

    @staticmethod
    def _lowfreq_block(k: int, d: int) -> np.ndarray:
        # deterministic cosine block (k>=1), L1 normalized
        j = np.arange(d, dtype=float)
        v = np.cos(2.0 * np.pi * k * j / float(d))
        # avoid all-zero by small offset at k multiple of d
        if np.allclose(v, 0.0):
            v[0] = 1.0
        return v / float(np.sum(np.abs(v)))

    # -------------------- building the canonical C with diagnostics --------------------
    def _build_A_and_rows(self, d: int) -> Tuple[np.ndarray, List[Dict]]:
        L, S, n = self.n_layers, self.n_phase_slots, self.n_qubits
        m_sched = self._layer_m(L)
        rows: List[Dict] = []
        mats: List[np.ndarray] = []

        for l in range(L):
            m_l = m_sched[l]
            # selector uploads: RY on each wire
            for q in range(n):
                patt = self._pattern_selector(l, q, d)
                mats.append(self.alpha_sel * m_l * patt)
                rows.append({"kind": "SEL", "l": l, "q": q})
            # entangler E1 (CZ ring) sits between selector and contrast in the circuit
            # contrast uploads: twirled RZ slots per wire
            for q in range(n):
                for s in range(S):
                    patt = self._pattern_contrast(l, q, s, d)
                    mats.append(self.betas[s] * m_l * patt)
                    rows.append({
                        "kind": "CON",
                        "l": l,
                        "q": q,
                        "s": s,
                        "B": self._palette_label(l, s, q),
                    })
            # E2 (CNOT ring, orientation alternates by layer)
            # echo uploads: two per wire (RX and RY realizations)
            for q in range(n):
                patt1 = self._pattern_echo(l, q, which=1, d=d)
                mats.append(self.gamma * m_l * patt1)
                rows.append({"kind": "ECH1", "l": l, "q": q})
            for q in range(n):
                patt2 = self._pattern_echo(l, q, which=2, d=d)
                mats.append(self.gamma * m_l * patt2)
                rows.append({"kind": "ECH2", "l": l, "q": q})

        A = np.vstack(mats) if mats else np.zeros((0, d), dtype=float)
        return A, rows

    @staticmethod
    def _svd_conditional(A: np.ndarray) -> Tuple[float, float]:
        if A.size == 0:
            return 1.0, 1.0
        # full SVD on CPU (M x d), d is modest (<=80)
        s = np.linalg.svd(A, full_matrices=False, compute_uv=False)
        s_max = float(s[0]) if s.size > 0 else 1.0
        s_min = float(s[-1]) if s.size > 0 else 1.0
        kappa = (s_max / s_min) if s_min > 0 else np.inf
        rel = (s_min / s_max) if s_max > 0 else 0.0
        return kappa, rel

    def _column_energy(self, A: np.ndarray) -> np.ndarray:
        return np.sum(A * A, axis=0)

    def _apply_corrections(self, A: np.ndarray, rows: List[Dict]) -> Tuple[np.ndarray, List[Dict], List[Dict]]:
        """Apply up to three low-intrusion corrective options until spectral thresholds are met.
        Returns (A_final, rows_main, corr_tail_rows).
        corr_tail_rows are additional identity/delta rows realized as an RZ tail.
        """
        d = A.shape[1]
        corr_tail: List[Dict] = []

        def check(A_: np.ndarray) -> Tuple[bool, float, float]:
            kappa, rel = self._svd_conditional(A_)
            ok = (kappa <= self.kappa_max) and (rel >= self.sigma_min_rel)
            return ok, kappa, rel

        ok, _, _ = check(A)
        if ok:
            return A, rows, corr_tail

        # Option A: inject ~5% delta rows as a separate tail block
        r = max(1, int(np.ceil(0.05 * d)))
        E = self._column_energy(A)
        order = np.argsort(E)  # lowest energy coordinates first
        chosen = list(order[:r])
        tail_mats: List[np.ndarray] = []
        for idx, i in enumerate(chosen):
            vec = np.zeros(d, dtype=float)
            vec[i] = 1.0
            # small but effective angle scale: use median of selector magnitudes if available
            tail_mats.append(0.25 * np.pi * vec)
            corr_tail.append({"kind": "CORR_ID", "wire": idx % self.n_qubits, "col": int(i)})
        if len(tail_mats) > 0:
            A = np.vstack([A, np.vstack(tail_mats)])
        ok, _, _ = check(A)
        if ok:
            return A, rows, corr_tail

        # Option B: replace ~5% of selector rows by low-frequency blocks
        sel_idx = [i for i, info in enumerate(rows) if info["kind"] == "SEL"]
        if len(sel_idx) > 0:
            k = max(1, int(round(0.05 * len(sel_idx))))
            for t in range(k):
                row_id = sel_idx[(t * len(sel_idx)) // k]
                freq = 1 + (t % max(1, d // 4))
                A[row_id, :] = self.alpha_sel * self._lowfreq_block(freq, d)
        ok, _, _ = check(A)
        if ok:
            return A, rows, corr_tail

        # Option C: contrast reweighting to balance per-coordinate energy
        # Compute energy and scale ALL contrast rows by a global factor <= 1
        con_rows = [i for i, info in enumerate(rows) if info["kind"] == "CON"]
        if len(con_rows) > 0:
            for _ in range(2):  # up to two passes
                E = self._column_energy(A)
                Emin, Emed, Emax = float(np.min(E)), float(np.median(E)), float(np.max(E))
                if Emin <= 0:
                    break
                ratio = Emax / max(Emin, 1e-12)
                if ratio <= 2.0:
                    break
                # scale to move Emax toward ~2*Emed
                target = max(2.0 * Emed, 1e-12)
                scale = float(min(1.0, np.sqrt(target / max(Emax, 1e-12))))
                A[con_rows, :] *= scale
        # final check (accept whatever comes next)
        return A, rows, corr_tail

    def _build_encoder(self, d: int) -> None:
        A, rows = self._build_A_and_rows(d)
        A_corr, rows_main, corr_tail = self._apply_corrections(A, rows)

        self._C = A_corr
        self._row_info = rows_main
        self._corr_rows = corr_tail
        self._m_schedule = self._layer_m(self.n_layers)
        self._d = d
        self._built = True

    # -------------------- public API --------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the DAX-CE (v3) feature map circuit for a single sample.

        Args:
            x (np.ndarray): input data of shape (d,), values in [0, 1].
        """
        d = int(x.shape[0])
        if (not self._built) or (self._d is not None and self._d != d):
            self._build_encoder(d)

        assert self._C is not None and self._row_info is not None
        Theta = self._C @ x  # (M,)

        idx = 0
        L, S, n = self.n_layers, self.n_phase_slots, self.n_qubits

        # Emit per-layer structure matching the row construction order
        for l in range(L):
            # selector uploads (RY)
            for q in range(n):
                theta = float(Theta[idx]); idx += 1
                qml.RY(phi=theta, wires=q)

            # entangler E1: CZ ring
            self._E1_CZ_ring()

            # contrast uploads (twirled RZ)
            for q in range(n):
                for s in range(S):
                    info = self._row_info[idx]
                    theta = float(Theta[idx]); idx += 1
                    self._HS_twirled_RZ(theta=theta, wire=q, label=info["B"])  # B^\u2020 RZ B

            # entangler E2: CNOT ring with alternating orientation
            self._E2_CNOT_ring(reverse=bool(l % 2))

            # echo uploads
            for q in range(n):
                theta = float(Theta[idx]); idx += 1
                self._RX_via_conjugation(theta=theta, wire=q)  # echo-1
            for q in range(n):
                theta = float(Theta[idx]); idx += 1
                qml.RY(phi=theta, wires=q)  # echo-2

        # correction tail (Option A) realized as small RZ rotations
        if self._corr_rows is not None and len(self._corr_rows) > 0:
            for _tail in self._corr_rows:
                theta = float(Theta[idx]); idx += 1
                w = int(_tail["wire"]) % n
                qml.RZ(phi=theta, wires=w)

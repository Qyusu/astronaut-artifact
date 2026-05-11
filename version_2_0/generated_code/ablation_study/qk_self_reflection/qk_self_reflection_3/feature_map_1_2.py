import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
from typing import List, Optional, Sequence, Tuple
import pennylane as qml


class CSCRAMFeatureMap(BaseFeatureMap):
    """C‑SCRAM: Clifford‑Scrambled Reuploading Diffuser (Refined).

    Deterministic, linear RY/RZ uploads with shallow Clifford scramblers
    surrounding a brickwork CZ entangler. Designed to be qubit-count agnostic
    and simulator-friendly. No trainable parameters, angles linear in inputs.

    Args:
        n_qubits (int): number of qubits.
        coverage_factor (float, optional): controls the number of reupload blocks
            via B = ceil(coverage_factor * F / (2*Q)). Default is 1.6, which
            gives B=6 for F=80 and Q=10.
        scrambler_cycle (Optional[Sequence[int]], optional): cycle of scrambler
            types per block, values in {0,1,2,3}. If None, defaults to
            (0, 1, 2, 3). These correspond to:
              0: H^{⊗Q}
              1: (S H)^{⊗Q}
              2: P_even · [(S H) on odd, H on even]
              3: P_odd  · [(S† H) on even, H on odd]
    """

    def __init__(
        self,
        n_qubits: int,
        coverage_factor: float = 1.6,
        scrambler_cycle: Optional[Sequence[int]] = None,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.coverage_factor: float = float(coverage_factor)
        cycle = (0, 1, 2, 3) if scrambler_cycle is None else tuple(int(c) for c in scrambler_cycle)
        self.scrambler_cycle: Tuple[int, ...] = cycle if len(cycle) > 0 else (0, 1, 2, 3)

        # caches for per-feature configuration
        self._stride_cache: Optional[Tuple[int, int]] = None  # (F, s)
        self._k_cache: Optional[Tuple[int, int]] = None       # (F, k)
        self._D_cache: Optional[Tuple[int, Tuple[int, ...]]] = None  # (F, D)

    def feature_map(self, x: np.ndarray) -> None:
        """Create the C‑SCRAM quantum feature map circuit.

        Args:
            x (np.ndarray): input data shape is (F,), values in [0, 1].
        """
        assert x.ndim == 1, "Input x must be a 1D array"
        F: int = int(x.shape[0])
        Q: int = self.n_qubits
        if Q <= 0:
            return

        # Determine number-theoretic indices for linear schedules
        s: int = self._pick_stride(F)
        k: int = self._pick_step_k(F)
        D: Tuple[int, ...] = self._choose_offsets(F)

        # Determine the number of reuploading blocks
        B: int = int(math.ceil(self.coverage_factor * F / (2 * Q)))
        B = max(B, 1)

        for b in range(B):
            # Linear modular offsets
            o_b: int = (k * b) % F
            d_b: int = D[b % len(D)]

            # Local linear uploads: RY(pi*x[sigma]) then RZ(pi*x[tau])
            for q in range(Q):
                sigma_bq = (o_b + s * q) % F
                tau_bq = (sigma_bq + d_b) % F
                qml.RY(phi=float(math.pi * x[sigma_bq]), wires=q)
                qml.RZ(phi=float(math.pi * x[tau_bq]), wires=q)

            # Conjugated brickwork entangler: C_b E_b C_b†
            scr_type: int = self.scrambler_cycle[b % len(self.scrambler_cycle)]
            self._apply_scrambler(scr_type=scr_type, inverse=False)
            self._apply_cz_brickwork(block_index=b)
            self._apply_scrambler(scr_type=scr_type, inverse=True)

    # ---------------------------- Helper methods ----------------------------
    @staticmethod
    def _gcd(a: int, b: int) -> int:
        return math.gcd(a, b)

    def _pick_stride(self, F: int) -> int:
        # Choose s ~ floor(F/11) that is coprime to F and not congruent to ±1 mod F
        if self._stride_cache is not None and self._stride_cache[0] == F:
            return self._stride_cache[1]
        start = max(2, F // 11)
        candidates = list(range(start, F)) + list(range(2, start))
        s = 2
        for cand in candidates:
            if cand in (1, F - 1):
                continue
            if self._gcd(cand, F) == 1:
                s = cand
                break
        self._stride_cache = (F, s)
        return s

    def _pick_step_k(self, F: int) -> int:
        # Prefer k=11 if coprime, else pick the smallest k>=3 coprime to F
        if self._k_cache is not None and self._k_cache[0] == F:
            return self._k_cache[1]
        preferred = 11
        if self._gcd(preferred, F) == 1:
            k = preferred
        else:
            k = 3
            while k < F and self._gcd(k, F) != 1:
                k += 1
            if k >= F:
                k = 1  # fallback (degenerate but defined)
        self._k_cache = (F, k)
        return k

    def _choose_offsets(self, F: int, m: int = 4) -> Tuple[int, ...]:
        # For F=80, use the recommended set
        if self._D_cache is not None and self._D_cache[0] == F:
            return self._D_cache[1]
        if F == 80:
            D = (13, 17, 19, 23)
            self._D_cache = (F, D)
            return D
        # Otherwise, pick up to m small offsets coprime to F
        small_primes = [3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37]
        D_list: List[int] = []
        for p in small_primes:
            if p < F and self._gcd(p, F) == 1:
                D_list.append(p)
            if len(D_list) >= m:
                break
        # Fallback if not enough primes found
        if len(D_list) < m:
            for d in range(2, F):
                if d not in D_list and self._gcd(d, F) == 1:
                    D_list.append(d)
                if len(D_list) >= m:
                    break
        D = tuple(D_list[:m]) if len(D_list) >= 1 else (1,)
        self._D_cache = (F, D)
        return D

    # ------------------------ Entangler: brickwork CZ ------------------------
    def _apply_cz_brickwork(self, block_index: int) -> None:
        Q = self.n_qubits
        if Q <= 1:
            return
        # even bonds
        for i in range(0, Q - 1, 2):
            qml.CZ(wires=[i, i + 1])
        # optional ring closure on odd blocks
        if (block_index % 2 == 1) and (Q > 2):
            qml.CZ(wires=[Q - 1, 0])
        # odd bonds
        for i in range(1, Q - 1, 2):
            qml.CZ(wires=[i, i + 1])

    # ---------------------- Clifford scrambler per block ---------------------
    def _apply_scrambler(self, scr_type: int, inverse: bool) -> None:
        Q = self.n_qubits
        if scr_type not in (0, 1, 2, 3):
            scr_type = 0

        # Define SWAP layers (single adjacent layer, no wrap)
        def P_even() -> None:
            for i in range(0, Q - 1, 2):
                qml.SWAP(wires=[i, i + 1])

        def P_odd() -> None:
            for i in range(1, Q - 1, 2):
                qml.SWAP(wires=[i, i + 1])

        # Local gate helpers
        def apply_SH_all() -> None:
            for q in range(Q):
                qml.S(wires=q)
                qml.H(wires=q)

        def apply_H_all() -> None:
            for q in range(Q):
                qml.H(wires=q)

        def apply_SH_odd_H_even() -> None:
            for q in range(Q):
                if q % 2 == 1:
                    qml.S(wires=q)
                    qml.H(wires=q)
                else:
                    qml.H(wires=q)

        def apply_SdgH_even_H_odd() -> None:
            for q in range(Q):
                if q % 2 == 0:
                    qml.adjoint(qml.S)(wires=q)
                    qml.H(wires=q)
                else:
                    qml.H(wires=q)

        # Inverses for local gates
        def apply_SH_all_dg() -> None:
            for q in range(Q):
                qml.H(wires=q)
                qml.adjoint(qml.S)(wires=q)

        def apply_SH_odd_H_even_dg() -> None:
            for q in range(Q):
                if q % 2 == 1:
                    qml.H(wires=q)
                    qml.adjoint(qml.S)(wires=q)
                else:
                    qml.H(wires=q)

        def apply_SdgH_even_H_odd_dg() -> None:
            for q in range(Q):
                if q % 2 == 0:
                    qml.H(wires=q)
                    qml.S(wires=q)
                else:
                    qml.H(wires=q)

        # Apply scrambler or its inverse
        if not inverse:
            if scr_type == 0:
                apply_H_all()
            elif scr_type == 1:
                apply_SH_all()
            elif scr_type == 2:
                apply_SH_odd_H_even()
                P_even()
            elif scr_type == 3:
                apply_SdgH_even_H_odd()
                P_odd()
        else:
            if scr_type == 0:
                apply_H_all()  # H is self-adjoint
            elif scr_type == 1:
                apply_SH_all_dg()
            elif scr_type == 2:
                P_even()  # SWAP is self-inverse
                apply_SH_odd_H_even_dg()
            elif scr_type == 3:
                P_odd()
                apply_SdgH_even_H_odd_dg()

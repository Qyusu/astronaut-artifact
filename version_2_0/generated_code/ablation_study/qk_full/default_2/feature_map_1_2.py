import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class PHLSQFMv12(BaseFeatureMap):
    """PHLS-QFM v1.2 — Topology‑Aware Canonical Paley–Hadamard Low‑Coherence
    Superposed Feature Map.

    Deterministic, non-trainable feature map using sparse Paley–Hadamard projections,
    ring/distance-2 entanglers, and lightweight topology-aware permutations. Works for any
    number of qubits and targets high accuracy for n_qubits=10.

    Args:
        n_qubits (int): number of qubits
        n_layers (int | None, optional): logical upload depth. If None, set to
            ceil(80 / (2 * n_qubits)) to keep total slots close to 80. Default None.
        gamma (float, optional): scale for Z-encoding angles. Default pi.
        eta (float, optional): scale for X-encoding angles. Default pi/2.
        fan_in (int, optional): number of nonzeros per sparse projection (in {3,4,6}).
            Default 6.
        perm_style (str, optional): permutation between layers: 'cyclic' (default) or
            'perfect'. 'perfect' uses bit-reversal if possible, else falls back to 'cyclic'.
        entangler (str, optional): entangler pattern: 'hybrid' (even layers ring, odd
            layers distance-2), 'ring', or 'ring_d2'. Default 'hybrid'.
        seed (int, optional): deterministic seed for Paley–Hadamard row scheduling. Default 23.
    """

    # Fixed constants
    INPUT_DIM: int = 80
    H_SIZE: int = 128  # Paley–Hadamard base size (>= INPUT_DIM, power of two)

    def __init__(
        self,
        n_qubits: int,
        n_layers: int | None = None,
        gamma: float = np.pi,
        eta: float = 0.5 * np.pi,
        fan_in: int = 6,
        perm_style: str = "cyclic",
        entangler: str = "hybrid",
        seed: int = 23,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = int(n_qubits)
        self.Q0: int = self.n_qubits  # use all qubits as work qubits
        # Depth heuristic to keep total slots ~ INPUT_DIM
        if n_layers is None:
            self.L0: int = max(2, int(np.ceil(self.INPUT_DIM / max(2, 2 * self.Q0))))
        else:
            self.L0: int = max(1, int(n_layers))
        self.gamma: float = float(gamma)
        self.eta: float = float(eta)
        self.fan_in: int = int(fan_in) if int(fan_in) in (3, 4, 6) else 6
        self.perm_style: str = str(perm_style)
        self.entangler: str = str(entangler)
        self.seed: int = int(seed)

        # Precompute Paley/Legendre chi (length 128). Use p=127 prime, pad one entry.
        self._chi: np.ndarray = self._paley_chi(self.H_SIZE)

    # ----------------------------- helpers ---------------------------------
    def _legendre(self, a: int, p: int) -> int:
        if a % p == 0:
            return 1
        # Euler's criterion
        return 1 if pow(a, (p - 1) // 2, p) == 1 else -1

    def _paley_chi(self, length: int) -> np.ndarray:
        # Build length-128 chi via Legendre symbol mod 127; append +1 for index 127
        p = 127
        chi = np.ones(length, dtype=float)
        for i in range(min(length, p)):
            chi[i] = float(self._legendre(i, p))
        if length > p:
            chi[p] = 1.0
            for i in range(p + 1, length):
                chi[i] = 1.0 if ((i - p) % 2 == 0) else -1.0
        return chi

    def _hadamard_row(self, n: int, r: int) -> np.ndarray:
        # Sylvester-Hadamard row r in {0..n-1} for n power of two
        row = np.empty(n, dtype=float)
        for c in range(n):
            row[c] = 1.0 if (bin((r & c)).count("1") % 2 == 0) else -1.0
        return row

    def _ph_row(self, idx: int) -> np.ndarray:
        # Paley–Hadamard signed row, pruned to first INPUT_DIM entries
        r = idx % self.H_SIZE
        h = self._hadamard_row(self.H_SIZE, r)
        v = self._chi * h
        return v[: self.INPUT_DIM]

    def _slot_index(self, layer: int, qpos: int, axis: int) -> int:
        # axis: 0 -> Z, 1 -> X
        return 2 * (layer * self.Q0 + qpos) + axis

    def _support_indices(self, u: int, f: int, alt: bool = False) -> List[int]:
        # Arithmetic progression supports with steps coprime to 80 to reduce overlaps
        # Different offsets/steps for alt=False/True to decorrelate Z/X channels
        base_offset = (11 * u + (7 if alt else 3)) % self.INPUT_DIM
        step = (79 - (2 * (u % 5)))  # gcd(step, 80)=1
        supp = [int((base_offset + j * step) % self.INPUT_DIM) for j in range(f)]
        # Ensure uniqueness within support (rare collisions if f small)
        uniq, seen = [], set()
        for s in supp:
            if s not in seen:
                uniq.append(s)
                seen.add(s)
        while len(uniq) < f:
            # fill deterministically if collision happened
            uniq.append((uniq[-1] + 1) % self.INPUT_DIM)
        return uniq

    def _sparse_linear(self, x: np.ndarray, row_vec: np.ndarray, u: int, f: int, alt: bool) -> float:
        supp = self._support_indices(u, f, alt=alt)
        val = 0.0
        for idx in supp:
            val += row_vec[idx] * x[idx]
        return float(val / np.sqrt(float(f)))

    def _permute_order(self, wires: List[int], style: str) -> List[int]:
        if style == "cyclic":
            return [wires[-1]] + wires[:-1] if len(wires) > 0 else []
        if style == "perfect":
            # Bit-reversal if power of two; else fallback to cyclic
            n = len(wires)
            if n and (n & (n - 1)) == 0:
                bits = int(np.log2(n))
                order = []
                for i in range(n):
                    rev = int(f"{i:0{bits}b}"[::-1], 2)
                    order.append(wires[rev])
                return order
            return self._permute_order(wires, "cyclic")
        return self._permute_order(wires, "cyclic")

    def _entangle(self, work: List[int], pattern: str, layer: int) -> None:
        if pattern == "hybrid":
            use = "ring" if (layer % 2 == 0) else "ring_d2"
        else:
            use = pattern
        n = len(work)
        if n <= 1:
            return
        if use in ("ring", "ring_d2"):
            # Nearest-neighbor ring
            for i in range(n):
                q1, q2 = work[i], work[(i + 1) % n]
                qml.CZ(wires=[q1, q2])
            if use == "ring_d2" and n >= 3:
                for i in range(n):
                    q1, q2 = work[i], work[(i + 2) % n]
                    qml.CZ(wires=[q1, q2])
        else:
            # Fallback to ring
            for i in range(n):
                q1, q2 = work[i], work[(i + 1) % n]
                qml.CZ(wires=[q1, q2])

    # --------------------------- circuit body -------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the PHLS-QFM v1.2 feature map circuit.
        The input data is a sample reduced to 80 features in [0,1].

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Prepare input vector length 80
        x = np.asarray(x, dtype=float).ravel()
        if x.size < self.INPUT_DIM:
            x = np.pad(x, (0, self.INPUT_DIM - x.size), mode="constant")
        elif x.size > self.INPUT_DIM:
            x = x[: self.INPUT_DIM]

        work_wires: List[int] = list(range(self.Q0))

        # Initialize in |0> then global Hadamards for balanced start
        for q in work_wires:
            qml.Hadamard(wires=q)

        # Layered encoding with permutations and entanglers
        for ell in range(self.L0):
            # Per-qubit local sparse Paley–Hadamard projections
            for qi, q in enumerate(work_wires):
                u_z = self._slot_index(layer=ell, qpos=qi, axis=0)
                u_x = self._slot_index(layer=ell, qpos=qi, axis=1)
                vz = self._ph_row(idx=(self.seed + 7 * u_z + 13 * (ell + 1)))
                vx = self._ph_row(idx=(self.seed + 5 * u_x + 19 * (ell + 1)))
                theta_z = self.gamma * self._sparse_linear(x, vz, u=u_z, f=self.fan_in, alt=False)
                theta_x = self.eta * self._sparse_linear(x, vx, u=u_x, f=self.fan_in, alt=True)
                qml.RZ(phi=theta_z, wires=q)
                qml.RX(phi=theta_x, wires=q)

            # Entangling block (topology-agnostic logical pattern)
            self._entangle(work_wires, self.entangler, ell)

            # Topology-aware lightweight permutation between layers
            if ell < self.L0 - 1 and self.Q0 >= 2:
                new_order = self._permute_order(work_wires, self.perm_style)
                qml.Permute(permutation=new_order, wires=work_wires)

        # Fixed output balancing
        for q in work_wires:
            qml.RY(phi=0.25 * np.pi, wires=q)

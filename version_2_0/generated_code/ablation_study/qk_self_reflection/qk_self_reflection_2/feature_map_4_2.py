import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Optional
import math


class HZZH2TapHISFeatureMap(BaseFeatureMap):
    """HZZH‑2Tap‑HIS: Interlaced H–RZ–CZ–H mixer with weak second tap and head‑indexed encoders.

    - Two‑sided encoders (pre/post mixer) using RX/RZ/RY with deterministic sparse ±1 banks.
    - Ancilla mixer follows a coin+shift walk: coin via ancilla RZ(δ1 <w,x>), shift via ancilla↔work CZs.
    - Fixed ancilla derangement (cyclic SWAPs) and a weak second H–RZ–H tap with disjoint banks.
    - All angles are linear in x. Circuit adapts to any n_qubits; defaults tuned for a 10‑qubit simulator.

    Args:
        n_qubits (int): Number of total qubits on the device.
        depth (int, optional): Number of encoder layers applied before and after the mixer. Defaults to 2.
        walk_reps (int, optional): Number of coin+shift repetitions inside the primary mixer. Defaults to 3.
        neighbor_degree (int, optional): Number of work neighbors per ancilla in the shift step. Defaults to 2.
        ancilla_qubits (Optional[int], optional): Number of ancilla qubits. If None, chosen deterministically. Defaults to None.
        delta1 (float, optional): Coin rotation scale for primary tap. Defaults to np.pi/3.
        delta3 (float, optional): Coin rotation scale for weak second tap. Defaults to np.pi/5.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int = 2,
        walk_reps: int = 3,
        neighbor_degree: int = 2,
        ancilla_qubits: Optional[int] = None,
        delta1: float = np.pi / 3,
        delta3: float = np.pi / 5,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # core hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.depth: int = int(max(1, depth))
        self.walk_reps: int = int(max(1, walk_reps))
        self.neighbor_degree: int = int(max(1, neighbor_degree))
        self.delta1: float = float(delta1)
        self.delta3: float = float(delta3)

        # choose ancilla count deterministically if not provided
        if ancilla_qubits is None:
            if self.n_qubits >= 6:
                m = 2
            elif self.n_qubits >= 3:
                m = 1
            else:
                m = 0
        else:
            m = max(0, int(ancilla_qubits))
        # ensure at least one work qubit remains if possible
        m = min(m, max(0, self.n_qubits - 1))
        self.m: int = m
        self.Q: int = max(0, self.n_qubits - self.m)  # work qubits

        # layer incommensurate scale cycle
        self.scale_cycle: List[float] = [1.0, np.sqrt(2) / 2.0, np.sqrt(3) / 2.0, np.sqrt(5) / 3.0]

        # input space setup
        self.input_dim: int = 80
        # smallest power of two >= 80 for Walsh rows
        self.D: int = 1
        while self.D < self.input_dim:
            self.D *= 2

        # number of base rows per axis; at least 8 for diversity
        self.B: int = max(8, self.Q if self.Q > 0 else 8)

        # construct Walsh-Hadamard matrix
        H = self._walsh_hadamard(self.D)  # (D, D) with entries in {+1, -1}

        # deterministic multi-scale sparsity choices
        self._ms_k_choices: List[int] = [3, 4, 9, 10, 11, 12]

        # build disjoint banks for work encoders t, s, u
        t_idxs = [(1 + i) % self.D for i in range(self.B)]
        s_idxs = [(1 + self.B + i) % self.D for i in range(self.B)]
        u_idxs = [(1 + 2 * self.B + i) % self.D for i in range(self.B)]
        self.bank_t = np.stack([self._sparsify_and_norm(H[idx, : self.input_dim], i) for i, idx in enumerate(t_idxs)], axis=0)
        self.bank_s = np.stack([self._sparsify_and_norm(H[idx, : self.input_dim], i + 37) for i, idx in enumerate(s_idxs)], axis=0)
        self.bank_u = np.stack([self._sparsify_and_norm(H[idx, : self.input_dim], i + 73) for i, idx in enumerate(u_idxs)], axis=0)

        # ancilla banks for primary and secondary taps (disjoint from work banks)
        self.anc_w1_rows: List[np.ndarray] = []
        self.anc_w2_rows: List[np.ndarray] = []
        if self.m > 0:
            base = 1 + 3 * self.B
            for a in range(self.m):
                r1 = H[(base + 2 * a) % self.D, : self.input_dim]
                r2 = H[(base + 2 * a + 1) % self.D, : self.input_dim]
                self.anc_w1_rows.append(self._sparsify_and_norm(r1, a + 101))
                self.anc_w2_rows.append(self._sparsify_and_norm(r2, a + 151))

        # stride for head-indexed shifts across encoder banks (coprime to B if possible)
        self._stride_r: int = self._largest_prime_less_than(self.B) if self.B > 2 else 1

    # ------------------------- helpers -------------------------
    def _walsh_hadamard(self, D: int) -> np.ndarray:
        H = np.array([[1]], dtype=int)
        while H.shape[0] < D:
            H = np.block([[H, H], [H, -H]])
        return H

    def _sparsify_and_norm(self, row: np.ndarray, seed_index: int) -> np.ndarray:
        k = self._ms_k_choices[seed_index % len(self._ms_k_choices)]
        pos = np.where(row > 0)[0]
        neg = np.where(row < 0)[0]
        chosen: List[int] = []
        # local picks from positives
        take_pos = min(k // 2, len(pos))
        if take_pos > 0:
            chosen.extend(pos[:take_pos].tolist())
        # global picks striding over negatives
        stride = max(1, self.input_dim // max(1, k))
        need = k - len(chosen)
        for j in range(need):
            if len(neg) > 0:
                chosen.append(neg[(j * stride) % len(neg)])
            else:
                chosen.append((j * stride) % self.input_dim)
        mask = np.zeros(self.input_dim, dtype=float)
        mask[np.array(chosen, dtype=int)] = 1.0
        sparse = np.where(mask > 0, row.astype(float), 0.0)
        l1 = float(np.sum(np.abs(sparse)))
        if l1 == 0.0:
            # fallback to uniform small support
            idxs = np.arange(min(k, self.input_dim))
            sparse = np.zeros(self.input_dim, dtype=float)
            sparse[idxs] = 1.0
            l1 = float(np.sum(np.abs(sparse)))
        return sparse / l1

    def _largest_prime_less_than(self, B: int) -> int:
        def is_prime(v: int) -> bool:
            if v < 2:
                return False
            if v % 2 == 0:
                return v == 2
            r = int(math.sqrt(v))
            for p in range(3, r + 1, 2):
                if v % p == 0:
                    return False
            return True
        for r in range(B - 1, 1, -1):
            if is_prime(r):
                return r
        return 1

    def _work_entangler(self, work_wires: List[int]) -> None:
        Q = len(work_wires)
        if Q <= 1:
            return
        # ring CZ
        for i in range(Q):
            q1 = work_wires[i]
            q2 = work_wires[(i + 1) % Q]
            qml.CZ(wires=[q1, q2])
        # distance-2 CZ if available
        if Q > 2:
            for i in range(Q):
                q1 = work_wires[i]
                q2 = work_wires[(i + 2) % Q]
                qml.CZ(wires=[q1, q2])

    def _ancilla_neighbors(self, a: int, work_wires: List[int]) -> List[int]:
        Q = len(work_wires)
        if Q == 0:
            return []
        s1 = 2
        while math.gcd(s1, Q) != 1 and s1 <= max(2, Q - 1):
            s1 += 1
        neighbors: List[int] = []
        start = (a * s1) % Q
        for d in range(self.neighbor_degree):
            q_idx = (start + d * s1) % Q
            neighbors.append(work_wires[q_idx])
        return neighbors

    def _ancilla_derangement(self, anc_wires: List[int]) -> None:
        # cyclic shift via SWAP chain
        m = len(anc_wires)
        if m <= 1:
            return
        for i in range(m - 1):
            qml.SWAP(wires=[anc_wires[i], anc_wires[i + 1]])

    # ------------------------- core circuit parts -------------------------
    def _apply_work_encoder_layer(self, x: np.ndarray, work_wires: List[int], layer: int) -> None:
        B = self.B
        sigma = (layer * self._stride_r) % B
        c0 = self.scale_cycle[layer % 4]
        c1 = self.scale_cycle[(layer + 1) % 4]
        c2 = self.scale_cycle[(layer + 2) % 4]
        for qi, w in enumerate(work_wires):
            idx = (qi + layer) % B
            t_vec = np.roll(self.bank_t[idx], sigma)
            s_vec = np.roll(self.bank_s[idx], sigma)
            u_vec = np.roll(self.bank_u[idx], sigma)
            dot_t = float(np.dot(t_vec, x))
            dot_s = float(np.dot(s_vec, x))
            dot_u = float(np.dot(u_vec, x))
            theta_x = (np.pi / 2.0) * c0 * dot_t
            theta_z = np.pi * c1 * dot_s
            theta_y = (np.pi / np.sqrt(2.0)) * c2 * dot_u
            qml.RX(phi=theta_x, wires=w)
            qml.RZ(phi=theta_z, wires=w)
            qml.RY(phi=theta_y, wires=w)

    def _apply_primary_mixer(self, x: np.ndarray, anc_wires: List[int], work_wires: List[int]) -> None:
        if len(anc_wires) == 0:
            return
        # H^{\otimes m}
        for a_w in anc_wires:
            qml.Hadamard(wires=a_w)
        # (S · C)^N
        for _ in range(self.walk_reps):
            # Coin: ancilla RZ with linear phases
            for a, a_w in enumerate(anc_wires):
                phi = float(self.delta1 * float(np.dot(self.anc_w1_rows[a], x)))
                qml.RZ(phi=phi, wires=a_w)
            # Shift: ancilla↔work CZs (no ancilla–ancilla coupling)
            for a, a_w in enumerate(anc_wires):
                for q_w in self._ancilla_neighbors(a, work_wires):
                    qml.CZ(wires=[a_w, q_w])
        # H^{\otimes m}
        for a_w in anc_wires:
            qml.Hadamard(wires=a_w)

    def _apply_second_tap(self, x: np.ndarray, anc_wires: List[int]) -> None:
        if len(anc_wires) == 0:
            return
        # H · RZ(weak) · H per ancilla
        for a_w in anc_wires:
            qml.Hadamard(wires=a_w)
        for a, a_w in enumerate(anc_wires):
            phi2 = float(self.delta3 * float(np.dot(self.anc_w2_rows[a], x)))
            qml.RZ(phi=phi2, wires=a_w)
        for a_w in anc_wires:
            qml.Hadamard(wires=a_w)

    # ------------------------- feature map -------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the HZZH‑2Tap‑HIS feature map circuit.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # ensure correct shape: pad/truncate deterministically
        x = np.asarray(x, dtype=float).reshape(-1)
        if x.size != self.input_dim:
            if x.size < self.input_dim:
                x = np.pad(x, (0, self.input_dim - x.size), mode="constant")
            else:
                x = x[: self.input_dim]

        anc_wires = list(range(self.m))
        work_wires = list(range(self.m, self.m + self.Q))

        # Pre-encoder
        for layer in range(self.depth):
            self._work_entangler(work_wires=work_wires)
            self._apply_work_encoder_layer(x=x, work_wires=work_wires, layer=layer)

        # Mixer: M(x) = M2 · Π_A · H (S·C)^N H
        if self.m > 0:
            self._apply_primary_mixer(x=x, anc_wires=anc_wires, work_wires=work_wires)
            self._ancilla_derangement(anc_wires=anc_wires)
            self._apply_second_tap(x=x, anc_wires=anc_wires)

        # Post-encoder
        for layer in range(self.depth):
            self._work_entangler(work_wires=work_wires)
            self._apply_work_encoder_layer(x=x, work_wires=work_wires, layer=layer)

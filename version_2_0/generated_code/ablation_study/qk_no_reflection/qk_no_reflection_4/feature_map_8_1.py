import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class HyMiAFDFTFeatureMap(BaseFeatureMap):
    """HyMi-AF-DF-T Feature Map

    Hybrid CZ/CNOT Parity Mixer with Asymmetric T-Enriched Frames and
    Full Difference-Family Pairing.

    Depth scales by blocks; angles are linear functions of the 80-D input.

    Args:
        n_qubits (int): number of qubits
        n_blocks (int, optional): number of compute–deposit–uncompute blocks. Defaults to 6.
        rzz_epsilon_scale (float, optional): small ZZ-coupling scale for odd blocks. Defaults to np.pi/64.
    """

    def __init__(self, n_qubits: int, n_blocks: int = 6, rzz_epsilon_scale: float = np.pi / 64.0) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        self.n_qubits: int = n_qubits
        self.n_blocks: int = int(n_blocks)
        self.rzz_epsilon_scale: float = float(rzz_epsilon_scale)

        # Fixed constants per design
        self._golden_ratio: float = (1.0 + np.sqrt(5.0)) / 2.0
        self._delta_full: List[int] = [
            1, 3, 7, 9, 11, 13, 17, 19, 21, 23, 27, 29, 31, 33, 37, 39,
            41, 43, 47, 49, 51, 53, 57, 59, 61, 63, 67, 69, 71, 73, 77, 79
        ]
        # Frame pair library (C_{L}, C_{R}) per block
        self._frame_pairs: List[Tuple[str, str]] = [
            ("I", "H"), ("H", "S"), ("S", "HS"), ("HS", "SH"), ("SH", "I"),
            ("HT", "TH"), ("TH", "ST"), ("ST", "TS"), ("TS", "HT")
        ]

    # ----------------------- helper utilities -----------------------
    @staticmethod
    def _mod80(idx: int) -> int:
        return int(idx % 80)

    @staticmethod
    def _walsh_signs(r: int) -> Tuple[int, int]:
        # 4 balanced 2-term patterns
        patterns = {
            0: (1, 1),
            1: (1, -1),
            2: (-1, 1),
            3: (-1, -1),
        }
        return patterns[r & 3]

    def _apply_frame(self, name: str, dagger: bool, wires: List[int]) -> None:
        # name is a concatenation of letters in {I,H,S,T} like "HS", "TH".
        if name == "I":
            return
        ops = list(name)  # sequence of single-qubit ops in given order

        def _apply_op(letter: str, w: int, inv: bool) -> None:
            if letter == "H":
                if inv:
                    # H is self-adjoint
                    qml.Hadamard(wires=w)
                else:
                    qml.Hadamard(wires=w)
            elif letter == "S":
                if inv:
                    qml.adjoint(qml.S)(wires=w)
                else:
                    qml.S(wires=w)
            elif letter == "T":
                if inv:
                    qml.adjoint(qml.T)(wires=w)
                else:
                    qml.T(wires=w)
            else:
                # treat unknown as identity
                return

        if not dagger:
            for w in wires:
                for letter in ops:
                    _apply_op(letter=letter, w=w, inv=False)
        else:
            # apply inverse in reverse order
            for w in wires:
                for letter in reversed(ops):
                    _apply_op(letter=letter, w=w, inv=True)

    def _cz_brick(self, b: int) -> None:
        # Alternating brickwork of CZ; ring closure on odd blocks
        Q = self.n_qubits
        if Q < 2:
            return
        if b % 2 == 0:
            # even layer: (0,1), (2,3), ...
            for i in range(0, Q - 1, 2):
                qml.CZ(wires=[i, i + 1])
        else:
            # odd layer: (1,2), (3,4), ..., with ring (Q-1,0)
            for i in range(1, Q - 1, 2):
                qml.CZ(wires=[i, i + 1])
            if Q > 2:
                qml.CZ(wires=[Q - 1, 0])

    def _topology_edges(self, topology: str) -> List[Tuple[int, int]]:
        Q = self.n_qubits
        edges: List[Tuple[int, int]] = []
        if Q < 2:
            return edges

        if topology == "ring":
            # two-layer ring: even bonds, then odd bonds with wrap
            for i in range(0, Q - 1, 2):
                edges.append((i, i + 1))
            for i in range(1, Q - 1, 2):
                edges.append((i, i + 1))
            edges.append((Q - 1, 0))
        elif topology == "ladder":
            # simple chain
            for i in range(Q - 1):
                edges.append((i, i + 1))
        elif topology == "butterfly":
            # approximate butterfly via doubling strides
            d = 1
            while d < Q:
                added = set()
                for q in range(Q):
                    t = (q + d) % Q
                    a, b = (q, t) if q < t else (t, q)
                    if a != b and (a, b) not in added:
                        edges.append((a, b))
                        added.add((a, b))
                d *= 2
        else:
            # fallback to ring
            return self._topology_edges("ring")
        return edges

    def _apply_mixer(self, b: int, gate: str) -> List[Tuple[int, int]]:
        # gate in {"CZ","CNOT"}; topology cycles with b mod 3
        topo_sel = ["ring", "butterfly", "ladder"][b % 3]
        edges = self._topology_edges(topo_sel)
        if gate == "CZ":
            for (u, v) in edges:
                qml.CZ(wires=[u, v])
        else:
            for (u, v) in edges:
                qml.CNOT(wires=[u, v])
        return edges

    # ----------------------- main feature map -----------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the HyMi-AF-DF-T quantum feature map circuit.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        Q = self.n_qubits
        wires = list(range(Q))
        if Q == 0:
            return

        # Precompute constants
        pi = float(np.pi)
        inv_sqrt2 = 1.0 / np.sqrt(2.0)
        inv_sqrt3 = 1.0 / np.sqrt(3.0)
        phi = self._golden_ratio

        for b in range(self.n_blocks):
            # Schedules per block
            s1_list = [7, 11, 13, 17, 9]
            s2_list = [9, 13, 17, 7, 11]
            s3_list = [11, 17, 7, 9, 13]
            s1 = s1_list[b % 5]
            s2 = s2_list[b % 5]
            s3 = s3_list[b % 5]
            o = 11 * b
            op = 13 * b
            od = 17 * b

            def sigma(q: int) -> int:
                return self._mod80(o + q * s1)

            def tau(q: int) -> int:
                return self._mod80(o + 23 + q * s1)

            def tau2(q: int) -> int:
                return self._mod80(o + 37 + q * s1)

            def sigma2(q: int) -> int:
                return self._mod80(op + q * s2)

            def tau_p(q: int) -> int:
                return self._mod80(op + 41 + q * s2)

            def sigma3(q: int) -> int:
                return self._mod80(od + q * s3)

            # 1) Diffusion scaffold: H^⊗Q -> brick CZ -> H^⊗Q
            for q in wires:
                qml.Hadamard(wires=q)
            self._cz_brick(b=b)
            for q in wires:
                qml.Hadamard(wires=q)

            # 2) Channel-1 linear upload RY(π x_sigma) -> RZ(π x_tau)
            for q in wires:
                qml.RY(phi=pi * float(x[sigma(q)]), wires=q)
                qml.RZ(phi=pi * float(x[tau(q)]), wires=q)

            # 3) Alternating RX micro-upload (pre): odd blocks on odd wires
            if b % 2 == 1:
                for q in wires:
                    if q % 2 == 1:
                        qml.RX(phi=pi * inv_sqrt3 * float(x[sigma3(q)]), wires=q)

            # 4) Hybrid parity injection via compute–deposit–uncompute
            # mixer selection
            if b % 2 == 0:
                mixer_gate = "CZ"
            else:
                mixer_gate = "CNOT"
            # apply compute mixer U_M
            edges_used = self._apply_mixer(b=b, gate=mixer_gate)

            # asymmetric frames
            C_L, C_R = self._frame_pairs[b % len(self._frame_pairs)]
            self._apply_frame(name=C_L, dagger=False, wires=wires)

            # deposits
            # a) RZ per-wire with pair subset mod 4 and Walsh signs
            delta_b = self._delta_full[b % len(self._delta_full)]
            for q in wires:
                if (q % 4) == (b % 4):
                    i_idx = self._mod80(op + q * s2)
                    j_idx = self._mod80(i_idx + delta_b)
                    sgn1, sgn2 = self._walsh_signs((b + q) % 4)
                    theta = sgn1 * float(x[i_idx]) + sgn2 * float(x[j_idx])
                    qml.RZ(phi=pi * theta, wires=q)
                else:
                    qml.RZ(phi=pi * float(x[tau2(q)]), wires=q)

            # b) sparse tiny RZZ on odd blocks using selected CNOT mixer edges
            if (b % 2 == 1) and len(edges_used) > 0:
                # deterministic sparse subset: first 4*G edges
                L = len(edges_used)
                G = max(1, L // 8)  # group count
                sel_edges = edges_used[: 4 * G]
                oR_b = (29 + 13 * b) % 80
                for g in range(G):
                    a_idx = self._mod80(oR_b + g * s2)
                    b_idx = self._mod80(a_idx + delta_b)
                    c_idx = self._mod80(a_idx + 2 * delta_b)
                    d_idx = self._mod80(a_idx + 3 * delta_b)
                    thetas = [
                        float(x[a_idx]) + float(x[b_idx]),
                        float(x[c_idx]) + float(x[d_idx]),
                        - (float(x[a_idx]) + float(x[d_idx])),
                        - (float(x[c_idx]) + float(x[b_idx]))
                    ]
                    for k in range(4):
                        epos = 4 * g + k
                        if epos >= len(sel_edges):
                            break
                        (u, v) = sel_edges[epos]
                        qml.IsingZZ(phi=self.rzz_epsilon_scale * thetas[k], wires=[u, v])

            # apply right frame adjoint and uncompute mixer U_M^† (self-inverse)
            self._apply_frame(name=C_R, dagger=True, wires=wires)
            # U_M^† (CZ and CNOT are self-inverse; reapply same sequence)
            edges_unused = self._apply_mixer(b=b, gate=mixer_gate)
            _ = edges_unused  # silence linters

            # 5) Channel-2 linear upload
            for q in wires:
                qml.RY(phi=pi * inv_sqrt2 * float(x[sigma2(q)]), wires=q)
                qml.RZ(phi=pi * (1.0 / phi) * float(x[tau_p(q)]), wires=q)

            # 6) Alternating RX micro-upload (post): even blocks on even wires
            if b % 2 == 0:
                for q in wires:
                    if q % 2 == 0:
                        qml.RX(phi=pi * inv_sqrt3 * float(x[sigma3(q)]), wires=q)

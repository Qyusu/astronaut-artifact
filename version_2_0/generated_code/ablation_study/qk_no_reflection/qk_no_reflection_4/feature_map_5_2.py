import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class AFPaMDFDiffusionPlusFeatureMap(BaseFeatureMap):
    """AF-PaM-DF-Diffusion+ feature map.

    Asymmetric-Framed Single-Mixer with Difference-Family Pairing and
    Data-Linear Diffusion Micro-Deposits.

    The circuit is qubit-agnostic and adapts to any number of qubits.

    Args:
        n_qubits (int): number of qubits
        n_blocks (int, optional): number of circuit blocks (depth). Defaults to 10.
    """

    def __init__(self, n_qubits: int, n_blocks: int = 10) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_blocks: int = int(n_blocks) if n_blocks is not None else 10

        # fixed constants
        self._pi: float = float(np.pi)
        self._phi_golden: float = float((1.0 + np.sqrt(5.0)) / 2.0)
        self._gamma_rx: float = float(np.pi / np.sqrt(3.0))  # RX micro-upload scale
        self._ry_scale_ch2: float = float(np.pi / np.sqrt(2.0))  # channel-2 RY scale
        self._rz_scale_ch2: float = float(np.pi / self._phi_golden)  # channel-2 RZ scale
        self._eps_kappa: float = float(np.pi / np.sqrt(8.0))  # diffusion pre-CZ micro-deposit
        self._eps_lambda: float = float(np.pi / 3.0)  # diffusion post-CZ micro-deposit

        # stride cycles (modulo 5)
        self._s1_cycle: List[int] = [7, 11, 13, 17, 9]
        self._s2_cycle: List[int] = [9, 13, 17, 7, 11]
        self._s3_cycle: List[int] = [11, 17, 7, 9, 13]

        # diffusion micro-deposit stride cycles (modulo 5), disjoint from above
        self._skappa_cycle: List[int] = [19, 23, 29, 31, 37]
        self._slambda_cycle: List[int] = [23, 29, 31, 37, 19]

        # delta cycle (length 16), all coprime to 80
        self._delta_cycle: List[int] = [
            1, 3, 7, 9, 11, 13, 17, 19, 21, 23, 27, 29, 31, 33, 37, 39
        ]

        # frame cycle pairs (C_L, C_R) for b mod 5
        self._frame_pairs: List[Tuple[str, str]] = [
            ("I", "H"),
            ("H", "S"),
            ("S", "HS"),
            ("HS", "SH"),
            ("SH", "I"),
        ]

    # ----------------------------- helpers ---------------------------------
    def _idx80(self, k: int) -> int:
        return int(k % 80)

    def _val(self, x: np.ndarray, k: int) -> float:
        return float(x[self._idx80(k)])

    def _s_params(self, b: int) -> Tuple[int, int, int]:
        s1_b = self._s1_cycle[b % 5]
        s2_b = self._s2_cycle[b % 5]
        s3_b = self._s3_cycle[b % 5]
        return s1_b, s2_b, s3_b

    def _offsets(self, b: int) -> Tuple[int, int, int]:
        # o_b, o'_b, o"_b
        return 11 * b, 13 * b, 17 * b

    def _kappa_lambda_params(self, b: int) -> Tuple[int, int, int, int]:
        # offsets oκ_b=(5+21 b), oλ_b=(9+25 b)
        ok_b = (5 + 21 * b)  # mod handled by _val
        ol_b = (9 + 25 * b)
        sk_b = self._skappa_cycle[b % 5]
        sl_b = self._slambda_cycle[b % 5]
        return ok_b, sk_b, ol_b, sl_b

    def _apply_frame(self, label: str, wire: int, dagger: bool = False) -> None:
        # frames from {I, H, S, HS, SH}
        def _H(w: int) -> None:
            qml.H(wires=w)

        def _S(w: int) -> None:
            qml.S(wires=w)

        def _Sdg(w: int) -> None:
            qml.adjoint(qml.S)(wires=w)

        if label == "I":
            return

        if not dagger:
            if label == "H":
                _H(wire)
            elif label == "S":
                _S(wire)
            elif label == "HS":
                _H(wire)
                _S(wire)
            elif label == "SH":
                _S(wire)
                _H(wire)
        else:
            if label == "H":
                _H(wire)  # H is self-inverse
            elif label == "S":
                _Sdg(wire)
            elif label == "HS":
                # (HS)^\dagger = S^\dagger H
                _Sdg(wire)
                _H(wire)
            elif label == "SH":
                # (SH)^\dagger = H S^\dagger
                _H(wire)
                _Sdg(wire)

    def _apply_cz_brick(self, b: int) -> None:
        Q = self.n_qubits
        if Q < 2:
            return
        if b % 2 == 0:
            # even b: (0,1), (2,3), ...
            for q in range(0, Q - 1, 2):
                qml.CZ(wires=[q, q + 1])
        else:
            # odd b: (1,2), (3,4), ..., plus ring closure (Q-1,0)
            for q in range(1, Q - 1, 2):
                qml.CZ(wires=[q, q + 1])
            qml.CZ(wires=[Q - 1, 0])

    def _apply_diffusion_star(self, b: int, x: np.ndarray) -> None:
        # D_b^*(x) = H^{⊗Q} · (∏ RZ(ε x_{κ_b(q)})) · CZ_brick^{(b)} · (∏ RZ(ε' x_{λ_b(q)})) · H^{⊗Q}
        ok_b, sk_b, ol_b, sl_b = self._kappa_lambda_params(b)
        # entry H layer
        for q in range(self.n_qubits):
            qml.H(wires=q)
        # micro-deposit before CZ
        for q in range(self.n_qubits):
            kappa = ok_b + q * sk_b
            qml.RZ(phi=self._eps_kappa * self._val(x, kappa), wires=q)
        # CZ brickwork
        self._apply_cz_brick(b=b)
        # micro-deposit after CZ
        for q in range(self.n_qubits):
            lamb = ol_b + q * sl_b
            qml.RZ(phi=self._eps_lambda * self._val(x, lamb), wires=q)
        # exit H layer
        for q in range(self.n_qubits):
            qml.H(wires=q)

    def _apply_channel1(self, b: int, x: np.ndarray) -> None:
        s1_b, _, _ = self._s_params(b)
        o_b, _, _ = self._offsets(b)
        for q in range(self.n_qubits):
            sig = o_b + q * s1_b
            tau = o_b + 23 + q * s1_b
            qml.RY(phi=self._pi * self._val(x, sig), wires=q)
            qml.RZ(phi=self._pi * self._val(x, tau), wires=q)

    def _apply_channel2(self, b: int, x: np.ndarray) -> None:
        _, s2_b, _ = self._s_params(b)
        _, op_b, _ = self._offsets(b)
        for q in range(self.n_qubits):
            sig2 = op_b + q * s2_b
            taup = op_b + 41 + q * s2_b
            qml.RY(phi=self._ry_scale_ch2 * self._val(x, sig2), wires=q)
            qml.RZ(phi=self._rz_scale_ch2 * self._val(x, taup), wires=q)

    def _apply_rx_pre(self, b: int, x: np.ndarray) -> None:
        # pre only if b is odd, on odd wires
        if b % 2 == 1:
            _, _, s3_b = self._s_params(b)
            _, _, opp_b = self._offsets(b)
            for q in range(self.n_qubits):
                if q % 2 == 1:
                    sig3 = opp_b + q * s3_b
                    qml.RX(phi=self._gamma_rx * self._val(x, sig3), wires=q)

    def _apply_rx_post(self, b: int, x: np.ndarray) -> None:
        # post only if b is even, on even wires
        if b % 2 == 0:
            _, _, s3_b = self._s_params(b)
            _, _, opp_b = self._offsets(b)
            for q in range(self.n_qubits):
                if q % 2 == 0:
                    sig3 = opp_b + q * s3_b
                    qml.RX(phi=self._gamma_rx * self._val(x, sig3), wires=q)

    def _mixer_pairs(self, b: int) -> List[Tuple[int, int]]:
        Q = self.n_qubits
        pairs: List[Tuple[int, int]] = []
        if Q < 2:
            return pairs
        mode = b % 3  # 0: ring, 1: butterfly, 2: ladder
        if mode == 0:
            # ring
            for q in range(Q):
                pairs.append((q, (q + 1) % Q))
        elif mode == 1:
            # butterfly: across halves
            m = Q // 2 if Q > 1 else 1
            seen = set()
            for q in range(Q):
                t = (q + m) % Q
                u, v = (q, t) if q < t else (t, q)
                if u != v and (u, v) not in seen:
                    pairs.append((u, v))
                    seen.add((u, v))
        else:
            # ladder: gap-2 non-overlapping pairs
            used = set()
            for q in range(Q):
                t = (q + 2) % Q
                if q != t and q not in used and t not in used:
                    pairs.append((q, t))
                    used.add(q)
                    used.add(t)
        return pairs

    def _apply_mixer(self, b: int, dagger: bool = False) -> None:
        # CZ-based mixer; CZ is self-inverse; reverse order for dagger
        pairs = self._mixer_pairs(b)
        iterable = reversed(pairs) if dagger else pairs
        for (u, v) in iterable:
            qml.CZ(wires=[u, v])

    def _apply_parity_compute_uncompute(self, b: int, x: np.ndarray) -> None:
        # Compute: U_M^{(b)} then C_{b,L}
        self._apply_mixer(b=b, dagger=False)
        C_L, C_R = self._frame_pairs[b % 5]
        for q in range(self.n_qubits):
            self._apply_frame(label=C_L, wire=q, dagger=False)

        # Deposit RZ with pair subset and difference-family pairing
        s1_b, s2_b, _ = self._s_params(b)
        o_b, op_b, _ = self._offsets(b)
        delta_b = self._delta_cycle[b % 16]

        for q in range(self.n_qubits):
            in_pair = (q % 4) == (b % 4)
            if in_pair:
                i_bq = op_b + q * s2_b
                j_bq = i_bq + delta_b
                # Walsh row r = (b + q) mod 4 -> (1,1), (1,-1), (-1,1), (-1,-1)
                r = (b + q) % 4
                walsh = ((1, 1), (1, -1), (-1, 1), (-1, -1))
                sgn1, sgn2 = walsh[r]
                theta = sgn1 * self._val(x, i_bq) + sgn2 * self._val(x, j_bq)
                qml.RZ(phi=self._pi * theta, wires=q)
            else:
                tau2 = o_b + 37 + q * s1_b
                qml.RZ(phi=self._pi * self._val(x, tau2), wires=q)

        # Apply C_{b,R}^\dagger
        for q in range(self.n_qubits):
            self._apply_frame(label=C_R, wire=q, dagger=True)

        # Uncompute: U_M^{(b)\dagger}
        self._apply_mixer(b=b, dagger=True)

    # --------------------------- main circuit -------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create quantum circuit of feature map.
        The input data is a sample of MNIST image data. It is decomposed into 80 features by PCA.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        for b in range(self.n_blocks):
            # 1) Diffusion with data-linear micro-deposits
            self._apply_diffusion_star(b=b, x=x)
            # 2) Channel-1 (π) upload
            self._apply_channel1(b=b, x=x)
            # 3) Alternating RX pre (odd b on odd wires)
            self._apply_rx_pre(b=b, x=x)
            # 4) Compute–uncompute parity with asymmetric global frames and single mixer
            self._apply_parity_compute_uncompute(b=b, x=x)
            # 5) Channel-2 (incommensurate scales)
            self._apply_channel2(b=b, x=x)
            # 6) Alternating RX post (even b on even wires)
            self._apply_rx_post(b=b, x=x)

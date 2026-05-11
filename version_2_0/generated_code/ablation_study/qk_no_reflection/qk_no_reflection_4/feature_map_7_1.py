import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple


class AFCZPaMDFFeatureMap(BaseFeatureMap):
    """AF-CZ-PaM-DF feature map class.

    Asymmetric-Framed CZ Parity Mixer with Difference-Family Pairing.
    Designed to be qubit-agnostic and data-agnostic (linear, non-trainable angles).

    Args:
        n_qubits (int): number of qubits
        n_blocks (int, optional): number of encoding blocks (circuit depth control). Defaults to 4.
        global_scale (float, optional): global scaling for all feature angles. Defaults to 1.0.
    """

    def __init__(self, n_qubits: int, n_blocks: int = 4, global_scale: float = 1.0) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.n_blocks: int = int(n_blocks)
        self.global_scale: float = float(global_scale)

        # fixed constants (design-specific)
        self._phi: float = (1.0 + np.sqrt(5.0)) / 2.0  # golden ratio
        self._s1_cycle: List[int] = [7, 11, 13, 17, 9]
        self._s2_cycle: List[int] = [9, 13, 17, 7, 11]
        self._s3_cycle: List[int] = [11, 17, 7, 9, 13]
        self._delta_cycle: List[int] = [1, 3, 7, 9, 11, 13, 17, 19, 21, 23, 27, 29, 31, 33, 37, 39]
        self._frame_pairs: List[Tuple[str, str]] = [
            ("I", "H"),
            ("H", "S"),
            ("S", "HS"),
            ("HS", "SH"),
            ("SH", "I"),
        ]

    # ------------------------------- helper utilities -------------------------------
    def _apply_frame(self, name: str, dagger: bool = False) -> None:
        """Apply global single-qubit frame on all wires.

        Frames: I, H, S, HS, SH. dagger applies the inverse.
        """
        for w in range(self.n_qubits):
            if not dagger:
                if name == "I":
                    pass
                elif name == "H":
                    qml.H(wires=w)
                elif name == "S":
                    qml.S(wires=w)
                elif name == "HS":
                    qml.H(wires=w)
                    qml.S(wires=w)
                elif name == "SH":
                    qml.S(wires=w)
                    qml.H(wires=w)
            else:
                if name == "I":
                    pass
                elif name == "H":
                    qml.H(wires=w)  # H is self-adjoint
                elif name == "S":
                    qml.adjoint(qml.S)(wires=w)
                elif name == "HS":
                    # (HS)^† = S^† H
                    qml.adjoint(qml.S)(wires=w)
                    qml.H(wires=w)
                elif name == "SH":
                    # (SH)^† = H S^†
                    qml.H(wires=w)
                    qml.adjoint(qml.S)(wires=w)

    def _cz_pair(self, a: int, b: int) -> None:
        if self.n_qubits >= 2:
            qml.CZ(wires=[a % self.n_qubits, b % self.n_qubits])

    def _brick_layer(self, start: int, ring_close: bool) -> None:
        """Nearest-neighbor CZ brickwork layer.
        start=0 -> pairs (0,1),(2,3),...
        start=1 -> pairs (1,2),(3,4),... and if ring_close add (Q-1,0).
        """
        Q = self.n_qubits
        if Q < 2:
            return
        for a in range(start, Q - 1, 2):
            self._cz_pair(a, a + 1)
        if ring_close and (Q % 2 == 0 or start == 1):
            # ring closure connects last and first if using odd-start brick
            self._cz_pair(Q - 1, 0)

    def _mixer_ring(self) -> None:
        """Two-layer even/odd ring CZ mixer."""
        Q = self.n_qubits
        if Q < 2:
            return
        # layer 1: (0,1),(2,3),...
        for a in range(0, Q - 1, 2):
            self._cz_pair(a, a + 1)
        # layer 2: (1,2),(3,4),..., plus ring closure (Q-1,0)
        for a in range(1, Q - 1, 2):
            self._cz_pair(a, a + 1)
        self._cz_pair(Q - 1, 0)

    def _mixer_ladder(self) -> None:
        """Chain CZ mixer: (0,1),(1,2),..."""
        Q = self.n_qubits
        if Q < 2:
            return
        for a in range(0, Q - 1):
            self._cz_pair(a, a + 1)

    def _mixer_butterfly(self) -> None:
        """Butterfly CZ mixer with distances 2^ell mod Q."""
        Q = self.n_qubits
        if Q < 2:
            return
        d = 1
        while d < Q:
            seen = set()
            for a in range(Q):
                b = (a + d) % Q
                if a == b:
                    continue
                p = (min(a, b), max(a, b))
                if p in seen:
                    continue
                seen.add(p)
                self._cz_pair(a, b)
            d <<= 1

    def _apply_mixer(self, mix_type: int) -> None:
        if mix_type == 0:
            self._mixer_ring()
        elif mix_type == 1:
            self._mixer_butterfly()
        else:
            self._mixer_ladder()

    # ------------------------------ index schedules ------------------------------
    def _schedules(self, b: int) -> Tuple[int, int, int, int, int, int, int]:
        s1 = self._s1_cycle[b % 5]
        s2 = self._s2_cycle[b % 5]
        s3 = self._s3_cycle[b % 5]
        ob = 11 * b
        op = 13 * b
        opp = 17 * b
        dlt = self._delta_cycle[b % 16]
        return s1, s2, s3, ob, op, opp, dlt

    # ------------------------------ encoding channels ------------------------------
    def _channel1(self, b: int, x: np.ndarray) -> None:
        Q = self.n_qubits
        F = int(x.shape[0])
        s1, _, _, ob, _, _, _ = self._schedules(b)
        for q in range(Q):
            idx_sigma = (ob + q * s1) % F
            idx_tau = (ob + 23 + q * s1) % F
            qml.RY(phi=self.global_scale * np.pi * x[idx_sigma], wires=q)
            qml.RZ(phi=self.global_scale * np.pi * x[idx_tau], wires=q)

    def _channel2(self, b: int, x: np.ndarray) -> None:
        Q = self.n_qubits
        F = int(x.shape[0])
        _, s2, _, _, op, _, _ = self._schedules(b)
        for q in range(Q):
            idx_sigma2 = (op + q * s2) % F
            idx_tau_p = (op + 41 + q * s2) % F
            qml.RY(phi=self.global_scale * (np.pi / np.sqrt(2.0)) * x[idx_sigma2], wires=q)
            qml.RZ(phi=self.global_scale * (np.pi / self._phi) * x[idx_tau_p], wires=q)

    def _rx_micro_pre(self, b: int, x: np.ndarray) -> None:
        # apply on odd wires if b is odd
        if b % 2 == 1:
            Q = self.n_qubits
            F = int(x.shape[0])
            _, _, s3, _, _, opp, _ = self._schedules(b)
            for q in range(Q):
                if q % 2 == 1:
                    idx = (opp + q * s3) % F
                    qml.RX(phi=self.global_scale * (np.pi / np.sqrt(3.0)) * x[idx], wires=q)

    def _rx_micro_post(self, b: int, x: np.ndarray) -> None:
        # apply on even wires if b is even
        if b % 2 == 0:
            Q = self.n_qubits
            F = int(x.shape[0])
            _, _, s3, _, _, opp, _ = self._schedules(b)
            for q in range(Q):
                if q % 2 == 0:
                    idx = (opp + q * s3) % F
                    qml.RX(phi=self.global_scale * (np.pi / np.sqrt(3.0)) * x[idx], wires=q)

    def _pair_theta(self, b: int, q: int, x: np.ndarray) -> float:
        """Balanced two-term pairing theta with Walsh-like signs."""
        F = int(x.shape[0])
        _, s2, _, _, op, _, dlt = self._schedules(b)
        i_idx = (op + q * s2) % F
        j_idx = (i_idx + dlt) % F
        r = (b + q) % 4
        # signs per Walsh row r
        if r == 0:
            s1, s2s = 1.0, 1.0
        elif r == 1:
            s1, s2s = 1.0, -1.0
        elif r == 2:
            s1, s2s = -1.0, 1.0
        else:
            s1, s2s = -1.0, -1.0
        return s1 * x[i_idx] + s2s * x[j_idx]

    def _parity_conjugation(self, b: int, x: np.ndarray) -> None:
        """Compute–deposit–uncompute with asymmetric frames and CZ mixer."""
        Q = self.n_qubits
        F = int(x.shape[0])
        s1, _, _, ob, _, _, _ = self._schedules(b)
        # mixer type cycles with b mod 3: 0->ring, 1->butterfly, 2->ladder
        mix_type = b % 3
        # frame pair cycles with b mod 5
        fL, fR = self._frame_pairs[b % 5]

        # compute
        self._apply_mixer(mix_type=mix_type)
        self._apply_frame(name=fL, dagger=False)

        # deposit linear Z phases with sparse paired subset
        for q in range(Q):
            in_pair = (q % 4) == (b % 4)
            if in_pair:
                theta = self._pair_theta(b=b, q=q, x=x)
                qml.RZ(phi=self.global_scale * np.pi * theta, wires=q)
            else:
                idx_tau2 = (ob + 37 + q * s1) % F
                qml.RZ(phi=self.global_scale * np.pi * x[idx_tau2], wires=q)

        # uncompute frame and mixer (note: CZ mixers are self-adjoint)
        self._apply_frame(name=fR, dagger=True)
        self._apply_mixer(mix_type=mix_type)

    def _diffusion_scaffold(self, b: int) -> None:
        # H^{\otimes Q}
        for q in range(self.n_qubits):
            qml.H(wires=q)
        # CZ brickwork alternating; ring closure on odd b
        start = 0 if (b % 2 == 0) else 1
        ring_close = (b % 2 == 1)
        self._brick_layer(start=start, ring_close=ring_close)
        # H^{\otimes Q}
        for q in range(self.n_qubits):
            qml.H(wires=q)

    # ------------------------------------ API ------------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the AF-CZ-PaM-DF quantum feature map circuit.

        Args:
            x (np.ndarray): input data shape is (80,), values in [0,1].
        """
        # iterate blocks
        for b in range(self.n_blocks):
            # Diffusion scaffold
            self._diffusion_scaffold(b=b)
            # Channel-1 upload
            self._channel1(b=b, x=x)
            # Alternating RX pre-parity (odd b on odd wires)
            self._rx_micro_pre(b=b, x=x)
            # Parity mixer with asymmetric frames and compute–uncompute
            self._parity_conjugation(b=b, x=x)
            # Channel-2 upload (incommensurate)
            self._channel2(b=b, x=x)
            # Alternating RX post-parity (even b on even wires)
            self._rx_micro_post(b=b, x=x)

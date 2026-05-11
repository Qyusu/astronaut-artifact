import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import Dict, List, Tuple, Optional


class HCEchoSideAltSWPlusFeatureMap(BaseFeatureMap):
    """HC‑Echo‑SideAlt‑SW+ feature map.

    Deterministic, qubit-count independent QSVM feature map with:
    - Linear-angle embeddings using fixed ±1 Walsh/Hadamard row banks (L1-normalized).
    - Side-alternated in-encoder ZZ placement (pre: RX→ZZ→RZ→RY; post: RX→RZ→ZZ→RY).
    - Dual-mask banks (pre/post), echo mixer with cyclic shift, and X-basis ZZ taps
      scheduled via brickwork to guarantee multiplicity-2 per qubit across sides.

    All parameters dependent on x are linear inner products with fixed row vectors.
    No trainable parameters, no measurements performed here.
    """

    def __init__(
        self,
        n_qubits: int,
        depth_side: int = 3,
        beta0_scale: float = float(np.pi / 48.0),
        coin_z_scale: float = float(np.pi / 56.0),
        coin_zz_scale: float = float(np.pi / 60.0),
        x_tap_scale: float = float(np.pi / 66.0),
        use_expander: bool = True,
        echo_shifts: Optional[Tuple[int, int]] = None,
    ) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): number of work qubits (Q)
            depth_side (int, optional): number of encoder layers per side (pre/post). Defaults to 3.
            beta0_scale (float, optional): base ZZ entangler scale (radians). Defaults to pi/48.
            coin_z_scale (float, optional): Z-phase scale for echo (radians). Defaults to pi/56.
            coin_zz_scale (float, optional): ZZ-phase scale for echo (radians). Defaults to pi/60.
            x_tap_scale (float, optional): total X-basis ZZ strength (radians). Split equally pre/post. Defaults to pi/66.
            use_expander (bool, optional): add a sparse expander ZZ graph each layer. Defaults to True.
            echo_shifts (Optional[Tuple[int, int]], optional): two cyclic shifts used by echoes. Defaults to (1, 3).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = int(n_qubits)
        self.depth_side: int = max(1, int(depth_side))
        self.beta0_scale: float = float(beta0_scale)
        self.coin_z_scale: float = float(coin_z_scale)
        self.coin_zz_scale: float = float(coin_zz_scale)
        self.x_tap_scale: float = float(x_tap_scale)
        self.use_expander: bool = bool(use_expander)
        self.echo_shifts: Tuple[int, int] = echo_shifts if echo_shifts is not None else (1, 3)

        # Input dimension
        self.input_dim: int = 80

        # Layer scales (deterministic, mildly incommensurate and bounded)
        L = self.depth_side
        base_seq = np.array([1.0, np.sqrt(2)/2.0, np.sqrt(3)/2.0, np.sqrt(5)/3.0, 0.72, 0.65], dtype=float)
        self.c_x = base_seq[:L]
        self.c_z = np.roll(base_seq, -1)[:L]
        self.c_y = np.roll(base_seq, -2)[:L]
        self.beta = self.beta0_scale * np.clip(np.linspace(1.0, 0.72, L), 0.6, 1.0)

        # Bank size chosen as power-of-two for Walsh/Hadamard construction
        self.N_BANK: int = 128
        self._init_dual_banks()

        # Deterministic mapping parameters
        self._stride_q: int = 7      # coprime stride for qubit index mixing over rows
        self._stride_l: int = 19     # coprime layer stride over rows
        self._edge_stride: int = 11
        self._edge_layer_stride: int = 17

        # Per-bank offsets (distinct constants per bank to decorrelate assignments)
        self._offsets: Dict[str, int] = {
            # pre banks
            't_pre': 3, 's_pre': 11, 'u_pre': 19, 'r_pre': 23, 'w_pre': 31, 'px_pre': 37, 'v_pre': 43,
            # post banks
            't_post': 59, 's_post': 61, 'u_post': 67, 'r_post': 71, 'w_post': 73, 'px_post': 79, 'v_post': 83,
        }

    # ------------------------------
    # Walsh/Hadamard dual-bank generation (offline deterministic constants)
    # ------------------------------
    def _walsh_hadamard(self, order: int) -> np.ndarray:
        H = np.array([[1]], dtype=np.int8)
        for _ in range(order):
            H = np.block([[H, H], [H, -H]])
        return H

    def _init_dual_banks(self) -> None:
        """Build constant dual banks (pre/post) using Walsh/Hadamard masks; L1-normalized rows."""
        dim = self.input_dim
        H = self._walsh_hadamard(order=7)  # 128 x 128
        B = H[: self.N_BANK, : dim].astype(np.float64)

        # Distinct mask rows per bank to reduce cross-bank coherence
        mask_idx = {
            # pre
            't_pre': 5, 's_pre': 11, 'u_pre': 17, 'r_pre': 23, 'w_pre': 31, 'px_pre': 37, 'v_pre': 43,
            # post
            't_post': 59, 's_post': 61, 'u_post': 67, 'r_post': 71, 'w_post': 73, 'px_post': 79, 'v_post': 85,
        }
        self._banks: Dict[str, np.ndarray] = {}
        for name, mi in mask_idx.items():
            mask = H[mi % self.N_BANK, :dim].astype(np.float64)
            bank = B * mask  # column-wise Walsh mask
            bank = bank / float(dim)  # L1 norm = 1 for ±1 rows with dim columns
            self._banks[name] = bank

    # ------------------------------
    # Deterministic mapping helpers
    # ------------------------------
    def _row_index(self, bank: str, q: int, layer: int) -> int:
        return (self._offsets[bank] + q * self._stride_q + layer * self._stride_l) % self.N_BANK

    def _edge_row_index(self, bank: str, edge_id: int, layer: int) -> int:
        return (self._offsets[bank] + edge_id * self._edge_stride + layer * self._edge_layer_stride) % self.N_BANK

    def _ring_edges(self, jump: int = 1) -> List[Tuple[int, int]]:
        Q = self.n_qubits
        if Q <= 1:
            return []
        edges = [(q, (q + jump) % Q) for q in range(Q)]
        # filter self-loops and duplicates (keep a<b)
        filt = []
        for a, b in edges:
            if a == b:
                continue
            if a < b:
                filt.append((a, b))
            else:
                # ensure each undirected edge appears once
                if (b, a) not in filt:
                    filt.append((b, a))
        return filt

    def _distance2_edges(self) -> List[Tuple[int, int]]:
        return self._ring_edges(jump=2)

    def _expander_jump(self) -> int:
        Q = self.n_qubits
        for j in (3, 5, 7, 9):
            if np.gcd(j, Q) == 1:
                return j
        return 3

    def _brickwork_pairs(self, phase: int) -> List[Tuple[int, int]]:
        Q = self.n_qubits
        if Q <= 1:
            return []
        pairs: List[Tuple[int, int]] = []
        if phase == 0:
            for a in range(0, Q - 1, 2):
                pairs.append((a, a + 1))
        else:
            for a in range(1, Q - 1, 2):
                pairs.append((a, a + 1))
            if Q % 2 == 1:
                pairs.append((Q - 1, 0))
        return pairs

    def _apply_cyclic_shift(self, shift: int) -> None:
        Q = self.n_qubits
        s = shift % max(1, Q)
        if s == 0 or Q <= 1:
            return
        for _ in range(s):
            for a in range(Q - 2, -1, -1):
                qml.SWAP(wires=(a, a + 1))

    # ------------------------------
    # Core blocks
    # ------------------------------
    def _apply_U_side(self, proj: Dict[str, np.ndarray], side: str) -> None:
        Q = self.n_qubits
        is_pre = side == 'pre'
        for l in range(self.depth_side):
            # RX encodings
            bank_t = f"t_{side}"
            for q in range(Q):
                idx = self._row_index(bank=bank_t, q=q, layer=l)
                theta = (np.pi / 2.0) * self.c_x[l] * proj[bank_t][idx]
                qml.RX(phi=theta, wires=q)

            # Side-alternated in-encoder ZZ placement
            edges_even = self._ring_edges(jump=1)
            edges_odd = self._distance2_edges()
            edges = edges_even if (l % 2 == 0) else edges_odd

            bank_r = f"r_{side}"
            if is_pre:
                # RZZ before RZ
                for eid, (a, b) in enumerate(edges):
                    ridx = self._edge_row_index(bank=bank_r, edge_id=eid, layer=l)
                    phi = self.beta[l] * proj[bank_r][ridx]
                    qml.IsingZZ(phi=phi, wires=(a, b))

            # RZ encodings
            bank_s = f"s_{side}"
            for q in range(Q):
                idx = self._row_index(bank=bank_s, q=q, layer=l)
                theta = (np.pi) * self.c_z[l] * proj[bank_s][idx]
                qml.RZ(phi=theta, wires=q)

            if not is_pre:
                # RZZ after RZ (post side)
                for eid, (a, b) in enumerate(edges):
                    ridx = self._edge_row_index(bank=bank_r, edge_id=eid, layer=l)
                    phi = self.beta[l] * proj[bank_r][ridx]
                    qml.IsingZZ(phi=phi, wires=(a, b))

            # Optional sparse expander (small additional mixing)
            if self.use_expander and Q > 2:
                j = self._expander_jump()
                exp_edges = self._ring_edges(jump=j)
                for eid, (a, b) in enumerate(exp_edges):
                    ridx = self._edge_row_index(bank=bank_r, edge_id=eid, layer=l)
                    phi = 0.5 * self.beta[l] * proj[bank_r][ridx]
                    qml.IsingZZ(phi=phi, wires=(a, b))

            # RY encodings
            bank_u = f"u_{side}"
            for q in range(Q):
                idx = self._row_index(bank=bank_u, q=q, layer=l)
                theta = (np.pi / np.sqrt(2.0)) * self.c_y[l] * proj[bank_u][idx]
                qml.RY(phi=theta, wires=q)

    def _apply_coin_echo(self, proj: Dict[str, np.ndarray], shift: int, echo_idx: int) -> None:
        Q = self.n_qubits
        # C_pos with pre-side banks
        for q in range(Q):
            idx = self._row_index(bank='w_pre', q=q, layer=echo_idx)
            phi = self.coin_z_scale * proj['w_pre'][idx]
            qml.RZ(phi=phi, wires=q)
        edges = self._ring_edges(jump=1)
        for eid, (a, b) in enumerate(edges):
            ridx = self._edge_row_index(bank='r_pre', edge_id=eid, layer=echo_idx)
            phi = self.coin_zz_scale * proj['r_pre'][ridx]
            qml.IsingZZ(phi=phi, wires=(a, b))

        # S_echo: cyclic shift
        self._apply_cyclic_shift(shift=shift)

        # C_neg with post-side banks (opposite sign)
        for q in range(Q):
            idx = self._row_index(bank='w_post', q=q, layer=echo_idx)
            phi = -self.coin_z_scale * proj['w_post'][idx]
            qml.RZ(phi=phi, wires=q)
        for eid, (a, b) in enumerate(edges):
            ridx = self._edge_row_index(bank='r_post', edge_id=eid, layer=echo_idx)
            phi = -self.coin_zz_scale * proj['r_post'][ridx]
            qml.IsingZZ(phi=phi, wires=(a, b))

    def _apply_x_taps(self, proj: Dict[str, np.ndarray], echo_idx: int) -> None:
        # Pre side brickwork (phase 0)
        pre_pairs = self._brickwork_pairs(phase=0)
        for eid, (a, b) in enumerate(pre_pairs):
            ridx = self._edge_row_index(bank='px_pre', edge_id=eid, layer=echo_idx)
            phi = 0.5 * self.x_tap_scale * proj['px_pre'][ridx]
            qml.Hadamard(wires=a)
            qml.Hadamard(wires=b)
            qml.IsingZZ(phi=phi, wires=(a, b))
            qml.Hadamard(wires=a)
            qml.Hadamard(wires=b)
        # Post side brickwork (phase 1)
        post_pairs = self._brickwork_pairs(phase=1)
        for eid, (a, b) in enumerate(post_pairs):
            ridx = self._edge_row_index(bank='px_post', edge_id=eid, layer=echo_idx)
            phi = 0.5 * self.x_tap_scale * proj['px_post'][ridx]
            qml.Hadamard(wires=a)
            qml.Hadamard(wires=b)
            qml.IsingZZ(phi=phi, wires=(a, b))
            qml.Hadamard(wires=a)
            qml.Hadamard(wires=b)
        # Small additional ring mixer
        ring_edges = self._ring_edges(jump=1)
        tiny = 0.15 * np.pi
        for eid, (a, b) in enumerate(ring_edges):
            ridx = self._edge_row_index(bank='v_pre', edge_id=eid, layer=echo_idx)
            phi = tiny * proj['v_pre'][ridx]
            qml.IsingZZ(phi=phi, wires=(a, b))

    # ------------------------------
    # Public API: feature map builder
    # ------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit of the feature map.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Validate input
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 1 or x.shape[0] != self.input_dim:
            raise ValueError(f"x must have shape ({self.input_dim},), got {x.shape}.")

        # Precompute projections for all banks: proj[name][j] = <g_j, x>
        proj: Dict[str, np.ndarray] = {name: bank @ x for name, bank in self._banks.items()}

        # Sequence: U_pre -> Echo (two shifts) + X taps + small ring -> U_post
        self._apply_U_side(proj=proj, side='pre')

        s1, s2 = self.echo_shifts
        self._apply_coin_echo(proj=proj, shift=int(s1), echo_idx=0)
        self._apply_coin_echo(proj=proj, shift=int(s2), echo_idx=1)
        self._apply_x_taps(proj=proj, echo_idx=0)

        self._apply_U_side(proj=proj, side='post')

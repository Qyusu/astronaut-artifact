import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
from typing import List, Tuple, Optional


class HCEchoLatinEncZZFeatureMap(BaseFeatureMap):
    """HC‑Echo‑Latin‑EncZZ feature map.

    A deterministic, qubit-count independent encoder with:
    - Linear angle maps theta = alpha * <g, x> with fixed, precomputed rows g.
    - Alternating RX-RZ-RY with IsingZZ layers on circulant graphs.
    - Two coin-echo mixers (Z/Z-ZZ phases with opposite signs around a shift),
      and X-basis ZZ taps scheduled via a brickwork (Latin-like) pattern.

    Notes:
    - No trainable parameters. All rows and scalings are fixed.
    - Works for any number of work qubits Q = n_qubits; assumes input dim = 80.
    - No measurements are performed here.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int = 4,
        beta_scale: float = 0.7,
        coin_z_scale: float = 0.25,
        coin_zz_scale: float = 0.20,
        x_tap_scale: float = 0.30,
        use_expander: bool = True,
        echo_shifts: Optional[Tuple[int, int]] = None,
    ) -> None:
        """Initialize the feature map.

        Args:
            n_qubits (int): number of work qubits (Q)
            depth (int, optional): total encoder depth (number of RX-RZ-RY layers). Defaults to 4.
            beta_scale (float, optional): base scaling for IsingZZ angles per layer (radians multiplier). Defaults to 0.7.
            coin_z_scale (float, optional): Z coin phase scale (radians). Defaults to 0.25.
            coin_zz_scale (float, optional): ZZ coin phase scale (radians). Defaults to 0.20.
            x_tap_scale (float, optional): total X-basis ZZ strength (radians). Split equally pre/post echo. Defaults to 0.30.
            use_expander (bool, optional): add a sparse expander ZZ graph in entanglers. Defaults to True.
            echo_shifts (Optional[Tuple[int, int]], optional): two cyclic shifts used by the echoes. Defaults to (1, 2).
        """
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = max(1, int(depth))
        self.beta_scale: float = float(beta_scale)
        self.coin_z_scale: float = float(coin_z_scale)
        self.coin_zz_scale: float = float(coin_zz_scale)
        self.x_tap_scale: float = float(x_tap_scale)
        self.use_expander: bool = bool(use_expander)
        self.echo_shifts: Tuple[int, int] = echo_shifts if echo_shifts is not None else (1, 2)

        # Input dimension (fixed by PCA preprocessing)
        self.input_dim: int = 80

        # Layer scalings c_l for RX, RZ, RY (monotonically decreasing, conservative)
        L = self.depth
        self.c_x = np.linspace(0.95, 0.70, L)
        self.c_z = np.linspace(0.90, 0.65, L)
        self.c_y = np.linspace(0.85, 0.60, L)
        # ZZ layer scales per layer (radians)
        self.beta = (np.linspace(1.00, 0.70, L) * self.beta_scale * np.pi).astype(float)

        # Banks: precompute constant row matrices (shape: N_BANK x 80), l1-normalized
        self.N_BANK: int = 128  # matched to a Sylvester Hadamard order for stable, low-coherence rows
        self._init_row_banks()

        # Deterministic mapping parameters (coprime strides w.r.t. N_BANK)
        self._stride_q: int = 7
        self._stride_l: int = 19
        # Unique bank offsets (constants)
        self._offsets = {
            't': 0,
            's': 13,
            'u': 29,
            'r': 47,
            'w': 61,
            'px_pre': 79,
            'px_post': 97,
            'v': 113,
        }
        # Edge mapping parameters
        self._edge_stride: int = 11
        self._edge_layer_stride: int = 17

    # ------------------------------
    # Offline deterministic bank generation
    # ------------------------------
    def _walsh_hadamard(self, order: int) -> np.ndarray:
        """Construct Sylvester-Hadamard matrix of size 2^order x 2^order with entries ±1."""
        H = np.array([[1]], dtype=np.int8)
        for _ in range(order):
            H = np.block([[H, H], [H, -H]])
        return H

    def _init_row_banks(self) -> None:
        """Build constant row banks using Walsh/Hadamard templates and fixed masks.
        All rows are l1-normalized and kept as float64.
        """
        dim = self.input_dim
        # Use order=7 -> 128 x 128
        H = self._walsh_hadamard(order=7)
        # Base matrix: first N_BANK rows, first 80 columns
        B = H[: self.N_BANK, : dim].astype(np.float64)

        # Fixed column masks (different Walsh rows) for each bank
        mask_indices = {
            't': 5,
            's': 17,
            'u': 31,
            'r': 63,
            'w': 7,
            'px_pre': 11,
            'px_post': 23,
            'v': 47,
        }
        self._banks = {}
        for name, mi in mask_indices.items():
            mask = H[mi, :dim].astype(np.float64)
            bank = B * mask  # elementwise column mask
            # l1 normalization per row (here each row has |·| sum = dim due to ±1)
            bank = bank / float(dim)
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
        return [(q, (q + jump) % Q) for q in range(Q)]

    def _distance2_edges(self) -> List[Tuple[int, int]]:
        return self._ring_edges(jump=2)

    def _expander_jump(self) -> int:
        # Choose a small jump coprime to Q; fallback to 3
        Q = self.n_qubits
        for j in (3, 5, 7, 9):
            if np.gcd(j, Q) == 1:
                return j
        return 3

    def _brickwork_pairs(self, phase: int) -> List[Tuple[int, int]]:
        """Brickwork matching for X-basis ZZ taps.
        phase=0 -> (0,1),(2,3),...
        phase=1 -> (1,2),(3,4),..., wrap last with 0 when needed.
        """
        Q = self.n_qubits
        pairs = []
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
        """Implement the cyclic permutation by 'shift' via nearest-neighbor SWAP network.
        Applies s times a shift-by-one right rotation using adjacent SWAPs.
        """
        Q = self.n_qubits
        s = shift % Q
        if s == 0 or Q <= 1:
            return
        for _ in range(s):
            # shift by +1: SWAP(Q-2,Q-1), SWAP(Q-3,Q-2), ..., SWAP(0,1)
            for a in range(Q - 2, -1, -1):
                qml.SWAP(wires=(a, a + 1))

    # ------------------------------
    # Core circuit builders
    # ------------------------------
    def _apply_U_block(self, x: np.ndarray, proj: dict, layer_offset: int = 0, layers: int = 0) -> None:
        Q = self.n_qubits
        L = layers
        for l in range(L):
            ell = layer_offset + l
            # RX encodings
            for q in range(Q):
                idx = self._row_index('t', q=q, layer=ell)
                theta = (np.pi / 2.0) * self.c_x[ell] * proj['t'][idx]
                qml.RX(phi=theta, wires=q)

            # Entanglers (even layer position): use ring jump=1
            if ell % 2 == 0:
                edges = self._ring_edges(jump=1)
                for eid, (a, b) in enumerate(edges):
                    ridx = self._edge_row_index('r', edge_id=eid, layer=ell)
                    zeta = self.beta[ell] * proj['r'][ridx]
                    qml.IsingZZ(phi=zeta, wires=(a, b))

            # RZ encodings
            for q in range(Q):
                idx = self._row_index('s', q=q, layer=ell)
                theta = (np.pi) * self.c_z[ell] * proj['s'][idx]
                qml.RZ(phi=theta, wires=q)

            # Entanglers (odd layer position): use distance-2 ring
            if ell % 2 == 1:
                edges = self._distance2_edges()
                for eid, (a, b) in enumerate(edges):
                    ridx = self._edge_row_index('r', edge_id=eid, layer=ell)
                    zeta = self.beta[ell] * proj['r'][ridx]
                    qml.IsingZZ(phi=zeta, wires=(a, b))

            # Optional sparse expander each layer (small additional mixing)
            if self.use_expander:
                j = self._expander_jump()
                edges = self._ring_edges(jump=j)
                for eid, (a, b) in enumerate(edges):
                    ridx = self._edge_row_index('r', edge_id=eid, layer=ell)
                    zeta = 0.5 * self.beta[ell] * proj['r'][ridx]
                    qml.IsingZZ(phi=zeta, wires=(a, b))

            # RY encodings
            for q in range(Q):
                idx = self._row_index('u', q=q, layer=ell)
                theta = (np.pi / np.sqrt(2.0)) * self.c_y[ell] * proj['u'][idx]
                qml.RY(phi=theta, wires=q)

    def _apply_coin_echo(self, x: np.ndarray, proj: dict, shift: int, echo_idx: int) -> None:
        Q = self.n_qubits
        # C_pos: Z and ZZ phases (positive sign)
        for q in range(Q):
            idx = self._row_index('w', q=q, layer=echo_idx)
            phi = self.coin_z_scale * np.pi * proj['w'][idx]
            qml.RZ(phi=phi, wires=q)
        # ZZ coin on ring
        edges = self._ring_edges(jump=1)
        for eid, (a, b) in enumerate(edges):
            ridx = self._edge_row_index('r', edge_id=eid, layer=echo_idx)
            phi = self.coin_zz_scale * np.pi * proj['r'][ridx]
            qml.IsingZZ(phi=phi, wires=(a, b))

        # S_echo: deterministic cyclic shift
        self._apply_cyclic_shift(shift=shift)

        # C_neg: same magnitudes, opposite signs
        for q in range(Q):
            idx = self._row_index('w', q=q, layer=echo_idx)
            phi = -self.coin_z_scale * np.pi * proj['w'][idx]
            qml.RZ(phi=phi, wires=q)
        for eid, (a, b) in enumerate(edges):
            ridx = self._edge_row_index('r', edge_id=eid, layer=echo_idx)
            phi = -self.coin_zz_scale * np.pi * proj['r'][ridx]
            qml.IsingZZ(phi=phi, wires=(a, b))

        # X-basis taps via brickwork (Latin-like schedule)
        # Pre side
        pre_edges = self._brickwork_pairs(phase=0)
        for eid, (a, b) in enumerate(pre_edges):
            ridx = self._edge_row_index('px_pre', edge_id=eid, layer=echo_idx)
            phi = 0.5 * self.x_tap_scale * np.pi * proj['px_pre'][ridx]
            qml.Hadamard(wires=a)
            qml.Hadamard(wires=b)
            qml.IsingZZ(phi=phi, wires=(a, b))
            qml.Hadamard(wires=a)
            qml.Hadamard(wires=b)
        # Post side
        post_edges = self._brickwork_pairs(phase=1)
        for eid, (a, b) in enumerate(post_edges):
            ridx = self._edge_row_index('px_post', edge_id=eid, layer=echo_idx)
            phi = 0.5 * self.x_tap_scale * np.pi * proj['px_post'][ridx]
            qml.Hadamard(wires=a)
            qml.Hadamard(wires=b)
            qml.IsingZZ(phi=phi, wires=(a, b))
            qml.Hadamard(wires=a)
            qml.Hadamard(wires=b)

        # Small additional ring mixer (analogue of ancilla ring) with tiny scale
        tiny = 0.10 * np.pi
        for eid, (a, b) in enumerate(edges):
            ridx = self._edge_row_index('v', edge_id=eid, layer=echo_idx)
            phi = tiny * proj['v'][ridx]
            qml.IsingZZ(phi=phi, wires=(a, b))

    # ------------------------------
    # Public API: build the feature map circuit
    # ------------------------------
    def feature_map(self, x: np.ndarray) -> None:
        """Create the quantum circuit of the feature map.

        The input x is a single sample with shape (80,), values in [0,1].
        Angles are linear functionals of x with fixed, precomputed rows.

        Args:
            x (np.ndarray): input data shape is (80,).
        """
        # Validate input
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 1 or x.shape[0] != self.input_dim:
            raise ValueError(f"x must have shape ({self.input_dim},), got {x.shape}.")

        # Precompute projections for all banks: proj[name][j] = <g_j, x>
        proj = {name: bank @ x for name, bank in self._banks.items()}

        # Split encoder into two halves around the mixer echo: U - M - U
        L1 = self.depth // 2
        L2 = self.depth - L1

        # First encoder block
        self._apply_U_block(x=x, proj=proj, layer_offset=0, layers=L1)

        # Two complementary coin echoes with deterministic shifts
        s1, s2 = self.echo_shifts
        self._apply_coin_echo(x=x, proj=proj, shift=int(s1), echo_idx=0)
        self._apply_coin_echo(x=x, proj=proj, shift=int(s2), echo_idx=1)

        # Second encoder block
        self._apply_U_block(x=x, proj=proj, layer_offset=L1, layers=L2)

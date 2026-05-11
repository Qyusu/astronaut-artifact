from typing import List, Tuple, Optional, cast

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class OV_SX_SplitLR_XZ(BaseVQEAnsatz):
    """OV-SX-SplitLR-XZ (SU(2)-tight, Exact Heisenberg Blocks).

    Default design choices:
      - Exact SU(2)-invariant Heisenberg blocks implemented via fractional-SWAP synthesis
        using a CPhase-based construction (no Trotter error, global phase ignored).
      - Mandatory OV seed (occupied-virtual matchings) using Heisenberg blocks.
      - Untied cross-spin XY layer on spatial ring edges.
      - Spin-scalar Jastrow implemented as U_fFFT · diag(ZαZβ, Zα+Zβ) · U_fFFT† with
        spin-complemented orbital rotation (default: per-orbital Hadamard, self-inverse).
      - Split low-rank/edge-sparse macro layers: L = ceil(log2(N_s)) layers of two-color
        neighbor matchings, each with Heisenberg blocks, independent of qubit count.

    Notes:
      - The circuit prepares the Hartree-Fock reference automatically from the electron count.
      - All parameters come from the external optimizer via the `params` argument.
      - No measurement operations are included in this ansatz.

    Args:
        device: QXMT device wrapper
        hamiltonian: MolecularHamiltonian
        layers_L: number of macro layers (default: ceil(log2(N_s)) where N_s = n_qubits/2)
        use_exact_heisenberg: if True, use exact fSWAP-based Heisenberg; if False, use a
            symmetric XY-ZZ-XY Trotter fallback per pair
        use_pre_xy: include same-spin pre-XY ring layer
        use_cross_spin: include untied cross-spin XY ring layer
        use_jastrow_pre: include Jastrow block before macro layers
        use_jastrow_post: include Jastrow block after macro layers
        use_start_end_z: include per-orbital Z at the start and end (tied across spins)
        orbital_rotation_kind: spin-complemented orbital rotation inside Jastrow; default
            'hadamard' applies H on each orbital's α and β wires (self-inverse)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers_L: Optional[int] = None,
        use_exact_heisenberg: bool = True,
        use_pre_xy: bool = True,
        use_cross_spin: bool = True,
        use_jastrow_pre: bool = True,
        use_jastrow_post: bool = True,
        use_start_end_z: bool = True,
        orbital_rotation_kind: str = "hadamard",
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.N_s: int = max(1, self.n_qubits // 2)  # number of spatial orbitals
        self.N_e: int = int(self.hamiltonian.get_electrons())

        # Hyperparameters
        self.use_exact_heisenberg = bool(use_exact_heisenberg)
        self.use_pre_xy = bool(use_pre_xy)
        self.use_cross_spin = bool(use_cross_spin)
        self.use_jastrow_pre = bool(use_jastrow_pre)
        self.use_jastrow_post = bool(use_jastrow_post)
        self.use_start_end_z = bool(use_start_end_z)
        self.orbital_rotation_kind = str(orbital_rotation_kind)

        # Macro layers L
        self.L: int = int(layers_L) if layers_L is not None else max(1, int(math.ceil(math.log2(self.N_s))))

        # Precompute graph structures (independent of qubit count)
        self.ring_edges: List[Tuple[int, int]] = self._build_ring_edges(self.N_s)
        self.color0_edges: List[Tuple[int, int]]
        self.color1_edges: List[Tuple[int, int]]
        self.color0_edges, self.color1_edges = self._build_two_color_matchings(self.N_s)
        self.M_OV: List[Tuple[int, int]] = self._build_ov_pairs(self.N_s, self.N_e)

        # Count parameters
        n_params = 0
        if self.use_start_end_z:
            n_params += 2 * self.N_s  # start + end, shared across spins per orbital
        if self.use_pre_xy:
            n_params += len(self.ring_edges)  # one per edge, shared across spins
        n_params += len(self.M_OV)            # one per OV pair (applied to both spins)
        if self.use_cross_spin:
            n_params += len(self.ring_edges)  # one per edge
        if self.use_jastrow_pre:
            n_params += 2 * self.N_s          # phi_k and psi_k per orbital
        # macro layers: L layers * (color0 + color1 edges)
        n_params += self.L * (len(self.color0_edges) + len(self.color1_edges))
        if self.use_jastrow_post:
            n_params += 2 * self.N_s

        self.n_params = max(1, n_params)  # ensure at least 1 for external alloc; circuit will ignore extras if any

    # ----------------------------
    # Utility: wire mapping
    # ----------------------------
    def _wa(self, p: int) -> int:
        """Alpha-wire for spatial orbital p."""
        return 2 * p

    def _wb(self, p: int) -> int:
        """Beta-wire for spatial orbital p."""
        return 2 * p + 1

    # ----------------------------
    # Graph builders
    # ----------------------------
    @staticmethod
    def _build_ring_edges(N_s: int) -> List[Tuple[int, int]]:
        if N_s < 2:
            return []
        return [(i, (i + 1) % N_s) for i in range(N_s)]

    @staticmethod
    def _build_two_color_matchings(N_s: int) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
        # Color-0: (0,1), (2,3), ...
        color0 = [(i, i + 1) for i in range(0, N_s - 1, 2)]
        # Color-1: (1,2), (3,4), ... and wrap (N_s-1,0) if odd
        color1 = [(i, i + 1) for i in range(1, N_s - 1, 2)]
        if N_s % 2 == 1 and N_s > 1:
            color1.append((N_s - 1, 0))
        return color0, color1

    @staticmethod
    def _build_ov_pairs(N_s: int, N_e: int) -> List[Tuple[int, int]]:
        # Closed-shell heuristic: fill lowest n_occ_spatial orbitals doubly
        n_occ_spatial = max(0, min(N_s, N_e // 2))
        n_vir_spatial = max(0, N_s - n_occ_spatial)
        n_pairs = min(n_occ_spatial, n_vir_spatial)
        return [(o, n_occ_spatial + o) for o in range(n_pairs)]

    # ----------------------------
    # Exact fractional-SWAP via Bell-basis phase (global phase ignored)
    # Implements: exp(-i * gamma * SWAP)
    # Decomposition: B = CNOT(p->q) · H(p);  U = B · CPhase(2*gamma) · B† up to e^{-i*gamma}
    # ----------------------------
    @staticmethod
    def _fractional_swap(gamma: qml.numpy.ndarray, wires: Tuple[int, int]) -> None:
        p, q = wires
        qml.CNOT(wires=[p, q])
        qml.Hadamard(wires=p)
        qml.CPhase(phi=2.0 * gamma, wires=[p, q])
        qml.Hadamard(wires=p)
        qml.CNOT(wires=[p, q])

    def _heisenberg_pair(self, angle: qml.numpy.ndarray, wires: Tuple[int, int]) -> None:
        """Exact SU(2)-invariant Heisenberg: exp(-i * angle * (XX+YY+ZZ)).
        Implemented via fractional-SWAP with gamma = 2*angle (global phase ignored).
        Fallback: symmetric XY-ZZ-XY if exact disabled.
        """
        p, q = wires
        if self.use_exact_heisenberg:
            self._fractional_swap(gamma=2.0 * angle, wires=(p, q))
        else:
            # Symmetric Trotter fallback: e^{A/2} e^{B} e^{A/2}
            # A = -i * (angle/2) * (XX+YY), B = -i * (angle/2) * ZZ
            qml.IsingXY(phi=-angle, wires=[p, q])      # A/2
            qml.IsingZZ(phi=angle, wires=[p, q])       # B
            qml.IsingXY(phi=-angle, wires=[p, q])      # A/2

    def _heisenberg_spatial(self, angle: qml.numpy.ndarray, p: int, q: int) -> None:
        # Apply to alpha and beta channels independently (spin-complemented)
        self._heisenberg_pair(angle=angle, wires=(self._wa(p), self._wa(q)))
        self._heisenberg_pair(angle=angle, wires=(self._wb(p), self._wb(q)))

    # ----------------------------
    # Spin-complemented orbital rotation for Jastrow (default: hadamard per orbital)
    # ----------------------------
    def _apply_orbital_rotation(self) -> None:
        if self.orbital_rotation_kind.lower() == "hadamard":
            for p in range(self.N_s):
                qml.Hadamard(wires=self._wa(p))
                qml.Hadamard(wires=self._wb(p))
        else:
            # Identity fallback keeps the transformation spin-complemented
            return

    def _apply_orbital_rotation_dagger(self) -> None:
        # Hadamard is self-inverse; identity fallback is also its own inverse
        self._apply_orbital_rotation()

    # ----------------------------
    # Jastrow block: U_fFFT · exp(-i sum_k [phi_k Z_a Z_b + psi_k (Z_a + Z_b)]) · U_fFFT†
    # ----------------------------
    def _jastrow_block(self, phi_list: List[qml.numpy.ndarray], psi_list: List[qml.numpy.ndarray]) -> None:
        self._apply_orbital_rotation()
        for k in range(self.N_s):
            wa, wb = self._wa(k), self._wb(k)
            # ZZ term: exp(-i phi Z⊗Z) = IsingZZ with phi=2*phi
            qml.IsingZZ(phi=2.0 * phi_list[k], wires=[wa, wb])
            # Z terms: exp(-i psi Z) = RZ(2*psi)
            qml.RZ(phi=2.0 * psi_list[k], wires=wa)
            qml.RZ(phi=2.0 * psi_list[k], wires=wb)
        self._apply_orbital_rotation_dagger()

    # ----------------------------
    # Hartree-Fock preparation
    # ----------------------------
    def _prepare_hf(self) -> None:
        n_doubly = min(self.N_s, self.N_e // 2)
        rem = self.N_e - 2 * n_doubly
        for p in range(n_doubly):
            qml.X(wires=self._wa(p))
            qml.X(wires=self._wb(p))
        if rem == 1 and n_doubly < self.N_s:
            qml.X(wires=self._wa(n_doubly))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the OV-SX-SplitLR-XZ ansatz.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length (n_params,).
        """
        idx = 0

        # Initialize HF reference
        self._prepare_hf()

        # Start Z layer (tied across spins per spatial orbital)
        if self.use_start_end_z:
            for p in range(self.N_s):
                theta = params[idx]
                idx += 1
                qml.RZ(phi=theta, wires=self._wa(p))
                qml.RZ(phi=theta, wires=self._wb(p))

        # Pre same-spin XY ring
        if self.use_pre_xy and len(self.ring_edges) > 0:
            for (p, q) in self.ring_edges:
                theta = params[idx]
                idx += 1
                # e^{-i/2 theta (XX+YY)} for each spin -> IsingXY with phi = -2*theta
                qml.IsingXY(phi=-2.0 * theta, wires=[self._wa(p), self._wa(q)])
                qml.IsingXY(phi=-2.0 * theta, wires=[self._wb(p), self._wb(q)])

        # OV seed with exact Heisenberg blocks
        for (o, v) in self.M_OV:
            alpha = params[idx]
            idx += 1
            self._heisenberg_spatial(angle=alpha, p=o, q=v)

        # Untied cross-spin XY on ring edges
        if self.use_cross_spin and len(self.ring_edges) > 0:
            for (p, q) in self.ring_edges:
                eta = params[idx]
                idx += 1
                # Cross-spin XY terms on (pα, qβ) and (pβ, qα)
                qml.IsingXY(phi=-2.0 * eta, wires=[self._wa(p), self._wb(q)])
                qml.IsingXY(phi=-2.0 * eta, wires=[self._wb(p), self._wa(q)])

        # Jastrow (pre-macro)
        if self.use_jastrow_pre:
            phi_list = [params[idx + k] for k in range(self.N_s)]
            psi_list = [params[idx + self.N_s + k] for k in range(self.N_s)]
            idx += 2 * self.N_s
            self._jastrow_block(phi_list=phi_list, psi_list=psi_list)

        # Macro Heisenberg layers with two-color matchings (independent of qubit count)
        for _ in range(self.L):
            # Color 0
            for (p, q) in self.color0_edges:
                a = params[idx]
                idx += 1
                self._heisenberg_spatial(angle=a, p=p, q=q)
            # Color 1
            for (p, q) in self.color1_edges:
                a = params[idx]
                idx += 1
                self._heisenberg_spatial(angle=a, p=p, q=q)

        # Jastrow (post-macro)
        if self.use_jastrow_post:
            phi_list2 = [params[idx + k] for k in range(self.N_s)]
            psi_list2 = [params[idx + self.N_s + k] for k in range(self.N_s)]
            idx += 2 * self.N_s
            self._jastrow_block(phi_list=phi_list2, psi_list=psi_list2)

        # End Z layer
        if self.use_start_end_z:
            for p in range(self.N_s):
                theta = params[idx]
                idx += 1
                qml.RZ(phi=theta, wires=self._wa(p))
                qml.RZ(phi=theta, wires=self._wb(p))

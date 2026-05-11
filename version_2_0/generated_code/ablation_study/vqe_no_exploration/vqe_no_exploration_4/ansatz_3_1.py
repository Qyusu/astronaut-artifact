from typing import List, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class EDGECRUNCHORXAnsatz(BaseVQEAnsatz):
    """EDGE-CRUNCH-ORX (production-hardened) ansatz.

    Spin-adapted, parameter-shared interaction graph with:
      - SU(2)-tied same-spin exchange (SingleExcitation on alpha/beta)
      - Cross-spin exchange (alpha<->beta cross pairs)
      - ZZ interactions (IsingZZ)
      - Geminal pair entanglers (DoubleExcitation)
      - Ring-exchange boosts (XY cycles on 4-orbital plaquettes)
      - Orbital-rotation frames via qml.OrbitalRotation using an alternating (Beneš-like) schedule
      - Half-layer FermionicSWAP staggering to enhance connectivity

    The ansatz scales automatically with the number of qubits and applies parameter sharing
    across color-disjoint edge sets and bins.

    Args:
        device (BaseDevice): execution device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (uses allowed API only)
        L (int, optional): number of macro-layers. Defaults to 6.
        chi (int, optional): number of color-disjoint edge classes per layer. Defaults to 2.
        exchange_bins (int, optional): parameter bins for exchange/ZZ per color. Defaults to 1.
        geminal_bins (int, optional): parameter bins for geminal templates per layer. Defaults to 1.
        ring_bins (int, optional): parameter bins for ring-exchange per layer. Defaults to 1.
        orbital_bins (int, optional): number of shared orbital-rotation parameters (global, reused each insertion). Defaults to 1.
        K_orbital_period (int, optional): insert orbital-rotation frames every K layers (1-based). Defaults to 2.
        enable_same_spin (bool, optional): enable same-spin SU(2) exchange. Defaults to True.
        enable_cross_spin (bool, optional): enable cross-spin exchange. Defaults to True.
        enable_zz (bool, optional): enable ZZ interactions. Defaults to True.
        enable_geminal (bool, optional): enable geminal pair entanglers. Defaults to True.
        enable_ring (bool, optional): enable ring-exchange boosts. Defaults to True.
        enable_swaps (bool, optional): enable half-layer FermionicSWAP staggering. Defaults to True.
        periodic (bool, optional): if True, wrap spatial-orbital edges on a ring. Defaults to False.
        safety_mode (bool, optional): reduce aggressive features for large systems. Defaults to False.

    Example:
        Constructed automatically from Hamiltonian size; parameters must match self.n_params.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 6,
        chi: int = 2,
        exchange_bins: int = 1,
        geminal_bins: int = 1,
        ring_bins: int = 1,
        orbital_bins: int = 1,
        K_orbital_period: int = 2,
        enable_same_spin: bool = True,
        enable_cross_spin: bool = True,
        enable_zz: bool = True,
        enable_geminal: bool = True,
        enable_ring: bool = True,
        enable_swaps: bool = True,
        periodic: bool = False,
        safety_mode: bool = False,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes via allowed API
        self.n_qubits = self.hamiltonian.get_n_qubits()
        self.n_spin_orb = self.n_qubits
        self.n_spatial_orb = max(1, self.n_spin_orb // 2)

        # Hyperparameters
        self.L = max(1, int(L))
        self.chi = max(1, int(chi))
        self.exchange_bins = max(1, int(exchange_bins))
        self.geminal_bins = max(1, int(geminal_bins))
        self.ring_bins = max(1, int(ring_bins))
        self.orbital_bins = max(0, int(orbital_bins))
        self.K_orbital_period = max(1, int(K_orbital_period))
        self.enable_same_spin = bool(enable_same_spin)
        self.enable_cross_spin = bool(enable_cross_spin)
        self.enable_zz = bool(enable_zz)
        self.enable_geminal = bool(enable_geminal)
        self.enable_ring = bool(enable_ring)
        self.enable_swaps = bool(enable_swaps)
        self.periodic = bool(periodic)
        self.safety_mode = bool(safety_mode)

        # Safety gating: conservative downsizing for larger systems
        if self.safety_mode or self.n_qubits > 32:
            # collapse bins, reduce layers, disable ring boosts for stability/cost
            self.exchange_bins = 1
            self.geminal_bins = 1
            self.ring_bins = 0
            self.enable_ring = False
            self.L = min(self.L, 4)

        # Precompute color-disjoint edge sets on spatial orbitals
        self.edges_by_color: List[List[Tuple[int, int]]] = self._build_color_edges(
            self.n_spatial_orb, self.periodic
        )
        # Precompute disjoint ring plaquettes per parity (two interleaved tilings)
        self.quads_by_color: List[List[Tuple[int, int, int, int]]] = self._build_ring_quads(
            self.n_spatial_orb
        )

        # Parameter layout (flat):
        # [ alpha_start (n_spatial) | alpha_end (n_spatial) | layers (L * per_layer) | orbital (orbital_bins) ]
        self.offset_alpha_start = 0
        self.offset_alpha_end = self.offset_alpha_start + self.n_spatial_orb

        # Per-layer parameter count
        ops_per_bin = (
            (1 if self.enable_same_spin else 0)
            + (1 if self.enable_cross_spin else 0)
            + (1 if self.enable_zz else 0)
        )
        per_color_params = self.exchange_bins * ops_per_bin
        exchange_block_params = self.chi * per_color_params
        geminal_block_params = (self.geminal_bins if self.enable_geminal else 0)
        ring_block_params = (self.ring_bins if self.enable_ring else 0)
        self.per_layer_params = exchange_block_params + geminal_block_params + ring_block_params

        self.offset_layers = self.offset_alpha_end + self.n_spatial_orb
        self.offset_orbital = self.offset_layers + self.L * self.per_layer_params

        self.n_params = self.offset_orbital + (self.orbital_bins if self.orbital_bins > 0 else 0)

    def _build_color_edges(self, n_spatial: int, periodic: bool) -> List[List[Tuple[int, int]]]:
        edges_even: List[Tuple[int, int]] = []
        edges_odd: List[Tuple[int, int]] = []
        if n_spatial <= 1:
            return [edges_even, edges_odd]

        if periodic:
            # Ring: wrap last to first; construct two perfect matchings
            # even matching: (0,1), (2,3), ...
            # odd matching:  (1,2), (3,4), ... , (n-1,0)
            for p in range(0, n_spatial, 2):
                q = (p + 1) % n_spatial
                if p != q:
                    edges_even.append((p, q))
            for p in range(1, n_spatial + 1, 2):
                a = p % n_spatial
                b = (p + 1) % n_spatial
                if a != b:
                    edges_odd.append((a, b))
        else:
            # Open chain: disjoint neighbors
            for p in range(0, n_spatial - 1, 2):
                edges_even.append((p, p + 1))
            for p in range(1, n_spatial - 1, 2):
                edges_odd.append((p, p + 1))
        return [edges_even, edges_odd]

    def _build_ring_quads(self, n_spatial: int) -> List[List[Tuple[int, int, int, int]]]:
        quads_even: List[Tuple[int, int, int, int]] = []
        quads_odd: List[Tuple[int, int, int, int]] = []
        if n_spatial < 4:
            return [quads_even, quads_odd]
        # interleaved non-overlapping 4-cycles
        for s in range(0, n_spatial - 3, 4):
            quads_even.append((s, s + 1, s + 2, s + 3))
        for s in range(2, n_spatial - 1, 4):
            if s + 3 < n_spatial:
                quads_odd.append((s, s + 1, s + 2, s + 3))
        return [quads_even, quads_odd]

    def _alpha_wire(self, p: int) -> int:
        return 2 * p

    def _beta_wire(self, p: int) -> int:
        return 2 * p + 1

    def _apply_same_spin_exchange(self, theta: float, p: int, q: int) -> None:
        # exp(-i theta/2 (XX+YY)) on alpha and beta
        qml.SingleExcitation(phi=theta, wires=[self._alpha_wire(p), self._alpha_wire(q)])
        qml.SingleExcitation(phi=theta, wires=[self._beta_wire(p), self._beta_wire(q)])

    def _apply_cross_spin_exchange(self, eta: float, p: int, q: int) -> None:
        # Cross-spin XY exchange for both cross pairs
        qml.SingleExcitation(phi=eta, wires=[self._alpha_wire(p), self._beta_wire(q)])
        qml.SingleExcitation(phi=eta, wires=[self._beta_wire(p), self._alpha_wire(q)])

    def _apply_zz(self, phi: float, p: int, q: int) -> None:
        # Target: exp(-i phi/4 (ZpαZqα + ZpβZqβ))
        # IsingZZ(ang) = exp(-i ang/2 Z⊗Z). Use ang = phi/2 for each spin pair.
        ang = phi / 2.0
        qml.IsingZZ(phi=ang, wires=[self._alpha_wire(p), self._alpha_wire(q)])
        qml.IsingZZ(phi=ang, wires=[self._beta_wire(p), self._beta_wire(q)])

    def _apply_geminal(self, gamma: float, p: int, q: int) -> None:
        # Double excitation (pair transfer) between spatial orbitals p and q
        qml.DoubleExcitation(
            phi=gamma,
            wires=[self._alpha_wire(p), self._beta_wire(p), self._alpha_wire(q), self._beta_wire(q)],
        )

    def _apply_ring_exchange(self, kappa: float, quad: Tuple[int, int, int, int]) -> None:
        # XY ring on four consecutive spatial orbitals, applied per spin channel
        a, b, c, d = quad
        # alpha channel cycle
        qml.SingleExcitation(phi=kappa, wires=[self._alpha_wire(a), self._alpha_wire(b)])
        qml.SingleExcitation(phi=kappa, wires=[self._alpha_wire(b), self._alpha_wire(c)])
        qml.SingleExcitation(phi=kappa, wires=[self._alpha_wire(c), self._alpha_wire(d)])
        qml.SingleExcitation(phi=kappa, wires=[self._alpha_wire(d), self._alpha_wire(a)])
        # beta channel cycle
        qml.SingleExcitation(phi=kappa, wires=[self._beta_wire(a), self._beta_wire(b)])
        qml.SingleExcitation(phi=kappa, wires=[self._beta_wire(b), self._beta_wire(c)])
        qml.SingleExcitation(phi=kappa, wires=[self._beta_wire(c), self._beta_wire(d)])
        qml.SingleExcitation(phi=kappa, wires=[self._beta_wire(d), self._beta_wire(a)])

    def _apply_half_fswap_layer(self, parity: int) -> None:
        # Apply FermionicSWAP on disjoint neighbor bonds of given parity for both spins
        edges = self.edges_by_color[parity % 2]
        for p, q in edges:
            qml.FermionicSWAP(phi=math.pi, wires=[self._alpha_wire(p), self._alpha_wire(q)])
            qml.FermionicSWAP(phi=math.pi, wires=[self._beta_wire(p), self._beta_wire(q)])

    def _apply_orbital_rotation_frame(self, varphi: float, parity: int) -> None:
        # Alternating schedule: even bonds vs odd bonds
        edges = self.edges_by_color[parity % 2]
        for p, q in edges:
            qml.OrbitalRotation(phi=varphi, wires=[
                self._alpha_wire(p), self._beta_wire(p), self._alpha_wire(q), self._beta_wire(q)
            ])

    def _prepare_hf_state(self) -> None:
        # Prepare a closed-shell Hartree-Fock reference by default (interleaved spin ordering)
        n_elec = int(self.hamiltonian.get_electrons())
        n_alpha = math.ceil(n_elec / 2)
        n_beta = n_elec - n_alpha
        occ = [0] * self.n_spin_orb
        for p in range(self.n_spatial_orb):
            if p < n_alpha:
                occ[self._alpha_wire(p)] = 1
            if p < n_beta:
                occ[self._beta_wire(p)] = 1
        qml.BasisState(state=occ, wires=list(range(self.n_spin_orb)))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the EDGE-CRUNCH-ORX ansatz.

        Args:
            params (qml.numpy.ndarray): trainable parameters, flat vector of length self.n_params.
                The parameter ordering is fixed by the constructor.
        """
        # Reference state
        self._prepare_hf_state()

        # Pre and post orbital Z-phase frames (shared across spins per spatial orbital)
        for p in range(self.n_spatial_orb):
            a_start = params[self.offset_alpha_start + p]
            qml.RZ(phi=a_start, wires=self._alpha_wire(p))
            qml.RZ(phi=a_start, wires=self._beta_wire(p))

        # Layered structure
        layer_base = self.offset_layers
        for ell in range(self.L):
            li = layer_base + ell * self.per_layer_params

            # Exchange + ZZ blocks per color and bin (parameter sharing across edges in same bin/color)
            for c in range(self.chi):
                edges = self.edges_by_color[c % 2]
                for b in range(self.exchange_bins):
                    theta = None
                    eta = None
                    phi = None
                    if self.enable_same_spin:
                        theta = params[li]
                        li += 1
                    if self.enable_cross_spin:
                        eta = params[li]
                        li += 1
                    if self.enable_zz:
                        phi = params[li]
                        li += 1
                    # Apply to all edges in this color class
                    for (p, q) in edges:
                        if self.enable_same_spin:
                            self._apply_same_spin_exchange(theta, p, q)
                        if self.enable_cross_spin:
                            self._apply_cross_spin_exchange(eta, p, q)
                        if self.enable_zz:
                            self._apply_zz(phi, p, q)

            # Geminal pair entanglers (disjoint set per layer parity)
            if self.enable_geminal:
                gem_edges = self.edges_by_color[ell % 2]
                for _ in range(self.geminal_bins):
                    gamma = params[li]
                    li += 1
                    for (p, q) in gem_edges:
                        self._apply_geminal(gamma, p, q)

            # Ring-exchange boosts (interleaved plaquettes)
            if self.enable_ring and self.ring_bins > 0:
                quads = self.quads_by_color[ell % 2]
                for _ in range(self.ring_bins):
                    kappa = params[li]
                    li += 1
                    for quad in quads:
                        self._apply_ring_exchange(kappa, quad)

            # Half-layer FSWAP staggering
            if self.enable_swaps:
                self._apply_half_fswap_layer(parity=ell % 2)

            # Insert orbital-rotation frame every K layers (reuse global orbital parameters)
            if self.orbital_bins > 0 and ((ell + 1) % self.K_orbital_period == 0):
                orb_parity = ((ell + 1) // self.K_orbital_period) % 2
                # Share each orbital bin parameter across all pairs in this frame
                # For simplicity (and robustness), use first bin for all; if >1 bins are requested, reuse all bins sequentially.
                # Apply each bin once over the same disjoint set (acts as small-depth Beneš-like mixer).
                for b in range(self.orbital_bins):
                    varphi = params[self.offset_orbital + b]
                    self._apply_orbital_rotation_frame(varphi=varphi, parity=orb_parity)

        # Trailing Z-phase frame
        for p in range(self.n_spatial_orb):
            a_end = params[self.offset_alpha_end + p]
            qml.RZ(phi=a_end, wires=self._alpha_wire(p))
            qml.RZ(phi=a_end, wires=self._beta_wire(p))

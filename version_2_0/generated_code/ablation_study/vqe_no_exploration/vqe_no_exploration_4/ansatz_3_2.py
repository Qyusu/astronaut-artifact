from typing import List, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class SCOPEVQESU2XRAnsatz(BaseVQEAnsatz):
    """SCOPE-VQE-SU2-XR (budgeted, synthesis-aware & measurement-calibrated) ansatz.

    Fixed-structure, SU(2)-tied, parameter-shared interaction graph with:
      - Same-spin SU(2) exchange (XY on alpha and beta)
      - Cross-spin exchange (alpha-beta cross excitations)
      - ZZ interactions (Ising ZZ per spin)
      - Geminal pair entanglers (DoubleExcitation)
      - Ring-exchange boosts (4-orbital XY cycles per spin)
      - Orbital-rotation frames (qml.OrbitalRotation) inserted periodically
      - Routing layer via disjoint FermionicSWAPs (optional)

    Scaling: O(N_s) two-qubit gates per macro-layer on disjoint edge covers; parameters are binned
    and shared to keep m = O(chi*(ex_bins+sx_bins+zz_bins) + geminal_bins + ring_bins) per layer,
    plus 2*N_s Z-phase frames and global orbital frame bins.

    Args:
        device (BaseDevice): execution device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (allowed API only)
        L (int, optional): number of macro-layers. Default: 6
        chi (int, optional): number of color-disjoint edge classes per layer. Default: 2
        ex_bins (int, optional): bins for same-spin exchange parameters per color. Default: 2
        sx_bins (int, optional): bins for cross-spin exchange parameters per color. Default: 1
        zz_bins (int, optional): bins for ZZ interaction parameters per color. Default: 1
        geminal_bins (int, optional): bins for geminal parameters per layer. Default: 1
        ring_bins (int, optional): bins for ring-exchange parameters per layer. Default: 1
        orbital_bins (int, optional): global orbital-rotation parameters reused at each insertion. Default: 1
        K_orbital_period (int, optional): insert orbital frames every K layers. Default: 2
        enable_exchange (bool, optional): enable same-spin exchange. Default: True
        enable_cross_spin (bool, optional): enable cross-spin exchange. Default: True
        enable_zz (bool, optional): enable ZZ terms. Default: True
        enable_geminal (bool, optional): enable geminal entanglers. Default: True
        enable_ring (bool, optional): enable ring-exchange boosts. Default: True
        enable_route (bool, optional): enable disjoint FermionicSWAP routing per layer. Default: True
        route_mode (str, optional): 'fswap' or 'none'. Default: 'fswap'
        periodic (bool, optional): treat spatial orbitals as a ring for edge construction. Default: False
        safety_mode (bool, optional): conservative collapse for large systems. Default: False

    Notes:
        - Parameters are provided externally; this class computes total parameter count and circuit layout.
        - The Hartree-Fock reference is prepared automatically based on electron count.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 6,
        chi: int = 2,
        ex_bins: int = 2,
        sx_bins: int = 1,
        zz_bins: int = 1,
        geminal_bins: int = 1,
        ring_bins: int = 1,
        orbital_bins: int = 1,
        K_orbital_period: int = 2,
        enable_exchange: bool = True,
        enable_cross_spin: bool = True,
        enable_zz: bool = True,
        enable_geminal: bool = True,
        enable_ring: bool = True,
        enable_route: bool = True,
        route_mode: str = "fswap",
        periodic: bool = False,
        safety_mode: bool = False,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes (allowed API only)
        self.n_qubits = self.hamiltonian.get_n_qubits()
        self.n_spin_orb = self.n_qubits
        self.n_spatial_orb = max(1, self.n_spin_orb // 2)

        # Hyperparameters
        self.L = max(1, int(L))
        self.chi = max(1, int(chi))
        self.ex_bins = max(1, int(ex_bins))
        self.sx_bins = max(1, int(sx_bins))
        self.zz_bins = max(1, int(zz_bins))
        self.geminal_bins = max(0, int(geminal_bins))
        self.ring_bins = max(0, int(ring_bins))
        self.orbital_bins = max(0, int(orbital_bins))
        self.K_orbital_period = max(1, int(K_orbital_period))
        self.enable_exchange = bool(enable_exchange)
        self.enable_cross_spin = bool(enable_cross_spin)
        self.enable_zz = bool(enable_zz)
        self.enable_geminal = bool(enable_geminal)
        self.enable_ring = bool(enable_ring)
        self.enable_route = bool(enable_route)
        self.route_mode = route_mode if route_mode in ("fswap", "none") else "fswap"
        self.periodic = bool(periodic)
        self.safety_mode = bool(safety_mode)

        # Safety gating for larger systems: reduce aggressive features and depth
        if self.safety_mode or self.n_qubits > 32:
            self.ex_bins = min(self.ex_bins, 1)
            self.sx_bins = min(self.sx_bins, 1)
            self.zz_bins = min(self.zz_bins, 1)
            self.geminal_bins = min(self.geminal_bins, 1)
            self.ring_bins = 0
            self.enable_ring = False
            self.L = min(self.L, 4)

        # Precompute disjoint edge colorings and ring plaquettes on spatial orbitals
        self.edges_by_color: List[List[Tuple[int, int]]] = self._build_color_edges(
            self.n_spatial_orb, self.periodic
        )
        self.quads_by_color: List[List[Tuple[int, int, int, int]]] = self._build_ring_quads(
            self.n_spatial_orb
        )

        # Parameter layout
        # [alpha_start (n_spatial) | alpha_end (n_spatial) | layers (L * per_layer) | orbital (orbital_bins)]
        self.offset_alpha_start = 0
        self.offset_alpha_end = self.offset_alpha_start + self.n_spatial_orb

        per_color = 0
        if self.enable_exchange:
            per_color += self.ex_bins
        if self.enable_cross_spin:
            per_color += self.sx_bins
        if self.enable_zz:
            per_color += self.zz_bins
        exchange_color_block = self.chi * per_color

        per_layer = exchange_color_block
        if self.enable_geminal:
            per_layer += self.geminal_bins
        if self.enable_ring:
            per_layer += self.ring_bins

        self.per_layer_params = per_layer
        self.offset_layers = self.offset_alpha_end + self.n_spatial_orb
        self.offset_orbital = self.offset_layers + self.L * self.per_layer_params

        self.n_params = self.offset_orbital + (self.orbital_bins if self.orbital_bins > 0 else 0)

    # ---------- helpers ----------
    def _build_color_edges(self, n_spatial: int, periodic: bool) -> List[List[Tuple[int, int]]]:
        edges_even: List[Tuple[int, int]] = []
        edges_odd: List[Tuple[int, int]] = []
        if n_spatial <= 1:
            return [edges_even, edges_odd]
        if periodic:
            # Even perfect matching on ring
            for p in range(0, n_spatial, 2):
                q = (p + 1) % n_spatial
                if p != q:
                    edges_even.append((p, q))
            # Odd perfect matching (shifted)
            for p in range(1, n_spatial + 1, 2):
                a = p % n_spatial
                b = (p + 1) % n_spatial
                if a != b:
                    edges_odd.append((a, b))
        else:
            # Open chain disjoint edges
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
        # Two interleaved non-overlapping 4-cycles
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
        qml.SingleExcitation(phi=theta, wires=[self._alpha_wire(p), self._alpha_wire(q)])
        qml.SingleExcitation(phi=theta, wires=[self._beta_wire(p), self._beta_wire(q)])

    def _apply_cross_spin_exchange(self, eta: float, p: int, q: int) -> None:
        qml.SingleExcitation(phi=eta, wires=[self._alpha_wire(p), self._beta_wire(q)])
        qml.SingleExcitation(phi=eta, wires=[self._beta_wire(p), self._alpha_wire(q)])

    def _apply_zz(self, phi: float, p: int, q: int) -> None:
        ang = phi / 2.0
        qml.IsingZZ(phi=ang, wires=[self._alpha_wire(p), self._alpha_wire(q)])
        qml.IsingZZ(phi=ang, wires=[self._beta_wire(p), self._beta_wire(q)])

    def _apply_geminal(self, gamma: float, p: int, q: int) -> None:
        qml.DoubleExcitation(
            phi=gamma,
            wires=[self._alpha_wire(p), self._beta_wire(p), self._alpha_wire(q), self._beta_wire(q)],
        )

    def _apply_ring_exchange(self, kappa: float, quad: Tuple[int, int, int, int]) -> None:
        a, b, c, d = quad
        # alpha cycle
        qml.SingleExcitation(phi=kappa, wires=[self._alpha_wire(a), self._alpha_wire(b)])
        qml.SingleExcitation(phi=kappa, wires=[self._alpha_wire(b), self._alpha_wire(c)])
        qml.SingleExcitation(phi=kappa, wires=[self._alpha_wire(c), self._alpha_wire(d)])
        qml.SingleExcitation(phi=kappa, wires=[self._alpha_wire(d), self._alpha_wire(a)])
        # beta cycle
        qml.SingleExcitation(phi=kappa, wires=[self._beta_wire(a), self._beta_wire(b)])
        qml.SingleExcitation(phi=kappa, wires=[self._beta_wire(b), self._beta_wire(c)])
        qml.SingleExcitation(phi=kappa, wires=[self._beta_wire(c), self._beta_wire(d)])
        qml.SingleExcitation(phi=kappa, wires=[self._beta_wire(d), self._beta_wire(a)])

    def _apply_route_layer(self, parity: int) -> None:
        if not self.enable_route or self.route_mode == "none":
            return
        edges = self.edges_by_color[parity % 2]
        for p, q in edges:
            qml.FermionicSWAP(phi=math.pi / 2, wires=[self._alpha_wire(p), self._alpha_wire(q)])
            qml.FermionicSWAP(phi=math.pi / 2, wires=[self._beta_wire(p), self._beta_wire(q)])

    def _apply_orbital_rotation_frame(self, varphi: float, parity: int) -> None:
        edges = self.edges_by_color[parity % 2]
        for p, q in edges:
            qml.OrbitalRotation(
                phi=varphi,
                wires=[self._alpha_wire(p), self._beta_wire(p), self._alpha_wire(q), self._beta_wire(q)],
            )

    def _prepare_hf_state(self) -> None:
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

    # ---------- circuit ----------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SCOPE-VQE-SU2-XR ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length self.n_params.
        """
        # Prepare Hartree-Fock reference
        self._prepare_hf_state()

        # Leading Z-phase frame (shared across spins per spatial orbital)
        for p in range(self.n_spatial_orb):
            a_start = params[self.offset_alpha_start + p]
            qml.RZ(phi=a_start, wires=self._alpha_wire(p))
            qml.RZ(phi=a_start, wires=self._beta_wire(p))

        # Layers
        base = self.offset_layers
        for ell in range(self.L):
            li = base + ell * self.per_layer_params

            # Per-color parameter bins for exchange/cross/zz
            for c in range(self.chi):
                edges = self.edges_by_color[c % 2]
                ex_list: List[float] = []
                sx_list: List[float] = []
                zz_list: List[float] = []
                if self.enable_exchange:
                    for _ in range(self.ex_bins):
                        ex_list.append(params[li])
                        li += 1
                if self.enable_cross_spin:
                    for _ in range(self.sx_bins):
                        sx_list.append(params[li])
                        li += 1
                if self.enable_zz:
                    for _ in range(self.zz_bins):
                        zz_list.append(params[li])
                        li += 1
                # Apply shared parameters according to binning across disjoint edges
                for idx, (p, q) in enumerate(edges):
                    if self.enable_exchange and self.ex_bins > 0:
                        theta = ex_list[idx % self.ex_bins]
                        self._apply_same_spin_exchange(theta, p, q)
                    if self.enable_cross_spin and self.sx_bins > 0:
                        eta = sx_list[idx % self.sx_bins]
                        self._apply_cross_spin_exchange(eta, p, q)
                    if self.enable_zz and self.zz_bins > 0:
                        phi = zz_list[idx % self.zz_bins]
                        self._apply_zz(phi, p, q)

            # Geminal pair entanglers on a disjoint edge cover determined by parity
            if self.enable_geminal and self.geminal_bins > 0:
                gem_edges = self.edges_by_color[ell % 2]
                gamma_list: List[float] = []
                for _ in range(self.geminal_bins):
                    gamma_list.append(params[li])
                    li += 1
                for idx, (p, q) in enumerate(gem_edges):
                    gamma = gamma_list[idx % self.geminal_bins]
                    self._apply_geminal(gamma, p, q)

            # Ring-exchange boosts on interleaved plaquettes
            if self.enable_ring and self.ring_bins > 0:
                quads = self.quads_by_color[ell % 2]
                kappa_list: List[float] = []
                for _ in range(self.ring_bins):
                    kappa_list.append(params[li])
                    li += 1
                for idx, quad in enumerate(quads):
                    kappa = kappa_list[idx % self.ring_bins]
                    self._apply_ring_exchange(kappa, quad)

            # Routing layer (optional)
            self._apply_route_layer(parity=ell % 2)

            # Orbital-rotation frames every K layers (reuse global orbital params)
            if self.orbital_bins > 0 and ((ell + 1) % self.K_orbital_period == 0):
                orb_parity = ((ell + 1) // self.K_orbital_period) % 2
                for b in range(self.orbital_bins):
                    varphi = params[self.offset_orbital + b]
                    self._apply_orbital_rotation_frame(varphi=varphi, parity=orb_parity)

        # Trailing Z-phase frame
        for p in range(self.n_spatial_orb):
            a_end = params[self.offset_alpha_end + p]
            qml.RZ(phi=a_end, wires=self._alpha_wire(p))
            qml.RZ(phi=a_end, wires=self._beta_wire(p))

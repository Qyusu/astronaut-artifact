from typing import Dict, List, Optional, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from pennylane import numpy as np
import numpy as onp


class SU2PairedGaussianCASUNJ(BaseVQEAnsatz):
    """SU(2)-Paired-Gaussian CAS-UNJ (NoEcho-1 + Echo≥2).

    A number-conserving, spin-adapted ansatz designed for active-space (CAS) molecular
    Hamiltonians. Layer-1 uses no echo (UG pre-rotation + Jastrow). Layers ≥2 use echoed
    XY-pair blocks interleaved with diagonal Jastrow couplings and spin-phase terms.

    Wires layout (assumed interleaved): [0: Pα, 1: Pβ, 2: (P+1)α, 3: (P+1)β, ...].

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        layers (int, optional): total number of layers L. Default: 3
        ug_threshold (int, optional): enable UG pre-rotation if #spatial_orbitals >= threshold. Default: 6
        ug_depth (int, optional): depth of nearest-neighbor Givens (SingleExcitation) stacks per spin. Default: 1
        jastrow_connectivity (str, optional): 'nn' (nearest-neighbor) or 'all' spatial pairs for Jastrow. Default: 'nn'
        include_bridging (bool, optional): placeholder for CAS-to-external edges; disabled by default. Default: False
        seed_pairs (Optional[List[Tuple[int,int]]], optional): list of (i_occ, a_virt) spatial pairs for geminal seeds.
            If None, pairs HOMO↔LUMO, HOMO-1↔LUMO+1, ... up to min(n_occ, n_virt). Default: None

    Example:
        This class exposes the total parameter count via self.n_params and expects an external
        optimizer to provide a flat params array of shape (n_params,).
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 3,
        ug_threshold: int = 6,
        ug_depth: int = 1,
        jastrow_connectivity: str = "nn",
        include_bridging: bool = False,
        seed_pairs: Optional[List[Tuple[int, int]]] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core counts (use active space if provided, else full)
        n_so_active = self.hamiltonian.get_active_spin_orbitals()
        n_so_full = self.hamiltonian.get_spin_orbitals()
        self.n_qubits = self.hamiltonian.get_n_qubits()
        self.n_spin_orbitals = n_so_active if (n_so_active is not None and n_so_active > 0) else n_so_full
        self.n_spatial = self.n_spin_orbitals // 2

        # Electron numbers
        n_el_active = self.hamiltonian.get_active_electrons()
        n_el_full = self.hamiltonian.get_electrons()
        self.n_electrons = n_el_active if (n_el_active is not None and n_el_active > 0) else n_el_full

        # Hyperparameters
        self.layers = max(1, int(layers))
        self.ug_threshold = max(0, int(ug_threshold))
        self.ug_depth = max(0, int(ug_depth))
        self.jastrow_connectivity = jastrow_connectivity if jastrow_connectivity in ("nn", "all") else "nn"
        self.include_bridging = bool(include_bridging)

        # Derived structural choices
        self.use_ug = self.n_spatial >= self.ug_threshold and self.ug_depth > 0

        # Build seed geminal pairs (occupied ↔ virtual) if not provided
        self.seed_pairs: List[Tuple[int, int]] = []
        n_occ_spatial = max(0, min(self.n_spatial, self.n_electrons // 2))
        n_virt_spatial = self.n_spatial - n_occ_spatial
        if seed_pairs is not None:
            # sanitize provided pairs to fit in [0, n_spatial)
            for (i, a) in seed_pairs:
                if 0 <= i < self.n_spatial and 0 <= a < self.n_spatial and i != a:
                    self.seed_pairs.append((i, a))
        else:
            kmax = min(n_occ_spatial, n_virt_spatial)
            for k in range(kmax):
                i = n_occ_spatial - 1 - k  # HOMO, HOMO-1, ...
                a = n_occ_spatial + k      # LUMO, LUMO+1, ...
                if 0 <= i < self.n_spatial and 0 <= a < self.n_spatial and i != a:
                    self.seed_pairs.append((i, a))

        # Build connectivity sets
        self.nn_edges = [(p, p + 1) for p in range(self.n_spatial - 1)]
        if self.jastrow_connectivity == "all":
            self.j_edges_all = [(p, q) for p in range(self.n_spatial) for q in range(p + 1, self.n_spatial)]
        else:
            self.j_edges_all = list(self.nn_edges)

        # Precompute layer matchings for XY echo (layers >= 2)
        self.layer_matchings: Dict[int, List[Tuple[int, int]]] = {}
        for ell in range(2, self.layers + 1):
            if ell % 2 == 0:
                # even layer: pairs (0,1), (2,3), ...
                edges = [(p, p + 1) for p in range(0, self.n_spatial - 1, 2)]
            else:
                # odd layer: pairs (1,2), (3,4), ...
                edges = [(p, p + 1) for p in range(1, self.n_spatial - 1, 2)]
            self.layer_matchings[ell] = edges

        # Parameter bookkeeping
        self.param_slices: Dict[str, slice] = {}
        self.layer_slices: Dict[int, Dict[str, slice]] = {}
        idx = 0

        # Seeds: XY angles and on-site ZZ (pair) angles per seed pair
        n_seed = len(self.seed_pairs)
        self.param_slices["seed_xy"] = slice(idx, idx + n_seed)
        idx += n_seed
        self.param_slices["seed_zz"] = slice(idx, idx + n_seed)
        idx += n_seed

        # UG pre-rotation per spin (if enabled): ug_depth * (n_spatial - 1) angles per spin
        if self.use_ug and self.n_spatial >= 2:
            n_ug_edges = self.ug_depth * max(0, self.n_spatial - 1)
            self.param_slices["ug_alpha"] = slice(idx, idx + n_ug_edges)
            idx += n_ug_edges
            self.param_slices["ug_beta"] = slice(idx, idx + n_ug_edges)
            idx += n_ug_edges

        # Layer 1 Jastrow edges (no echo)
        n_j1 = len(self.j_edges_all)
        if n_j1 > 0:
            self.param_slices["jastrow_l1"] = slice(idx, idx + n_j1)
            idx += n_j1
        else:
            self.param_slices["jastrow_l1"] = slice(idx, idx)

        # Echo layers ≥ 2
        for ell in range(2, self.layers + 1):
            edges = self.layer_matchings.get(ell, [])
            n_pairs = len(edges)
            # XY angles on matching edges
            s_xy = slice(idx, idx + n_pairs)
            idx += n_pairs
            # Jastrow on same edges
            s_j = slice(idx, idx + n_pairs)
            idx += n_pairs
            # On-site spin-phase per spatial orbital
            s_g = slice(idx, idx + self.n_spatial)
            idx += self.n_spatial
            self.layer_slices[ell] = {"xy": s_xy, "jastrow": s_j, "gamma": s_g}

        # Bridging disabled by default (no parameters allocated). Placeholder only.
        self.n_params = idx

    def _a(self, p: int) -> int:
        """Alpha-wire for spatial orbital p."""
        return 2 * p

    def _b(self, p: int) -> int:
        """Beta-wire for spatial orbital p."""
        return 2 * p + 1

    def _apply_xy_sum_spins(self, p: int, q: int, phi: float) -> None:
        """Apply exp(i phi/4 (XX+YY)) on (pα,qα) and (pβ,qβ)."""
        qml.IsingXY(phi=phi, wires=[self._a(p), self._a(q)])
        qml.IsingXY(phi=phi, wires=[self._b(p), self._b(q)])

    def _apply_spatial_jastrow(self, p: int, q: int, lam: float) -> None:
        """Approximate exp(-i lam * n̄_p n̄_q) using ZZ couplings across spins.
        Implemented as product over spin pairs with IsingZZ(phi=lam/2).
        """
        phi = 0.5 * lam
        qml.IsingZZ(phi=phi, wires=[self._a(p), self._a(q)])
        qml.IsingZZ(phi=phi, wires=[self._a(p), self._b(q)])
        qml.IsingZZ(phi=phi, wires=[self._b(p), self._a(q)])
        qml.IsingZZ(phi=phi, wires=[self._b(p), self._b(q)])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the SU2-Paired-Gaussian CAS-UNJ ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of shape (n_params,)
        """
        # Prepare Hartree–Fock reference state in interleaved spin ordering
        hf = onp.zeros(self.n_qubits, dtype=int)
        hf[: int(self.n_electrons)] = 1
        qml.BasisState(state=hf, wires=range(self.n_qubits))

        # 1) Geminal seeds: for each (i, a)
        s_seed_xy = self.param_slices["seed_xy"]
        s_seed_zz = self.param_slices["seed_zz"]
        for k, (i_sp, a_sp) in enumerate(self.seed_pairs):
            theta = params[s_seed_xy.start + k]
            phi_seed = params[s_seed_zz.start + k]
            # XY on both spins: exp(-i/2 theta * (XX+YY)) = IsingXY(phi=-2*theta)
            self._apply_xy_sum_spins(i_sp, a_sp, phi=-2.0 * theta)
            # On-site ZZ pairs: exp(-i/2 phi * Z_iα Z_iβ) and same for a
            qml.IsingZZ(phi=phi_seed, wires=[self._a(i_sp), self._b(i_sp)])
            qml.IsingZZ(phi=phi_seed, wires=[self._a(a_sp), self._b(a_sp)])

        # 2) UG (unitary Gaussian) pre-rotation as Givens chains per spin, if enabled
        if self.use_ug and self.n_spatial >= 2:
            n_edges_per_layer = max(0, self.n_spatial - 1)
            s_ug_a = self.param_slices["ug_alpha"]
            s_ug_b = self.param_slices["ug_beta"]
            # Alpha spin chain(s)
            for d in range(self.ug_depth):
                base = s_ug_a.start + d * n_edges_per_layer
                for p in range(self.n_spatial - 1):
                    phi = params[base + p]
                    qml.SingleExcitation(phi=phi, wires=[self._a(p), self._a(p + 1)])
            # Beta spin chain(s)
            for d in range(self.ug_depth):
                base = s_ug_b.start + d * n_edges_per_layer
                for p in range(self.n_spatial - 1):
                    phi = params[base + p]
                    qml.SingleExcitation(phi=phi, wires=[self._b(p), self._b(p + 1)])

        # 3) Layer-1 Jastrow (NoEcho-1 policy)
        s_j1 = self.param_slices.get("jastrow_l1", slice(0, 0))
        for e_idx, (p, q) in enumerate(self.j_edges_all):
            lam = params[s_j1.start + e_idx]
            self._apply_spatial_jastrow(p, q, lam)

        # 4) Echo layers (ℓ = 2..L)
        for ell in range(2, self.layers + 1):
            if ell not in self.layer_slices:
                continue
            edges = self.layer_matchings.get(ell, [])
            s_xy = self.layer_slices[ell]["xy"]
            s_j = self.layer_slices[ell]["jastrow"]
            s_g = self.layer_slices[ell]["gamma"]

            # Pre XY on matching edges: exp(-i/4 theta sumσ(XX+YY)) = IsingXY(phi=-theta)
            for e_idx, (p, q) in enumerate(edges):
                theta_l = params[s_xy.start + e_idx]
                self._apply_xy_sum_spins(p, q, phi=-theta_l)

            # Jastrow on matching edges
            for e_idx, (p, q) in enumerate(edges):
                lam_l = params[s_j.start + e_idx]
                self._apply_spatial_jastrow(p, q, lam_l)

            # Post XY (echo) with opposite sign
            for e_idx, (p, q) in enumerate(edges):
                theta_l = params[s_xy.start + e_idx]
                self._apply_xy_sum_spins(p, q, phi=theta_l)

            # On-site spin-phase per spatial orbital: exp(-i/2 gamma (Z_a + Z_b)) = RZ(gamma) on both spins
            for P in range(self.n_spatial):
                gamma_p = params[s_g.start + P]
                qml.RZ(phi=gamma_p, wires=self._a(P))
                qml.RZ(phi=gamma_p, wires=self._b(P))

        # 5) Bridging blocks not included by default (no external wires beyond active space)
        # Intentionally left as no-op to keep compiler-safe and CAS-contained.
        return

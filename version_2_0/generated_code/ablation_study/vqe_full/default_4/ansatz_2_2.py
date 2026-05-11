from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
from typing import Dict, List, Tuple, Optional
from pennylane import numpy as np


class S2PairedCASHVA(BaseVQEAnsatz):
    """S2-Paired CAS HVA with spin-symmetric generators and UG budget.

    Spin is preserved by tying parameters across alpha/beta and using spin-summed
    generators: sum_sigma (XX+YY) and density-density Jastrow terms. Layer-1 builds
    geminal seeds + Jastrow; optional UG pre-rotation with a quantified bandwidth.
    Layers >=2 implement a hardware-efficient variational ansatz (HVA) with
    echoed XY blocks (Layer-A) alternating with bracketed Jastrow (Layer-B).

    Wires are assumed interleaved per spatial orbital: [P_alpha, P_beta, (P+1)_alpha, (P+1)_beta, ...].

    Args:
        device (BaseDevice): execution device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        layers (int, optional): total layers L (>=1). Default: 3
        ug_enable (bool, optional): enable UG pre-rotation layer (before Layer-1 Jastrow). Default: True
        ug_layers (int, optional): number of UG nearest-neighbor Givens layers per spin (parity-alternating). Default: 2
        jastrow_connectivity (str, optional): 'nn' for nearest-neighbor spatial pairs or 'all' for all-to-all. Default: 'nn'
        include_onsite_phase (bool, optional): include per-spatial on-site Z phases in layers >=2. Default: True
        n_seed_pairs (int, optional): number of geminal seed pairs (HOMO/LUMO ladder). Default: 2
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 3,
        ug_enable: bool = True,
        ug_layers: int = 2,
        jastrow_connectivity: str = "nn",
        include_onsite_phase: bool = True,
        n_seed_pairs: int = 2,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core sizes using allowed accessors
        self.n_qubits = self.hamiltonian.get_n_qubits()
        self.n_electrons = self.hamiltonian.get_active_electrons()
        if not isinstance(self.n_electrons, int) or self.n_electrons <= 0:
            self.n_electrons = self.hamiltonian.get_electrons()
        self.n_spin_orbitals = self.hamiltonian.get_active_spin_orbitals()
        if not isinstance(self.n_spin_orbitals, int) or self.n_spin_orbitals <= 0:
            self.n_spin_orbitals = self.hamiltonian.get_spin_orbitals()
        # Fallback to qubit count for spatial sizing consistency
        if not isinstance(self.n_spin_orbitals, int) or self.n_spin_orbitals <= 0:
            self.n_spin_orbitals = self.n_qubits
        self.n_spatial = max(0, self.n_spin_orbitals // 2)

        # Hyperparameters (defaults tuned for accuracy vs depth)
        self.layers = max(1, int(layers))
        self.ug_enable = bool(ug_enable)
        self.ug_layers = max(0, int(ug_layers))
        self.jastrow_connectivity = jastrow_connectivity if jastrow_connectivity in ("nn", "all") else "nn"
        self.include_onsite_phase = bool(include_onsite_phase)
        self.n_seed_pairs = max(0, int(n_seed_pairs))

        # Build connectivity
        self.nn_edges: List[Tuple[int, int]] = [(p, p + 1) for p in range(self.n_spatial - 1)]
        if self.jastrow_connectivity == "all":
            self.j_edges: List[Tuple[int, int]] = [(p, q) for p in range(self.n_spatial) for q in range(p + 1, self.n_spatial)]
        else:
            self.j_edges = list(self.nn_edges)

        # Seed geminal (i,a) pairs: HOMO/LUMO ladder
        n_occ = max(0, min(self.n_spatial, self.n_electrons // 2))
        n_virt = self.n_spatial - n_occ
        kmax = min(self.n_seed_pairs, n_occ, n_virt)
        self.seed_pairs: List[Tuple[int, int]] = []
        for k in range(kmax):
            i = n_occ - 1 - k
            a = n_occ + k
            if 0 <= i < self.n_spatial and 0 <= a < self.n_spatial and i != a:
                self.seed_pairs.append((i, a))

        # Precompute alternating matchings for neighbor pairs by layer index
        # Even index: (0,1),(2,3),... Odd index: (1,2),(3,4),...
        def matching(parity: int) -> List[Tuple[int, int]]:
            start = 0 if parity % 2 == 0 else 1
            return [(p, p + 1) for p in range(start, self.n_spatial - 1, 2)]

        # Store matchings for UG layers and HVA layers >=2
        self.ug_matchings: Dict[int, List[Tuple[int, int]]] = {d: matching(d) for d in range(self.ug_layers)}
        self.hva_matchings: Dict[int, List[Tuple[int, int]]] = {}
        for ell in range(2, self.layers + 1):
            self.hva_matchings[ell] = matching(ell)

        # Parameter indexing
        self.param_slices: Dict[str, slice] = {}
        self.layer_slices: Dict[int, Dict[str, slice]] = {}
        idx = 0

        # Seed blocks: XY and on-site ZZ per seed pair
        n_seed = len(self.seed_pairs)
        self.param_slices["seed_xy"] = slice(idx, idx + n_seed)
        idx += n_seed
        self.param_slices["seed_zz"] = slice(idx, idx + n_seed)
        idx += n_seed

        # UG pre-rotation: one parameter per neighbor pair per UG layer (spins tied via OrbitalRotation)
        if self.ug_enable and self.n_spatial >= 2 and self.ug_layers > 0:
            n_ug_params = sum(len(self.ug_matchings[d]) for d in range(self.ug_layers))
            self.param_slices["ug_phi"] = slice(idx, idx + n_ug_params)
            idx += n_ug_params
        else:
            self.param_slices["ug_phi"] = slice(idx, idx)

        # Layer-1 Jastrow
        n_j1 = len(self.j_edges)
        self.param_slices["jastrow_l1"] = slice(idx, idx + n_j1)
        idx += n_j1

        # Layers >= 2 (HVA). Per layer: XY on matching edges, Jastrow on E, optional onsite phases
        for ell in range(2, self.layers + 1):
            n_xy = len(self.hva_matchings.get(ell, []))
            n_j = len(self.j_edges)
            s_xy = slice(idx, idx + n_xy)
            idx += n_xy
            s_j = slice(idx, idx + n_j)
            idx += n_j
            if self.include_onsite_phase:
                s_g = slice(idx, idx + self.n_spatial)
                idx += self.n_spatial
            else:
                s_g = slice(idx, idx)
            self.layer_slices[ell] = {"xy": s_xy, "j": s_j, "gamma": s_g}

        self.n_params = idx

    # Wire helpers for interleaved alpha/beta ordering
    def _a(self, p: int) -> int:
        return 2 * p

    def _b(self, p: int) -> int:
        return 2 * p + 1

    # Spin-summed XY on spatial pair (p,q)
    def _xy_sum_spins(self, p: int, q: int, theta: float) -> None:
        # e^{-i/2 theta (XX+YY)} == IsingXY(phi=-2*theta)
        qml.IsingXY(phi=-2.0 * theta, wires=[self._a(p), self._a(q)])
        qml.IsingXY(phi=-2.0 * theta, wires=[self._b(p), self._b(q)])

    # Echo-half XY (quarter in exponent)
    def _xy_echo_half(self, p: int, q: int, theta: float, sign: float) -> None:
        # e^{sign * (-i/4) theta (XX+YY)} == IsingXY(phi=sign * -theta)
        qml.IsingXY(phi=sign * (-theta), wires=[self._a(p), self._a(q)])
        qml.IsingXY(phi=sign * (-theta), wires=[self._b(p), self._b(q)])

    # Density-density Jastrow across spatial orbitals (spin-summed approximation)
    def _jastrow(self, p: int, q: int, lam: float) -> None:
        # Implement exp(-i lam n̄_p n̄_q) via product of ZZ with phi = lam/2 on spin pairs
        phi = 0.5 * lam
        qml.IsingZZ(phi=phi, wires=[self._a(p), self._a(q)])
        qml.IsingZZ(phi=phi, wires=[self._a(p), self._b(q)])
        qml.IsingZZ(phi=phi, wires=[self._b(p), self._a(q)])
        qml.IsingZZ(phi=phi, wires=[self._b(p), self._b(q)])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the S2-Paired CAS HVA circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of shape (n_params,).
        """
        # Prepare Hartree-Fock reference state (manual construction to avoid qchem dependency)
        e = int(self.n_electrons)
        n = int(self.n_qubits)
        e = max(0, min(e, n))
        hf = np.zeros(n, dtype=int)
        if e > 0:
            hf[:e] = 1
        qml.BasisState(state=hf, wires=range(self.n_qubits))

        # 1) Geminal seed layer
        s_xy = self.param_slices["seed_xy"]
        s_zz = self.param_slices["seed_zz"]
        for k, (i, a) in enumerate(self.seed_pairs):
            th = params[s_xy.start + k]
            ph = params[s_zz.start + k]
            # Spin-summed XY between (i,a)
            self._xy_sum_spins(i, a, th)
            # On-site pairing ZZ on i and a (spin-symmetric)
            qml.IsingZZ(phi=ph, wires=[self._a(i), self._b(i)])
            qml.IsingZZ(phi=ph, wires=[self._a(a), self._b(a)])

        # 2) UG pre-rotation (spin-adapted orbital rotations), parity-alternating
        s_ug = self.param_slices.get("ug_phi", slice(0, 0))
        if self.ug_enable and s_ug.stop - s_ug.start > 0 and self.n_spatial >= 2:
            uidx = s_ug.start
            for d in range(self.ug_layers):
                edges = self.ug_matchings.get(d, [])
                for (p, q) in edges:
                    # OrbitalRotation applies tied-αβ Givens between adjacent spatial orbitals
                    phi = params[uidx]
                    uidx += 1
                    qml.OrbitalRotation(phi=phi, wires=[self._a(p), self._b(p), self._a(q), self._b(q)])

        # 3) Layer-1 Jastrow
        s_j1 = self.param_slices["jastrow_l1"]
        for e, (p, q) in enumerate(self.j_edges):
            lam = params[s_j1.start + e]
            self._jastrow(p, q, lam)

        # 4) Layers >= 2: alternate A (echoed XY) and B (bracketed Jastrow)
        for ell in range(2, self.layers + 1):
            edges_m = self.hva_matchings.get(ell, [])
            s_xy = self.layer_slices[ell]["xy"]
            s_j = self.layer_slices[ell]["j"]
            s_g = self.layer_slices[ell]["gamma"]

            if ell % 2 == 0:
                # Layer A: echo XY - J - -XY
                for e_idx, (p, q) in enumerate(edges_m):
                    theta = params[s_xy.start + e_idx]
                    self._xy_echo_half(p, q, theta, sign=+1.0)
                for e_idx, (p, q) in enumerate(self.j_edges):
                    lam = params[s_j.start + e_idx]
                    self._jastrow(p, q, lam)
                for e_idx, (p, q) in enumerate(edges_m):
                    theta = params[s_xy.start + e_idx]
                    self._xy_echo_half(p, q, theta, sign=-1.0)
            else:
                # Layer B: J(-lam/2) - XY(theta) - J(+lam/2)
                for e_idx, (p, q) in enumerate(self.j_edges):
                    lam = params[s_j.start + e_idx]
                    self._jastrow(p, q, 0.5 * lam)
                for e_idx, (p, q) in enumerate(edges_m):
                    theta = params[s_xy.start + e_idx]
                    self._xy_sum_spins(p, q, theta)
                for e_idx, (p, q) in enumerate(self.j_edges):
                    lam = params[s_j.start + e_idx]
                    self._jastrow(p, q, -0.5 * lam)

            # Optional on-site spin phase per spatial orbital
            if s_g.stop - s_g.start > 0:
                for P in range(self.n_spatial):
                    gamma = params[s_g.start + P]
                    qml.RZ(phi=gamma, wires=self._a(P))
                    qml.RZ(phi=gamma, wires=self._b(P))

        return

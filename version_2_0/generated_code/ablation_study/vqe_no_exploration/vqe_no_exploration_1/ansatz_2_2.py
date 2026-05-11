from typing import List, Tuple, Dict, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class NPGateSVDGemAnsatz(BaseVQEAnsatz):
    """NPGATE-SVD-Gem ansatz (Production Pipeline):

    Continuous SA-FLR2 with shared per-channel angles (vartheta_g), per-matching
    multipliers (lambda_{g,m}), and fixed SVD-like pair weights w_{p,a}^{(norm)}.
    Adds: lightweight exchange layers, geminal-intrasector mixing, and a Jastrow ZZ ladder.

    The circuit is number-preserving and spin-adapted (apply identical XY blocks on
    alpha and beta spin sectors). All defaults scale to O(N) parameters and are
    chosen for robust accuracy on simulators.

    Args:
        device: target device wrapper
        hamiltonian: molecular Hamiltonian wrapper
        r (Optional[int], default None): number of SA-FLR2 channels; default min(4, N_occ)
        L_prime (Optional[int], default None): number of disjoint matchings per channel; default min(3, max_matchings)
        L_ex (int, default 2): number of extra exchange layers across spatial neighbors
        L_gem (int, default 1): number of geminal-intrasector mixing layers (occ-occ and virt-virt)
        include_jastrow (bool, default True): include ZZ Jastrow ladder
        svd_weights (Optional[Dict[Tuple[int,int], float]], default None): optional pair weights {(p,a): w}
        normalize_weights (bool, default True): normalize pair weights to max 1
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        r: Optional[int] = None,
        L_prime: Optional[int] = None,
        L_ex: int = 2,
        L_gem: int = 1,
        include_jastrow: bool = True,
        svd_weights: Optional[Dict[Tuple[int, int], float]] = None,
        normalize_weights: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Dimensions (only via allowed accessors)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_so_active: int = self.hamiltonian.get_active_spin_orbitals()
        if n_so_active <= 0:
            n_so_active = self.hamiltonian.get_spin_orbitals()
        if n_so_active <= 0:
            n_so_active = self.n_qubits

        electrons: int = self.hamiltonian.get_active_electrons()
        if electrons <= 0:
            electrons = self.hamiltonian.get_electrons()

        # Spin partition
        self.n_alpha: int = self.n_qubits // 2
        self.n_beta: int = self.n_qubits - self.n_alpha
        n_spatial: int = self.n_alpha
        N_occ: int = max(0, min(n_spatial, electrons // 2))
        N_virt: int = max(0, n_spatial - N_occ)
        self._electrons: int = electrons
        self._n_qubits_state: int = self.n_qubits

        # Hyperparameters
        self.L_ex: int = max(0, int(L_ex))
        self.L_gem: int = max(0, int(L_gem))
        self.include_jastrow: bool = bool(include_jastrow)

        # Channels and matchings
        if r is None:
            self.r: int = max(0, min(4, N_occ))
        else:
            self.r = max(0, min(int(r), max(0, N_occ)))

        # Base occupied-virtual pair list sorted by distance to Fermi
        all_pairs: List[Tuple[int, int]] = []
        if N_occ > 0 and N_virt > 0:
            for p in range(N_occ):
                for a in range(N_occ, n_spatial):
                    all_pairs.append((p, a))
            all_pairs.sort(key=lambda t: (t[1] - t[0], t[0]))

        # Build L' disjoint matchings (greedy) reused across channels
        max_disjoint = min(N_occ, N_virt)
        if L_prime is None:
            self.L_prime: int = min(3, max_disjoint) if max_disjoint > 0 else 0
        else:
            self.L_prime = max(0, min(int(L_prime), max_disjoint))

        self.matchings: List[List[Tuple[int, int]]] = []
        for m in range(self.L_prime):
            used_occ = set()
            used_virt = set()
            matching_m: List[Tuple[int, int]] = []
            # offset start to diversify matchings
            for (p, a) in all_pairs[m % max(1, len(all_pairs)) :] + all_pairs[: m % max(1, len(all_pairs))]:
                if (p not in used_occ) and (a not in used_virt):
                    matching_m.append((p, a))
                    used_occ.add(p)
                    used_virt.add(a)
                if len(matching_m) >= max_disjoint:
                    break
            self.matchings.append(matching_m)

        # Pair weights (SVD-like), default heuristic by distance
        self.weights: Dict[Tuple[int, int], float] = {}
        if svd_weights is not None:
            for k, v in svd_weights.items():
                if isinstance(k, tuple) and len(k) == 2:
                    self.weights[(int(k[0]), int(k[1]))] = float(abs(v))
        # Fill missing with heuristic
        if len(self.weights) == 0 and len(all_pairs) > 0:
            for (p, a) in all_pairs:
                d = max(1, a - p)
                self.weights[(p, a)] = 1.0 / float(d)
        # Normalize if requested
        if normalize_weights and len(self.weights) > 0:
            wmax = max(self.weights.values())
            if wmax > 0:
                for k in list(self.weights.keys()):
                    self.weights[k] = self.weights[k] / wmax

        # Exchange layers over spatial neighbors (alpha/beta mirrored)
        self.ex_edges: List[List[Tuple[int, int]]] = []
        for ell in range(self.L_ex):
            parity = ell % 2
            edges = [(i, i + 1) for i in range(parity, max(0, n_spatial - 1), 2)]
            self.ex_edges.append(edges)

        # Geminal intrasector mixing (occ-occ and virt-virt neighbors)
        self.gem_edges: List[List[Tuple[int, int]]] = []
        for ell in range(self.L_gem):
            layer_edges: List[Tuple[int, int]] = []
            parity = ell % 2
            # occ block
            for i in range(parity, max(0, N_occ - 1), 2):
                layer_edges.append((i, i + 1))
            # virt block (shifted by N_occ in spatial indices)
            for j in range(N_occ + parity, max(N_occ, n_spatial - 1), 2):
                layer_edges.append((j, j + 1))
            self.gem_edges.append(layer_edges)

        # Parameter counts and slices
        self.n_vartheta: int = self.r
        self.n_lambda: int = self.r * self.L_prime
        self.n_ex_params: int = sum(len(ed) for ed in self.ex_edges)
        self.n_gem_params: int = sum(len(ed) for ed in self.gem_edges)
        self.n_jastrow: int = (self.n_qubits - 1) if (self.include_jastrow and self.n_qubits >= 2) else 0

        self.n_params: int = (
            self.n_vartheta + self.n_lambda + self.n_ex_params + self.n_gem_params + self.n_jastrow
        )

        # Offsets
        off = 0
        self.slice_vartheta: slice = slice(off, off + self.n_vartheta)
        off += self.n_vartheta
        self.slice_lambda: slice = slice(off, off + self.n_lambda)
        off += self.n_lambda
        self.slice_ex: slice = slice(off, off + self.n_ex_params)
        off += self.n_ex_params
        self.slice_gem: slice = slice(off, off + self.n_gem_params)
        off += self.n_gem_params
        self.slice_jz: slice = slice(off, off + self.n_jastrow)

    def _hf_prep(self) -> None:
        # Construct Hartree-Fock occupation bitstring manually (lowest spin-orbitals filled)
        n = int(self._n_qubits_state)
        e = int(self._electrons)
        e = max(0, min(e, n))
        hf = qml.numpy.zeros(n, dtype=int)
        hf[:e] = 1
        qml.BasisState(hf, wires=range(self.n_qubits))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """NPGATE-SVD-Gem circuit.

        Parameter layout (flat):
            [ vartheta_g (r) | lambda_{g,m} (r*L') | ex_angles (sum_edges_ex) |
              gem_angles (sum_edges_gem) | jastrow_gamma (n_qubits-1) ]
        """
        # HF reference
        self._hf_prep()

        n_spatial = self.n_alpha
        beta_off = self.n_alpha

        # Unpack parameter segments
        vartheta = params[self.slice_vartheta] if self.n_vartheta > 0 else qml.numpy.array([])
        lambdas = params[self.slice_lambda] if self.n_lambda > 0 else qml.numpy.array([])
        ex_params = params[self.slice_ex] if self.n_ex_params > 0 else qml.numpy.array([])
        gem_params = params[self.slice_gem] if self.n_gem_params > 0 else qml.numpy.array([])
        jz_params = params[self.slice_jz] if self.n_jastrow > 0 else qml.numpy.array([])

        # SA-FLR2: shared per-channel, per-matching multipliers, fixed weights
        lam_idx = 0
        for g in range(self.r):
            theta_g = vartheta[g] if self.n_vartheta > 0 else 0.0
            for m in range(self.L_prime):
                lam_gm = lambdas[lam_idx] if self.n_lambda > 0 else 1.0
                lam_idx += 1
                if m >= len(self.matchings):
                    continue
                for (p, a) in self.matchings[m]:
                    w = self.weights.get((p, a), 1.0)
                    theta_eff = theta_g * lam_gm * w
                    # IsingXY: U = exp(i * phi/4 * (XX+YY)); target exp(-i/2 * theta * (XX+YY)) => phi = -2*theta
                    phi_xy = -2.0 * theta_eff
                    # alpha sector
                    if 0 <= p < n_spatial and 0 <= a < n_spatial:
                        qml.IsingXY(phi=phi_xy, wires=[p, a])
                    # beta sector
                    pb = p + beta_off
                    ab = a + beta_off
                    if 0 <= pb < self.n_qubits and 0 <= ab < self.n_qubits:
                        qml.IsingXY(phi=phi_xy, wires=[pb, ab])

        # Extra exchange layers (neighbor XY across spatial chain, mirrored on beta)
        ex_ptr = 0
        for edges in self.ex_edges:
            for (i, j) in edges:
                phi_ex = -2.0 * ex_params[ex_ptr]
                ex_ptr += 1
                # alpha
                if 0 <= i < n_spatial and 0 <= j < n_spatial:
                    qml.IsingXY(phi=phi_ex, wires=[i, j])
                # beta
                ib = i + beta_off
                jb = j + beta_off
                if 0 <= ib < self.n_qubits and 0 <= jb < self.n_qubits:
                    qml.IsingXY(phi=phi_ex, wires=[ib, jb])

        # Geminal intrasector mixing (occ-occ and virt-virt)
        gem_ptr = 0
        for edges in self.gem_edges:
            for (i, j) in edges:
                phi_g = -2.0 * gem_params[gem_ptr]
                gem_ptr += 1
                # alpha
                if 0 <= i < n_spatial and 0 <= j < n_spatial:
                    qml.IsingXY(phi=phi_g, wires=[i, j])
                # beta
                ib = i + beta_off
                jb = j + beta_off
                if 0 <= ib < self.n_qubits and 0 <= jb < self.n_qubits:
                    qml.IsingXY(phi=phi_g, wires=[ib, jb])

        # Jastrow ZZ ladder
        if self.include_jastrow and self.n_jastrow > 0:
            for k in range(self.n_qubits - 1):
                qml.IsingZZ(phi=jz_params[k], wires=[k, k + 1])
        # End circuit (no measurements)

from typing import cast, List, Tuple, Optional, Dict

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class NOPEXJAnsatz(BaseVQEAnsatz):
    """NOPEX-J: Natural-Orbital Paired EXchange with Jastrow Phases.

    This implementation uses only number-conserving or diagonal gates:
    - Exchange (XY) interactions via IsingXX + IsingYY for each selected O–V pair
    - Diagonal Jastrow ZZ interactions on a sparse, distance-based graph
    - Optional on-site RZ phases

    Notes:
    - Natural-orbital reordering is assumed to be a classical pre-step. Here we keep
      the given wire order (no basis-change gates).
    - Active space and connectivity are auto-derived from available metadata without
      accessing any integrals (per project constraints).

    Args:
        device (BaseDevice): backend device
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        L (int, optional): number of layers. Default: 3
        k_pair (int, optional): number of O–V matchings (exchange sublayers) per layer. Default: 2
        k_j (int, optional): Jastrow neighborhood depth in lattice distance (max pair distance included). Default: 3
        B (int, optional): number of Jastrow magnitude bins for parameter sharing. Default: 3
        active_space (Optional[List[int]], optional): list of active spin-orbital indices; if None, auto-select
            a window centered at the Fermi level with a small margin. Default: None
        share_jastrow_bins (bool, optional): if True, share one parameter per bin per layer; otherwise
            assign one parameter per edge. Default: True
        enable_onsite (bool, optional): include on-site RZ phases per active qubit per layer. Default: True
        include_phi (bool, optional): include ZZ phase for each O–V pair (in addition to XY exchange). Default: True

    Example:
        ansatz = NOPEXJAnsatz(device, hamiltonian)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: Optional[int] = 3,
        k_pair: int = 2,
        k_j: int = 3,
        B: int = 3,
        active_space: Optional[List[int]] = None,
        share_jastrow_bins: bool = True,
        enable_onsite: bool = True,
        include_phi: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Basic sizes
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        n_electrons_total: int = int(self.hamiltonian.get_electrons())

        # Hyperparameters (with safe defaults)
        self.L: int = int(3 if L is None else L)
        self.k_pair: int = max(0, int(k_pair))
        self.k_j: int = max(0, int(k_j))
        self.B: int = max(1, int(B))
        self.share_jastrow_bins: bool = bool(share_jastrow_bins)
        self.enable_onsite: bool = bool(enable_onsite)
        self.include_phi: bool = bool(include_phi)

        # Active space selection (auto, centered around Fermi index = n_electrons_total - 1)
        if active_space is None:
            N = self.n_qubits
            n_e = max(0, min(n_electrons_total, N))
            margin = min(4, int(math.ceil(0.1 * max(1, N))))
            # target active count ~ 2*n_e + 2*margin, clamped to [2, N]
            n_active_target = max(2, min(N, 2 * n_e + 2 * margin))
            start = max(0, n_e - n_active_target // 2)
            end = start + n_active_target
            if end > N:
                start = max(0, N - n_active_target)
                end = N
            self.active_wires: List[int] = list(range(start, end))
        else:
            # sanitize user-given active space
            filt = [int(i) for i in active_space if 0 <= int(i) < self.n_qubits]
            self.active_wires = sorted(list(dict.fromkeys(filt)))
            if len(self.active_wires) == 0:
                # fallback to full space if empty after filtering
                self.active_wires = list(range(self.n_qubits))

        self.n_active: int = len(self.active_wires)
        # Position lookup within the active ordering
        self._pos_in_active: Dict[int, int] = {w: idx for idx, w in enumerate(self.active_wires)}

        # HF reference occupation: first n_electrons_total spin orbitals are occupied
        self.n_occ_spin: int = max(0, min(n_electrons_total, self.n_qubits))

        # Split active into occupied/virtual by HF reference
        self.occ_active: List[int] = [w for w in self.active_wires if w < self.n_occ_spin]
        self.virt_active: List[int] = [w for w in self.active_wires if w >= self.n_occ_spin]

        # Build exchange matchings (K_match sublayers)
        self._build_exchange_schedule()

        # Build Jastrow schedule using distance-based sparse graph up to k_j
        self._build_jastrow_schedule()

        # Count parameters per layer and in total
        self._compute_n_params()

    # -------------------------- internal helpers --------------------------
    def _build_exchange_schedule(self) -> None:
        """Construct disjoint O–V matchings per sublayer using a round-robin scheme."""
        n_O = len(self.occ_active)
        n_V = len(self.virt_active)
        if n_O == 0 or n_V == 0 or self.k_pair == 0:
            self.K_match: int = 0
            self.exchange_sublayers: List[List[Tuple[int, int]]] = []
            self.exchange_pairs_flat: List[Tuple[int, int]] = []
            return

        m = min(n_O, n_V)
        occ_use = self.occ_active[:m]
        virt = self.virt_active[:]

        self.K_match = min(self.k_pair, n_V)  # limited by available virtuals
        sublayers: List[List[Tuple[int, int]]] = []
        for s in range(self.K_match):
            layer_pairs: List[Tuple[int, int]] = []
            for t in range(m):
                o = occ_use[t]
                a = virt[(t + s) % n_V]
                layer_pairs.append((o, a))
            sublayers.append(layer_pairs)

        self.exchange_sublayers = sublayers
        # flattened list for parameter indexing convenience
        self.exchange_pairs_flat = [p for sub in sublayers for p in sub]

    def _build_jastrow_schedule(self) -> None:
        """Construct distance-based ZZ edges scheduled into disjoint sublayers.

        For each distance d = 1..d_max, we create two sublayers (even/odd along each residue chain),
        which together cover all edges at that distance without conflicts.
        """
        self.d_max: int = 0
        self.jastrow_sublayers: List[List[Tuple[int, int]]] = []
        if self.n_active <= 1 or self.k_j <= 0:
            return

        self.d_max = min(self.k_j, self.n_active - 1)

        schedule: List[List[Tuple[int, int]]] = []
        # Build sublayers per distance
        for d in range(1, self.d_max + 1):
            edges_even_d: List[Tuple[int, int]] = []
            edges_odd_d: List[Tuple[int, int]] = []
            # residue classes modulo d
            for r in range(d):
                t = 0
                while True:
                    p_idx = r + t * d
                    q_idx = p_idx + d
                    if q_idx >= self.n_active:
                        break
                    p = self.active_wires[p_idx]
                    q = self.active_wires[q_idx]
                    if (t % 2) == 0:
                        edges_even_d.append((p, q))
                    else:
                        edges_odd_d.append((p, q))
                    t += 1
            if len(edges_even_d) > 0:
                schedule.append(edges_even_d)
            if len(edges_odd_d) > 0:
                schedule.append(edges_odd_d)

        self.jastrow_sublayers = schedule

    def _distance_to_bin(self, d: int) -> int:
        """Map a lattice distance d in [1, d_max] to a bin index in [0, B-1]."""
        if self.d_max <= 0:
            return 0
        # linear binning by normalized distance
        # ensure d in [1, d_max]
        d_clamped = max(1, min(d, self.d_max))
        idx = int(math.floor((d_clamped - 1) * self.B / float(self.d_max)))
        return min(self.B - 1, max(0, idx))

    def _compute_n_params(self) -> None:
        # per-layer counts
        n_ex_pairs = len(self.exchange_pairs_flat)
        n_theta = n_ex_pairs
        n_phi = n_ex_pairs if self.include_phi else 0

        # Jastrow params per layer
        if len(self.jastrow_sublayers) == 0:
            n_lambda = 0
        else:
            if self.share_jastrow_bins:
                n_lambda = self.B
            else:
                # count unique edges across all sublayers (each edge is present once)
                unique_edges = set()
                for sub in self.jastrow_sublayers:
                    for e in sub:
                        unique_edges.add(tuple(sorted(e)))
                n_lambda = len(unique_edges)

        n_gamma = self.n_active if self.enable_onsite else 0

        self.n_params_per_layer: int = n_theta + n_phi + n_lambda + n_gamma
        self.n_params: int = self.L * self.n_params_per_layer

    # -------------------------- circuit --------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the NOPEX-J ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat array of parameters with length self.n_params.
        """
        # Prepare HF reference state |1...1 0...0> with n_occ_spin ones
        if self.n_qubits > 0:
            occ = [1 if i < self.n_occ_spin else 0 for i in range(self.n_qubits)]
            qml.BasisState(state=qml.numpy.array(occ, dtype=int), wires=list(range(self.n_qubits)))

        # Layered structure
        idx = 0
        for _ in range(self.L):
            # Exchange stage: XY then optional ZZ for each O–V pair, scheduled by sublayers
            # Apply XY (IsingXX + IsingYY) angles (theta)
            if len(self.exchange_sublayers) > 0:
                # thetas
                for sub in self.exchange_sublayers:
                    for (i, a) in sub:
                        theta = params[idx]
                        idx += 1
                        qml.IsingXX(phi=theta, wires=(i, a))
                        qml.IsingYY(phi=theta, wires=(i, a))
                # phis (ZZ)
                if self.include_phi:
                    for sub in self.exchange_sublayers:
                        for (i, a) in sub:
                            phi = params[idx]
                            idx += 1
                            qml.IsingZZ(phi=phi, wires=(i, a))

            # Jastrow ZZ stage
            if len(self.jastrow_sublayers) > 0:
                if self.share_jastrow_bins:
                    # fetch bin parameters for this layer
                    lam_bins = []
                    for _b in range(self.B):
                        lam_bins.append(params[idx])
                        idx += 1
                    # apply shared-binned lambdas
                    for sub in self.jastrow_sublayers:
                        for (p, q) in sub:
                            # compute lattice distance in active ordering
                            d = abs(self._pos_in_active[p] - self._pos_in_active[q])
                            b = self._distance_to_bin(d)
                            qml.IsingZZ(phi=lam_bins[b], wires=(p, q))
                else:
                    # per-edge lambdas in deterministic order
                    # Build a stable unique edge order consistent with _compute_n_params
                    # We iterate sublayers and apply once per unique edge
                    seen = set()
                    for sub in self.jastrow_sublayers:
                        for (p, q) in sub:
                            edge = tuple(sorted((p, q)))
                            if edge in seen:
                                continue
                            seen.add(edge)
                            lam = params[idx]
                            idx += 1
                            qml.IsingZZ(phi=lam, wires=(p, q))

            # Optional on-site phases
            if self.enable_onsite and self.n_active > 0:
                for w in self.active_wires:
                    gamma = params[idx]
                    idx += 1
                    qml.RZ(phi=gamma, wires=w)

        # End of ansatz

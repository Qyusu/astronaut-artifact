from typing import cast, List, Tuple, Optional, Dict

import math
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class LRLHVAAnsatz(BaseVQEAnsatz):
    """LR-LHVA: Low-Rank, Symmetry-Preserving Hamiltonian Variational Ansatz

    This ansatz approximates a low-rank factorization of electron interactions into R
    latent factors. Each factor induces weighted, number- and Sz-preserving entanglers:
      - Weighted IsingXY (XX+YY) exchanges on disjoint matchings
      - Weighted IsingZZ Jastrow phases on the same graph
      - Weighted on-site RZ phases

    The weights are automatically generated from smooth, low-rank surrogate features
    over the active spin-orbital index to remain device- and qubit-count agnostic and
    to avoid direct access to integrals.

    Args:
        device (BaseDevice): Backend device
        hamiltonian (MolecularHamiltonian): Molecular Hamiltonian wrapper
        L (int, optional): Number of layers. Default: 2
        R (Optional[int], optional): Low-rank factors. If None, auto-chosen from `eta` and `rho`. Default: None
        eta (float, optional): Target cumulative weight fraction for auto-rank. Default: 0.98
        rho (float, optional): Geometric decay for auto-rank (0<rho<1). Default: 0.6
        active_space (Optional[List[int]], optional): Active spin-orbital indices. If None, use all qubits. Default: None
        split_spin (bool, optional): Restrict two-qubit gates to same-spin pairs assuming even/odd wires encode spin. Default: True
        enable_onsite (bool, optional): Include on-site RZ phases. Default: True

    Notes:
        - Basis preparation: prepares HF reference |1..1 0..0> according to electron count.
        - Weighting:
            * Pair weights W_k[pq] = |f_k[p] f_k[q]| normalized to max 1 over allowed pairs.
            * On-site weights u_p: smooth envelope over active positions, max-normalized to 1.
        - Parameter mapping to PennyLane gates:
            * Desired: exp(-i/2 * alpha * W * (XX+YY)) -> IsingXY with phi = -2 * alpha * W
            * Desired: exp(-i/2 * beta  * W * ZZ)      -> IsingZZ with phi = beta * W
            * Desired: exp(-i/2 * gamma * u * Z)       -> RZ with    phi = gamma * u
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        R: Optional[int] = None,
        eta: float = 0.98,
        rho: float = 0.6,
        active_space: Optional[List[int]] = None,
        split_spin: bool = True,
        enable_onsite: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core sizes from Hamiltonian API (only allowed getters)
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.n_electrons: int = int(self.hamiltonian.get_electrons())

        # Hyperparameters
        self.L: int = max(1, int(L))
        self.eta: float = float(eta)
        self.rho: float = float(rho)
        self.split_spin: bool = bool(split_spin)
        self.enable_onsite: bool = bool(enable_onsite)

        # Active space: default all wires to capture global low-rank structure
        if active_space is None:
            self.active_wires: List[int] = list(range(self.n_qubits))
        else:
            filt = [int(i) for i in active_space if 0 <= int(i) < self.n_qubits]
            self.active_wires = sorted(list(dict.fromkeys(filt)))
            if len(self.active_wires) == 0:
                self.active_wires = list(range(self.n_qubits))
        self.n_active: int = len(self.active_wires)

        # HF reference: first n_electrons orbitals occupied
        self.n_occ_spin: int = max(0, min(self.n_electrons, self.n_qubits))

        # Map from wire to active position index
        self._pos_in_active: Dict[int, int] = {w: i for i, w in enumerate(self.active_wires)}

        # Auto rank if not provided
        self.R: int = self._auto_rank(R_user=R)

        # Build disjoint-matchings schedule over allowed edges
        self.matching_sublayers: List[List[Tuple[int, int]]] = self._build_complete_graph_schedule()

        # Precompute factor feature vectors and pair weights W_k
        self.factors_f: List[List[float]] = self._build_factor_features()
        self.W_factors: List[Dict[Tuple[int, int], float]] = self._build_pair_weights()

        # On-site diagonal weights u_p (max-normalized to 1)
        self.u_weights: List[float] = self._build_onsite_weights()

        # Parameter count: 3 scalars per (layer, factor)
        self.n_params_per_layer: int = 3 * self.R
        self.n_params: int = self.L * self.n_params_per_layer

    # -------------------------- helpers --------------------------
    def _auto_rank(self, R_user: Optional[int]) -> int:
        if self.n_active <= 1:
            return 1
        if R_user is not None:
            return max(1, min(int(R_user), self.n_active))
        # Use geometric spectrum heuristic: cumulative fraction = 1 - rho**(2R) >= eta
        r = max(1e-6, min(0.999, float(self.rho)))
        target = 1.0 - float(self.eta)
        target = max(1e-6, min(0.999, target))
        # Solve rho**(2R) <= 1 - eta -> R >= 0.5 * log(1-eta)/log(rho)
        denom = math.log(r)
        R_est = int(math.ceil(0.5 * math.log(target) / denom)) if denom != 0 else 1
        R_est = max(1, R_est)
        # Modest cap to avoid overly large ranks by default
        return max(1, min(R_est, self.n_active))

    def _sectorize(self) -> List[List[int]]:
        if not self.split_spin:
            return [self.active_wires]
        even = [w for w in self.active_wires if (w % 2) == 0]
        odd = [w for w in self.active_wires if (w % 2) == 1]
        sectors = []
        if len(even) > 0:
            sectors.append(even)
        if len(odd) > 0:
            sectors.append(odd)
        return sectors if len(sectors) > 0 else [self.active_wires]

    def _build_complete_graph_schedule(self) -> List[List[Tuple[int, int]]]:
        """Round-robin edge-coloring for disjoint pair matchings per sublayer.
        Built per spin sector and concatenated to preserve Sz.
        """
        sublayers: List[List[Tuple[int, int]]] = []
        for sector in self._sectorize():
            n = len(sector)
            if n < 2:
                continue
            # Round-robin tournament scheduling
            # Use a working list; add a dummy None if odd
            work = sector[:]
            has_dummy = False
            if n % 2 == 1:
                work.append(None)  # type: ignore
                has_dummy = True
            m = len(work)
            rounds = m - 1
            for r in range(rounds):
                pairs: List[Tuple[int, int]] = []
                for i in range(m // 2):
                    a = work[i]
                    b = work[m - 1 - i]
                    if a is None or b is None:
                        continue
                    pairs.append((a, b))
                if len(pairs) > 0:
                    sublayers.append(pairs)
                # rotate all but first element
                work = [work[0], work[-1]] + work[1:-1]
            # If odd original n, there are 'm' rounds but we used rounds=m-1 like even; fine for coverage
        return sublayers

    def _build_factor_features(self) -> List[List[float]]:
        """Construct R smooth Gaussian feature vectors over active positions."""
        f_list: List[List[float]] = []
        if self.n_active == 0:
            return f_list
        pos = [self._pos_in_active[w] for w in self.active_wires]
        # centers distributed across the active range
        if self.R == 1:
            centers = [0.5 * (self.n_active - 1)]
        else:
            centers = [t * (self.n_active - 1) / float(self.R - 1) for t in range(self.R)]
        # width relative to system size
        sigma = max(1.0, 0.35 * max(1, self.n_active - 1))
        inv_two_sig2 = 1.0 / (2.0 * sigma * sigma)
        for c in centers:
            f = [math.exp(-((p - c) * (p - c)) * inv_two_sig2) for p in pos]
            # normalize max to 1 to keep numeric scale
            fmax = max(f) if len(f) > 0 else 1.0
            f = [val / (fmax if fmax > 0 else 1.0) for val in f]
            f_list.append(f)
        return f_list

    def _allowed_edges(self) -> List[Tuple[int, int]]:
        edges: List[Tuple[int, int]] = []
        for i in range(self.n_active):
            p = self.active_wires[i]
            for j in range(i + 1, self.n_active):
                q = self.active_wires[j]
                if self.split_spin and ((p % 2) != (q % 2)):
                    continue
                edges.append((p, q))
        return edges

    def _build_pair_weights(self) -> List[Dict[Tuple[int, int], float]]:
        """Compute per-factor pair weights W_k[pq] with max over allowed edges normalized to 1."""
        edges = self._allowed_edges()
        if len(edges) == 0 or self.n_active == 0:
            return [{} for _ in range(self.R)]
        # Map wire->local index in active list
        idx_map: Dict[int, int] = {w: i for i, w in enumerate(self.active_wires)}
        W_all: List[Dict[Tuple[int, int], float]] = []
        for f in self.factors_f:
            # compute max |f[p]*f[q]| over allowed edges
            maxpq = 0.0
            for (p, q) in edges:
                fp = abs(f[idx_map[p]])
                fq = abs(f[idx_map[q]])
                val = fp * fq
                if val > maxpq:
                    maxpq = val
            if maxpq <= 0.0:
                maxpq = 1.0
            Wk: Dict[Tuple[int, int], float] = {}
            for (p, q) in edges:
                fp = abs(f[idx_map[p]])
                fq = abs(f[idx_map[q]])
                Wk[(p, q)] = (fp * fq) / maxpq
            W_all.append(Wk)
        return W_all

    def _build_onsite_weights(self) -> List[float]:
        """Smooth on-site envelope u_p over active positions, max-normalized to 1."""
        if self.n_active == 0:
            return []
        pos = [self._pos_in_active[w] for w in self.active_wires]
        center = 0.5 * (self.n_active - 1)
        # Triangular envelope peaked at center
        u = [1.0 - abs(p - center) / (center if center > 0 else 1.0) for p in pos]
        umax = max(u) if len(u) > 0 else 1.0
        return [val / (umax if umax > 0 else 1.0) for val in u]

    # -------------------------- circuit --------------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the LR-LHVA ansatz circuit.

        Args:
            params (qml.numpy.ndarray): Flat array with length = self.n_params.
                                       Order per layer: [alpha_k, beta_k, gamma_k] for k=0..R-1.
        """
        # Prepare HF reference state with n_occ_spin ones on lowest-index wires
        if self.n_qubits > 0:
            occ = [1 if i < self.n_occ_spin else 0 for i in range(self.n_qubits)]
            qml.BasisState(state=qml.numpy.array(occ, dtype=int), wires=list(range(self.n_qubits)))

        # Early exits if no active interactions
        if self.n_active <= 0:
            return

        # Pre-captured schedules and weights
        sublayers = self.matching_sublayers
        R = self.R
        W = self.W_factors
        u = self.u_weights
        w_eps = 1e-12

        idx = 0
        for _ in range(self.L):
            for k in range(R):
                # Shared parameters per factor
                alpha = params[idx]; idx += 1
                beta = params[idx]; idx += 1
                gamma = params[idx]; idx += 1

                # Exchange (XY) with weights W_k
                if len(sublayers) > 0 and len(W[k]) > 0:
                    for sub in sublayers:
                        for (p, q) in sub:
                            w_pq = W[k].get((p, q), 0.0)
                            if abs(w_pq) <= w_eps:
                                continue
                            phi_xy = -2.0 * alpha * w_pq
                            qml.IsingXY(phi=phi_xy, wires=(p, q))

                # Jastrow (ZZ) with weights W_k
                if len(sublayers) > 0 and len(W[k]) > 0:
                    for sub in sublayers:
                        for (p, q) in sub:
                            w_pq = W[k].get((p, q), 0.0)
                            if abs(w_pq) <= w_eps:
                                continue
                            phi_zz = beta * w_pq
                            qml.IsingZZ(phi=phi_zz, wires=(p, q))

                # On-site phases
                if self.enable_onsite and len(u) == self.n_active:
                    for i, w in enumerate(self.active_wires):
                        phi_z = gamma * u[i]
                        if abs(phi_z) <= 0.0:
                            qml.RZ(phi=phi_z, wires=w)
                        else:
                            qml.RZ(phi=phi_z, wires=w)
        # end of circuit

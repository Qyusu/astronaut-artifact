from typing import Dict, List, Tuple, cast

import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class OVB_RVB_XJ_Lite_v3(BaseVQEAnsatz):
    """OVB-RVB-XJ-Lite v3 ansatz: SU(2) number-conserving layers with low-rank per-edge corrections.

    - Layers are formed via round-robin matchings of spatial orbitals (independent of qubit count).
    - Each edge (p,q) applies same-spin exchange (alpha and beta) using qml.SingleExcitation.
    - A shared base angle per layer-group is augmented by a low-rank, symmetric correction
      Delta^{(l)}_{pq} from factor matrices U^{(l)}, V^{(l)} of rank r.
    - Optional diagonal ZZ entanglers per edge share the same correction term.
    - Optional Hartree-Fock reference state preparation.

    Args:
        device (BaseDevice): execution device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian handle (use only allowed getters)
        rank_r (int, optional): low-rank correction rank r in Delta^{(l)}; default 2 for high accuracy
        cap_L (int | None, optional): number of macro layers; if None, L = min(ceil(log2 Ns), 4)
        param_tying_group_size (int, optional): tie base angles across this many consecutive layers; default 2
        low_rank_keep_frac (float, optional): fraction of edges per layer kept by locality heuristic; default 0.95
        random_hedge_fraction (float, optional): drop this fraction of kept edges at random per layer; default 0.0
        include_phi_diag (bool, optional): include ZZ per-edge diagonal entangler with its own base angle; default True
        prepare_hf (bool, optional): prepare closed-shell HF bitstring on active spin orbitals; default True
        seed (int, optional): RNG seed for hedging; default 123
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        rank_r: int = 2,
        cap_L: int | None = None,
        param_tying_group_size: int = 2,
        low_rank_keep_frac: float = 0.95,
        random_hedge_fraction: float = 0.0,
        include_phi_diag: bool = True,
        prepare_hf: bool = True,
        seed: int = 123,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Problem sizes via allowed getters only
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        n_act_so = self.hamiltonian.get_active_spin_orbitals()
        if n_act_so is None or n_act_so <= 0:
            n_act_so = self.hamiltonian.get_spin_orbitals()
        if n_act_so is None or n_act_so <= 0:
            n_act_so = self.n_qubits
        self.n_spin_orb: int = int(n_act_so)

        n_act_orb = self.hamiltonian.get_active_orbitals()
        if n_act_orb is None or n_act_orb <= 0:
            n_act_orb = self.hamiltonian.get_molecular_orbitals()
        if n_act_orb is None or n_act_orb <= 0:
            n_act_orb = max(1, self.n_spin_orb // 2)
        self.Ns: int = int(n_act_orb)  # number of spatial orbitals

        # Hyperparameters
        self.rank_r: int = max(1, int(rank_r))
        self.group_size: int = max(1, int(param_tying_group_size))
        self.keep_frac: float = float(np.clip(low_rank_keep_frac, 0.0, 1.0))
        self.hedge_frac: float = float(np.clip(random_hedge_fraction, 0.0, 1.0))
        self.include_phi_diag: bool = bool(include_phi_diag)
        self.prepare_hf: bool = bool(prepare_hf)
        self.seed: int = int(seed)

        # Determine number of layers L (cap). Round-robin supports up to Ns-1 layers (Ns even)
        max_rr_layers = max(1, self.Ns - 1)
        default_L = int(min(max_rr_layers, max(1, int(np.ceil(np.log2(max(self.Ns, 2)))))))
        self.L: int = int(min(cap_L, max_rr_layers)) if cap_L is not None else default_L

        # Build round-robin matchings and prune edges per layer
        rr_layers = self._build_round_robin_matchings(self.Ns)[: self.L]
        rng = np.random.RandomState(self.seed)
        self.layer_edges: List[List[Tuple[int, int]]] = []
        for edges in rr_layers:
            kept = self._retain_top_fraction_by_distance(edges, frac=self.keep_frac)
            if self.hedge_frac > 0.0 and len(kept) > 0:
                n_drop = int(np.ceil(self.hedge_frac * len(kept)))
                if n_drop > 0:
                    drop_idx = set(rng.choice(len(kept), size=min(n_drop, len(kept)), replace=False).tolist())
                    kept = [e for j, e in enumerate(kept) if j not in drop_idx]
            self.layer_edges.append(kept)

        # Group layers for parameter tying of base angles
        self.groups: List[List[int]] = [list(range(s, min(self.L, s + self.group_size))) for s in range(0, self.L, self.group_size)]
        self.layer_to_group: Dict[int, int] = {}
        for gi, glist in enumerate(self.groups):
            for l in glist:
                self.layer_to_group[l] = gi

        # Parameter indexing
        # 1) Base angles per group: theta_xy and (optional) phi_zz
        self.base_theta_idx: Dict[int, int] = {}
        self.base_phi_idx: Dict[int, int] = {}
        param_counter = 0
        for gi in range(len(self.groups)):
            self.base_theta_idx[gi] = param_counter
            param_counter += 1
            if self.include_phi_diag:
                self.base_phi_idx[gi] = param_counter
                param_counter += 1

        # 2) Low-rank factor matrices per layer: U^{(l)} and V^{(l)} of shape (Ns, r)
        # Indexing: (l, mat, t, p) -> idx, where mat in {'U','V'}, t in [0..r-1], p in [0..Ns-1]
        self.lr_index: Dict[Tuple[int, str, int, int], int] = {}
        for l in range(self.L):
            for t in range(self.rank_r):
                # U row params
                for p in range(self.Ns):
                    self.lr_index[(l, 'U', t, p)] = param_counter
                    param_counter += 1
                # V row params
                for p in range(self.Ns):
                    self.lr_index[(l, 'V', t, p)] = param_counter
                    param_counter += 1

        self.n_params: int = int(param_counter)

        # Cache electrons for HF state
        nelec = self.hamiltonian.get_active_electrons()
        if nelec is None or nelec <= 0:
            nelec = self.hamiltonian.get_electrons()
        self.n_electrons: int = int(max(0, nelec))

    def _build_round_robin_matchings(self, n: int) -> List[List[Tuple[int, int]]]:
        """Create round-robin perfect matchings for n nodes (spatial orbitals).
        For odd n, one node is idle per round. Returns a list of layers of (p,q) with p<q.
        """
        if n <= 1:
            return [[]]
        players = list(range(n))
        odd = False
        if n % 2 == 1:
            players.append(-1)
            n += 1
            odd = True
        layers: List[List[Tuple[int, int]]] = []
        half = n // 2
        for _ in range(n - 1):
            pairs = []
            for i in range(half):
                a, b = players[i], players[n - 1 - i]
                if a != -1 and b != -1:
                    pairs.append((min(a, b), max(a, b)))
            layers.append(pairs)
            # rotate except first
            players = [players[0]] + [players[-1]] + players[1:-1]
        if odd:
            pass
        return layers

    def _retain_top_fraction_by_distance(
        self, edges: List[Tuple[int, int]], frac: float
    ) -> List[Tuple[int, int]]:
        if frac >= 1.0:
            return list(edges)
        if len(edges) == 0:
            return []
        sorted_edges = sorted(edges, key=lambda pq: abs(pq[0] - pq[1]))
        k = int(np.ceil(frac * len(sorted_edges)))
        return sorted_edges[:k]

    def _p_wire(self, p: int, spin: str) -> int:
        # spin-orbital index mapping: alpha->0 offset, beta->+1
        return 2 * p + (1 if spin == 'beta' else 0)

    def _prepare_reference(self) -> None:
        if self.n_electrons <= 0:
            return
        occ = np.zeros(self.n_qubits, dtype=int)
        ne = int(min(self.n_electrons, self.n_qubits))
        occ[:ne] = 1
        qml.BasisState(state=occ, wires=range(self.n_qubits))

    def _delta_corr(self, params: qml.numpy.ndarray, l: int, p: int, q: int) -> qml.numpy.ndarray:
        """Compute Delta^{(l)}_{pq} = 0.5 * sum_t ( U[p,t] V[q,t] + U[q,t] V[p,t] )."""
        acc = 0.0
        for t in range(self.rank_r):
            up = params[self.lr_index[(l, 'U', t, p)]]
            vq = params[self.lr_index[(l, 'V', t, q)]]
            uq = params[self.lr_index[(l, 'U', t, q)]]
            vp = params[self.lr_index[(l, 'V', t, p)]]
            acc = acc + 0.5 * (up * vq + uq * vp)
        return acc

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Apply OVB-RVB-XJ-Lite v3 circuit.

        - Optional HF reference state.
        - For each layer, apply per-edge same-spin SingleExcitation with angle (theta_group + Delta_l[pq]).
        - Optionally, apply per-edge IsingZZ on same-spin wires with angle (phi_group + Delta_l[pq]).

        Args:
            params (qml.numpy.ndarray): flattened parameter vector of length n_params. Do not reassign.
        """
        if self.prepare_hf:
            self._prepare_reference()

        for l in range(self.L):
            gi = self.layer_to_group[l]
            theta_base = params[self.base_theta_idx[gi]]
            phi_base = params[self.base_phi_idx[gi]] if self.include_phi_diag else 0.0

            for (p, q) in self.layer_edges[l]:
                pa = self._p_wire(p, 'alpha')
                pb = self._p_wire(p, 'beta')
                qa = self._p_wire(q, 'alpha')
                qb = self._p_wire(q, 'beta')
                if max(pa, pb, qa, qb) >= self.n_qubits:
                    continue

                dlt = self._delta_corr(params=params, l=l, p=p, q=q)
                theta_edge = theta_base + dlt
                phi_edge = phi_base + dlt

                # Same-spin exchange (number and Sz conserving)
                qml.SingleExcitation(phi=theta_edge, wires=[pa, qa])
                qml.SingleExcitation(phi=theta_edge, wires=[pb, qb])

                # Optional diagonal ZZ entangler per spin
                if self.include_phi_diag:
                    qml.IsingZZ(phi=phi_edge, wires=[pa, qa])
                    qml.IsingZZ(phi=phi_edge, wires=[pb, qb])

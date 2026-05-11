from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.

import math
from typing import List, Tuple, Optional


class DS_ABS_PH_d(BaseVQEAnsatz):
    """DS-ABS-PH-d: SU(2)-aware Distance-Sliced Asymmetric Backflow with Pair-Hopping and OV exchange.

    Canonical spin-orbital ordering: [i_up, i_down, (i+1)_up, (i+1)_down, ...].

    Per block, for distances d in `distances`:
      - Pre XY exchange on same-spin pairs (economy mode) or SU(2)-aware exchange (strict mode) between spatial orbitals i and i+d
      - Local Jastrow ZZ phases n_i n_{i+d} (implemented as ZZ on same-spin pairs)
      - Post XY exchange
      - Pair-hopping (DoubleExcitation) across `pair_distances`
      - Optional short OO/VV mixing (Givens chains) within α and β spin blocks
      - Sparsified occupied-virtual exchange across a capped set of OV edges

    Args:
        device: wrapped device
        hamiltonian: MolecularHamiltonian (only get_* methods used)
        n_blocks (int, optional): number of repeating blocks B. Default: 2
        distances (Optional[List[int]], optional): distance slices for exchange/Jastrow. Default: [1, 2, 4]
        pair_distances (Optional[List[int]], optional): distances for pair-hopping kernel. Default: [1]
        su2_mode (str, optional): 'economy' (same-spin XY) or 'strict' (adds ZZ terms to emulate 2 S·S). Default: 'economy'
        k_edge (int, optional): OV edges per occupied orbital to retain. Default: 3
        span_cap_factor (float, optional): cap for OV span as fraction of N_sp (S_max = ceil(f*N_sp)). Default: 0.15
        mix_depth (int, optional): OO/VV mixing Givens depth (alternating even/odd layers). Default: 1
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_blocks: int = 2,
        distances: Optional[List[int]] = None,
        pair_distances: Optional[List[int]] = None,
        su2_mode: str = "economy",
        k_edge: int = 3,
        span_cap_factor: float = 0.15,
        mix_depth: int = 1,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes via allowed accessors only
        self.n_qubits = int(self.hamiltonian.get_n_qubits())
        n_spin_orb = int(self.hamiltonian.get_spin_orbitals())
        if n_spin_orb <= 0:
            n_spin_orb = self.n_qubits
        # spatial orbitals, clamped to device qubit count to avoid length mismatches
        self.n_sp = max(1, n_spin_orb // 2)
        self.n_sp = min(self.n_sp, max(1, self.n_qubits // 2))

        # Distances
        if distances is None:
            distances = [1, 2, 4]
        self.distances: List[int] = [d for d in distances if 0 < d < self.n_sp]
        if len(self.distances) == 0 and self.n_sp > 1:
            self.distances = [1]
        self.n_blocks = max(1, int(n_blocks))

        # Pair-hopping distances
        if pair_distances is None:
            pair_distances = [1]
        self.pair_distances: List[int] = [d for d in pair_distances if 0 < d < self.n_sp]

        # SU(2) mode
        self.su2_mode = su2_mode if su2_mode in ("economy", "strict") else "economy"

        # OV sparsification parameters
        self.k_edge = max(0, int(k_edge))
        self.S_max = max(1, int(math.ceil(span_cap_factor * self.n_sp)))

        # Mixing depth
        self.mix_depth = max(0, int(mix_depth))

        # Electron count and HF reference
        ne_act = self.hamiltonian.get_active_electrons()
        if not isinstance(ne_act, int) or ne_act <= 0:
            ne_act = int(self.hamiltonian.get_electrons())
        ne = max(0, int(ne_act))
        self.n_alpha = min(self.n_sp, ne // 2)
        self.n_beta = min(self.n_sp, ne - self.n_alpha)

        # Build HF bitstring in canonical interleaved order [i_up, i_down, ...]
        self.hf_bits = self._build_hf_bitstring_interleaved(self.n_sp, self.n_alpha, self.n_beta)

        # Precompute OV edges and edge-color matchings
        self.ov_edges: List[Tuple[int, int]] = self._build_ov_edges(
            n_sp=self.n_sp, n_occ=self.n_alpha, k_edge=self.k_edge, S_max=self.S_max
        )
        self.ov_matchings: List[List[Tuple[int, int]]] = self._build_matchings(self.ov_edges)

        # Parameter counting
        nd = len(self.distances)
        sum_pairs = sum(self.n_sp - d for d in self.distances)
        n_edges = len(self.ov_edges)
        n_dp = len(self.pair_distances)

        per_block = 0
        per_block += nd  # theta_pre per distance
        per_block += sum_pairs  # Jastrow local gamma_{i,d}
        per_block += nd  # theta_post per distance
        if self.su2_mode == "strict":
            per_block += nd  # extra ZZ strength per distance (eta_d)
        per_block += n_dp  # pair-hopping xi_d per distance
        per_block += 4 * self.mix_depth  # OO/VV mixing angles per layer (even/odd for O and V)
        per_block += 2 * n_edges  # OV exchange: (theta, phi) per edge

        self.n_params = max(1, self.n_blocks * per_block)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Build the DS-ABS-PH-d ansatz circuit.

        Parameter ordering per block b:
          [ theta_pre[d]*nd, Jastrow_local[sum_pairs], theta_post[d]*nd, (eta[d]*nd if strict),
            pair_hop[xi_d]*n_dp, mix_angles*(4*mix_depth), OV_exch[(theta,phi) per edge] ]
        """
        n_sp = self.n_sp
        if n_sp <= 0:
            return

        # Wire helpers: canonical interleaved ordering
        def w_alpha(i: int) -> int:
            return 2 * i

        def w_beta(i: int) -> int:
            return 2 * i + 1

        # Local helper: apply FSim-equivalent using native gates to avoid QubitUnitary decomposition
        def _apply_fsim(theta, phi, wires):
            # exp[-i (theta/2) (XX+YY)] part
            qml.IsingXX(phi=theta, wires=wires)
            qml.IsingYY(phi=theta, wires=wires)
            # diag(1,1,1,e^{-i phi}) part
            qml.ControlledPhaseShift(phi=-phi, wires=wires)

        # Prepare HF state
        qml.BasisState(state=self.hf_bits, wires=range(self.n_qubits))

        nd = len(self.distances)
        sum_pairs = sum(n_sp - d for d in self.distances)
        n_edges = len(self.ov_edges)
        n_dp = len(self.pair_distances)

        idx = 0
        for _b in range(self.n_blocks):
            # Pre XY globals per distance
            theta_pre = params[idx : idx + nd]
            idx += nd
            # Jastrow local per (d,i)
            jastrow_loc = params[idx : idx + sum_pairs]
            idx += sum_pairs
            # Post XY globals per distance
            theta_post = params[idx : idx + nd]
            idx += nd
            # Strict SU(2) extra ZZ weight per distance
            eta = None
            if self.su2_mode == "strict":
                eta = params[idx : idx + nd]
                idx += nd
            # Pair-hopping xi per pair-distance
            xi = params[idx : idx + n_dp]
            idx += n_dp
            # OO/VV mixing angles per layer (OO_even, OO_odd, VV_even, VV_odd)
            mix_angles = params[idx : idx + 4 * self.mix_depth]
            idx += 4 * self.mix_depth
            # OV exchange (theta, phi) per edge
            ov_theta = params[idx : idx + n_edges]
            idx += n_edges
            ov_phi = params[idx : idx + n_edges]
            idx += n_edges

            # Distance-sliced sandwiches
            jp = 0  # pointer into jastrow_loc
            for d_i, d in enumerate(self.distances):
                th_pre = theta_pre[d_i]
                th_post = theta_post[d_i]
                eta_d = eta[d_i] if (eta is not None) else 0.0
                for i in range(0, n_sp - d):
                    j = i + d
                    # Pre XY same-spin exchange
                    qml.IsingXX(phi=th_pre, wires=[w_alpha(i), w_alpha(j)])
                    qml.IsingYY(phi=th_pre, wires=[w_alpha(i), w_alpha(j)])
                    qml.IsingXX(phi=th_pre, wires=[w_beta(i), w_beta(j)])
                    qml.IsingYY(phi=th_pre, wires=[w_beta(i), w_beta(j)])
                    # Optional SU(2)-aware additional ZZ couplings
                    if eta is not None and eta_d != 0.0:
                        qml.IsingZZ(phi=eta_d, wires=[w_alpha(i), w_alpha(j)])
                        qml.IsingZZ(phi=eta_d, wires=[w_beta(i), w_beta(j)])
                    # Jastrow ZZ (number-number on same spins as proxy)
                    gamma_ij = jastrow_loc[jp]
                    jp += 1
                    qml.IsingZZ(phi=gamma_ij, wires=[w_alpha(i), w_alpha(j)])
                    qml.IsingZZ(phi=gamma_ij, wires=[w_beta(i), w_beta(j)])
                    # Post XY exchange
                    qml.IsingXX(phi=th_post, wires=[w_alpha(i), w_alpha(j)])
                    qml.IsingYY(phi=th_post, wires=[w_alpha(i), w_alpha(j)])
                    qml.IsingXX(phi=th_post, wires=[w_beta(i), w_beta(j)])
                    qml.IsingYY(phi=th_post, wires=[w_beta(i), w_beta(j)])

            # Pair-hopping kernel (DoubleExcitation) across pair_distances
            for pd_i, d in enumerate(self.pair_distances):
                xi_d = xi[pd_i]
                for i in range(0, n_sp - d):
                    j = i + d
                    qml.DoubleExcitation(
                        phi=xi_d,
                        wires=[w_alpha(i), w_beta(i), w_alpha(j), w_beta(j)],
                    )

            # OO/VV short-range mixing (Givens chains) within α and β blocks
            if self.mix_depth > 0:
                n_occ = self.n_alpha
                n_virt = max(0, n_sp - n_occ)
                ang_ptr = 0
                for _layer in range(self.mix_depth):
                    oo_even = mix_angles[ang_ptr]
                    oo_odd = mix_angles[ang_ptr + 1]
                    vv_even = mix_angles[ang_ptr + 2]
                    vv_odd = mix_angles[ang_ptr + 3]
                    ang_ptr += 4
                    # Occupied region [0..n_occ-1]
                    for parity in (0, 1):
                        ang = oo_even if parity == 0 else oo_odd
                        for i in range(parity, max(0, n_occ - 1), 2):
                            qml.SingleExcitation(phi=ang, wires=[w_alpha(i), w_alpha(i + 1)])
                            qml.SingleExcitation(phi=ang, wires=[w_beta(i), w_beta(i + 1)])
                    # Virtual region [n_occ..n_sp-1]
                    base = n_occ
                    for parity in (0, 1):
                        ang = vv_even if parity == 0 else vv_odd
                        for k in range(parity, max(0, n_virt - 1), 2):
                            i = base + k
                            qml.SingleExcitation(phi=ang, wires=[w_alpha(i), w_alpha(i + 1)])
                            qml.SingleExcitation(phi=ang, wires=[w_beta(i), w_beta(i + 1)])

            # OV exchange grouped by matchings (no wire conflicts per sublayer)
            if n_edges > 0:
                e_ptr = 0
                for matching in self.ov_matchings:
                    for (o, v) in matching:
                        t = ov_theta[e_ptr]
                        p = ov_phi[e_ptr]
                        e_ptr += 1
                        _apply_fsim(t, p, wires=[w_alpha(o), w_alpha(v)])
                        _apply_fsim(t, p, wires=[w_beta(o), w_beta(v)])

    # -----------------------------
    # Helper methods (no measurements)
    # -----------------------------

    @staticmethod
    def _build_hf_bitstring_interleaved(n_sp: int, n_alpha: int, n_beta: int) -> qml.numpy.ndarray:
        """HF bitstring in interleaved [i_up, i_down, ...] ordering."""
        n_qubits = 2 * n_sp
        bits = qml.numpy.zeros((n_qubits,), dtype=int)
        a_left = int(n_alpha)
        b_left = int(n_beta)
        for i in range(n_sp):
            if a_left > 0:
                bits[2 * i] = 1
                a_left -= 1
            if b_left > 0:
                bits[2 * i + 1] = 1
                b_left -= 1
        return bits

    @staticmethod
    def _build_matchings(edges: List[Tuple[int, int]]) -> List[List[Tuple[int, int]]]:
        """Greedy edge coloring into matchings with no shared spatial indices per layer."""
        remaining = list(edges)
        layers: List[List[Tuple[int, int]]] = []
        while remaining:
            used = set()
            layer: List[Tuple[int, int]] = []
            next_remaining: List[Tuple[int, int]] = []
            for (o, v) in remaining:
                if (o not in used) and (v not in used):
                    layer.append((o, v))
                    used.add(o)
                    used.add(v)
                else:
                    next_remaining.append((o, v))
            layers.append(layer)
            remaining = next_remaining
        return layers

    @staticmethod
    def _build_ov_edges(n_sp: int, n_occ: int, k_edge: int, S_max: int) -> List[Tuple[int, int]]:
        """Heuristic OV edges: for each occupied o, connect to up to k_edge nearest virtuals within span cap."""
        if k_edge <= 0 or n_occ <= 0 or n_occ >= n_sp:
            return []
        edges: List[Tuple[int, int]] = []
        for o in range(n_occ):
            count = 0
            for v in range(o + 1, min(n_sp, o + 1 + S_max)):
                if v >= n_occ:
                    edges.append((o, v))
                    count += 1
                    if count >= k_edge:
                        break
        return edges

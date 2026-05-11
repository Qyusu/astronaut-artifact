from typing import cast, Dict, List, Optional, Tuple
from math import ceil

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class IWNCHA(BaseVQEAnsatz):
    """Integral-Weighted Number-Conserving Hardware Ansatz (IWNCHA).

    This ansatz preserves electron number and S_z by using excitation-preserving
    XY couplers between occupied and virtual spin-orbitals of the same spin.

    Hyperparameters are auto-derived from the MolecularHamiltonian using
    only the allowed get_* methods and simple heuristics.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian
        layers (int, optional): number of repeating layers L. Defaults to 3.
        s (int, optional): per-occupied degree for edge selection. Defaults to 3.
        spin_tie (bool, optional): tie gamma_alpha==gamma_beta. Defaults to True.
        enable_pair (Optional[bool], optional): enable across-spin pair channel. If None,
            enables automatically by a simple occupancy heuristic. Defaults to None.
        small_angle (float, optional): nominal small angle scale for initialization policy
            (not used to set params here, but useful for external initializers).
            Defaults to 0.05.

    Example:
        Instantiate and use in a VQE workflow. The ansatz starts from the HF state
        and applies per-layer on-site phases and weighted XY couplers.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 3,
        s: int = 3,
        spin_tie: bool = True,
        enable_pair: Optional[bool] = None,
        small_angle: float = 0.05,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Core sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        N = self.n_qubits
        # Choose electron count from active space if available, else full
        n_elec_active = self.hamiltonian.get_active_electrons()
        n_elec_full = self.hamiltonian.get_electrons()
        n_elec = n_elec_active if (n_elec_active is not None and n_elec_active > 0) else n_elec_full
        n_elec = int(n_elec)

        # Spin-orbital layout: assume standard ordering (all alpha first, then beta)
        n_spatial = max(1, N // 2)
        # Closed/open-shell handling
        n_alpha = min(n_spatial, int(ceil(n_elec / 2)))
        n_beta = min(n_spatial, int(n_elec - n_alpha))

        # Store hyperparameters
        self.layers: int = max(1, int(layers))
        self.s: int = max(1, int(s))
        self.spin_tie: bool = bool(spin_tie)
        self.small_angle: float = float(small_angle)

        # Build HF reference computational basis state |Phi_HF>
        self.hf_state = self._build_hf_state(N=N, n_spatial=n_spatial, n_alpha=n_alpha, n_beta=n_beta)

        # Build edge sets and weights per spin block using a distance-based proxy
        (
            self.E_alpha,
            self.w_alpha,
            self.E_beta,
            self.w_beta,
        ) = self._build_weighted_edges(N=N, n_spatial=n_spatial, n_alpha=n_alpha, n_beta=n_beta, s=self.s)

        # Optional pair channel: derive paired edges (spatial pairs)
        self.E_pair, self.w_pair = self._build_pair_edges(n_spatial=n_spatial)

        # Enable pair heuristically if not provided; prefer enabling for small/near half-filled systems
        if enable_pair is None:
            small_or_edge_case = (n_alpha <= 2) or (n_beta <= 2) or (N <= 8)
            near_balanced_spins = abs(n_alpha - n_beta) <= 1
            auto_pair = bool(near_balanced_spins and small_or_edge_case)
            self.enable_pair: bool = auto_pair
        else:
            self.enable_pair = bool(enable_pair)

        # Only active if edges are available
        self.has_pair_channel: bool = bool(self.enable_pair and len(self.E_pair) > 0)

        # Count parameters: per layer -> N on-site phases + shared scales
        shared_scales = 1 if self.spin_tie else 2
        if self.has_pair_channel:
            shared_scales += 1
        self.n_params = self.layers * (N + shared_scales)

    def _build_hf_state(self, N: int, n_spatial: int, n_alpha: int, n_beta: int):
        # Alpha electrons occupy first n_alpha alpha-spin orbitals -> wires [0, n_alpha-1]
        # Beta electrons occupy first n_beta beta-spin orbitals -> wires [n_spatial, n_spatial+n_beta-1]
        bitstring = [0] * N
        for i in range(n_alpha):
            if i < n_spatial:
                bitstring[i] = 1
        for j in range(n_beta):
            w = n_spatial + j
            if w < N:
                bitstring[w] = 1
        return qml.numpy.array(bitstring, dtype=int)

    def _build_weighted_edges(
        self,
        N: int,
        n_spatial: int,
        n_alpha: int,
        n_beta: int,
        s: int,
    ) -> Tuple[List[Tuple[int, int]], Dict[Tuple[int, int], float], List[Tuple[int, int]], Dict[Tuple[int, int], float]]:
        # Define occupied/virtual sets per spin block
        occ_alpha = list(range(0, max(0, n_alpha)))
        vir_alpha = list(range(max(0, n_alpha), n_spatial))
        occ_beta = list(range(n_spatial, n_spatial + max(0, n_beta)))
        vir_beta = list(range(n_spatial + max(0, n_beta), N))

        def select_edges(occ: List[int], vir: List[int], offset: int = 0) -> Tuple[List[Tuple[int, int]], Dict[Tuple[int, int], float]]:
            edges: List[Tuple[int, int]] = []
            weights: Dict[Tuple[int, int], float] = {}
            if len(vir) == 0 or len(occ) == 0:
                return edges, weights
            s_eff = max(0, min(s, len(vir)))
            for p in occ:
                # spatial indices within block
                p_sp = p - offset
                # rank virtual by proximity in spatial index
                ranked = sorted(vir, key=lambda q: (abs((q - offset) - p_sp), q))
                chosen = ranked[:s_eff]
                for q in chosen:
                    q_sp = q - offset
                    # distance-based proxy weight, larger for closer orbitals
                    dist = abs(q_sp - p_sp)
                    w = 1.0 / (1.0 + float(dist))
                    edges.append((p, q))
                    weights[(p, q)] = w
            # normalize weights
            ssum = sum(weights.values())
            if ssum > 0.0:
                for k in list(weights.keys()):
                    weights[k] = weights[k] / ssum
            else:
                # fallback uniform distribution
                uniform_w = 1.0 / max(1, len(edges))
                for k in edges:
                    weights[k] = uniform_w
            return edges, weights

        E_alpha, w_alpha = select_edges(occ_alpha, vir_alpha, offset=0)
        E_beta, w_beta = select_edges(occ_beta, vir_beta, offset=n_spatial)
        return E_alpha, w_alpha, E_beta, w_beta

    def _build_pair_edges(
        self,
        n_spatial: int,
    ) -> Tuple[List[Tuple[int, int, int, int]], Dict[Tuple[int, int, int, int], float]]:
        # Pair edges derived from alpha edges when the corresponding beta indices are valid
        E_pair: List[Tuple[int, int, int, int]] = []
        w_pair: Dict[Tuple[int, int, int, int], float] = {}
        if len(self.E_alpha) == 0:
            return E_pair, w_pair
        # Construct paired tuples (p_alpha,q_alpha,p_beta,q_beta)
        for (pa, qa) in self.E_alpha:
            pb = pa + n_spatial
            qb = qa + n_spatial
            E_pair.append((pa, qa, pb, qb))
            # inherit weight from alpha edge for the pair channel; will renormalize later
            w_pair[(pa, qa, pb, qb)] = float(self.w_alpha.get((pa, qa), 1.0))
        # normalize weights over all pair edges
        ssum = sum(w_pair.values())
        if ssum > 0.0:
            for k in list(w_pair.keys()):
                w_pair[k] = w_pair[k] / ssum
        else:
            uniform_w = 1.0 / max(1, len(E_pair))
            for k in list(w_pair.keys()):
                w_pair[k] = uniform_w
        return E_pair, w_pair

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the IWNCHA ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of length n_params.
                Per layer parameters are ordered as:
                [phi[0:N], gamma_alpha, (gamma_beta if not spin_tie), (gamma_pair if enabled)]
        """
        N = self.n_qubits
        # Prepare Hartree-Fock reference state
        qml.BasisState(state=self.hf_state, wires=list(range(N)))

        idx = 0
        for _layer in range(self.layers):
            # On-site phases
            phi_layer = params[idx : idx + N]
            idx += N
            for i in range(N):
                qml.RZ(phi=phi_layer[i], wires=i)

            # Shared XY scales per spin
            gamma_alpha = params[idx]
            idx += 1
            if self.spin_tie:
                gamma_beta = gamma_alpha
            else:
                gamma_beta = params[idx]
                idx += 1

            # Number-conserving XY entanglers (alpha)
            for (p, q) in self.E_alpha:
                theta = gamma_alpha * self.w_alpha[(p, q)]
                qml.IsingXY(phi=-2.0 * theta, wires=[p, q])

            # Number-conserving XY entanglers (beta)
            for (p, q) in self.E_beta:
                theta = gamma_beta * self.w_beta[(p, q)]
                qml.IsingXY(phi=-2.0 * theta, wires=[p, q])

            # Optional across-spin pair channel
            if self.has_pair_channel:
                gamma_pair = params[idx]
                idx += 1
                for (pa, qa, pb, qb) in self.E_pair:
                    w = self.w_pair[(pa, qa, pb, qb)]
                    theta_pair = gamma_pair * w
                    qml.IsingXY(phi=-2.0 * theta_pair, wires=[pa, qa])
                    qml.IsingXY(phi=-2.0 * theta_pair, wires=[pb, qb])

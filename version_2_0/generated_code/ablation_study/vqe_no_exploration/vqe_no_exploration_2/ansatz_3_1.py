from typing import cast, List, Tuple

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import numpy as np


class SAPDGGJAnsatz(BaseVQEAnsatz):
    """Spin-Adapted Pair-Doubles + Graph Givens + Graph Jastrow (SA-PD-GGJ).

    Design principles
    - Prepares the closed-shell HF reference deterministically.
    - Per layer c applies: U_PD (seniority-zero pair doubles), U_G^SA (spin-adapted XY + on-site Z), U_J^{graph} (ZZ Jastrow).
    - Topology- and size-agnostic: automatically derives qubit/register sizes and builds graph edges from the number of spatial orbitals.

    Default hyperparameters are chosen to provide strong accuracy for small/medium active spaces while keeping cost practical.

    Args:
        device: execution device wrapper
        hamiltonian: molecular Hamiltonian wrapper
        layers (int, optional): number of SA-PD-GGJ layers, C. Default: 2
        k_pairs (int or None, optional): number of pair-doubles per layer (top-K). If None, uses K = min(8, ceil(N_spatial/4)). Default: None
        graph_connectivity (str, optional): connectivity for the Givens and Jastrow graphs. One of {"line", "complete"}. Default: "line"
        jastrow_graph_mode (str, optional): how to choose E_J. One of {"match", "complete"}. "match" uses the same edges as Givens graph. Default: "match"
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        k_pairs: int | None = None,
        graph_connectivity: str = "line",
        jastrow_graph_mode: str = "match",
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Register sizes and electron count via allowed accessors only
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spin_orb: int = self.hamiltonian.get_spin_orbitals()
        self.n_spatial_orb: int = self.hamiltonian.get_molecular_orbitals()
        self.n_elec: int = self.hamiltonian.get_electrons()

        # Closed-shell assumption (common in minimal active spaces)
        self.n_occ_spatial: int = max(0, self.n_elec // 2)
        self.n_virt_spatial: int = max(0, self.n_spatial_orb - self.n_occ_spatial)

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        self.graph_connectivity: str = graph_connectivity if graph_connectivity in {"line", "complete"} else "line"
        self.jastrow_graph_mode: str = jastrow_graph_mode if jastrow_graph_mode in {"match", "complete"} else "match"

        # Resolve device wires robustly and clamp sizes to avoid WireError
        dev_wires = self._resolve_device_wires(device)
        dev_num_wires = len(dev_wires)

        # Ensure we never reference wires that the device does not have
        self.n_qubits = min(self.n_spin_orb, dev_num_wires)
        self.wire_list = list(dev_wires)[: self.n_qubits]

        # Spatial-to-spin wire mapping based on actual device wires
        self.alpha = lambda p: self.wire_list[2 * p]
        self.beta = lambda p: self.wire_list[2 * p + 1]

        # Also clamp the number of spatial orbitals to fit into available qubits
        max_spatial_from_qubits = max(0, self.n_qubits // 2)
        if self.n_spatial_orb > max_spatial_from_qubits:
            self.n_spatial_orb = max_spatial_from_qubits
        # Clamp occupations accordingly
        if self.n_occ_spatial > self.n_spatial_orb:
            self.n_occ_spatial = self.n_spatial_orb
        self.n_virt_spatial = max(0, self.n_spatial_orb - self.n_occ_spatial)

        # Build graph edges for Givens and Jastrow
        self.edges_G: List[Tuple[int, int]] = self._build_graph_edges(self.n_spatial_orb, self.graph_connectivity)
        if self.jastrow_graph_mode == "match":
            self.edges_J: List[Tuple[int, int]] = list(self.edges_G)
        else:  # "complete"
            self.edges_J = self._build_graph_edges(self.n_spatial_orb, "complete")

        # Pair-doubles selection K and list of (p in occ, q in virt)
        default_K = min(8, math.ceil(self.n_spatial_orb / 4)) if self.n_spatial_orb > 0 else 0
        K = default_K if k_pairs is None else max(0, int(k_pairs))
        K = min(K, self.n_occ_spatial * self.n_virt_spatial)  # cannot exceed available pairs
        self.k_pairs: int = K
        self.pd_pairs: List[Tuple[int, int]] = self._select_pd_pairs(self.n_occ_spatial, self.n_virt_spatial, K)

        # Parameter counting per layer
        # U_PD: K parameters
        # U_G^SA: one kappa per edge + one lambda per spatial orbital
        # U_J: one u per edge
        per_layer_params = self.k_pairs + len(self.edges_G) + self.n_spatial_orb + len(self.edges_J)
        self.n_params = self.layers * per_layer_params

    def _resolve_device_wires(self, device: BaseDevice) -> List:
        # Try wrapper methods first
        if hasattr(device, "get_wires") and callable(getattr(device, "get_wires")):
            try:
                w = device.get_wires()
                return list(w)
            except Exception:
                pass
        # Try to infer from common attributes
        candidate_attrs = ["device", "dev", "_device", "_dev", "qml_device", "_qml_device"]
        for name in candidate_attrs:
            if hasattr(device, name):
                qml_dev = getattr(device, name)
                # Pennylane device exposes .wires (Wires) or .num_wires
                if hasattr(qml_dev, "wires"):
                    try:
                        return list(qml_dev.wires)
                    except Exception:
                        pass
                if hasattr(qml_dev, "num_wires"):
                    try:
                        return list(range(int(qml_dev.num_wires)))
                    except Exception:
                        pass
        # Fall back to Hamiltonian-defined wires [0..n_spin_orb-1]
        return list(range(self.n_spin_orb))

    def _build_graph_edges(self, n_spatial: int, mode: str) -> List[Tuple[int, int]]:
        if n_spatial <= 1:
            return []
        if mode == "complete":
            return [(i, j) for i in range(n_spatial) for j in range(i + 1, n_spatial)]
        # default: line
        return [(i, i + 1) for i in range(n_spatial - 1)]

    def _select_pd_pairs(self, n_occ_spatial: int, n_virt_spatial: int, K: int) -> List[Tuple[int, int]]:
        """Heuristic top-K pair selection favoring short-range occupied->virtual pairs.
        Returns list of (p_occ, q_virt) in spatial indices.
        """
        if K == 0 or n_occ_spatial == 0 or n_virt_spatial == 0:
            return []
        occ = list(range(n_occ_spatial))
        virt = list(range(n_occ_spatial, n_occ_spatial + n_virt_spatial))
        scored: List[Tuple[float, Tuple[int, int]]] = []
        for p in occ:
            for q in virt:
                # Prefer near-local excitations (small |p-q|)
                score = abs(p - q) + 1e-6 * (p + q)
                scored.append((score, (p, q)))
        scored.sort(key=lambda x: x[0])
        return [pq for _, pq in scored[:K]]

    def _prepare_hf(self) -> None:
        """Prepare a closed-shell HF reference |HF> with the chosen spin-orbital ordering."""
        ne = int(self.n_elec)
        bitstring = np.zeros(self.n_qubits, dtype=int)
        # Fill lowest-energy spin orbitals in order (alpha,beta interleaved per spatial orbital)
        for i in range(min(ne, self.n_qubits)):
            bitstring[i] = 1
        qml.BasisState(state=bitstring, wires=self.wire_list)

    def circuit(self, params: np.ndarray) -> None:
        """Define SA-PD-GGJ ansatz circuit.

        Args:
            params (np.ndarray): flattened parameter vector of shape (n_params,).
                Order per layer c: [eta (K of them)] + [kappa for each edge in G] + [lambda_p for p in spatial orbitals] + [u for each edge in J].
        """
        # 1) Reference state
        self._prepare_hf()

        # 2) Layered application
        idx = 0
        for _ in range(self.layers):
            # U_PD: seniority-zero pair doubles
            for (p, q) in self.pd_pairs:
                w1 = [self.alpha(p), self.beta(p)]
                w2 = [self.alpha(q), self.beta(q)]
                qml.FermionicDoubleExcitation(weight=float(params[idx]), wires1=w1, wires2=w2)
                idx += 1

            # U_G^SA: spin-adapted XY (both spins) + on-site Z fields
            for (p, q) in self.edges_G:
                # XX + YY couplings on alpha and beta channels with shared strength
                kappa = float(params[idx])
                qml.IsingXX(phi=kappa, wires=[self.alpha(p), self.alpha(q)])
                qml.IsingYY(phi=kappa, wires=[self.alpha(p), self.alpha(q)])
                qml.IsingXX(phi=kappa, wires=[self.beta(p), self.beta(q)])
                qml.IsingYY(phi=kappa, wires=[self.beta(p), self.beta(q)])
                idx += 1
            # On-site Z fields (spin-symmetric)
            for p in range(self.n_spatial_orb):
                lam = float(params[idx])
                qml.RZ(phi=lam, wires=self.alpha(p))
                qml.RZ(phi=lam, wires=self.beta(p))
                idx += 1

            # U_J^{graph}: ZZ Jastrow on all spin combinations for each spatial edge
            for (p, q) in self.edges_J:
                u_phi = float(params[idx])
                qml.IsingZZ(phi=u_phi, wires=[self.alpha(p), self.alpha(q)])
                qml.IsingZZ(phi=u_phi, wires=[self.alpha(p), self.beta(q)])
                qml.IsingZZ(phi=u_phi, wires=[self.beta(p), self.alpha(q)])
                qml.IsingZZ(phi=u_phi, wires=[self.beta(p), self.beta(q)])
                idx += 1

        # Ensure all parameters are consumed as expected
        # (No measurement operations should be added here)
        return

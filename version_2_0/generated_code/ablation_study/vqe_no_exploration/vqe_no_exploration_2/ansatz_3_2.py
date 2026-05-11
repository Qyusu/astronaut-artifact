from typing import cast, List, Tuple, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math
import numpy as np


class PEELSALRJAnsatz(BaseVQEAnsatz):
    """PEEL-SALRJ v1.2 — Proximal-regularized Gradient-aware Seeded Spin-Adapted Gaussian
    + Low-Rank + Residual Graph-Jastrow.

    Circuit layout per layer c:
      - PEEL seeded pair-doubles on top-M occupied→virtual spatial pairs (spin-adapted)
      - Spin-adapted orbital Givens rotations on a chosen spatial-graph
      - Local on-site Z fields (spin-symmetric)
      - Low-rank graph Jastrow with rank R (shared rank amplitude and per-orbital weights)
      - Residual graph Jastrow on a chosen spatial-graph

    Defaults favor line connectivity and compact ranks for stable, high-accuracy starts.

    Args:
        device: execution device wrapper
        hamiltonian: molecular Hamiltonian wrapper
        layers: number of PEEL-SALRJ layers C (default: 2)
        peel_m_seeds: number of seeded pair-doubles per layer M (default: auto)
        graph_connectivity: graph for orbital rotations {'line','complete'} (default: 'line')
        residual_mode: residual Jastrow graph {'match','complete','line'} (default: 'match')
        lr_rank: low-rank Jastrow rank R (default: auto)
        lr_connectivity: graph for LR Jastrow edges {'auto','line','complete'} (default: 'auto')
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        peel_m_seeds: Optional[int] = None,
        graph_connectivity: str = "line",
        residual_mode: str = "match",
        lr_rank: Optional[int] = None,
        lr_connectivity: str = "auto",
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Register sizes via allowed accessors
        # Prefer the actual device wire count when available to avoid using non-existent wires.
        dev_qubits: Optional[int] = None
        try:
            if hasattr(self.device, "get_n_qubits"):
                dev_qubits = int(self.device.get_n_qubits())  # type: ignore[attr-defined]
        except Exception:
            dev_qubits = None
        if dev_qubits is None:
            # fallbacks for common attributes
            try:
                dev_qubits = int(getattr(self.device, "num_wires"))  # type: ignore[arg-type]
            except Exception:
                try:
                    dev_qubits = int(getattr(self.device, "n_qubits"))  # type: ignore[arg-type]
                except Exception:
                    dev_qubits = None

        self.n_qubits: int = int(dev_qubits) if dev_qubits is not None else int(self.hamiltonian.get_n_qubits())
        self.n_spin_orb: int = self.hamiltonian.get_spin_orbitals()
        self.n_spatial_orb: int = self.hamiltonian.get_molecular_orbitals()
        self.n_elec: int = self.hamiltonian.get_electrons()

        # Closed-shell assumption (common minimal active spaces)
        self.n_occ_spatial: int = max(0, self.n_elec // 2)
        self.n_virt_spatial: int = max(0, self.n_spatial_orb - self.n_occ_spatial)

        # Sanity: wires must match spin orbitals; if not, cap to device to avoid invalid wires
        if self.n_qubits != self.n_spin_orb:
            # Cap spin and spatial orbitals to available device wires
            self.n_spin_orb = min(self.n_spin_orb, self.n_qubits)
            self.n_spatial_orb = min(self.n_spatial_orb, self.n_spin_orb // 2)
            # Adjust occupancies accordingly
            self.n_occ_spatial = min(self.n_occ_spatial, self.n_spatial_orb)
            self.n_virt_spatial = max(0, self.n_spatial_orb - self.n_occ_spatial)

        # Spin-orbital wire mapping (interleaved spin): (p, alpha)=2p, (p, beta)=2p+1
        self.alpha = lambda p: 2 * p
        self.beta = lambda p: 2 * p + 1

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        self.graph_connectivity: str = graph_connectivity if graph_connectivity in {"line", "complete"} else "line"
        self.residual_mode: str = residual_mode if residual_mode in {"match", "complete", "line"} else "match"
        self.lr_connectivity: str = lr_connectivity if lr_connectivity in {"auto", "line", "complete"} else "auto"

        # Default ranks and seeds tuned for accuracy-cost balance
        if lr_rank is None:
            # 1–2 ranks typically sufficient for small/medium spaces
            self.lr_rank: int = max(1, min(2, max(1, self.n_spatial_orb // 4)))
        else:
            self.lr_rank = max(1, int(lr_rank))

        # Seeds M for PEEL (pair-doubles)
        if peel_m_seeds is None:
            # Prefer 1–2 high-impact seeds when available
            auto_M = 2 if (self.n_occ_spatial > 0 and self.n_virt_spatial > 0) else 0
            self.peel_m_seeds: int = min(auto_M, self.n_occ_spatial * self.n_virt_spatial)
        else:
            self.peel_m_seeds = max(0, min(int(peel_m_seeds), self.n_occ_spatial * self.n_virt_spatial))

        # Build spatial graphs
        self.edges_G: List[Tuple[int, int]] = self._build_graph_edges(self.n_spatial_orb, self.graph_connectivity)
        if self.residual_mode == "match":
            self.edges_resJ: List[Tuple[int, int]] = list(self.edges_G)
        elif self.residual_mode == "complete":
            self.edges_resJ = self._build_graph_edges(self.n_spatial_orb, "complete")
        else:  # 'line'
            self.edges_resJ = self._build_graph_edges(self.n_spatial_orb, "line")

        # Low-rank Jastrow connectivity
        if self.lr_connectivity == "auto":
            lr_mode = "complete" if self.n_spatial_orb <= 6 else "line"
        else:
            lr_mode = self.lr_connectivity
        self.edges_LR: List[Tuple[int, int]] = self._build_graph_edges(self.n_spatial_orb, lr_mode)

        # PEEL seed pair selection (heuristic nearest occ→virt)
        self.peel_pairs: List[Tuple[int, int]] = self._select_seed_pairs(self.n_occ_spatial, self.n_virt_spatial, self.peel_m_seeds)

        # Per-layer parameter count
        # PEEL: M
        # Orbital rotations: |E_G|
        # On-site fields: N_spatial
        # Low-rank Jastrow: R * (1 + N_spatial)  [a_r and v_{r,p}]
        # Residual Jastrow: |E_resJ|
        per_layer = self.peel_m_seeds + len(self.edges_G) + self.n_spatial_orb + self.lr_rank * (1 + self.n_spatial_orb) + len(self.edges_resJ)
        self.n_params = self.layers * per_layer

    def _build_graph_edges(self, n_spatial: int, mode: str) -> List[Tuple[int, int]]:
        if n_spatial <= 1:
            return []
        if mode == "complete":
            return [(i, j) for i in range(n_spatial) for j in range(i + 1, n_spatial)]
        # default: line
        return [(i, i + 1) for i in range(n_spatial - 1)]

    def _select_seed_pairs(self, n_occ_spatial: int, n_virt_spatial: int, M: int) -> List[Tuple[int, int]]:
        if M == 0 or n_occ_spatial == 0 or n_virt_spatial == 0:
            return []
        occ = list(range(n_occ_spatial))
        virt = list(range(n_occ_spatial, n_occ_spatial + n_virt_spatial))
        scored: List[Tuple[float, Tuple[int, int]]] = []
        for p in occ:
            for q in virt:
                score = abs(p - q) + 1e-6 * (p + q)  # prefer local occ→virt
                scored.append((score, (p, q)))
        scored.sort(key=lambda x: x[0])
        return [pq for _, pq in scored[:M]]

    def _prepare_hf(self) -> None:
        # |HF> as computational basis with lowest-energy spin orbitals filled
        ne = int(self.n_elec)
        # Use a plain Python list to avoid NumPy subclass deprecation warnings
        bitstring = [1 if i < min(ne, self.n_qubits) else 0 for i in range(self.n_qubits)]
        qml.BasisState(state=bitstring, wires=range(self.n_qubits))

    def _default_lr_weights(self, r: int) -> List[float]:
        # Default Gaussian-shaped v_{r,p} profiles centered across the chain
        N = self.n_spatial_orb
        if N == 0:
            return []
        center = (r + 1) * (N + 1) / (self.lr_rank + 1) - 1.0
        sigma = max(1.0, N / 3.0)
        vals = [math.exp(-((p - center) ** 2) / (2.0 * sigma * sigma)) for p in range(N)]
        # Normalize to unit max for numerical stability
        vmax = max(1e-9, max(vals))
        return [v / vmax for v in vals]

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the PEEL-SALRJ ansatz.

        Parameter ordering per layer c:
          [PEEL M angles] + [OrbitalRotation |E_G| angles] + [on-site Z fields N_spatial]
          + [for each rank r: a_r then v_{r,p} for p in 0..N_spatial-1]
          + [Residual Jastrow |E_resJ| angles]
        """
        # 1) Prepare HF reference
        self._prepare_hf()

        # 2) Apply layers
        idx = 0
        for _ in range(self.layers):
            # PEEL: seeded spin-adapted pair-doubles (FermionicDoubleExcitation)
            for (p, q) in self.peel_pairs:
                w1 = [self.alpha(p), self.beta(p)]
                w2 = [self.alpha(q), self.beta(q)]
                if idx < len(params):
                    qml.FermionicDoubleExcitation(weight=params[idx], wires1=w1, wires2=w2)
                idx += 1

            # Spin-adapted orbital Givens rotations on graph
            for (p, q) in self.edges_G:
                if idx < len(params):
                    qml.OrbitalRotation(phi=params[idx], wires=[self.alpha(p), self.beta(p), self.alpha(q), self.beta(q)])
                idx += 1

            # On-site Z fields (spin-symmetric)
            for p in range(self.n_spatial_orb):
                if idx < len(params):
                    lam = params[idx]
                    qml.RZ(phi=lam, wires=self.alpha(p))
                    qml.RZ(phi=lam, wires=self.beta(p))
                idx += 1

            # Low-rank Jastrow: per rank r use shared amplitude a_r and per-orbital weights v_{r,p}
            for r in range(self.lr_rank):
                # rank amplitude
                a_r = params[idx] if idx < len(params) else 0.0
                idx += 1
                # per-orbital weights v_{r,p}; if not provided (idx overflow), use robust defaults
                v_r: List[float] = []
                for p in range(self.n_spatial_orb):
                    if idx < len(params):
                        v_r.append(params[idx])
                    else:
                        # fallback to deterministic Gaussian profile
                        v_r = self._default_lr_weights(r)
                        # fast-forward idx to expected end of this block
                        idx += (self.n_spatial_orb - len(v_r))
                        break
                    idx += 1
                if len(v_r) < self.n_spatial_orb:
                    # ensure length
                    v_r = (v_r + self._default_lr_weights(r))[: self.n_spatial_orb]
                # compile ZZ edges per rank with shared-factor angles
                for (p, q) in self.edges_LR:
                    phi_r_pq = a_r * v_r[p] * v_r[q]
                    qml.IsingZZ(phi=phi_r_pq, wires=[self.alpha(p), self.alpha(q)])
                    qml.IsingZZ(phi=phi_r_pq, wires=[self.alpha(p), self.beta(q)])
                    qml.IsingZZ(phi=phi_r_pq, wires=[self.beta(p), self.alpha(q)])
                    qml.IsingZZ(phi=phi_r_pq, wires=[self.beta(p), self.beta(q)])

            # Residual graph Jastrow: independent edge parameters
            for (p, q) in self.edges_resJ:
                if idx < len(params):
                    delta = params[idx]
                else:
                    delta = 0.0
                qml.IsingZZ(phi=delta, wires=[self.alpha(p), self.alpha(q)])
                qml.IsingZZ(phi=delta, wires=[self.alpha(p), self.beta(q)])
                qml.IsingZZ(phi=delta, wires=[self.beta(p), self.alpha(q)])
                qml.IsingZZ(phi=delta, wires=[self.beta(p), self.beta(q)])
                idx += 1

        return

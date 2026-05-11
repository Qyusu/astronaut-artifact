from typing import List, Tuple, Dict, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np
import math


class DBFSN(BaseVQEAnsatz):
    """Distance‑Binned Fermionic Swap‑Network Exchange–Jastrow Ansatz (DB‑FSN).

    Per layer ℓ:
      - For T ≈ N_spatial-1 swap-network steps over spatial ordering:
          * For each adjacent spatial pair (u, v):
              · Charge–charge Jastrow on both spins with bin‑tied γ_b^(ℓ)
              · Same‑spin XY exchange with bin‑tied θ_{b,α}^{(ℓ)} and θ_{b,β}^{(ℓ)}
              · FermionicSWAP on α and β wires to realize the network
      - On‑site opposite‑spin Jastrow with global η^(ℓ)

    Parameters per layer: 3*D + 1 (θ_α[D], θ_β[D], γ[D], η).

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        layers (int, optional): number of layers L. Defaults to 2.
        num_bins (Optional[int], optional): number of distance bins D. Defaults to None -> min(5, ceil(log2 N_spatial)), at least 1.
        ordering (str, optional): 'boys' or 'spectral'. Defaults to 'boys'.
        eta_prune (float, optional): pruning threshold for very small distances' weights (not needed here, kept for API symmetry). Defaults to 0.0.
        prepare_hf (bool, optional): prepare Hartree–Fock reference. Defaults to True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        num_bins: Optional[int] = None,
        ordering: str = "boys",
        eta_prune: float = 0.0,
        prepare_hf: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes via allowed getters only
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_spin_orb: int = self.hamiltonian.get_spin_orbitals()
        n_spatial_max = max(1, min(self.n_qubits // 2, n_spin_orb // 2))
        active_orb: int = self.hamiltonian.get_active_orbitals()
        self.n_spatial: int = active_orb if isinstance(active_orb, int) and 0 < active_orb <= n_spatial_max else n_spatial_max

        ne_active: int = self.hamiltonian.get_active_electrons()
        ne_total: int = self.hamiltonian.get_electrons()
        ne = ne_active if isinstance(ne_active, int) and ne_active > 0 else int(ne_total)
        ne = max(0, ne)
        self.n_alpha: int = (ne + 1) // 2
        self.n_beta: int = ne // 2

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        self.prepare_hf: bool = bool(prepare_hf)
        self.ordering: str = ordering.lower().strip()
        self.eta_prune: float = float(max(0.0, eta_prune))

        # Determine number of bins
        default_bins = max(1, min(5, int(math.ceil(math.log2(max(2, self.n_spatial))))))
        self.D: int = max(1, int(num_bins)) if num_bins is not None else default_bins

        # Build initial spatial ordering and distance metric
        self.initial_order: List[int] = self._build_order(self.n_spatial, self.ordering)
        self.pos0: Dict[int, int] = {orb: i for i, orb in enumerate(self.initial_order)}

        # Precompute distance-to-bin mapping on initial ordering
        self.dist_to_bin: Dict[int, int] = self._build_distance_bins(self.n_spatial, self.D)

        # Parameter count: per layer 3*D + 1
        self.n_params: int = self.layers * (3 * self.D + 1)

    # Wire helpers (alpha wire = 2p, beta wire = 2p+1)
    def _a_wire(self, p: int) -> int:
        return 2 * p

    def _b_wire(self, p: int) -> int:
        return 2 * p + 1

    def _prepare_hf(self) -> None:
        if not self.prepare_hf:
            return
        bits = [0] * self.n_qubits
        for p in range(min(self.n_alpha, self.n_spatial)):
            w = self._a_wire(p)
            if w < self.n_qubits:
                bits[w] = 1
        for p in range(min(self.n_beta, self.n_spatial)):
            w = self._b_wire(p)
            if w < self.n_qubits:
                bits[w] = 1
        qml.BasisState(state=tuple(bits), wires=range(self.n_qubits))

    def _build_order(self, n: int, method: str) -> List[int]:
        # Without access to orbital centers/integrals, provide stable surrogates.
        if n <= 1:
            return list(range(n))
        method = method.lower()
        if method == "spectral":
            # Spectral ordering on a smooth kernel graph over indices
            idx = np.arange(n)
            lam = max(1.0, 0.35 * n)
            W = np.exp(-np.abs(idx[:, None] - idx[None, :]) / lam)
            np.fill_diagonal(W, 0.0)
            d = np.sum(W, axis=1)
            L = np.diag(d) - W
            vals, vecs = np.linalg.eigh(L)
            order_vec = vecs[:, 1] if n > 1 else np.zeros(n)
            order = list(np.argsort(order_vec))
            return order
        # 'boys' fallback: natural index order
        return list(range(n))

    def _build_distance_bins(self, n: int, D: int) -> Dict[int, int]:
        """Map integer distances 1..(n-1) to bin indices 0..D-1 using quantiles of pair counts."""
        if n <= 1:
            return {0: 0}
        # Count number of pairs at each distance d
        counts = {d: (n - d) for d in range(1, n)}  # number of (p,q) with |p-q|=d on a line
        total_pairs = n * (n - 1) // 2
        # Determine cumulative thresholds for equal-count bins
        targets = [math.ceil((k + 1) * total_pairs / D) for k in range(D - 1)]
        cum = 0
        boundaries: List[int] = []
        distances = list(range(1, n))
        for d in distances:
            cum += counts[d]
            if len(boundaries) < len(targets) and cum >= targets[len(boundaries)]:
                boundaries.append(d)
        # Fill to D-1 if not enough distinct distances
        while len(boundaries) < D - 1:
            boundaries.append(distances[-1])
        # Create mapping
        dist_to_bin: Dict[int, int] = {}
        prev = 0
        for b_idx in range(D):
            if b_idx < D - 1:
                thresh = boundaries[b_idx]
            else:
                thresh = n - 1
            for d in range(prev + 1, thresh + 1):
                dist_to_bin[d] = b_idx
            prev = thresh
        return dist_to_bin

    def _bin_of_pair(self, p: int, q: int) -> int:
        # Distance from initial ordering (fixed metric)
        i = self.pos0[p]
        j = self.pos0[q]
        d = abs(i - j)
        d = max(1, d)  # clamp
        return self.dist_to_bin.get(d, self.D - 1)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the DB‑FSN ansatz circuit. No measurements here.

        Parameter layout per layer l:
          [theta_alpha[0..D-1], theta_beta[0..D-1], gamma[0..D-1], eta]
        """
        # Prepare HF reference
        self._prepare_hf()

        N = self.n_spatial
        if N <= 0:
            return

        idx = 0
        # Dynamic spatial order for swap network scheduling
        order: List[int] = list(self.initial_order)

        for _layer in range(self.layers):
            # Odd-even transposition swap network: T = N-1 steps
            for t in range(max(0, N - 1)):
                # Determine disjoint neighbor pairs for this step
                start = 0 if (t % 2 == 0) else 1
                pairs: List[Tuple[int, int]] = []  # position indices in 'order'
                pos = start
                while pos + 1 < N:
                    pairs.append((pos, pos + 1))
                    pos += 2

                # Apply interactions and fermionic swaps per pair
                for (i_pos, j_pos) in pairs:
                    u = order[i_pos]
                    v = order[j_pos]
                    p, q = (u, v) if u < v else (v, u)
                    b = self._bin_of_pair(p, q)

                    # Extract angles for this bin from params
                    # theta_α, theta_β, gamma, eta comes later
                    theta_a = params[idx + b]
                    theta_b = params[idx + self.D + b]
                    gamma = params[idx + 2 * self.D + b]

                    # Charge–charge Jastrow exp(i γ (Zα+Zβ)(Zα+Zβ)) -> four ZZ with phi = -2γ
                    phi_zz = -2.0 * gamma
                    qml.IsingZZ(phi=phi_zz, wires=(self._a_wire(u), self._a_wire(v)))
                    qml.IsingZZ(phi=phi_zz, wires=(self._a_wire(u), self._b_wire(v)))
                    qml.IsingZZ(phi=phi_zz, wires=(self._b_wire(u), self._a_wire(v)))
                    qml.IsingZZ(phi=phi_zz, wires=(self._b_wire(u), self._b_wire(v)))

                    # Same-spin XY exchange with IsingXY: exp(i phi/4 (XX+YY)); want exp(i θ (XX+YY))
                    phi_xy_a = 4.0 * theta_a
                    phi_xy_b = 4.0 * theta_b
                    qml.IsingXY(phi=phi_xy_a, wires=(self._a_wire(u), self._a_wire(v)))
                    qml.IsingXY(phi=phi_xy_b, wires=(self._b_wire(u), self._b_wire(v)))

                    # Fermionic SWAPs to realize the network
                    qml.FermionicSWAP(phi=math.pi, wires=(self._a_wire(u), self._a_wire(v)))
                    qml.FermionicSWAP(phi=math.pi, wires=(self._b_wire(u), self._b_wire(v)))

                # Update spatial order to reflect swaps (disjoint pairs, safe left-to-right)
                for (i_pos, j_pos) in pairs:
                    order[i_pos], order[j_pos] = order[j_pos], order[i_pos]

            # On-site opposite-spin Jastrow: exp(i η Zα Zβ) for all spatial orbitals
            eta = params[idx + 3 * self.D]
            for p in range(N):
                qml.IsingZZ(phi=-2.0 * eta, wires=(self._a_wire(p), self._b_wire(p)))

            # Advance parameter base index for next layer
            idx += (3 * self.D + 1)
        # end circuit

from typing import List, Tuple, Optional, Dict, Set, cast
from math import ceil, exp, log

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class LRJA(BaseVQEAnsatz):
    """Low-Rank Interaction Graph Jastrow Ansatz (LR-JA).

    Structure (per block): U_mix(Φ) -> U_JZ(Γ) -> U_mix(Φ') with B blocks.
    - U_mix: nearest-neighbor Givens (qml.SingleExcitation) sweep on a linear chain (number-conserving).
    - U_JZ: ZZ-phase entangler on a pruned graph derived from synthetic low-rank mode profiles.

    Defaults target high accuracy while remaining scalable and independent of qubit count.

    Args:
        device (BaseDevice): quantum device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        B (int, optional): number of LR-JA blocks. Default: 2
        share_mix (bool, optional): tie the second mixer angles as Φ' = -Φ per block. Default: True
        eta (float, optional): rank-coverage threshold in (0,1); sets effective rank R' via
            a decaying spectrum model. Default: 0.95
        s (Optional[int], optional): number of top indices per rank mode to connect. If None, uses
            s = min(6, ceil(0.1*N)). Default: None
        tau_J (float, optional): relative threshold for Jastrow graph pruning; keep edges
            with weight >= tau_J * max_weight. Default: 0.005

    Notes:
        - Only get_* methods from MolecularHamiltonian are used.
        - Parameters are provided by the optimizer; this class only defines the circuit and counts.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        B: int = 2,
        share_mix: bool = True,
        eta: float = 0.95,
        s: Optional[int] = None,
        tau_J: float = 0.005,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes and partitions (HF reference uses first n_occ orbitals)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_occ = self.hamiltonian.get_active_electrons()
        if not isinstance(n_occ, int) or n_occ <= 0:
            n_occ = self.hamiltonian.get_electrons()
            if not isinstance(n_occ, int) or n_occ <= 0:
                n_occ = min(self.n_qubits // 2, self.n_qubits)
        self.n_occ: int = max(0, min(n_occ, self.n_qubits))

        # Hyperparameters
        self.B: int = max(1, int(B))
        self.share_mix: bool = bool(share_mix)
        self.eta: float = float(max(0.0, min(1.0, eta))) if eta is not None else 0.95
        self.s: int = (
            min(6, ceil(0.1 * max(1, self.n_qubits))) if s is None else max(1, int(s))
        )
        self.tau_J: float = float(max(0.0, min(1.0, tau_J)))

        # Derived sizes
        self.mix_size: int = max(0, self.n_qubits - 1)  # nearest-neighbor pairs on a line

        # Jastrow interaction graph
        self.jz_edges: List[Tuple[int, int]] = self._build_jz_graph()
        self.gamma_size: int = len(self.jz_edges)

        # Parameter count per block
        per_block = self.mix_size + self.gamma_size + (0 if self.share_mix else self.mix_size)
        self.n_params: int = self.B * per_block

    def _prepare_hf(self) -> None:
        if self.n_qubits == 0:
            return
        occ_bits = [1 if i < self.n_occ else 0 for i in range(self.n_qubits)]
        qml.BasisState(state=qml.numpy.array(occ_bits, dtype=int), wires=list(range(self.n_qubits)))

    def _build_jz_graph(self) -> List[Tuple[int, int]]:
        # Synthetic low-rank mode profiles (diagonal weights) to emulate dominant interactions
        N = self.n_qubits
        if N <= 1:
            return []

        # Determine effective rank R' from eta using an exponential spectrum model
        # lambda_mu ~ exp(-(mu-1)/lambda_scale)
        lambda_scale = max(1.0, N / 6.0)
        if self.eta >= 1.0:
            R_eff = N
        else:
            # sum_{mu=1..R} exp(-(mu-1)/s) / sum_{mu=1..inf} = 1 - exp(-R/s)
            # Need 1 - exp(-R/s) >= eta  => R >= -s * ln(1-eta)
            R_eff = int(ceil(-lambda_scale * log(max(1e-9, 1.0 - self.eta))))
            R_eff = max(1, min(R_eff, N))

        # Gaussian-like localized mode profiles along the chain
        # Mode mu centered at c_mu with width sigma proportional to spacing
        centers = [((mu) * (N + 1) / (R_eff + 1)) - 0.5 for mu in range(1, R_eff + 1)]
        sigma = max(1.0, N / max(3.0, 2.0 * R_eff))

        edge_weights: Dict[Tuple[int, int], float] = {}
        for mu, c in enumerate(centers, start=1):
            lam_mu = exp(-(mu - 1) / lambda_scale)  # mode importance
            # Build profile |D_p^{(mu)}|
            prof = [exp(-0.5 * ((p - c) / sigma) ** 2) for p in range(N)]
            # pick top-s indices
            idx_sorted = sorted(range(N), key=lambda p: (-prof[p], p))
            top_idx = idx_sorted[: min(self.s, N)]
            # accumulate pair weights within this mode
            for i in range(len(top_idx)):
                p = top_idx[i]
                for j in range(i + 1, len(top_idx)):
                    q = top_idx[j]
                    w = lam_mu * prof[p] * prof[q]
                    e = (p, q) if p < q else (q, p)
                    edge_weights[e] = edge_weights.get(e, 0.0) + w

        if not edge_weights:
            # Fallback to chain coupling if profiles degenerate
            return [(i, i + 1) for i in range(N - 1)]

        # Prune by relative threshold tau_J
        max_w = max(edge_weights.values())
        thr = self.tau_J * max_w if max_w > 0 else 0.0
        kept = [(e, w) for e, w in edge_weights.items() if w >= thr]
        if not kept:
            kept = sorted(edge_weights.items(), key=lambda x: (-x[1], x[0][0], x[0][1]))[: max(1, N - 1)]

        # Deterministic ordering: by descending weight then lexicographic
        kept.sort(key=lambda ew: (-ew[1], ew[0][0], ew[0][1]))
        edges = [e for e, _ in kept]
        return edges

    def _apply_u_mix(self, phis: List[float]) -> None:
        # Single sweep of nearest-neighbor Givens rotations
        for j in range(self.mix_size):
            qml.SingleExcitation(phi=phis[j], wires=[j, j + 1])

    def _apply_u_jz(self, gammas: List[float]) -> None:
        # ZZ entangler: e^{-i gamma Z Z} implemented by IsingZZ(phi=2*gamma)
        for k, (p, q) in enumerate(self.jz_edges):
            qml.IsingZZ(phi=2.0 * gammas[k], wires=[p, q])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Construct LR-JA circuit.

        Parameter layout per block b = 0..B-1:
            - mix_size angles for U_mix(Φ_b)
            - gamma_size angles for Jastrow U_JZ(Γ_b)
            - (if not share_mix) mix_size angles for U_mix(Φ'_b)
        """
        # Prepare Hartree–Fock reference state
        self._prepare_hf()

        if self.n_params == 0:
            return

        offset = 0
        for _ in range(self.B):
            # First mixer
            mix1 = []
            if self.mix_size > 0:
                mix1 = [params[offset + j] for j in range(self.mix_size)]
                self._apply_u_mix(phis=mix1)
            offset += self.mix_size

            # Jastrow ZZ entangler
            if self.gamma_size > 0:
                gammas = [params[offset + k] for k in range(self.gamma_size)]
                self._apply_u_jz(gammas=gammas)
            offset += self.gamma_size

            # Second mixer (shared or independent)
            if self.mix_size > 0:
                if self.share_mix:
                    mix2 = [-phi for phi in mix1]
                    self._apply_u_mix(phis=mix2)
                else:
                    mix2 = [params[offset + j] for j in range(self.mix_size)]
                    self._apply_u_mix(phis=mix2)
                    offset += self.mix_size
        # No measurements here

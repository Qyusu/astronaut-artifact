from typing import List, Tuple, Dict, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import numpy as np


class RFCHVA(BaseVQEAnsatz):
    """Rank‑Factored Chemistry Hamiltonian Variational Ansatz (RF-CHVA).

    Per-layer structure over retained rank factors k:
      1) Jastrow: exp[i alpha_k * sum_{p<q} W_k^zz(p,q) (Z_pα+Z_pβ)(Z_qα+Z_qβ)]
      2) Exchange: exp[i beta_k  * sum_{(i,a)} W_k^xy(i,a) sum_s (X_{i_s}X_{a_s}+Y_{i_s}Y_{a_s})]

    Hyperparameters (all have defaults):
      layers (p): depth; default 2
      epsilon: rank tolerance; default 1e-5
      eta: pruning threshold for weights; default 1e-2
      prepare_hf: prepare HF reference; default True

    Parameter layout per layer l:
      [alpha_0^(l), beta_0^(l), alpha_1^(l), beta_1^(l), ..., alpha_{R-1}^(l), beta_{R-1}^(l)]
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        epsilon: float = 1e-5,
        eta: float = 1e-2,
        prepare_hf: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes via allowed getters only
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        spin_orb: int = self.hamiltonian.get_spin_orbitals()
        active_orb: int = self.hamiltonian.get_active_orbitals()
        ne_active: int = self.hamiltonian.get_active_electrons()
        ne_total: int = self.hamiltonian.get_electrons()

        # Determine spatial orbitals available on device
        n_spatial_max = max(1, min(self.n_qubits // 2, spin_orb // 2))
        self.n_spatial: int = active_orb if isinstance(active_orb, int) and 0 < active_orb <= n_spatial_max else n_spatial_max

        # Electron counts and HF occupations (paired first)
        ne = ne_active if isinstance(ne_active, int) and ne_active > 0 else int(ne_total)
        ne = max(0, ne)
        self.n_alpha: int = (ne + 1) // 2
        self.n_beta: int = ne // 2
        self.n_occ_pairs: int = min(self.n_spatial, self.n_beta)  # number of doubly occupied spatial orbitals

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        self.epsilon: float = float(max(1e-12, epsilon))
        self.eta: float = float(max(0.0, eta))
        self.prepare_hf: bool = bool(prepare_hf)

        # Build low-rank factors and weighted edges (data-independent surrogate)
        self.factors: List[Dict[str, List[Tuple[int, int, float]]]] = self._build_rank_factors()
        self.R: int = len(self.factors)

        # Total parameters: 2 per factor per layer (alpha_k, beta_k)
        self.n_params: int = self.layers * 2 * self.R

    # Wire helpers (alpha=2p, beta=2p+1)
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

    def _build_rank_factors(self) -> List[Dict[str, List[Tuple[int, int, float]]]]:
        """Construct surrogate low-rank factors and corresponding pruned, normalized edges.

        We form a smooth, decaying kernel over spatial indices to emulate Coulomb structure,
        perform eigen-decomposition, and retain components explaining (1 - epsilon) variance.
        For each retained component k, we build:
          - zz_edges_k: list of (p, q, w) with p<q, |w|>=eta, max |w| normalized to 1 per k
          - xy_edges_k: list of (i, a, w) for occupied-virtual pairs, w>=eta, normalized per k
        Factors with no surviving edges are dropped.
        """
        n = self.n_spatial
        if n < 1:
            return []

        # Smooth distance kernel (Toeplitz) + small diagonal stabilization
        idx = np.arange(n)
        # scale length grows with n to keep long-range structure
        lam = max(1.0, 0.35 * n)
        D = np.abs(idx[:, None] - idx[None, :])
        K = np.exp(-D / lam) + 0.05 * np.eye(n)

        # Eigen-decomposition (symmetric PSD surrogate)
        s, U = np.linalg.eigh(K)
        order = np.argsort(s)[::-1]
        s = s[order]
        U = U[:, order]
        total = np.maximum(1e-16, np.sum(s))
        cumsum = np.cumsum(s)
        # retain minimal r with cumulative energy >= (1 - epsilon)
        r = int(np.searchsorted(cumsum / total, 1.0 - self.epsilon, side="left") + 1)
        r = max(1, min(r, n))

        # Occupied / virtual partitions for XY weights
        n_occ = max(0, min(self.n_occ_pairs, n))
        virt_start = n_occ

        factors: List[Dict[str, List[Tuple[int, int, float]]]] = []
        for k in range(r):
            vec = np.sqrt(max(0.0, s[k])) * U[:, k]
            Gk = np.outer(vec, vec)  # rank-1 contribution

            # ZZ weights: symmetric, signed; normalize by max |Gk[p,q]| over p<q
            zz_pairs: List[Tuple[int, int, float]] = []
            if n >= 2:
                absvals = []
                for p in range(n):
                    for q in range(p + 1, n):
                        absvals.append(abs(Gk[p, q]))
                max_val = float(np.max(absvals)) if len(absvals) > 0 else 0.0
                if max_val > 0:
                    for p in range(n):
                        for q in range(p + 1, n):
                            w = float(Gk[p, q] / max_val)
                            if abs(w) >= self.eta:
                                zz_pairs.append((p, q, w))

            # XY weights on occupied-virtual block: nonnegative magnitudes; normalize to 1
            xy_pairs: List[Tuple[int, int, float]] = []
            if virt_start < n and n_occ > 0:
                block_abs = []
                for i in range(n_occ):
                    for a in range(virt_start, n):
                        block_abs.append(abs(Gk[i, a]))
                max_xy = float(np.max(block_abs)) if len(block_abs) > 0 else 0.0
                if max_xy > 0:
                    for i in range(n_occ):
                        for a in range(virt_start, n):
                            w = float(abs(Gk[i, a]) / max_xy)
                            if w >= self.eta:
                                xy_pairs.append((i, a, w))

            if len(zz_pairs) > 0 or len(xy_pairs) > 0:
                factors.append({"zz": zz_pairs, "xy": xy_pairs})

        return factors

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define RF-CHVA circuit. No measurements here.

        Parameter order per layer l: for k in 0..R-1 -> [alpha_k^(l), beta_k^(l)]
        """
        # Prepare HF reference
        self._prepare_hf()

        R = self.R
        factors = self.factors
        idx = 0

        for _l in range(self.layers):
            for k in range(R):
                alpha_k = params[idx]
                beta_k = params[idx + 1]
                idx += 2

                # 1) Jastrow ZZ with weight W_k^zz over (p,q) and both spins
                for (p, q, w) in factors[k]["zz"]:
                    phi = -2.0 * alpha_k * w
                    qml.IsingZZ(phi=phi, wires=(self._a_wire(p), self._a_wire(q)))
                    qml.IsingZZ(phi=phi, wires=(self._a_wire(p), self._b_wire(q)))
                    qml.IsingZZ(phi=phi, wires=(self._b_wire(p), self._a_wire(q)))
                    qml.IsingZZ(phi=phi, wires=(self._b_wire(p), self._b_wire(q)))

                # 2) Exchange XY between occupied i and virtual a, applied in both spin sectors
                for (i, a, w) in factors[k]["xy"]:
                    phi_xy = 4.0 * beta_k * w
                    qml.IsingXY(phi=phi_xy, wires=(self._a_wire(i), self._a_wire(a)))
                    qml.IsingXY(phi=phi_xy, wires=(self._b_wire(i), self._b_wire(a)))
        # end circuit

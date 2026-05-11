from typing import List, Tuple, Dict, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class EPGLBfSWAP(BaseVQEAnsatz):
    """Echoed Pair-Givens CAS with Per-Orbital Local Bridges and fSWAP-Enhanced Exchange (EPG-LB-fSWAP).

    This ansatz implements a double-echo exchange scaffold with:
      - Spin-restricted exchange layers with fSWAP-based orbital reach
      - Spin-summed Jastrow terms binned by chain distance and shared across echoes
      - CAS-focused pair-hopping (pair-Givens via DoubleExcitation) with shell-binned angles
      - CAS–environment bridges (exchange + density) with per-CAS-orbital parameters
      - Deterministic RHF state preparation with optional small geminal seeding

    Hyperparameters default to values designed for robust, accurate performance across molecules
    without requiring system-specific integrals beyond the Hamiltonian size and electron count.

    Args:
        device: quantum device wrapper
        hamiltonian: MolecularHamiltonian (methods used are restricted per framework)
        L (int, optional): number of double-echo macro-layers. Defaults to 3.
        kpair (int, optional): CAS neighbor distance considered for pair-hopping. Defaults to 2.
        kbridge (int, optional): number of environment neighbors per CAS orbital for bridges. Defaults to 3.
        BJ (int, optional): number of Jastrow distance bins. Defaults to 3.
        pair_shells (int, optional): number of distinct pair-hopping shell angles per layer. Defaults to 2.
        seed_geminal (bool, optional): apply small deterministic pair seeds around HOMO-LUMO. Defaults to True.
        cas_orbitals (List[int] | None, optional): explicit CAS spatial-orbital indices; if None, auto-select. Defaults to None.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 3,
        kpair: int = 2,
        kbridge: int = 3,
        BJ: int = 3,
        pair_shells: int = 2,
        seed_geminal: bool = True,
        cas_orbitals: List[int] | None = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        n_spin_orbs: int = self.hamiltonian.get_spin_orbitals()
        self.m_spatial: int = self.hamiltonian.get_molecular_orbitals()
        self.nelec: int = self.hamiltonian.get_electrons()

        # Safety: ensure consistency
        if self.n_qubits != n_spin_orbs:
            # Ensure we do not exceed the device wire count
            self.n_qubits = min(self.n_qubits, n_spin_orbs)
        if self.n_qubits != 2 * self.m_spatial:
            # Interleaved-spin JW expected: enforce even qubits
            self.m_spatial = self.n_qubits // 2

        # Hyperparameters
        self.L: int = max(1, int(L))
        self.kpair: int = max(0, int(kpair))
        self.kbridge: int = max(0, int(kbridge))
        self.BJ: int = max(1, int(BJ))
        self.pair_shells: int = max(0, int(pair_shells))
        self.seed_geminal: bool = bool(seed_geminal)

        # Interleaved spin-wire helpers
        # Spatial orbital P in [0, m_spatial-1]
        self._alpha = lambda P: 2 * P
        self._beta = lambda P: 2 * P + 1

        # Auto CAS selection if not provided: center around HOMO-LUMO boundary
        # robust even-sized window, floor 4, cap at m/2
        if cas_orbitals is None:
            m = self.m_spatial
            n_alpha = self.nelec // 2
            homo = max(0, min(m - 1, n_alpha - 1))
            # choose an even-sized window near boundary
            target_size = min(max(4, (m // 3) // 2 * 2), max(2, (m // 2) // 2 * 2))  # even, ~m/3 capped by m/2
            half = max(1, target_size // 2)
            start = max(0, homo - half + 1)
            end = min(m, start + 2 * half)
            # adjust to stay within bounds with even count
            if (end - start) % 2 == 1:
                end = min(m, end + 1)
                if end - start > 2 * half:
                    start = max(0, start - 1)
            if end - start < 4 and m >= 4:
                # ensure at least 4 if possible
                delta = 4 - (end - start)
                start = max(0, start - (delta // 2))
                end = min(m, end + (delta - delta // 2))
            self.cas_orbitals: List[int] = list(range(start, end))
        else:
            # use provided; ensure sorted and unique and within range
            cleaned = sorted({int(p) for p in cas_orbitals if 0 <= int(p) < self.m_spatial})
            # enforce even count for balanced spins
            if len(cleaned) % 2 == 1 and len(cleaned) > 1:
                cleaned = cleaned[:-1]
            self.cas_orbitals = cleaned

        self.m_cas: int = len(self.cas_orbitals)

        # Precompute environment orbitals (spatial indices not in CAS)
        all_spatial = list(range(self.m_spatial))
        self.env_orbitals: List[int] = [p for p in all_spatial if p not in self.cas_orbitals]

        # Neighbor lists for bridges: choose kbridge nearest environment orbitals by chain distance
        # weights ~ 1/(dist+1), then normalized per CAS orbital
        self.bridge_neighbors: Dict[int, List[Tuple[int, float]]] = {}
        if self.kbridge > 0 and self.m_cas > 0 and len(self.env_orbitals) > 0:
            for P in self.cas_orbitals:
                # sort env by distance and then by index for determinism
                sorted_env = sorted(self.env_orbitals, key=lambda Q: (abs(Q - P), Q))
                chosen = sorted_env[: min(self.kbridge, len(sorted_env))]
                if len(chosen) > 0:
                    raw_w = [1.0 / (abs(Q - P) + 1.0) for Q in chosen]
                    s = sum(raw_w)
                    if s <= 0:
                        weights = [1.0 / len(chosen)] * len(chosen)
                    else:
                        weights = [w / s for w in raw_w]
                    self.bridge_neighbors[P] = list(zip(chosen, weights))
                else:
                    self.bridge_neighbors[P] = []
        else:
            for P in self.cas_orbitals:
                self.bridge_neighbors[P] = []

        # Pair-hopping neighbor shells inside CAS: shells by |P-Q| distance
        # We'll use up to min(kpair, pair_shells) shells with distance s=1,2,...
        self.max_shell = min(self.kpair, self.pair_shells)
        # Precompute shell pairs as sets to avoid duplication
        self.shell_pairs: Dict[int, List[Tuple[int, int]]] = {}
        if self.m_cas > 1 and self.max_shell > 0:
            cas_set = set(self.cas_orbitals)
            for s in range(1, self.max_shell + 1):
                pairs: List[Tuple[int, int]] = []
                for P in self.cas_orbitals:
                    Q = P + s
                    if Q in cas_set:
                        pairs.append((P, Q))
                self.shell_pairs[s] = pairs
        else:
            self.shell_pairs = {}

        # Exchange adjacency pairs over spatial chain
        # We will use two matchings over adjacent spatial pairs to cover all P-(P+1) edges
        self.adjacent_pairs: List[Tuple[int, int]] = [(P, P + 1) for P in range(self.m_spatial - 1)]
        self.even_pairs: List[Tuple[int, int]] = [(P, P + 1) for P in range(0, self.m_spatial - 1, 2)]
        self.odd_pairs: List[Tuple[int, int]] = [(P, P + 1) for P in range(1, self.m_spatial - 1, 2)]

        # Parameter count and layout
        # params = [ lambdas (BJ) | Theta (m_cas) | Lambda (m_cas) | for each layer l: theta_A (m-1) | eta (pair_shells) | phi_B (m-1) ]
        per_layer_ex_A = max(0, self.m_spatial - 1)
        per_layer_ex_B = max(0, self.m_spatial - 1)
        per_layer_pair = max(0, self.pair_shells)
        base = self.BJ + 2 * self.m_cas
        per_layer = per_layer_ex_A + per_layer_pair + per_layer_ex_B
        self.n_params = base + self.L * per_layer

        # Precompute Jastrow binning function over spatial distances
        # bin index b = min(BJ-1, max(0, d-1)) so that: d=1->0, d=2->1, d>=3->BJ-1
        self._bin = lambda d: min(self.BJ - 1, max(0, d - 1))

    def _apply_rhf_seed(self) -> None:
        # Prepare RHF determinant in interleaved JW ordering via X on occupied spin orbitals
        n_alpha = (self.nelec + 1) // 2
        n_beta = self.nelec - n_alpha
        for P in range(min(n_alpha, self.m_spatial)):
            qml.PauliX(wires=self._alpha(P))
        for P in range(min(n_beta, self.m_spatial)):
            qml.PauliX(wires=self._beta(P))

    def _apply_geminal_seed(self) -> None:
        # Small deterministic pair seeding near HOMO/LUMO (angles clipped at 0.05)
        if not self.seed_geminal:
            return
        if self.m_spatial < 2:
            return
        n_alpha = self.nelec // 2
        homo = max(0, min(self.m_spatial - 1, n_alpha - 1))
        lumo = min(self.m_spatial - 1, homo + 1)
        seed_pairs: List[Tuple[int, int]] = []
        # couple a few near-boundary orbitals if available
        for dp in [0, 1]:
            P = max(0, homo - dp)
            Q = min(self.m_spatial - 1, lumo + dp)
            if P < Q:
                seed_pairs.append((P, Q))
        used = set()
        for (P, Q) in seed_pairs:
            key = (P, Q)
            if key in used:
                continue
            used.add(key)
            wires = [self._alpha(P), self._beta(P), self._alpha(Q), self._beta(Q)]
            qml.DoubleExcitation(phi=0.05, wires=wires)

    def _apply_exchange_layer(self, angles: List[float], fswap_pattern: str = "even") -> None:
        # angles length should be (m_spatial - 1). Use two matchings: even then odd.
        # Spin-restricted: same angle on alpha and beta spins for the same spatial pair.
        idx = 0
        # even matching
        for (P, Q) in self.even_pairs:
            if idx >= len(angles):
                break
            phi = angles[idx]
            idx += 1
            qml.SingleExcitation(phi=phi, wires=[self._alpha(P), self._alpha(Q)])
            qml.SingleExcitation(phi=phi, wires=[self._beta(P), self._beta(Q)])
        # fSWAP network between matchings to enhance reach
        self._apply_fswap_network(kind=fswap_pattern)
        # odd matching
        for (P, Q) in self.odd_pairs:
            if idx >= len(angles):
                break
            phi = angles[idx]
            idx += 1
            qml.SingleExcitation(phi=phi, wires=[self._alpha(P), self._alpha(Q)])
            qml.SingleExcitation(phi=phi, wires=[self._beta(P), self._beta(Q)])

    def _apply_fswap_network(self, kind: str = "even") -> None:
        # Linear-depth fSWAP network. kind selects bonds: 'even' => (0,1),(2,3),...; 'odd' => (1,2),(3,4),...
        start = 0 if kind == "even" else 1
        for i in range(start, self.n_qubits - 1, 2):
            qml.FermionicSWAP(phi=math.pi, wires=[i, i + 1])

    def _apply_jastrow(self, lambdas: List[float]) -> None:
        # Spin-summed density Jastrow as ZZ couplings across spin combinations with distance-binned angles
        if self.BJ <= 0:
            return
        m = self.m_spatial
        for P in range(m - 1):
            for Q in range(P + 1, m):
                d = Q - P
                b = self._bin(d)
                lam = lambdas[b]
                # Apply ZZ on all spin combinations (alpha-alpha, beta-beta, and cross)
                aP, bP = self._alpha(P), self._beta(P)
                aQ, bQ = self._alpha(Q), self._beta(Q)
                qml.IsingZZ(phi=lam, wires=[aP, aQ])
                qml.IsingZZ(phi=lam, wires=[bP, bQ])
                qml.IsingZZ(phi=lam, wires=[aP, bQ])
                qml.IsingZZ(phi=lam, wires=[bP, aQ])

    def _apply_pair_givens(self, etas_layer: List[float]) -> None:
        # Pair-hopping inside CAS; per shell s has shared angle etas_layer[s-1]
        if self.max_shell == 0:
            return
        for s in range(1, self.max_shell + 1):
            if s - 1 >= len(etas_layer):
                break
            eta = etas_layer[s - 1]
            pairs = self.shell_pairs.get(s, [])
            for (P, Q) in pairs:
                wires = [self._alpha(P), self._beta(P), self._alpha(Q), self._beta(Q)]
                qml.DoubleExcitation(phi=eta, wires=wires)

    def _apply_bridges(self, thetas_per_P: List[float], lambdas_per_P: List[float]) -> None:
        # For each CAS orbital P, couple to selected environment neighbors Q with normalized weights
        for idx_P, P in enumerate(self.cas_orbitals):
            if idx_P >= len(thetas_per_P) or idx_P >= len(lambdas_per_P):
                break
            thetaP = thetas_per_P[idx_P]
            lambdaP = lambdas_per_P[idx_P]
            neighbors = self.bridge_neighbors.get(P, [])
            if not neighbors:
                continue
            for (Q, w_hat) in neighbors:
                # Exchange bridge, spin restricted
                qml.SingleExcitation(phi=thetaP * w_hat, wires=[self._alpha(P), self._alpha(Q)])
                qml.SingleExcitation(phi=thetaP * w_hat, wires=[self._beta(P), self._beta(Q)])
                # Density bridge (spin-summed via ZZ on all spin pairs)
                aP, bP = self._alpha(P), self._beta(P)
                aQ, bQ = self._alpha(Q), self._beta(Q)
                phiZZ = lambdaP * w_hat
                qml.IsingZZ(phi=phiZZ, wires=[aP, aQ])
                qml.IsingZZ(phi=phiZZ, wires=[bP, bQ])
                qml.IsingZZ(phi=phiZZ, wires=[aP, bQ])
                qml.IsingZZ(phi=phiZZ, wires=[bP, aQ])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the EPG-LB-fSWAP ansatz circuit.

        Args:
            params (qml.numpy.ndarray): Flat parameter vector of shape (n_params,).
                Layout:
                  - lambdas: BJ
                  - bridge Thetas: m_cas
                  - bridge Lambdas: m_cas
                  - for each layer l in [0..L-1]:
                      * exchange-A thetas: (m_spatial - 1)
                      * pair-Givens etas (per shell): pair_shells
                      * exchange-B phis: (m_spatial - 1)
        """
        # 0) Seed state: RHF + small geminal seeding
        self._apply_rhf_seed()
        self._apply_geminal_seed()

        # Unpack parameters by the deterministic layout
        m = self.m_spatial
        n_adj = max(0, m - 1)
        offset = 0
        # Jastrow shared lambdas
        lambdas = [params[offset + i] for i in range(self.BJ)]
        offset += self.BJ
        # Bridge parameters per CAS orbital
        thetas_P = [params[offset + i] for i in range(self.m_cas)]
        offset += self.m_cas
        lambdas_P = [params[offset + i] for i in range(self.m_cas)]
        offset += self.m_cas

        for l in range(self.L):
            # Exchange A + fSWAP (pattern even)
            theta_A = [params[offset + i] for i in range(n_adj)]
            offset += n_adj
            self._apply_exchange_layer(angles=theta_A, fswap_pattern="even")

            # Bridges
            self._apply_bridges(thetas_per_P=thetas_P, lambdas_per_P=lambdas_P)

            # Pair-Givens (CAS shell-binned)
            etas_layer = [params[offset + i] for i in range(self.pair_shells)]
            offset += self.pair_shells
            self._apply_pair_givens(etas_layer=etas_layer)

            # Jastrow (shared across echoes)
            self._apply_jastrow(lambdas=lambdas)

            # Exchange B + fSWAP (pattern odd)
            phi_B = [params[offset + i] for i in range(n_adj)]
            offset += n_adj
            self._apply_exchange_layer(angles=phi_B, fswap_pattern="odd")

            # Jastrow again (double-echo with tied lambda)
            self._apply_jastrow(lambdas=lambdas)

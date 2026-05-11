from typing import List, Tuple, Optional, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class S2_QJAX_PT_v3(BaseVQEAnsatz):
    """S2-QJAX-PT-v3: spin-adapted, reproducible Pauli templates with PT and Jastrow blocks.

    Blocks per layer (in order):
      1) Jastrow density-density on spatial edges E_J: exp(-i sum_{(p,q) in E_J} gamma (n_p-1)(n_q-1))
      2) Spin-conserving hopping on E_s via SingleExcitation on both spins with shared angle beta
      3) Pair-transfer (PT) on E_PT via DoubleExcitation across (p_alpha, p_beta, q_alpha, q_beta)
      4) Triple-density phase on triplets T via controlled PhaseShift on each spin sector (alpha and beta)

    Defaults are NISQ-friendly and independent of qubit count; symmetry is preserved by applying
    identical operations to alpha/beta spin wires for spatial-orbital-indexed gates.

    Args:
        device (BaseDevice): target device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian wrapper
        n_layers (int, optional): number of layers L. Defaults to 3.
        K_J (int, optional): Jastrow edge range per orbital (ring with distances 1..K_J). Defaults to 2.
        K_s (int, optional): hopping edge range per orbital. Defaults to 2.
        K_PT (int, optional): PT edge range per orbital. Defaults to 2.
        K_T (int, optional): number of shifted triple families. Defaults to 1.

    Notes:
        - Wire convention: interleaved spin ordering [p_alpha, p_beta] for spatial orbital p.
        - Parameter ordering per layer: [gamma over E_J] + [beta over E_s] + [kappa over E_PT] + [eta over T].
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int = 3,
        K_J: int = 2,
        K_s: int = 2,
        K_PT: int = 2,
        K_T: int = 1,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # sizes from Hamiltonian (only allowed getters)
        self.n_qubits: int = int(self.hamiltonian.get_n_qubits())
        self.n_orbitals: int = max(1, self.n_qubits // 2)

        # hyperparameters
        self.n_layers: int = max(1, int(n_layers))
        self.K_J: int = max(0, int(K_J))
        self.K_s: int = max(0, int(K_s))
        self.K_PT: int = max(0, int(K_PT))
        self.K_T: int = max(0, int(K_T))

        # connectivity (deterministic ring-based ranges)
        self.E_J: List[Tuple[int, int]] = self._build_edges(self.K_J)
        self.E_s: List[Tuple[int, int]] = self._build_edges(self.K_s)
        self.E_PT: List[Tuple[int, int]] = self._build_edges(self.K_PT)
        self.T_triples: List[Tuple[int, int, int]] = self._build_triples(self.K_T)

        # parameter count
        per_layer = len(self.E_J) + len(self.E_s) + len(self.E_PT) + len(self.T_triples)
        self.n_params = self.n_layers * per_layer

    # ---------------- internal helpers ----------------
    def _a(self, p: int) -> int:
        return 2 * p

    def _b(self, p: int) -> int:
        return 2 * p + 1

    def _build_edges(self, K: int) -> List[Tuple[int, int]]:
        edges = set()
        if self.n_orbitals <= 1 or K <= 0:
            return []
        for p in range(self.n_orbitals):
            for k in range(1, K + 1):
                q = (p + k) % self.n_orbitals
                i, j = (p, q) if p < q else (q, p)
                if i != j:
                    edges.add((i, j))
        return sorted(edges)

    def _build_triples(self, K_T: int) -> List[Tuple[int, int, int]]:
        triples: List[Tuple[int, int, int]] = []
        if self.n_orbitals < 3 or K_T <= 0:
            return triples
        for shift in range(K_T):
            for p in range(self.n_orbitals):
                q = (p + 1 + shift) % self.n_orbitals
                r = (p + 2 + shift) % self.n_orbitals
                # canonical ordering for determinism
                triples.append((p, q, r))
        return triples

    def _prepare_hf(self) -> None:
        # Hartree–Fock reference: fill lowest spatial orbitals with paired electrons, interleaved wires
        nelec = int(self.hamiltonian.get_electrons())
        n_alpha = (nelec + 1) // 2
        n_beta = nelec // 2
        for p in range(min(n_beta, self.n_orbitals)):
            qml.X(wires=self._a(p))
            qml.X(wires=self._b(p))
        if n_alpha > n_beta and n_beta < self.n_orbitals:
            qml.X(wires=self._a(n_beta))

    # ---------------- circuit blocks ----------------
    def _apply_jastrow_pair(self, p: int, q: int, gamma: float) -> None:
        # (n_p - 1)(n_q - 1) = 1/4 * sum_{s,t in {alpha,beta}} Z_{p,s} Z_{q,t}
        # IsingZZ(phi) implements exp(-i phi/2 Z⊗Z); need phi = gamma/2 for each combo
        phi = 0.5 * gamma
        qml.IsingZZ(phi=phi, wires=[self._a(p), self._a(q)])
        qml.IsingZZ(phi=phi, wires=[self._a(p), self._b(q)])
        qml.IsingZZ(phi=phi, wires=[self._b(p), self._a(q)])
        qml.IsingZZ(phi=phi, wires=[self._b(p), self._b(q)])

    def _apply_hopping_pair(self, i: int, j: int, beta: float) -> None:
        # Spin-conserving hopping on both spin chains with shared angle
        qml.SingleExcitation(phi=beta, wires=[self._a(i), self._a(j)])
        qml.SingleExcitation(phi=beta, wires=[self._b(i), self._b(j)])

    def _apply_pair_transfer(self, p: int, q: int, kappa: float) -> None:
        # Pair transfer between spatial orbitals p <-> q
        qml.DoubleExcitation(phi=kappa, wires=[self._a(p), self._b(p), self._a(q), self._b(q)])

    def _apply_triple_phase(self, p: int, q: int, r: int, eta: float) -> None:
        # Decompose a doubly-controlled PhaseShift on target into Z, ZZ, and ZZZ exponentials
        # to avoid unsupported multi-controlled operations on some devices.
        # Implements exp(i phi |111><111|) with phi = eta/2 (global phase omitted).
        phi = 0.5 * eta
        def sector(a: int, b: int, t: int, angle: float) -> None:
            # Single-Z terms: exp(-i angle/8 Z)
            rz = angle / 4.0
            qml.RZ(rz, wires=a)
            qml.RZ(rz, wires=b)
            qml.RZ(rz, wires=t)
            # Two-body ZZ terms: exp(i angle/8 Z⊗Z) -> IsingZZ with parameter -angle/4
            zz_param = -angle / 4.0
            qml.IsingZZ(zz_param, wires=[a, b])
            qml.IsingZZ(zz_param, wires=[a, t])
            qml.IsingZZ(zz_param, wires=[b, t])
            # Three-body ZZZ term: exp(-i angle/8 Z⊗Z⊗Z) -> MultiRZ with parameter -angle/4
            qml.MultiRZ(-angle / 4.0, wires=[a, b, t])
        # alpha sector
        sector(self._a(p), self._a(q), self._a(r), phi)
        # beta sector
        sector(self._b(p), self._b(q), self._b(r), phi)

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the S2-QJAX-PT-v3 ansatz circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized, shape (n_params,).
                Per-layer ordering: [gamma over E_J] + [beta over E_s] + [kappa over E_PT] + [eta over T].
        """
        # 1) Prepare HF reference state
        self._prepare_hf()

        # 2) Layered application
        idx = 0
        mJ = len(self.E_J)
        mS = len(self.E_s)
        mPT = len(self.E_PT)
        mT = len(self.T_triples)

        for _ in range(self.n_layers):
            # Jastrow density-density
            for (p, q) in self.E_J:
                gamma = params[idx]
                idx += 1
                self._apply_jastrow_pair(p=p, q=q, gamma=gamma)

            # Spin-conserving hopping
            for (i, j) in self.E_s:
                beta = params[idx]
                idx += 1
                self._apply_hopping_pair(i=i, j=j, beta=beta)

            # Pair-transfer
            for (p, q) in self.E_PT:
                kappa = params[idx]
                idx += 1
                self._apply_pair_transfer(p=p, q=q, kappa=kappa)

            # Triple-density phases
            for (p, q, r) in self.T_triples:
                eta = params[idx]
                idx += 1
                self._apply_triple_phase(p=p, q=q, r=r, eta=eta)

        # No measurements here; handled by external VQE driver.

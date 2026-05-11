from typing import List, Optional, Sequence, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class S2_BE_2J_CRUplus_FSN(BaseVQEAnsatz):
    """S2-BE-2J-CRU+-FSN ansatz.

    SU(2)-safe Biased-Echo Two-Jastrow with Fermionic Swap-Network mixers and explicit
    diagonal (CRU-equivalent) Jastrow decompositions. The circuit is independent of the
    number of qubits (adapts to the Hamiltonian size) and uses only PennyLane primitives.

    Per layer ℓ, the unitary is:
      U_FSN(β_ℓ) → [Kicker_ℓ(ε_ℓ)] → U_PT(κ_ℓ) → Π_k exp{-i θ_{ℓ,1,k} (Σ_p u_p^{(k)} n_p)^2}
      → U_PT(-λ κ_ℓ) → U_FSN'(β'_ℓ) → U_twist(s) → Π_k exp{-i θ_{ℓ,2,k} (Σ_p u_p^{(k)} n_p)^2} → U_twist†(s)

    with n_p = (I - Z_p)/2 on spin-orbital wires. The Jastrow blocks are implemented exactly
    as commuting RZ and IsingZZ rotations (no ancilla/measurement).

    Trainable parameters per layer:
      - β (FSN mixer): (n_qubits - 1)
      - ε (kicker): 1
      - κ (pair-transfer via SingleExcitation on chain edges): (n_qubits - 1)
      - θ_{1,k}: r parameters (first Jastrow bank)
      - β' (second FSN mixer): (n_qubits - 1)
      - θ_{2,k}: r parameters (second Jastrow bank)
      Total per layer: 3*(n_qubits - 1) + 1 + 2*r

    Hyperparameters (defaults chosen for high accuracy and robustness):
      - L (int): number of layers, default 2
      - r (int): Jastrow rank, default 2
      - lambda_scale (float): echo scale 0<λ<1, default 0.5
      - twist_angle (float): strength of U_twist, default 0.25
      - use_hf_init (bool): prepare HF reference by flipping first Ne wires, default True
      - mapping (str): 'BK' or 'JW' (heuristic only), default 'BK'
      - lnn (bool): linear-nearest-neighbor heuristic, default False
      - ancilla_bits (int): CRU heuristic precision bits, default 12
      - u_vectors (Optional[List[Sequence[float]]]): rank directions; if None, generated
        as [uniform, zero-mean sinusoids] and L2-normalized.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        r: int = 2,
        lambda_scale: float = 0.5,
        twist_angle: float = 0.25,
        use_hf_init: bool = True,
        mapping: str = "BK",
        lnn: bool = False,
        ancilla_bits: int = 12,
        u_vectors: Optional[List[Sequence[float]]] = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Hyperparameters
        self.L: int = max(1, int(L))
        self.r: int = max(1, int(r))
        self.lambda_scale: float = float(lambda_scale) if 0.0 < lambda_scale < 1.0 else 0.5
        self.twist_angle: float = float(twist_angle)
        self.use_hf_init: bool = bool(use_hf_init)
        self.mapping: str = (mapping or "BK").upper()
        self.lnn: bool = bool(lnn)
        self.ancilla_bits: int = int(ancilla_bits) if ancilla_bits is not None else 12

        # Chain edges (0,1),(1,2),... for FSN/PT/kicker
        self.edges: List[Tuple[int, int]] = [(i, i + 1) for i in range(max(0, self.n_qubits - 1))]

        # Prepare Jastrow rank vectors u^(k) with robust, physics-motivated defaults
        self.u_vectors: List[qml.numpy.ndarray] = self._prepare_u_vectors(u_vectors)

        # Parameter count
        e = max(0, self.n_qubits - 1)
        per_layer = 3 * e + 1 + 2 * self.r
        self._per_layer = per_layer
        self.n_params = self.L * per_layer

    # ---------- Helpers ----------
    def _prepare_u_vectors(self, u_vectors: Optional[List[Sequence[float]]]) -> List[qml.numpy.ndarray]:
        nq = self.n_qubits
        r = self.r
        out: List[qml.numpy.ndarray] = []
        if u_vectors is not None:
            for k in range(r):
                base = list(u_vectors[k]) if k < len(u_vectors) else [0.0] * nq
                vec = qml.numpy.array(base, dtype=float)
                if len(vec) < nq:
                    pad = qml.numpy.zeros((nq - len(vec),), dtype=float)
                    vec = qml.numpy.concatenate([vec, pad], axis=0)
                elif len(vec) > nq:
                    vec = vec[:nq]
                norm = float(qml.numpy.linalg.norm(vec)) + 1e-12
                out.append(vec / norm)
            return out
        for k in range(r):
            if k == 0:
                vec = qml.numpy.ones((nq,), dtype=float)
                vec = vec / (float(qml.numpy.linalg.norm(vec)) + 1e-12)
            else:
                idx = qml.numpy.arange(nq)
                if k % 2 == 1:
                    vec = qml.numpy.sin(k * 2.0 * qml.numpy.pi * (idx + 0.5) / max(1, nq))
                else:
                    vec = qml.numpy.cos(k * 2.0 * qml.numpy.pi * (idx + 0.5) / max(1, nq))
                vec = vec - qml.numpy.mean(vec)
                nrm = float(qml.numpy.linalg.norm(vec))
                if nrm < 1e-9:
                    vec = qml.numpy.zeros((nq,), dtype=float)
                    if nq > 0:
                        vec = vec.copy()
                        vec[0] = 1.0
                    nrm = 1.0
                vec = vec / nrm
            out.append(vec)
        return out

    def _hf_reference(self) -> None:
        if not self.use_hf_init:
            return
        ne = self.hamiltonian.get_active_electrons()
        if ne <= 0:
            ne = self.hamiltonian.get_electrons()
        ne = max(0, int(ne))
        for w in range(min(ne, self.n_qubits)):
            qml.PauliX(wires=w)

    def _fsn_mixer(self, betas: Sequence[float]) -> None:
        # Fermionic SWAP network mixer applied in two disjoint matchings
        nq = self.n_qubits
        if nq < 2:
            return
        # even edges: (0,1),(2,3),...
        for i in range(0, nq - 1, 2):
            angle = betas[i] if i < len(betas) else 0.0
            qml.FermionicSWAP(phi=angle, wires=[i, i + 1])
        # odd edges: (1,2),(3,4),...
        for i in range(1, nq - 1, 2):
            angle = betas[i] if i < len(betas) else 0.0
            qml.FermionicSWAP(phi=angle, wires=[i, i + 1])

    def _pair_transfer(self, kappas: Sequence[float], scale: float = 1.0) -> None:
        # Number-conserving SingleExcitation on chain edges, two disjoint matchings
        nq = self.n_qubits
        if nq < 2:
            return
        # even edges first
        for i in range(0, nq - 1, 2):
            ang = scale * (kappas[i] if i < len(kappas) else 0.0)
            qml.SingleExcitation(phi=ang, wires=[i, i + 1])
        # odd edges
        for i in range(1, nq - 1, 2):
            ang = scale * (kappas[i] if i < len(kappas) else 0.0)
            qml.SingleExcitation(phi=ang, wires=[i, i + 1])

    def _kicker(self, epsilon: float) -> None:
        # Weak ZZ couplings on all nearest-neighbor edges (number and S_z preserving)
        for a, b in self.edges:
            if a < b:
                qml.IsingZZ(phi=epsilon, wires=[a, b])

    def _twist(self, s: float, dagger: bool = False) -> None:
        # Alternating Z phases (its adjoint is achieved by negating s)
        s_eff = -s if dagger else s
        for w in range(self.n_qubits):
            phase = s_eff if (w % 2 == 0) else -s_eff
            qml.RZ(phi=phase, wires=w)

    def _jastrow_block(self, theta: float, u_vec: Sequence[float]) -> None:
        # Implements exp(-i theta (sum_j u_j n_j)^2) with commuting RZ and IsingZZ
        nq = self.n_qubits
        if nq == 0:
            return
        u = qml.numpy.array(u_vec, dtype=float)[:nq]
        sum_u = float(qml.numpy.sum(u))
        # Single-Z terms: coefficient c_j = -(u_j/2) * sum_u → RZ(phi=2*theta*c_j) = RZ(-theta*u_j*sum_u)
        if abs(sum_u) > 1e-18:
            for j in range(nq):
                phi_j = -theta * float(u[j]) * sum_u
                qml.RZ(phi=phi_j, wires=j)
        # ZZ terms: coefficient for Z_p Z_q is (u_p u_q)/2 → IsingZZ(phi=theta*u_p*u_q)
        for p in range(nq):
            up = float(u[p])
            if abs(up) < 1e-18:
                continue
            for q in range(p + 1, nq):
                uq = float(u[q])
                coef = theta * up * uq
                qml.IsingZZ(phi=coef, wires=[p, q])

    # ---------- Circuit ----------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the S2-BE-2J-CRU+-FSN ansatz circuit.

        Args:
            params (qml.numpy.ndarray): trainable flat vector of shape (n_params,).
        """
        # Initialize HF reference state
        self._hf_reference()

        nq = self.n_qubits
        e = max(0, nq - 1)
        ptr = 0

        for _ in range(self.L):
            # Layout per layer: [ beta(e) | epsilon(1) | kappa(e) | theta1(r) | beta'(e) | theta2(r) ]
            beta = params[ptr : ptr + e]
            self._fsn_mixer(betas=beta)
            ptr += e

            epsilon = params[ptr] if self._per_layer > 0 else 0.0
            self._kicker(epsilon=epsilon)
            ptr += 1

            kappa = params[ptr : ptr + e]
            self._pair_transfer(kappas=kappa, scale=+1.0)
            ptr += e

            for k in range(self.r):
                theta1 = params[ptr + k]
                self._jastrow_block(theta=theta1, u_vec=self.u_vectors[k])
            ptr += self.r

            # Echo uncompute with scaled -lambda * kappa
            if e > 0:
                kappa_back = params[ptr - self.r - e : ptr - self.r]
                self._pair_transfer(kappas=kappa_back, scale=-self.lambda_scale)

            beta_p = params[ptr : ptr + e]
            self._fsn_mixer(betas=beta_p)
            ptr += e

            self._twist(s=self.twist_angle, dagger=False)
            for k in range(self.r):
                theta2 = params[ptr + k]
                self._jastrow_block(theta=theta2, u_vec=self.u_vectors[k])
            ptr += self.r
            self._twist(s=self.twist_angle, dagger=True)

        # No measurements here
        return

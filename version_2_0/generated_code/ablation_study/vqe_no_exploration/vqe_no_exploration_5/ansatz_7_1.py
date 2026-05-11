from typing import cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane.numpy as np
from pennylane import math as qmlmath


class S2BE2JPG_LadderTwist(BaseVQEAnsatz):
    """S2-BE-2J-PG-LadderTwist ansatz with automatic Φ–c control and ZZ fallback.

    This implementation builds a hardware-efficient chemistry-inspired circuit with:
      - Paired-Givens orbital mixers (qml.OrbitalRotation over adjacent spatial-orbital pairs)
      - Two rounds of pair-transfer (qml.DoubleExcitation) between adjacent spatial-orbital pairs
      - Two-rank Jastrow block implementing exp(-i theta (u·n)^2) using a single-ancilla ladder
        (compute–RZ–uncompute) when an ancilla wire is provided and safe, otherwise exact ZZ compile
      - Final twist layer (paired Givens)

    The ansatz adapts automatically to any number of qubits implied by the MolecularHamiltonian.

    Notes:
      - The ancilla-based ladder is used only if `ancilla_wire` is not None and the internal
        safety criteria are satisfied; otherwise the circuit falls back to an exact ZZ compilation
        of the diagonal operator. This keeps the circuit valid for any device.
      - No measurements are performed here; this class only defines the state preparation ansatz.

    Args:
        device (BaseDevice): QXMT device wrapper
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (used only via allowed getters)
        r_ranks (int): number of Jastrow ranks (default 2)
        K_m (int): number of paired-Givens mixer layers (default 2)
        pt_rounds (int): number of pair-transfer rounds (default 2)
        use_twist (bool): include final twist paired-Givens layer (default True)
        ancilla_wire (int | None): optional ancilla wire index for ladder (default None → ZZ fallback)
        eps_local (float): local linearization target for arcsin; used to set c (default 0.02)
        phi_max (float): cap for amplified phase Φ = 2θ/c^2 (default 20.0)
        tol_op (float): operator tolerance guiding fallback preference (unused in static build; kept for completeness) (default 1e-3)
        x_max_cap (float): hard cap for |c|·||u||_∞ to ensure arcsin domain (default 0.99)

    Example:
        The number of trainable parameters n_params is computed automatically from the problem size.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        r_ranks: int = 2,
        K_m: int = 2,
        pt_rounds: int = 2,
        use_twist: bool = True,
        ancilla_wire: int | None = None,
        eps_local: float = 0.02,
        phi_max: float = 20.0,
        tol_op: float = 1e-3,
        x_max_cap: float = 0.99,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits = self.hamiltonian.get_n_qubits()

        # Hyperparameters
        self.r_ranks = int(max(1, r_ranks))
        self.K_m = int(max(0, K_m))
        self.pt_rounds = int(max(0, pt_rounds))
        self.use_twist = bool(use_twist)
        self.ancilla_wire = ancilla_wire
        self.eps_local = float(eps_local)
        self.phi_max = float(phi_max)
        self.tol_op = float(tol_op)
        self.x_max_cap = float(min(max(x_max_cap, 0.5), 0.999999))

        # Geometry
        self.N = int(self.n_qubits)
        self.n_spatial = self.N // 2  # interleaved spin-orbital mapping assumed
        self.num_pairs = max(self.n_spatial - 1, 0)  # adjacent spatial-orbital pairs

        # Parameter layout
        # Mixers: K_m layers, each with num_pairs angles
        mixers_params = self.K_m * self.num_pairs
        # Pair-transfer: pt_rounds * num_pairs
        pt_params = self.pt_rounds * self.num_pairs
        # Twist: one set over num_pairs when enabled
        twist_params = self.num_pairs if self.use_twist else 0
        # Jastrow ranks: each rank has one theta + N-component u vector
        jastrow_params = self.r_ranks * (1 + self.N)

        self.n_params = mixers_params + pt_params + twist_params + jastrow_params

        # Build parameter index slices for convenience
        idx = 0
        self._mixers_slice = slice(idx, idx + mixers_params)
        idx += mixers_params
        self._pt_slice = slice(idx, idx + pt_params)
        idx += pt_params
        self._twist_slice = slice(idx, idx + twist_params)
        idx += twist_params
        # Jastrow ranks: list of (theta_index, u_slice)
        self._jastrow_layout = []
        for _ in range(self.r_ranks):
            theta_idx = idx
            u_slice = slice(idx + 1, idx + 1 + self.N)
            self._jastrow_layout.append((theta_idx, u_slice))
            idx += 1 + self.N

        # Precompute Hartree-Fock reference occupation (seniority-zero when possible)
        self._hf_occ = self._build_hf_occupation()

    def _build_hf_occupation(self) -> np.ndarray:
        N = self.N
        occ = np.zeros((N,), dtype=int)
        # Seniority-zero filling: fill spatial orbitals with paired spins first
        Ne = int(self.hamiltonian.get_electrons())
        pairs = min(self.n_spatial, Ne // 2)
        for s in range(pairs):
            a, b = 2 * s, 2 * s + 1
            if a < N:
                occ[a] = 1
            if b < N:
                occ[b] = 1
        if Ne % 2 == 1:
            # One extra alpha if available
            extra = 2 * pairs
            if extra < N:
                occ[extra] = 1
        return occ

    def _adjacent_spatial_pairs(self) -> list[tuple[int, int, int, int]]:
        # Return wires [alpha_i, beta_i, alpha_j, beta_j] for adjacent spatial orbitals i and j=i+1
        pairs = []
        for i in range(self.n_spatial - 1):
            a_i, b_i = 2 * i, 2 * i + 1
            a_j, b_j = 2 * (i + 1), 2 * (i + 1) + 1
            if b_j < self.N:
                pairs.append((a_i, b_i, a_j, b_j))
        return pairs

    def _apply_mixers(self, angles: np.ndarray) -> None:
        # K_m layers of paired-Givens (qml.OrbitalRotation) on adjacent spatial pairs
        pairs = self._adjacent_spatial_pairs()
        if self.num_pairs == 0 or self.K_m == 0:
            return
        angles = np.reshape(angles, (self.K_m, self.num_pairs))
        for m in range(self.K_m):
            for p, wires4 in enumerate(pairs):
                qml.OrbitalRotation(phi=angles[m, p], wires=list(wires4))

    def _apply_pair_transfer(self, angles: np.ndarray) -> None:
        # pt_rounds of DoubleExcitation over adjacent spatial pairs (seniority-zero transfer)
        pairs = self._adjacent_spatial_pairs()
        if self.num_pairs == 0 or self.pt_rounds == 0:
            return
        angles = np.reshape(angles, (self.pt_rounds, self.num_pairs))
        for r in range(self.pt_rounds):
            for p, wires4 in enumerate(pairs):
                a_i, b_i, a_j, b_j = wires4
                qml.DoubleExcitation(phi=angles[r, p], wires=[a_i, b_i, a_j, b_j])

    def _apply_twist(self, angles: np.ndarray) -> None:
        if not self.use_twist or self.num_pairs == 0:
            return
        pairs = self._adjacent_spatial_pairs()
        for p, wires4 in enumerate(pairs):
            qml.OrbitalRotation(phi=angles[p], wires=list(wires4))

    def _ladder_or_zz_jastrow(self, theta: float, u_vec: np.ndarray) -> None:
        # Automatic Φ–c control and safe fallback to exact ZZ compile if needed or no ancilla
        # Compute norms
        u_abs = np.abs(u_vec)
        u_inf = np.max(u_abs) + 1e-12
        u_l2_sq = np.sum(u_vec * u_vec)
        Ne = float(self.hamiltonian.get_electrons())
        A = Ne * u_l2_sq

        # Safety-driven c selection (lower bounds), then domain cap
        c_lin = self.eps_local / u_inf
        c_phi = np.sqrt(np.maximum(0.0, (2.0 * np.abs(theta) * A) / (self.phi_max + 1e-12)))
        c = np.maximum(c_lin, c_phi)
        x_max = c * u_inf

        # Check ancilla availability and arcsin domain using unwrapped scalar for safe control flow
        has_ancilla = self.ancilla_wire is not None
        x_max_val = qmlmath.unwrap(x_max)
        ladder_ok = bool(has_ancilla and (x_max_val < self.x_max_cap))

        if ladder_ok:
            # Single-ancilla compute–RZ–uncompute ladder
            anc = int(self.ancilla_wire)  # type: ignore[arg-type]
            # Compute phase angles: 2*arcsin(c*u_j)
            cap = float(self.x_max_cap)
            v = np.clip(c * u_vec, -cap, cap)
            phis = 2.0 * np.arcsin(v)
            # Compute: product of controlled RY (apply even if 0 to avoid traced-conditionals)
            for j in range(self.N):
                op = qml.ctrl(qml.RY, control=int(j))
                op(phi=phis[j], wires=anc)
            # Ancilla RZ with amplified phase Φ = 2θ/c^2 (use safe denominator)
            Phi = (2.0 * theta) / (c * c + 1e-12)
            qml.RZ(phi=Phi, wires=anc)
            # Uncompute
            for j in range(self.N - 1, -1, -1):
                op = qml.ctrl(qml.RY, control=int(j))
                op(phi=-phis[j], wires=anc)
        else:
            # Exact ZZ compile: exp(-i theta (u·n)^2) = exp(-i theta [sum_j L_j Z_j + sum_{j<k} 0.5 u_j u_k Z_j Z_k]) up to a global phase
            U_sum = np.sum(u_vec)
            # Single-qubit Z terms (apply always; zero angles are no-ops)
            for j in range(self.N):
                L_j = -0.5 * u_vec[j] * U_sum
                lam = theta * L_j
                qml.RZ(phi=2.0 * lam, wires=int(j))
            # Pairwise ZZ terms
            for j in range(self.N - 1):
                for k in range(j + 1, self.N):
                    phi_jk = theta * u_vec[j] * u_vec[k]
                    qml.IsingZZ(phi=phi_jk, wires=[int(j), int(k)])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat vector of trainable parameters with shape (n_params,).
                The parameter layout is automatically computed from the system size.
        """
        # Prepare seniority-zero Hartree-Fock reference
        qml.BasisState(state=self._hf_occ, wires=list(range(self.N)))

        # Unpack parameters according to layout
        idx = 0
        # Mixers
        if self.K_m > 0 and self.num_pairs > 0:
            mix_flat = params[self._mixers_slice]
            self._apply_mixers(angles=mix_flat)
            idx = self._mixers_slice.stop
        # Pair transfer
        if self.pt_rounds > 0 and self.num_pairs > 0:
            pt_flat = params[self._pt_slice]
            self._apply_pair_transfer(angles=pt_flat)
            idx = self._pt_slice.stop
        # First Jastrow rank (if any)
        for r in range(self.r_ranks):
            theta_idx, u_slice = self._jastrow_layout[r]
            theta_r = params[theta_idx]
            u_r = params[u_slice]
            self._ladder_or_zz_jastrow(theta=theta_r, u_vec=u_r)
        # Optional second mixer/PT interleaving already covered by K_m/pt_rounds placement above
        # Final twist
        if self.use_twist and self.num_pairs > 0:
            tw_flat = params[self._twist_slice]
            self._apply_twist(angles=tw_flat)

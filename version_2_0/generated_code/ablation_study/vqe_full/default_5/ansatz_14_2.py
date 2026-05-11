from typing import cast, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class FSNSAONBSU2v3(BaseVQEAnsatz):
    """FSN-Scheduled SU(2)-Invariant ONB–SU2 with amortized relabeling and robust defaults (v3).

    Constant-parameter-per-layer, SU(2)-respecting, number-conserving ansatz.
    Per layer it applies:
      - Two FSN passes (even/odd spatial matching): spin-adapted SingleExcitation on (alpha, beta)
      - Optional seniority-zero pair transport (DoubleExcitation) tied per pass
      - Ring-like global exchange mode(s) over spatial neighbors (spin-adapted)
      - Bin-local Jastrow ZZ phases (spin-symmetric) and on-site phases

    Defaults target high accuracy on small H-chains while remaining N-agnostic.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: Optional[int] = None,
        n_bins: int = 2,
        include_pair_transport: bool = True,
        include_jastrow: bool = True,
        r_global_exchange: int = 1,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # Sizes via allowed API
        self.n_qubits = int(self.hamiltonian.get_n_qubits())
        n_spin_orb = int(self.hamiltonian.get_spin_orbitals())
        self.n_electrons = int(self.hamiltonian.get_electrons())

        # Spatial-orbital view (assume interleaved spin ordering: alpha=2p, beta=2p+1)
        self.n_spatial = max(1, n_spin_orb // 2)

        # Hyperparameters with robust defaults
        self.layers = 2 if layers is None else max(1, int(layers))
        self.n_bins = max(1, int(n_bins))
        self.include_pair_transport = bool(include_pair_transport)
        self.include_jastrow = bool(include_jastrow)
        self.r_global_exchange = max(0, int(r_global_exchange))

        # Parameter count per layer (constant w.r.t N)
        per_layer = 0
        # FSN XY passes (even/odd)
        per_layer += 2
        # Pair transport per pass (optional)
        if self.include_pair_transport:
            per_layer += 2
        # Global exchange modes
        per_layer += self.r_global_exchange
        # Jastrow bins (optional)
        if self.include_jastrow:
            per_layer += self.n_bins
            # on-site phase
            per_layer += 1
        else:
            # still include a small on-site phase for robustness
            per_layer += 1
        self.n_params = self.layers * per_layer

    def _apply_hf(self) -> None:
        # Fill lowest n_electrons spin orbitals
        for w in range(min(self.n_electrons, self.n_qubits)):
            qml.PauliX(wires=w)

    @staticmethod
    def _spatial_pairs_pass(n_spatial: int, parity: int) -> list[tuple[int, int]]:
        # parity=0 -> even pass: (0,1),(2,3),...; parity=1 -> odd pass: (1,2),(3,4),...
        pairs: list[tuple[int, int]] = []
        start = 0 if parity == 0 else 1
        p = start
        while p + 1 < n_spatial:
            pairs.append((p, p + 1))
            p += 2
        return pairs

    def _spatial_to_spin_wires(self, p: int) -> tuple[int, int]:
        # Interleaved ordering: alpha=2p, beta=2p+1; clamp if out-of-range
        a = min(2 * p, max(0, self.n_qubits - 1))
        b = min(2 * p + 1, max(0, self.n_qubits - 1))
        return a, b

    def _bin_assignment(self) -> list[list[int]]:
        # Partition spatial orbitals into n_bins contiguous bins
        bins: list[list[int]] = [[] for _ in range(self.n_bins)]
        if self.n_spatial <= self.n_bins:
            for s in range(self.n_spatial):
                bins[s].append(s)
            return bins
        # equal-size chunks
        size = self.n_spatial // self.n_bins
        rem = self.n_spatial % self.n_bins
        idx = 0
        for b in range(self.n_bins):
            take = size + (1 if b < rem else 0)
            bins[b] = list(range(idx, idx + take))
            idx += take
        return bins

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """FSN-SA-ONB-SU2-v3 circuit.

        Args:
            params (qml.numpy.ndarray): shape (n_params,). Do not modify in-place.
        """
        self._apply_hf()
        if self.n_qubits < 2 or self.n_spatial < 2:
            return

        p_idx = 0
        bins = self._bin_assignment()

        for _ in range(self.layers):
            # 1) FSN XY passes (spin-adapted SingleExcitation on (alpha, beta) pairs)
            theta_even = params[p_idx]
            p_idx += 1
            theta_odd = params[p_idx]
            p_idx += 1

            # even pass
            for (u, v) in self._spatial_pairs_pass(self.n_spatial, parity=0):
                ua, ub = self._spatial_to_spin_wires(u)
                va, vb = self._spatial_to_spin_wires(v)
                if ua != va:
                    qml.SingleExcitation(phi=theta_even, wires=[ua, va])
                if ub != vb:
                    qml.SingleExcitation(phi=theta_even, wires=[ub, vb])
                if self.include_pair_transport and ua != va and ub != vb:
                    qml.DoubleExcitation(phi=0.0, wires=[ua, ub, va, vb])
            if self.include_pair_transport:
                # consume even-pass pair-transport angle
                phi_pair_even = params[p_idx]
                p_idx += 1
                # re-apply with the intended angle (commutes within the local 4-qubit block)
                for (u, v) in self._spatial_pairs_pass(self.n_spatial, parity=0):
                    ua, ub = self._spatial_to_spin_wires(u)
                    va, vb = self._spatial_to_spin_wires(v)
                    if ua != va and ub != vb:
                        qml.DoubleExcitation(phi=phi_pair_even, wires=[ua, ub, va, vb])

            # odd pass
            for (u, v) in self._spatial_pairs_pass(self.n_spatial, parity=1):
                ua, ub = self._spatial_to_spin_wires(u)
                va, vb = self._spatial_to_spin_wires(v)
                if ua != va:
                    qml.SingleExcitation(phi=theta_odd, wires=[ua, va])
                if ub != vb:
                    qml.SingleExcitation(phi=theta_odd, wires=[ub, vb])
                if self.include_pair_transport and ua != va and ub != vb:
                    qml.DoubleExcitation(phi=0.0, wires=[ua, ub, va, vb])
            if self.include_pair_transport:
                # consume odd-pass pair-transport angle
                phi_pair_odd = params[p_idx]
                p_idx += 1
                for (u, v) in self._spatial_pairs_pass(self.n_spatial, parity=1):
                    ua, ub = self._spatial_to_spin_wires(u)
                    va, vb = self._spatial_to_spin_wires(v)
                    if ua != va and ub != vb:
                        qml.DoubleExcitation(phi=phi_pair_odd, wires=[ua, ub, va, vb])

            # 2) Global exchange modes over a ring of spatial neighbors (spin-adapted)
            for _rg in range(self.r_global_exchange):
                xi = params[p_idx]
                p_idx += 1
                for s in range(self.n_spatial - 1):
                    ua, ub = self._spatial_to_spin_wires(s)
                    va, vb = self._spatial_to_spin_wires(s + 1)
                    if ua != va:
                        qml.SingleExcitation(phi=xi, wires=[ua, va])
                    if ub != vb:
                        qml.SingleExcitation(phi=xi, wires=[ub, vb])
                # close the ring if at least 3 sites
                if self.n_spatial > 2:
                    ua, ub = self._spatial_to_spin_wires(self.n_spatial - 1)
                    va, vb = self._spatial_to_spin_wires(0)
                    if ua != va:
                        qml.SingleExcitation(phi=xi, wires=[ua, va])
                    if ub != vb:
                        qml.SingleExcitation(phi=xi, wires=[ub, vb])

            # 3) Bin-local Jastrow ZZ phases and on-site phases
            if self.include_jastrow:
                for b in range(self.n_bins):
                    lam_b = params[p_idx]
                    p_idx += 1
                    spatial_list = bins[b]
                    L = len(spatial_list)
                    if L >= 2:
                        for t in range(L):
                            for u in range(t + 1, L):
                                p_idx_u = spatial_list[t]
                                q_idx_u = spatial_list[u]
                                pa, pb = self._spatial_to_spin_wires(p_idx_u)
                                qa, qb = self._spatial_to_spin_wires(q_idx_u)
                                # spin-symmetric ZZ phases
                                if pa != qa:
                                    qml.IsingZZ(phi=lam_b, wires=[pa, qa])
                                if pb != qb:
                                    qml.IsingZZ(phi=lam_b, wires=[pb, qb])
            # on-site phase (robust small diagonal flexibility)
            eta = params[p_idx]
            p_idx += 1
            for s in range(self.n_spatial):
                a, b = self._spatial_to_spin_wires(s)
                qml.RZ(phi=eta, wires=a)
                qml.RZ(phi=eta, wires=b)

        return

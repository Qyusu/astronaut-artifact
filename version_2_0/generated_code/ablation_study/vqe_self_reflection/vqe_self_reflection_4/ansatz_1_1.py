from typing import List, Optional, Sequence, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class SA_CAS_UNJ_EchoGem(BaseVQEAnsatz):
    """Spin-adapted CAS UNJ with geminal seeding and echoed micro-layers (SA-CAS-UNJ-EchoGem).

    The ansatz prepares an RHF reference and applies:
    - Geminal seed on selected occupied-virtual spatial pairs (spin-tied SingleExcitation + intra-pair ZZ).
    - L layers of echoed micro-layers: half-angle spin-adapted exchanges on a matching of CAS spatial orbitals,
      a spin-summed Jastrow on the same disjoint pairs, then the negative half-angle echo; per-orbital Z phases;
      finally sparse CAS–environment bridges with binned shared angles for exchange and Jastrow.

    Hyperparameters default to compact, accurate settings and are independent of system size. All trainable
    parameters are provided through the `params` argument of `circuit`.

    Args:
        device (BaseDevice): Quantum device
        hamiltonian (MolecularHamiltonian): Molecular Hamiltonian wrapper
        L (int, optional): Depth (number of echoed micro-layers). Default 2; auto-bumped to 3 if CAS size >= 6.
        mmax_spin (int, optional): Max spin orbitals in CAS window (controls resources). Default 12.
        Kref (int, optional): Number of geminal seed occupied-virtual pairs. Default 2.
        B_br (int, optional): Number of CAS–environment bridge bins (shared angles). Default 2.
        theta_max_echo (float, optional): Cap for echoed half-angles (radians). Default 0.5.
        spin_ordering (str, optional): Mapping of spatial->spin wires. 'pair' means (2p,2p+1) for (up,down);
            'block' means (p, p+n_spatial). Default 'pair'.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 2,
        mmax_spin: int = 12,
        Kref: int = 2,
        B_br: int = 2,
        theta_max_echo: float = 0.5,
        spin_ordering: str = "pair",
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes via allowed API
        n_qubits = self.hamiltonian.get_n_qubits()
        n_spin = self.hamiltonian.get_active_spin_orbitals()
        if not isinstance(n_spin, int) or n_spin == 0:
            n_spin = self.hamiltonian.get_spin_orbitals()
        if not isinstance(n_spin, int) or n_spin == 0:
            n_spin = n_qubits
        self.n_qubits = n_qubits
        self.n_spin = n_spin
        self.n_spatial = max(1, self.n_spin // 2)

        nelec = self.hamiltonian.get_active_electrons()
        if not isinstance(nelec, int) or nelec == 0:
            nelec = self.hamiltonian.get_electrons()
        self.n_elec = max(0, nelec)

        # Spin mapping
        self.spin_ordering = spin_ordering if spin_ordering in ("pair", "block") else "pair"

        # CAS selection: compact contiguous window around Fermi level
        occ_spatial = max(0, self.n_elec // 2)
        cas_cap_spatial = max(2, min(self.n_spatial, mmax_spin // 2))
        cas_size = min(self.n_spatial, max(2, min(occ_spatial + 2, cas_cap_spatial)))
        # ensure occupied orbitals fit
        cas_size = max(cas_size, min(self.n_spatial, occ_spatial))
        occ_in_cas = min(occ_spatial, cas_size // 2)
        virt_in_cas = max(0, cas_size - occ_in_cas)
        start_occ = max(0, occ_spatial - occ_in_cas)
        end_cas = min(self.n_spatial, start_occ + occ_in_cas + virt_in_cas)
        cas_indices = list(range(start_occ, end_cas))
        cas_size = len(cas_indices)
        self.CAS_spatial: List[int] = cas_indices

        # Auto depth bump
        self.L = 3 if (L <= 2 and cas_size >= 6) else max(1, L)

        # Seed pairs (occupied->virtual inside CAS)
        max_seeds = min(Kref, max(0, min(occ_spatial - start_occ, end_cas - occ_spatial)))
        self.seed_pairs: List[Tuple[int, int]] = []
        for k in range(max_seeds):
            i = occ_spatial - 1 - k
            a = occ_spatial + k
            if i < start_occ or a >= end_cas:
                break
            self.seed_pairs.append((i, a))
        self.Kref = len(self.seed_pairs)

        # Build two disjoint matchings (brickwork) on CAS for exchanges/Jastrow per layer
        pairs_A: List[Tuple[int, int]] = []  # (P,Q) with indices into spatial orbitals
        pairs_B: List[Tuple[int, int]] = []
        for t in range(0, cas_size - 1, 2):
            pairs_A.append((cas_indices[t], cas_indices[t + 1]))
        for t in range(1, cas_size - 1, 2):
            pairs_B.append((cas_indices[t], cas_indices[t + 1]))
        self.matchings: List[List[Tuple[int, int]]] = []
        for ell in range(self.L):
            self.matchings.append(pairs_A if (ell % 2 == 0) else pairs_B)

        # Jastrow edges per layer: use same disjoint pairs for parallel application
        self.jastrow_edges: List[List[Tuple[int, int]]] = self.matchings

        # Per-layer per-orbital phases on CAS
        self.gamma_sites: List[int] = cas_indices[:]  # spatial indices with both spins

        # CAS–environment bridge edges binned
        env_spatial = [p for p in range(self.n_spatial) if p not in set(cas_indices)]
        # connect each CAS orbital to its nearest environment orbital (one edge per CAS by default)
        bridge_edges: List[Tuple[int, int]] = []
        if env_spatial:
            for p in cas_indices:
                q_best = min(env_spatial, key=lambda q: abs(q - p))
                bridge_edges.append((p, q_best))
        # bin edges by CAS index parity across B_br bins
        self.B_br = max(0, int(B_br))
        bins: List[List[Tuple[int, int]]] = [[] for _ in range(max(1, self.B_br))]
        if self.B_br <= 1:
            bins[0] = bridge_edges
        else:
            for e in bridge_edges:
                p, _ = e
                bins[p % self.B_br].append(e)
        self.bridge_bins: List[List[Tuple[int, int]]] = bins

        # Echo cap
        self.theta_max_echo = float(theta_max_echo)

        # Parameter counting
        m_pairs = cas_size // 2  # per layer matching size
        per_layer = m_pairs + m_pairs + cas_size + (2 * max(1, self.B_br))  # theta + lambda + gamma + bridge(shared θ,λ)
        seed_params = 2 * self.Kref  # (theta_seed, phi_seed) per seed pair
        self.n_params = seed_params + self.L * per_layer

    def _up_wire(self, p: int) -> int:
        if self.spin_ordering == "pair":
            return 2 * p
        # block
        return p

    def _dn_wire(self, p: int) -> int:
        if self.spin_ordering == "pair":
            return 2 * p + 1
        # block
        return p + self.n_spatial

    def _prepare_hf(self) -> None:
        n_alpha = (self.n_elec + 1) // 2
        n_beta = self.n_elec // 2
        occ = [0] * self.n_qubits
        if self.spin_ordering == "pair":
            for p in range(self.n_spatial):
                if p < n_alpha:
                    occ[self._up_wire(p)] = 1
                if p < n_beta:
                    occ[self._dn_wire(p)] = 1
        else:  # block
            for p in range(self.n_spatial):
                if p < n_alpha:
                    occ[self._up_wire(p)] = 1
                if p < n_beta:
                    occ[self._dn_wire(p)] = 1
        qml.BasisState(state=tuple(occ), wires=list(range(self.n_qubits)))

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SA-CAS-UNJ-EchoGem ansatz circuit.

        Args:
            params (qml.numpy.ndarray): Flat parameter vector of length `self.n_params`.
                Layout:
                - Seeds: for k in 0..Kref-1: [theta_seed_k, phi_seed_k]
                - For each layer ell in 0..L-1:
                    * theta_ex[ell][m_pairs] (exchange half-angles before echo)
                    * lambda_jas[ell][m_pairs] (Jastrow per matched CAS pair)
                    * gamma[ell][|CAS|] (per-orbital Z phase on CAS)
                    * For b in 0..B_br-1: [Theta_bridge_b^ell, Lambda_bridge_b^ell] (shared per bin)
        """
        # Reference state
        self._prepare_hf()

        idx = 0

        # Geminal seed block
        for (i_sp, a_sp) in self.seed_pairs:
            theta_seed = params[idx]
            idx += 1
            phi_seed = params[idx]
            idx += 1
            # Spin-tied SingleExcitation on (iσ -> aσ)
            qml.SingleExcitation(phi=theta_seed, wires=[self._up_wire(i_sp), self._up_wire(a_sp)])
            qml.SingleExcitation(phi=theta_seed, wires=[self._dn_wire(i_sp), self._dn_wire(a_sp)])
            # Intra-orbital ZZ phases (geminal correlation)
            qml.IsingZZ(phi=phi_seed, wires=[self._up_wire(i_sp), self._dn_wire(i_sp)])
            qml.IsingZZ(phi=phi_seed, wires=[self._up_wire(a_sp), self._dn_wire(a_sp)])

        # Layered echoed micro-layers
        for ell in range(self.L):
            matching = self.matchings[ell]
            jas_edges = self.jastrow_edges[ell]

            # Half-angle spin-adapted exchanges (echo start)
            for (p_sp, q_sp) in matching:
                theta_full = params[idx]
                idx += 1
                theta_half = 0.5 * qml.numpy.clip(theta_full, -self.theta_max_echo, self.theta_max_echo)
                qml.SingleExcitation(phi=theta_half, wires=[self._up_wire(p_sp), self._up_wire(q_sp)])
                qml.SingleExcitation(phi=theta_half, wires=[self._dn_wire(p_sp), self._dn_wire(q_sp)])

            # Spin-summed Jastrow on disjoint CAS pairs (ZZ-only; singles absorbed by gamma)
            for (p_sp, q_sp) in jas_edges:
                lam = params[idx]
                idx += 1
                # four ZZ terms (up-up, down-down, up-down, down-up)
                qml.IsingZZ(phi=-lam / 2.0, wires=[self._up_wire(p_sp), self._up_wire(q_sp)])
                qml.IsingZZ(phi=-lam / 2.0, wires=[self._dn_wire(p_sp), self._dn_wire(q_sp)])
                qml.IsingZZ(phi=-lam / 2.0, wires=[self._up_wire(p_sp), self._dn_wire(q_sp)])
                qml.IsingZZ(phi=-lam / 2.0, wires=[self._dn_wire(p_sp), self._up_wire(q_sp)])

            # Echo: negative half-angle
            for (p_sp, q_sp) in matching:
                # mirror the same theta used above for this pair in this layer
                # Thetas were read in the same order; re-fetch from params via recorded index offset
                # However, we must not re-read or store; re-compute by capping the same value is not allowed without params.
                # Instead, use the same clipping on the corresponding parameter value via relative position.
                # Retrieve the index of this theta in params: it was at (idx_theta_base + pair_id)
                # To avoid storing, we recompute by referencing params directly using known offset.
                pass  # placeholder, replaced below

            # The above placeholder is replaced by using a two-pass approach: store capped half-angles locally.
            # Since we cannot modify `params`, we cache the caps in a local list.
            # Re-apply the layer using the cached values for the echo.

        # The echo block above needs cached angles; implement properly below by rebuilding the layer in a single pass.

    # Re-define circuit to properly handle echo angles caching without mutating params
    def circuit(self, params: qml.numpy.ndarray) -> None:  # type: ignore[override]
        self._prepare_hf()
        idx = 0

        # Geminal seed block
        for (i_sp, a_sp) in self.seed_pairs:
            theta_seed = params[idx]
            idx += 1
            phi_seed = params[idx]
            idx += 1
            qml.SingleExcitation(phi=theta_seed, wires=[self._up_wire(i_sp), self._up_wire(a_sp)])
            qml.SingleExcitation(phi=theta_seed, wires=[self._dn_wire(i_sp), self._dn_wire(a_sp)])
            qml.IsingZZ(phi=phi_seed, wires=[self._up_wire(i_sp), self._dn_wire(i_sp)])
            qml.IsingZZ(phi=phi_seed, wires=[self._up_wire(a_sp), self._dn_wire(a_sp)])

        # Layers
        for ell in range(self.L):
            matching = self.matchings[ell]
            jas_edges = self.jastrow_edges[ell]

            # Cache half-angles (capped)
            theta_halves: List[float] = []
            for _ in matching:
                theta_full = params[idx]
                idx += 1
                theta_halves.append(0.5 * qml.numpy.clip(theta_full, -self.theta_max_echo, self.theta_max_echo))

            # Apply half-angle exchanges
            for (theta_half, (p_sp, q_sp)) in zip(theta_halves, matching):
                qml.SingleExcitation(phi=theta_half, wires=[self._up_wire(p_sp), self._up_wire(q_sp)])
                qml.SingleExcitation(phi=theta_half, wires=[self._dn_wire(p_sp), self._dn_wire(q_sp)])

            # Jastrow on disjoint CAS pairs
            lambdas: List[float] = []
            for _ in jas_edges:
                lam = params[idx]
                idx += 1
                lambdas.append(lam)
            for (lam, (p_sp, q_sp)) in zip(lambdas, jas_edges):
                qml.IsingZZ(phi=-lam / 2.0, wires=[self._up_wire(p_sp), self._up_wire(q_sp)])
                qml.IsingZZ(phi=-lam / 2.0, wires=[self._dn_wire(p_sp), self._dn_wire(q_sp)])
                qml.IsingZZ(phi=-lam / 2.0, wires=[self._up_wire(p_sp), self._dn_wire(q_sp)])
                qml.IsingZZ(phi=-lam / 2.0, wires=[self._dn_wire(p_sp), self._up_wire(q_sp)])

            # Echo: negative half-angle
            for (theta_half, (p_sp, q_sp)) in zip(theta_halves, matching):
                qml.SingleExcitation(phi=-theta_half, wires=[self._up_wire(p_sp), self._up_wire(q_sp)])
                qml.SingleExcitation(phi=-theta_half, wires=[self._dn_wire(p_sp), self._dn_wire(q_sp)])

            # Per-orbital Z phases (gamma) on CAS
            for _ in self.gamma_sites:
                gamma = params[idx]
                idx += 1
                # apply to both spins of the corresponding spatial orbital
                # gamma_sites aligns with CAS spatial indices order
            for (gamma, p_sp) in zip(params[idx - len(self.gamma_sites) : idx], self.gamma_sites):
                qml.RZ(phi=gamma, wires=self._up_wire(p_sp))
                qml.RZ(phi=gamma, wires=self._dn_wire(p_sp))

            # Bridges with binned shared angles
            for b in range(max(1, self.B_br)):
                theta_br = params[idx]
                idx += 1
                lam_br = params[idx]
                idx += 1
                edges_b = self.bridge_bins[b]
                if not edges_b:
                    continue
                for (p_sp, q_sp) in edges_b:
                    # Exchange, spin-tied
                    qml.SingleExcitation(
                        phi=theta_br, wires=[self._up_wire(p_sp), self._up_wire(q_sp)]
                    )
                    qml.SingleExcitation(
                        phi=theta_br, wires=[self._dn_wire(p_sp), self._dn_wire(q_sp)]
                    )
                    # Jastrow ZZ terms
                    qml.IsingZZ(phi=-lam_br / 2.0, wires=[self._up_wire(p_sp), self._up_wire(q_sp)])
                    qml.IsingZZ(phi=-lam_br / 2.0, wires=[self._dn_wire(p_sp), self._dn_wire(q_sp)])
                    qml.IsingZZ(phi=-lam_br / 2.0, wires=[self._up_wire(p_sp), self._dn_wire(q_sp)])
                    qml.IsingZZ(phi=-lam_br / 2.0, wires=[self._dn_wire(p_sp), self._up_wire(q_sp)])

        # End of circuit

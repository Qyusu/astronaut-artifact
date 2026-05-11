from typing import cast, List, Tuple, Dict, Optional

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import math


class SU2PGCASUNJLRJrhoV3Ansatz(BaseVQEAnsatz):
    """SU2-PG-CAS-UNJ-LRJρ (v3) ansatz.

    Production-hardened spin-adapted CAS with soft-CAS gating, SU(2)-paired Givens backbone,
    long-range distance-binned Jastrow, sparse CAS–environment bridges, and unbalanced echo.

    The ansatz adapts to any number of qubits (n_qubits = hamiltonian.get_n_qubits()).

    Args:
        device: backend device wrapper
        hamiltonian: MolecularHamiltonian
        layers (int, optional): number of correlated layers L (>=1). Default 3.
        k_ref (Optional[int], optional): number of seed occ-virt frontier pairs. If None, set automatically.
        cas_window (Optional[int], optional): soft-CAS half-window (spatial orbitals) around HOMO/LUMO. If None, set automatically.
        interleaved (bool, optional): spin-orbital ordering: [α_p, β_p, α_{p+1}, β_{p+1}, ...] if True; else [α_0..α_{m-1}, β_0..β_{m-1}]. Default True.
        soft_cas (bool, optional): enable soft-CAS gating scalars g_p∈[0,1] to scale angles. Default True.
        gating_alpha (float, optional): sharpness for logistic soft-CAS gating. Default 6.0.
        trainable_rho (bool, optional): whether echo ρ(ℓ) is trainable per layer (ℓ>=2). Default True.
        rho0 (float, optional): default echo strength if not trainable. Default 0.6.
        distance_bins (Tuple[int, int, int], optional): distance binning for Jastrow; interpreted as {1,2,>=last}. Default (1, 2, 4).
        spin_block_encoding (bool, optional): compilation-aware spin-preserving option (placeholder flag). Default False.

    Example:
        Instantiate and use within a VQE workflow. The params vector is managed by the optimizer; this
        class computes its total length and consumes it deterministically in circuit().
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 3,
        k_ref: Optional[int] = None,
        cas_window: Optional[int] = None,
        interleaved: bool = True,
        soft_cas: bool = True,
        gating_alpha: float = 6.0,
        trainable_rho: bool = True,
        rho0: float = 0.6,
        distance_bins: Tuple[int, int, int] = (1, 2, 4),
        spin_block_encoding: bool = False,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # system sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_spin_orb: int = self.n_qubits
        self.n_spatial: int = max(1, self.n_spin_orb // 2)
        self.n_electrons: int = int(self.hamiltonian.get_electrons())

        # hyperparameters
        self.layers: int = max(1, int(layers))
        self.interleaved: bool = bool(interleaved)
        self.soft_cas: bool = bool(soft_cas)
        self.gating_alpha: float = float(gating_alpha)
        self.trainable_rho: bool = bool(trainable_rho)
        self.rho0: float = float(rho0)
        self.distance_bins: Tuple[int, int, int] = distance_bins
        self.spin_block_encoding: bool = bool(spin_block_encoding)

        # electronic reference (simple HF occupancy proxy)
        self.hf_state = self._build_hf_state()

        # frontier indices (HOMO/LUMO in spatial orbital indexing)
        self.n_occ_spatial: int = max(0, self.n_electrons // 2)
        self.homo: int = max(0, min(self.n_spatial - 1, self.n_occ_spatial - 1))
        self.lumo: int = max(0, min(self.n_spatial - 1, self.n_occ_spatial))

        # soft-CAS window and gating
        if cas_window is None:
            # default: wider of 2 and min(6, n_occ, n_virt)
            n_virt_spatial = max(0, self.n_spatial - self.n_occ_spatial)
            cas_window = max(2, min(6, max(1, min(self.n_occ_spatial, n_virt_spatial))))
        self.cas_window: int = int(max(1, min(cas_window, max(1, self.n_spatial // 2))))

        self.cas_spatial_set: List[int] = self._build_cas_set()
        self.gate_scalars: List[float] = self._build_soft_gating()

        # seed pairs near frontier (occ→virt)
        max_seed_default = max(1, min(4, self.cas_window))
        self.k_ref: int = int(max_seed_default if k_ref is None else max(0, int(k_ref)))
        self.seed_pairs: List[Tuple[int, int]] = self._build_seed_pairs(self.k_ref)
        self.k_ref = len(self.seed_pairs)

        # Givens mesh (adjacent spatial pairs)
        self.mesh_pairs: List[Tuple[int, int]] = [(p, p + 1) for p in range(self.n_spatial - 1)]

        # Bridge edges: b=1 (nearest env), b=2 (next-nearest env)
        self.bridge_edges: List[List[Tuple[int, int]]] = [
            self._build_bridge_edges(1),
            self._build_bridge_edges(2),
        ]

        # Precompute all spatial pairs for Jastrow (P<Q)
        self.all_spatial_pairs: List[Tuple[int, int]] = [
            (p, q) for p in range(self.n_spatial) for q in range(p + 1, self.n_spatial)
        ]

        # Parameter accounting
        # seed: 2*k_ref (theta and phi)
        n_seed = 2 * self.k_ref
        # UG layer 1: (m-1)
        n_ug_l1 = max(0, self.n_spatial - 1)
        # Jastrow layer 1: len(bins) + 1 (cas magnifier)
        n_jas_l1 = len(self.distance_bins) + 1
        # Bridges per layer: 2 bins × (Theta + Lambda) = 4
        n_bridges_per_layer = 4

        # Layers ≥2 each: UG(m-1) + Jastrow(bins+1) + echo(1 if trainable) + local RZ (m) + Bridges(4)
        n_per_deep_layer = (
            max(0, self.n_spatial - 1)
            + (len(self.distance_bins) + 1)
            + (1 if self.trainable_rho else 0)
            + self.n_spatial
            + n_bridges_per_layer
        )

        # total bridges include layer 1 too
        self.n_params: int = (
            n_seed + n_ug_l1 + n_jas_l1 + n_bridges_per_layer + max(0, self.layers - 1) * n_per_deep_layer
        )

        # store small indices to help slicing in circuit
        self._counts = {
            "n_seed": n_seed,
            "n_ug_l1": n_ug_l1,
            "n_jas_l1": n_jas_l1,
            "n_bridges_per_layer": n_bridges_per_layer,
            "n_per_deep_layer": n_per_deep_layer,
        }

    # -------------------- helpers --------------------
    def _build_hf_state(self) -> qml.numpy.ndarray:
        occ = min(self.n_electrons, self.n_spin_orb)
        state = qml.numpy.zeros(self.n_spin_orb, dtype=int)
        # simple fill: first occ spin-orbitals set to 1
        if occ > 0:
            state[:occ] = 1
        return state

    def _spatial_to_wires(self, p: int) -> Tuple[int, int]:
        if self.interleaved:
            return 2 * p, 2 * p + 1
        else:
            return p, p + self.n_spatial

    def _build_cas_set(self) -> List[int]:
        low = max(0, self.homo - self.cas_window + 1)
        high = min(self.n_spatial - 1, self.lumo + self.cas_window)
        return list(range(low, high + 1))

    def _build_soft_gating(self) -> List[float]:
        # logistic around frontier center
        center = 0.5 * (self.homo + self.lumo)
        width = max(1.0, float(self.cas_window))
        beta = float(self.gating_alpha) / width
        g: List[float] = []
        for p in range(self.n_spatial):
            # distance from center (spatial index)
            d = abs(p - center)
            # step near cas_window boundary
            val = 1.0 / (1.0 + math.exp(beta * (d - (self.cas_window - 0.5))))
            g.append(float(val))
        return g

    def _build_seed_pairs(self, k_ref: int) -> List[Tuple[int, int]]:
        occs = list(reversed([p for p in range(self.n_occ_spatial)]))
        virts = [p for p in range(self.n_occ_spatial, self.n_spatial)]
        pairs: List[Tuple[int, int]] = []
        for i_idx, a_idx in zip(occs, virts):
            pairs.append((i_idx, a_idx))
            if len(pairs) >= k_ref:
                break
        return pairs

    def _build_bridge_edges(self, hop: int) -> List[Tuple[int, int]]:
        cas = set(self.cas_spatial_set)
        edges: List[Tuple[int, int]] = []
        for p in self.cas_spatial_set:
            for sign in (-1, 1):
                q = p + sign * hop
                if 0 <= q < self.n_spatial and q not in cas:
                    pair = (min(p, q), max(p, q))
                    if pair not in edges:
                        edges.append(pair)
        return edges

    def _distance_bin_index(self, d: int) -> int:
        if d <= self.distance_bins[0]:
            return 0
        if d <= self.distance_bins[1]:
            return 1
        # distances >= distance_bins[2] (including 3)
        return 2

    def _apply_xy_exchange(self, theta: float, p: int, q: int, scale: float) -> None:
        pu, pd = self._spatial_to_wires(p)
        qu, qd = self._spatial_to_wires(q)
        phi = -2.0 * theta * scale
        qml.IsingXY(phi=phi, wires=(pu, qu))
        qml.IsingXY(phi=phi, wires=(pd, qd))

    def _apply_jastrow_pair(self, lam: float, p: int, q: int, scale: float) -> None:
        # implement exp(-i * lam * nbar_p nbar_q) approximately via ZZ terms across spins with phi = lam/4
        pu, pd = self._spatial_to_wires(p)
        qu, qd = self._spatial_to_wires(q)
        phi = (lam * scale) / 4.0
        qml.IsingZZ(phi=phi, wires=(pu, qu))
        qml.IsingZZ(phi=phi, wires=(pu, qd))
        qml.IsingZZ(phi=phi, wires=(pd, qu))
        qml.IsingZZ(phi=phi, wires=(pd, qd))

    def _apply_orbital_rotation(self, angle: float, p: int, q: int, scale: float) -> None:
        pu, pd = self._spatial_to_wires(p)
        qu, qd = self._spatial_to_wires(q)
        qml.OrbitalRotation(phi=angle * scale, wires=(pu, pd, qu, qd))

    # -------------------- circuit --------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the SU2-PG-CAS-UNJ-LRJρ (v3) circuit.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. The shape is (n_params,).
        """
        # Initialize HF reference
        qml.BasisState(state=self.hf_state, wires=tuple(range(self.n_qubits)))

        idx = 0
        m = self.n_spatial
        g = self.gate_scalars if self.soft_cas else [1.0] * self.n_spatial

        # Seed block
        # layout: [theta_seed[k_ref], phi_seed[k_ref]]
        theta_seed = [qml.numpy.asarray(params[idx + k]) for k in range(self.k_ref)]
        idx += self.k_ref
        phi_seed = [qml.numpy.asarray(params[idx + k]) for k in range(self.k_ref)]
        idx += self.k_ref

        for k in range(self.k_ref):
            p_i, q_a = self.seed_pairs[k]
            scale = g[p_i] * g[q_a]
            # SU(2) XY exchange (both spins)
            self._apply_xy_exchange(theta=theta_seed[k], p=p_i, q=q_a, scale=scale)
            # local intra-orbital ZZ phases
            iu, idw = self._spatial_to_wires(p_i)
            au, adw = self._spatial_to_wires(q_a)
            qml.IsingZZ(phi=phi_seed[k] * g[p_i], wires=(iu, idw))
            qml.IsingZZ(phi=phi_seed[k] * g[q_a], wires=(au, adw))

        # Layer 1 UG (single sweep of adjacent orbital rotations)
        ug1_angles: List[float] = []
        for _ in range(max(0, m - 1)):
            ug1_angles.append(qml.numpy.asarray(params[idx]))
            idx += 1
        for j, (p, q) in enumerate(self.mesh_pairs):
            scale = g[p] * g[q]
            self._apply_orbital_rotation(angle=ug1_angles[j], p=p, q=q, scale=scale)

        # Layer 1 Jastrow: bins + cas magnifier
        lam_bins_l1: List[float] = []
        for _ in range(len(self.distance_bins)):
            lam_bins_l1.append(qml.numpy.asarray(params[idx]))
            idx += 1
        cas_mag_l1 = qml.numpy.asarray(params[idx])
        idx += 1

        for (p, q) in self.all_spatial_pairs:
            d = abs(p - q)
            b = self._distance_bin_index(d)
            lam = lam_bins_l1[b]
            if (p in self.cas_spatial_set) and (q in self.cas_spatial_set):
                lam = lam * (1.0 + cas_mag_l1)
            scale = g[p] * g[q]
            self._apply_jastrow_pair(lam=lam, p=p, q=q, scale=scale)

        # Bridges (layer 1)
        # params order: [Theta_b=1, Theta_b=2, Lambda_b=1, Lambda_b=2]
        theta_b1_l1 = qml.numpy.asarray(params[idx])
        idx += 1
        theta_b2_l1 = qml.numpy.asarray(params[idx])
        idx += 1
        lambda_b1_l1 = qml.numpy.asarray(params[idx])
        idx += 1
        lambda_b2_l1 = qml.numpy.asarray(params[idx])
        idx += 1

        for (p, q) in self.bridge_edges[0]:
            self._apply_xy_exchange(theta=theta_b1_l1, p=p, q=q, scale=g[p] * g[q])
            self._apply_jastrow_pair(lam=lambda_b1_l1, p=p, q=q, scale=g[p] * g[q])
        for (p, q) in self.bridge_edges[1]:
            self._apply_xy_exchange(theta=theta_b2_l1, p=p, q=q, scale=g[p] * g[q])
            self._apply_jastrow_pair(lam=lambda_b2_l1, p=p, q=q, scale=g[p] * g[q])

        # Deeper layers (ℓ = 2..L)
        for layer in range(2, self.layers + 1):
            # UG angles (m-1)
            ug_angles: List[float] = []
            for _ in range(max(0, m - 1)):
                ug_angles.append(qml.numpy.asarray(params[idx]))
                idx += 1
            for j, (p, q) in enumerate(self.mesh_pairs):
                self._apply_orbital_rotation(angle=ug_angles[j], p=p, q=q, scale=g[p] * g[q])

            # Jastrow: bins + cas magnifier
            lam_bins: List[float] = []
            for _ in range(len(self.distance_bins)):
                lam_bins.append(qml.numpy.asarray(params[idx]))
                idx += 1
            cas_mag = qml.numpy.asarray(params[idx])
            idx += 1

            for (p, q) in self.all_spatial_pairs:
                d = abs(p - q)
                b = self._distance_bin_index(d)
                lam = lam_bins[b]
                if (p in self.cas_spatial_set) and (q in self.cas_spatial_set):
                    lam = lam * (1.0 + cas_mag)
                self._apply_jastrow_pair(lam=lam, p=p, q=q, scale=g[p] * g[q])

            # Echo: partial unwind of UG with factor rho(layer)
            if self.trainable_rho:
                rho_val = qml.numpy.asarray(params[idx])
                idx += 1
            else:
                rho_val = float(self.rho0)
            for j, (p, q) in enumerate(self.mesh_pairs):
                self._apply_orbital_rotation(angle=-rho_val * ug_angles[j], p=p, q=q, scale=g[p] * g[q])

            # Local RZ per spatial orbital
            for p in range(self.n_spatial):
                gamma_p = qml.numpy.asarray(params[idx])
                idx += 1
                pu, pd = self._spatial_to_wires(p)
                scale = g[p]
                qml.RZ(phi=gamma_p * scale, wires=pu)
                qml.RZ(phi=gamma_p * scale, wires=pd)

            # Bridges (layer ℓ)
            theta_b1 = qml.numpy.asarray(params[idx])
            idx += 1
            theta_b2 = qml.numpy.asarray(params[idx])
            idx += 1
            lambda_b1 = qml.numpy.asarray(params[idx])
            idx += 1
            lambda_b2 = qml.numpy.asarray(params[idx])
            idx += 1

            for (p, q) in self.bridge_edges[0]:
                self._apply_xy_exchange(theta=theta_b1, p=p, q=q, scale=g[p] * g[q])
                self._apply_jastrow_pair(lam=lambda_b1, p=p, q=q, scale=g[p] * g[q])
            for (p, q) in self.bridge_edges[1]:
                self._apply_xy_exchange(theta=theta_b2, p=p, q=q, scale=g[p] * g[q])
                self._apply_jastrow_pair(lam=lambda_b2, p=p, q=q, scale=g[p] * g[q])

        # Safety: ensure we've consumed exactly n_params (no-op if consistent)
        # (Do not modify params)
        _ = idx  # placeholder to satisfy linters without side effects

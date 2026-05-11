from typing import List, Tuple, cast

import math
import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class ONB_LRXJ_Echo_AGP_v3(BaseVQEAnsatz):
    """ONB‑Compiled SU(2)‑Scalar XY+Jastrow with DAH‑Echo, Energy‑Aware ONB, Residual Local Layer and
    Scalable Precompute (ONB‑LRXJ‑Echo‑AGP‑v3)

    The circuit implements per-layer blocks of:
      1) DAH-echoed compiled XY exciters on a capped, energy-aware ONB of occupied→virtual pairs
      2) SU(2)-scalar diagonal Jastrow sector (IsingZZ across distance bins) + on-site density phase
      3) Pair-logical swap network (FermionicSWAP across distance bins)
      4) Small residual local XY corrections on Top-K pairs

    Notes:
      - The ONB candidate generation and binning are lightweight heuristics with conservative caps,
        keeping the circuit scalable and independent of the qubit count.
      - All trainable parameters are provided externally via the `params` vector.
      - The Hartree-Fock reference state is prepared automatically from electron count.

    Args:
        device (BaseDevice): backend device wrapper (not used directly here)
        hamiltonian (MolecularHamiltonian): molecular Hamiltonian (only get_* methods are used)
        n_layers (int | None): number of repetition layers L. Default chosen based on system size.
        D_bins (int | None): number of distance bins D used for diagonal Jastrow and swap network.
        r_xy (int | None): number of XY ONB modes retained (compression rank for XY sector).
        r_zz (int | None): number of diagonal SU(2)-scalar ONB modes for ZZ sector.
        K_residual (int | None): number of residual local XY corrections (Top-K edges).
        include_rho_global (bool): include global rho parameter per layer for DAH-echo scaling.
        pair_cap_per_bin (int | None): safety cap on number of (p,q) pairs per distance bin.

    Example:
        >>> ansatz = ONB_LRXJ_Echo_AGP_v3(device, hamiltonian)
        >>> print(ansatz.n_params)
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        n_layers: int | None = None,
        D_bins: int | None = None,
        r_xy: int | None = None,
        r_zz: int | None = None,
        K_residual: int | None = None,
        include_rho_global: bool = True,
        pair_cap_per_bin: int | None = None,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes (use only allowed getters)
        n_qubits = int(self.hamiltonian.get_n_qubits())
        n_spin_orb = n_qubits
        n_spatial = max(1, n_spin_orb // 2)
        # prefer active electron count if available; otherwise total electrons
        try:
            n_elec = int(self.hamiltonian.get_active_electrons())
        except Exception:
            n_elec = int(self.hamiltonian.get_electrons())
        if n_elec <= 0:
            n_elec = int(self.hamiltonian.get_electrons())
        n_elec = max(0, min(n_elec, n_spin_orb))

        self.n_qubits = n_qubits
        self.wires = list(range(self.n_qubits))

        # Default hyperparameters based on scalable rules
        if n_layers is None:
            # shallow by default; allow modest depth for larger systems
            n_layers = 2 if n_spatial <= 8 else 3
        if D_bins is None:
            D_bins = 2 if n_spatial <= 8 else 3
        r_target = min(6, math.ceil(0.15 * n_spatial))
        if r_xy is None:
            r_xy = max(1, r_target)
        if r_zz is None:
            r_zz = max(1, min(2, r_target))
        if pair_cap_per_bin is None:
            pair_cap_per_bin = min(4 * n_spatial, 200)

        # Build occupied/virtual partition (heuristic)
        occ = list(range(n_elec))
        virt = list(range(n_elec, n_spin_orb))

        # XY ONB candidate edges: greedy by increasing wire distance with conservative cap
        G_default = min(4 * r_xy, 2 * n_spatial, 200)
        xy_candidates: List[Tuple[int, int, int]] = []  # (i, a, dist)
        for i in occ:
            for a in virt:
                d = abs(a - i)
                if d > 0:
                    xy_candidates.append((i, a, d))
        xy_candidates.sort(key=lambda t: t[2])
        xy_candidates = xy_candidates[:G_default]
        self.xy_edges: List[Tuple[int, int]] = [(i, a) for (i, a, _d) in xy_candidates]
        edge_dists = np.array([d for (_i, _a, d) in xy_candidates], dtype=float) if xy_candidates else np.array([], dtype=float)
        max_edge_dist = int(edge_dists.max()) if edge_dists.size > 0 else 1

        # Distance binning for edges and pairs
        self.D_bins = int(D_bins)

        def bin_of_distance(dist: int) -> int:
            if max_edge_dist <= 1:
                return 0
            # Uniform partitioning over [1, max_edge_dist]
            b = int((dist - 1) * self.D_bins // max(1, max_edge_dist))
            return min(max(0, b), self.D_bins - 1)

        self.xy_edge_bins: List[int] = (
            [bin_of_distance(int(d)) for d in edge_dists] if edge_dists.size > 0 else []
        )

        # XY ONB mode weights w_j(e): smooth distance modes (cosine basis), normalized per mode
        self.r_xy = int(r_xy)
        if len(self.xy_edges) > 0:
            dvec = edge_dists  # shape (E,)
            w_xy = []
            denom = max_edge_dist + 1
            for j in range(self.r_xy):
                mode = np.cos((j + 1) * np.pi * dvec / denom)
                # normalize to max abs = 1 (avoid scale blowup)
                m = float(np.max(np.abs(mode)))
                if m > 0:
                    mode = mode / m
                w_xy.append(mode)
            self.w_xy = np.stack(w_xy, axis=0)  # (r_xy, E)
        else:
            self.w_xy = np.zeros((self.r_xy, 0), dtype=float)

        # Residual Top-K edges: take the closest ones
        if K_residual is None:
            K_residual = min(max(2, self.r_xy), max(0, len(self.xy_edges) // 4), 12)
        K_residual = min(K_residual, len(self.xy_edges))
        self.K_residual = int(K_residual)
        self.residual_edges: List[Tuple[int, int]] = self.xy_edges[: self.K_residual]

        # Diagonal Jastrow pairs by bin with cap per bin
        self.pair_cap_per_bin = int(pair_cap_per_bin)
        self.diag_pairs_by_bin: List[List[Tuple[int, int]]] = [[] for _ in range(self.D_bins)]
        # build all pairs (p<q) with distances and sample evenly up to cap per bin
        all_pairs_by_bin: List[List[Tuple[int, int]]] = [[] for _ in range(self.D_bins)]
        max_dist_pairs = max(1, n_spin_orb - 1)
        for p in range(n_spin_orb):
            for q in range(p + 1, n_spin_orb):
                d = q - p
                b = bin_of_distance(min(d, max_edge_dist if edge_dists.size > 0 else max_dist_pairs))
                all_pairs_by_bin[b].append((p, q))
        for b in range(self.D_bins):
            sel = all_pairs_by_bin[b]
            if len(sel) > self.pair_cap_per_bin:
                # deterministic thinning: stride sampling
                stride = max(1, len(sel) // self.pair_cap_per_bin)
                sel = sel[::stride][: self.pair_cap_per_bin]
            self.diag_pairs_by_bin[b] = sel

        # Diagonal ONB weights z_j(p,q) over the selected diagonal pairs (flattened list)
        self.r_zz = int(r_zz)
        self.diag_pairs_all: List[Tuple[int, int]] = [
            pq for b in range(self.D_bins) for pq in self.diag_pairs_by_bin[b]
        ]
        if len(self.diag_pairs_all) > 0:
            dists_diag = np.array([abs(q - p) for (p, q) in self.diag_pairs_all], dtype=float)
            max_dd = int(dists_diag.max()) if dists_diag.size > 0 else 1
            denom_d = max_dd + 1
            z_modes = []
            for j in range(self.r_zz):
                mode = np.cos((j + 1) * np.pi * dists_diag / denom_d)
                m = float(np.max(np.abs(mode)))
                if m > 0:
                    mode = mode / m
                z_modes.append(mode)
            self.z_zz = np.stack(z_modes, axis=0) if z_modes else np.zeros((0, 0))
        else:
            self.z_zz = np.zeros((self.r_zz, 0), dtype=float)

        # Pair-logical swap network pairs (disjoint per bin using brickwork to avoid collisions)
        self.swap_pairs_by_bin: List[List[Tuple[int, int]]] = [[] for _ in range(self.D_bins)]
        for b in range(self.D_bins):
            # representative distance for bin b
            # map bin to distance in [1, max_edge_dist] (approximate midpoint)
            if self.D_bins > 0:
                d_mid = int(round((b + 0.5) * max(1, max_edge_dist) / self.D_bins))
                d_mid = max(1, d_mid)
            else:
                d_mid = 1
            pairs: List[Tuple[int, int]] = []
            # brickwork: start offsets 0 and 1 to collect disjoint pairs
            for offset in [0, 1]:
                p = offset
                while p + d_mid < n_spin_orb:
                    pairs.append((p, p + d_mid))
                    p += 2
            # cap
            if len(pairs) > self.pair_cap_per_bin:
                stride = max(1, len(pairs) // self.pair_cap_per_bin)
                pairs = pairs[::stride][: self.pair_cap_per_bin]
            self.swap_pairs_by_bin[b] = pairs

        # Parameter bookkeeping
        self.n_layers = int(n_layers)
        self.include_rho_global = bool(include_rho_global)
        # per-layer parameter counts
        per_layer = 0
        per_layer += self.r_xy  # phi_j for XY ONB
        per_layer += self.D_bins  # delta_bin for XY
        if self.include_rho_global:
            per_layer += 1  # rho_global
        per_layer += self.D_bins  # lambda_d for Jastrow ZZ
        per_layer += 1  # eta (on-site density phase)
        per_layer += self.r_zz  # chi_j for diagonal ONB
        per_layer += self.D_bins  # kappa_d for FermionicSWAP network
        per_layer += self.K_residual  # epsilon_e for residual XY
        self.n_params = self.n_layers * per_layer

        # Hartree-Fock reference state (fill lowest spin-orbitals)
        hf = np.zeros((self.n_qubits,), dtype=int)
        if n_elec > 0:
            hf[:n_elec] = 1
        self.hf_state = hf

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ONB-LRXJ-Echo-AGP-v3 ansatz.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of shape (n_params,).
                The order per layer is:
                    [ phi_xy[r_xy], delta_bins[D], (rho_global?), lambda_bins[D], eta,
                      chi_zz[r_zz], kappa_bins[D], epsilon_residual[K] ]
        """
        # Prepare HF reference
        qml.BasisState(state=self.hf_state, wires=self.wires)

        # Early exit if no parameters/layers
        if self.n_layers <= 0:
            return

        # Helper to extract parameter slices per layer
        idx = 0
        E = len(self.xy_edges)
        # Pre-cast to numpy for lightweight transforms (params remains unmodified)
        for _layer in range(self.n_layers):
            # XY ONB parameters
            phi_xy = params[idx : idx + self.r_xy]
            idx += self.r_xy
            delta_bins = params[idx : idx + self.D_bins]
            idx += self.D_bins
            rho_global = 0.0
            if self.include_rho_global:
                rho_global = params[idx]
                idx += 1
            # Diagonal Jastrow
            lambda_bins = params[idx : idx + self.D_bins]
            idx += self.D_bins
            eta = params[idx]
            idx += 1
            chi_zz = params[idx : idx + self.r_zz]
            idx += self.r_zz
            # Swap network
            kappa_bins = params[idx : idx + self.D_bins]
            idx += self.D_bins
            # Residual
            eps_res = params[idx : idx + self.K_residual]
            idx += self.K_residual

            # 1) DAH-echoed compiled XY on ONB edges
            if E > 0:
                # theta_eff(e) = sum_j phi_j * w_j(e) + delta_{bin(e)}
                # vectorized: t_eff[e] = w_xy^T @ phi_xy + delta_bin[bin[e]]
                t_eff = None
                if self.r_xy > 0:
                    # (E,) = (r_xy,E)^T @ (r_xy,)
                    t_eff = qml.numpy.tensordot(qml.numpy.array(self.w_xy.T), phi_xy, axes=1)
                else:
                    t_eff = qml.numpy.zeros((E,))
                # add bin offsets
                if self.D_bins > 0 and len(self.xy_edge_bins) == E:
                    db = qml.numpy.array([delta_bins[b] for b in self.xy_edge_bins])
                    t_eff = t_eff + db
                # Apply echo phases and XY
                for e_idx, (i, a) in enumerate(self.xy_edges):
                    theta = t_eff[e_idx]
                    zeta = rho_global * theta
                    qml.RZ(phi=zeta / 2.0, wires=i)
                    qml.RZ(phi=zeta / 2.0, wires=a)
                    qml.IsingXY(phi=4.0 * theta, wires=[i, a])
                    qml.RZ(phi=zeta / 2.0, wires=i)
                    qml.RZ(phi=zeta / 2.0, wires=a)

            # 2) SU(2)-scalar diagonal sector: Jastrow by bins + on-site density + diagonal ONB
            # Jastrow ZZ with lambda per bin: exp(i * lambda_d * (n_p-1)(n_q-1))
            # Map to IsingZZ with phi = -lambda_d/2 on each (p,q)
            for b in range(self.D_bins):
                lam_b = lambda_bins[b]
                phi_b = -0.5 * lam_b
                for (p, q) in self.diag_pairs_by_bin[b]:
                    qml.IsingZZ(phi=phi_b, wires=[p, q])
            # On-site density phase: exp(i * eta * (1 - n_p)) -> RZ(-eta)
            for p in self.wires:
                qml.RZ(phi=-eta, wires=p)
            # Diagonal ONB modes: exp(i * chi_j * sum z_j(p,q) Z_p Z_q)
            if self.r_zz > 0 and len(self.diag_pairs_all) > 0:
                for j in range(self.r_zz):
                    chi = chi_zz[j]
                    # apply over all selected diag pairs with mode weights
                    z_mode = self.z_zz[j] if self.z_zz.size > 0 else []
                    for k, (p, q) in enumerate(self.diag_pairs_all):
                        w = float(z_mode[k]) if len(z_mode) > 0 else 0.0
                        qml.IsingZZ(phi=-2.0 * chi * w, wires=[p, q])

            # 3) Pair-logical swap network (FermionicSWAP by bins)
            for b in range(self.D_bins):
                kap = kappa_bins[b]
                for (p, q) in self.swap_pairs_by_bin[b]:
                    qml.FermionicSWAP(phi=kap, wires=[p, q])

            # 4) Residual local XY corrections on Top-K edges
            for k in range(self.K_residual):
                eps = eps_res[k]
                (i, a) = self.residual_edges[k]
                qml.IsingXY(phi=4.0 * eps, wires=[i, a])
        return None

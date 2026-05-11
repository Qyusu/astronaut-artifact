from typing import Dict, List, Optional, Tuple, cast

import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.

from pennylane import numpy as qnp
import math


class S2CASUGSigmaPiTiedScaleLRBoosterABrhoV3(BaseVQEAnsatz):
    """S2-CAS-UG-σσπ-TiedScale+LR-Booster (ABρ) — v3 (auto-calibrated σ/π, normalized LR, compiled Heisenberg + safe booster)

    This implementation follows the provided design while remaining device/qubit-count agnostic.
    It builds:
      - HF reference state
      - Seed spin-adapted exchange + intra-orbital ZZ priming
      - UG block via spin-adapted orbital rotations
      - Heisenberg atomic blocks organized by (group g in {σσ, ππ, σπ}, distance bins d) with tied base scalars,
        low-rank edge modes (u_r over edges, v_r over layers), and sparse per-edge offsets δ on a small support S
      - Layered echo structure with ZZ density couplings ("mag" and distance-binned)
      - Safe booster for long-range bins with caps
      - Optional weak bridging edges between σ/π sets

    Notes:
      - Default σ/π classification is heuristic (even/odd spatial index). Users can supply their own mapping by
        overriding `sigma_pi_mode` to "manual" and setting `custom_sigma_set`.
      - All schedules are smooth and layer-normalized. Atomic Heisenberg blocks are compiled as tightly packed
        IsingXX/YY/ZZ triples with identical angles.

    Args:
        device: Backend device wrapper
        hamiltonian: MolecularHamiltonian (only get_* methods are used)
        L (int, optional): number of main layers. Defaults to 3.
        R (int, optional): low-rank modes for edge-layer factorization. Defaults to 1 (auto 2 if m>=10).
        distance_bins (Optional[List[Tuple[int, Optional[int]]]], optional): distance bins over |P-Q|.
            Defaults to [(1,1),(2,3),(4,None)].
        sigma_pi_mode (str, optional): 'auto' (even/odd split) or 'manual'. Defaults to 'auto'.
        custom_sigma_set (Optional[List[int]], optional): spatial-orbital indices tagged as σ when mode='manual'. Defaults to None.
        K_ref (Optional[int], optional): number of seed excitations. Defaults to 1 if possible else 0.
        k_sparse_ratio (float, optional): fraction of edges for δ-support S (per layer). Defaults to 0.02.
        enable_bridges (bool, optional): enable weak σ–π bridge edges E_b (b=1,2). Defaults to True.
        bridge_ratio (float, optional): per-bridge subset fraction of cross-set edges. Defaults to 0.01.
        rho_main (int, optional): echo sign for main layers (+1 or -1). Defaults to +1.
        rho_boost (int, optional): echo sign for booster (+1 or -1). Defaults to +1.
        cap_kappa (float, optional): safe cap for booster κ. Defaults to 0.15.
        cap_lambda_boost (float, optional): safe cap for booster λ_boost. Defaults to 0.10.
        bch_safety (float, optional): enforce κ^2 * |λ_boost| <= bch_safety. Defaults to 1e-2.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        L: int = 3,
        R: int = 1,
        distance_bins: Optional[List[Tuple[int, Optional[int]]]] = None,
        sigma_pi_mode: str = "auto",
        custom_sigma_set: Optional[List[int]] = None,
        K_ref: Optional[int] = None,
        k_sparse_ratio: float = 0.02,
        enable_bridges: bool = True,
        bridge_ratio: float = 0.01,
        rho_main: int = +1,
        rho_boost: int = +1,
        cap_kappa: float = 0.15,
        cap_lambda_boost: float = 0.10,
        bch_safety: float = 1e-2,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)

        # System sizes
        self.n_qubits: int = self.hamiltonian.get_n_qubits()
        self.n_elec: int = self.hamiltonian.get_electrons()
        self.n_so: int = self.n_qubits  # spin orbitals
        self.n_spatial: int = max(1, self.n_so // 2)
        self.n_occ_spatial: int = min(self.n_spatial, max(0, self.n_elec // 2))

        # Layers / modes
        self.L: int = max(1, int(L))
        # Auto-bump R for larger active spaces
        self.R: int = int(R)
        if self.n_spatial >= 10 and self.R < 2:
            self.R = 2

        # Distance bins
        if distance_bins is None:
            # [(low, high), high=None means >= low]
            self.distance_bins: List[Tuple[int, Optional[int]]] = [(1, 1), (2, 3), (4, None)]
        else:
            self.distance_bins = distance_bins
        self.n_bins: int = len(self.distance_bins)

        # σ/π labeling over spatial orbitals
        self.sigma_pi_mode: str = sigma_pi_mode
        if sigma_pi_mode not in ("auto", "manual"):
            self.sigma_pi_mode = "auto"
        if self.sigma_pi_mode == "manual" and custom_sigma_set is not None:
            sigma_set = set(int(i) for i in custom_sigma_set if 0 <= int(i) < self.n_spatial)
        else:
            # Heuristic: even-index spatial orbitals as σ, odd as π
            sigma_set = {i for i in range(self.n_spatial) if i % 2 == 0}
        self.sigma_set = sigma_set
        self.pi_set = set(range(self.n_spatial)) - self.sigma_set

        # Seed count
        if K_ref is None:
            self.K_ref: int = 1 if (self.n_occ_spatial >= 1 and self.n_occ_spatial < self.n_spatial) else 0
        else:
            self.K_ref = max(0, int(K_ref))

        # δ-support size per layer
        self.k_sparse_ratio = float(k_sparse_ratio)
        self.enable_bridges = bool(enable_bridges)
        self.bridge_ratio = float(bridge_ratio)

        # Echo/booster signs and caps
        self.rho_main = int(qnp.sign(rho_main)) if rho_main != 0 else 1
        self.rho_boost = int(qnp.sign(rho_boost)) if rho_boost != 0 else 1
        self.cap_kappa = float(cap_kappa)
        self.cap_lambda_boost = float(cap_lambda_boost)
        self.bch_safety = float(bch_safety)

        # Build spatial-pair catalog and group/bin partitions
        self.edges_all: List[Tuple[int, int]] = []  # (p,q) with p<q over spatial orbitals
        for p in range(self.n_spatial):
            for q in range(p + 1, self.n_spatial):
                self.edges_all.append((p, q))
        self.n_edges: int = len(self.edges_all)
        self.edge_index: Dict[Tuple[int, int], int] = {e: i for i, e in enumerate(self.edges_all)}

        # Bins by distance
        self.edges_by_bin: List[List[Tuple[int, int]]] = [[] for _ in range(self.n_bins)]
        for (p, q) in self.edges_all:
            d = abs(p - q)
            b_idx = self._bin_index(d)
            if b_idx is not None:
                self.edges_by_bin[b_idx].append((p, q))

        # Grouping into {ss, pp, sp}
        self.groups = ["ss", "pp", "sp"]
        self.edges_by_group_bin: Dict[str, List[List[Tuple[int, int]]]] = {
            g: [[] for _ in range(self.n_bins)] for g in self.groups
        }
        for b_idx in range(self.n_bins):
            for (p, q) in self.edges_by_bin[b_idx]:
                if (p in self.sigma_set) and (q in self.sigma_set):
                    g = "ss"
                elif (p in self.pi_set) and (q in self.pi_set):
                    g = "pp"
                else:
                    g = "sp"
                self.edges_by_group_bin[g][b_idx].append((p, q))

        # δ-support S: pick edges starting from short-range
        k_support = max(1, int(qnp.ceil(self.k_sparse_ratio * self.n_edges))) if self.n_edges > 0 else 0
        self.delta_support: List[Tuple[int, int]] = []
        if k_support > 0:
            ordered_edges: List[Tuple[int, int]] = []
            for b_idx in range(self.n_bins):
                # sort by distance ascending inside bin for determinism
                bin_edges = sorted(self.edges_by_bin[b_idx], key=lambda e: abs(e[0] - e[1]))
                ordered_edges.extend(bin_edges)
            self.delta_support = ordered_edges[:k_support]
        self.delta_support_index: Dict[Tuple[int, int], int] = {
            e: i for i, e in enumerate(self.delta_support)
        }
        self.k_support = len(self.delta_support)

        # Bridge edges E_b between σ and π sets (two disjoint subsets)
        self.bridge_edges_b: List[List[Tuple[int, int]]] = [[], []]
        if self.enable_bridges and self.n_edges > 0:
            cross_edges = [(p, q) for (p, q) in self.edges_all if (p in self.sigma_set) ^ (q in self.sigma_set)]
            cross_edges = sorted(cross_edges, key=lambda e: abs(e[0] - e[1]))
            k_bridge = max(1, int(qnp.ceil(self.bridge_ratio * len(cross_edges)))) if len(cross_edges) > 0 else 0
            self.bridge_edges_b[0] = cross_edges[:k_bridge]
            self.bridge_edges_b[1] = cross_edges[k_bridge : 2 * k_bridge]
        else:
            self.bridge_edges_b = [[], []]

        # Seed pairs (i_k, a_k)
        self.seed_pairs: List[Tuple[int, int]] = []
        if self.K_ref > 0 and self.n_occ_spatial >= 1 and self.n_occ_spatial < self.n_spatial:
            # main HOMO->LUMO-like pair
            self.seed_pairs.append((self.n_occ_spatial - 1, self.n_occ_spatial))
            # additional deterministic neighbors if requested
            k_extra = self.K_ref - 1
            left = self.n_occ_spatial - 2
            right = self.n_occ_spatial + 1
            while k_extra > 0 and (left >= 0 or right < self.n_spatial):
                if left >= 0:
                    self.seed_pairs.append((left, self.n_occ_spatial))
                    k_extra -= 1
                    left -= 1
                    if k_extra == 0:
                        break
                if right < self.n_spatial:
                    self.seed_pairs.append((self.n_occ_spatial - 1, right))
                    k_extra -= 1
                    right += 1
        self.K_ref = len(self.seed_pairs)

        # Parameter layout and total count
        # 1) Seeds: 2 params per seed (theta_seed_k, phi_seed_k)
        n_seed_params = 2 * self.K_ref
        # 2) UG strength (single scalar)
        n_ug_params = 1
        # 3) Base tied angles per (g,d)
        self.n_g = len(self.groups)
        n_base_params = self.n_g * self.n_bins
        # 4) Low-rank u (over edges) and v (over layers)
        n_u_params = self.R * self.n_edges
        n_v_params = self.R * self.L
        # 5) Sparse δ on S per layer
        n_delta_params = self.L * self.k_support
        # 6) Jastrow λ_mag and λ_dist per distance bin
        n_lambda_mag = self.n_bins
        n_lambda_dist = self.n_bins
        # 7) Booster κ_d and λ_boost_d for bins d>=2 (exclude nearest bin index 0)
        n_kappa = max(0, self.n_bins - 1)
        n_lambda_boost = max(0, self.n_bins - 1)
        # 8) Bridges b=1,2: Θ_b and Λ_b
        n_theta_bridge = 2
        n_lambda_bridge = 2

        # Slices bookkeeping
        idx = 0
        self.slice_seed = (idx, idx + n_seed_params); idx += n_seed_params
        self.slice_ug = (idx, idx + n_ug_params); idx += n_ug_params
        self.slice_base = (idx, idx + n_base_params); idx += n_base_params
        self.slice_u = (idx, idx + n_u_params); idx += n_u_params
        self.slice_v = (idx, idx + n_v_params); idx += n_v_params
        self.slice_delta = (idx, idx + n_delta_params); idx += n_delta_params
        self.slice_lambda_mag = (idx, idx + n_lambda_mag); idx += n_lambda_mag
        self.slice_lambda_dist = (idx, idx + n_lambda_dist); idx += n_lambda_dist
        self.slice_kappa = (idx, idx + n_kappa); idx += n_kappa
        self.slice_lambda_boost = (idx, idx + n_lambda_boost); idx += n_lambda_boost
        self.slice_theta_bridge = (idx, idx + n_theta_bridge); idx += n_theta_bridge
        self.slice_lambda_bridge = (idx, idx + n_lambda_bridge); idx += n_lambda_bridge

        self.n_params: int = idx

    # ---------------------- helpers ----------------------
    def _bin_index(self, dist: int) -> Optional[int]:
        for i, (low, high) in enumerate(self.distance_bins):
            if high is None:
                if dist >= low:
                    return i
            else:
                if low <= dist <= high:
                    return i
        return None

    @staticmethod
    def _schedule_theta(layer: int) -> float:
        # Smooth decay to stabilize deep stacks
        return 1.0 / math.sqrt(float(layer))

    @staticmethod
    def _schedule_lambda_mag(layer: int) -> float:
        # Alternating sign echo-friendly
        return 1.0 if (layer % 2 == 1) else -1.0

    @staticmethod
    def _schedule_lambda_dist(layer: int) -> float:
        return -1.0 if (layer % 2 == 1) else 1.0

    @staticmethod
    def _schedule_bridge_theta(layer: int) -> float:
        return 1.0 / math.sqrt(float(layer))

    @staticmethod
    def _schedule_bridge_lambda(layer: int) -> float:
        return 0.5 / math.sqrt(float(layer))

    @staticmethod
    def _hf_bitstring(n_qubits: int, n_elec: int) -> qnp.ndarray:
        occ = qnp.zeros((n_qubits,), dtype=int)
        k = int(qml.math.clip(n_elec, 0, n_qubits))
        if k > 0:
            occ = qnp.array([1 if i < k else 0 for i in range(n_qubits)], dtype=int)
        return occ

    def _qubit_up(self, p: int) -> int:
        return 2 * p

    def _qubit_dn(self, p: int) -> int:
        return 2 * p + 1

    @staticmethod
    def _apply_heisenberg_block(phi: float, wires_pair: Tuple[int, int]) -> None:
        # Atomic XX-YY-ZZ triple on a given pair
        qml.IsingXX(phi=phi, wires=wires_pair)
        qml.IsingYY(phi=phi, wires=wires_pair)
        qml.IsingZZ(phi=phi, wires=wires_pair)

    def _apply_HPQ(self, theta: float, p: int, q: int) -> None:
        # Implements exp(-i (theta/4) * (XX+YY+ZZ)_up * exp(-i (theta/4) * (XX+YY+ZZ)_down)
        # Each Ising gate is exp(-i phi/2 * PauliPauli), so set phi = theta/2
        phi = 0.5 * theta
        up = (self._qubit_up(p), self._qubit_up(q))
        dn = (self._qubit_dn(p), self._qubit_dn(q))
        self._apply_heisenberg_block(phi=phi, wires_pair=up)
        self._apply_heisenberg_block(phi=phi, wires_pair=dn)

    def _apply_echo_HPQ(self, theta: float, rho: int, p: int, q: int) -> None:
        # exp(+i (rho*theta/4) H) -> use phi = -rho*theta/2
        phi = -0.5 * rho * theta
        up = (self._qubit_up(p), self._qubit_up(q))
        dn = (self._qubit_dn(p), self._qubit_dn(q))
        self._apply_heisenberg_block(phi=phi, wires_pair=up)
        self._apply_heisenberg_block(phi=phi, wires_pair=dn)

    def _apply_density_pair(self, lam: float, p: int, q: int) -> None:
        # Approximate exp(-i lam n_p n_q) by ZZ couplings on spins (up,down). Single-qubit Z phases omitted.
        if p == q:
            return
        up = (self._qubit_up(p), self._qubit_up(q))
        dn = (self._qubit_dn(p), self._qubit_dn(q))
        qml.IsingZZ(phi=lam, wires=up)
        qml.IsingZZ(phi=lam, wires=dn)

    # ---------------------- circuit ----------------------
    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector of shape (n_params,).
                The 'params' array is updated externally by the optimizer. Do not reassign it here.
        """
        # 0) Reference state (HF)
        hf = self._hf_bitstring(n_qubits=self.n_qubits, n_elec=self.n_elec)
        qml.BasisState(state=hf, wires=range(self.n_qubits))

        # Unpack parameter segments (do not modify params)
        s0, s1 = self.slice_seed
        seed_params = params[s0:s1]
        u0, u1 = self.slice_ug
        ug_param = params[u0:u1][0] if (u1 - u0) > 0 else 0.0
        b0, b1 = self.slice_base
        base_params = params[b0:b1]
        uu0, uu1 = self.slice_u
        u_params = params[uu0:uu1]
        vv0, vv1 = self.slice_v
        v_params = params[vv0:vv1]
        dd0, dd1 = self.slice_delta
        delta_params = params[dd0:dd1]
        lm0, lm1 = self.slice_lambda_mag
        lambda_mag = params[lm0:lm1]
        ld0, ld1 = self.slice_lambda_dist
        lambda_dist = params[ld0:ld1]
        k0, k1 = self.slice_kappa
        kappa_params = params[k0:k1]
        lb0, lb1 = self.slice_lambda_boost
        lambda_boost_params = params[lb0:lb1]
        tb0, tb1 = self.slice_theta_bridge
        theta_bridge = params[tb0:tb1]
        lb2_0, lb2_1 = self.slice_lambda_bridge
        lambda_bridge = params[lb2_0:lb2_1]

        # Helpful views
        # base[g, d]
        base = qnp.reshape(base_params, (self.n_g, self.n_bins)) if base_params.size > 0 else qnp.zeros((self.n_g, self.n_bins))
        # u[r, edge]
        u_mat = qnp.reshape(u_params, (self.R, self.n_edges)) if u_params.size > 0 else qnp.zeros((self.R, self.n_edges))
        # v[r, ell]
        v_mat = qnp.reshape(v_params, (self.R, self.L)) if v_params.size > 0 else qnp.zeros((self.R, self.L))
        # delta[ell, j]
        delta_mat = (
            qnp.reshape(delta_params, (self.L, self.k_support)) if delta_params.size > 0 else qnp.zeros((self.L, self.k_support))
        )

        # 1) Seed priming: for each (i_k, a_k), apply spin-adapted single-excitation on ↑ and ↓, and intra-orbital ZZ
        for k in range(self.K_ref):
            th = seed_params[2 * k] if seed_params.size >= 2 * (k + 1) else 0.0
            ph = seed_params[2 * k + 1] if seed_params.size >= 2 * (k + 1) else 0.0
            i, a = self.seed_pairs[k]
            # ↑ branch
            i_up = self._qubit_up(i)
            a_up = self._qubit_up(a)
            if i_up != a_up:
                if i_up < a_up:
                    wires_up = list(range(i_up, a_up + 1))
                else:
                    wires_up = list(range(a_up, i_up + 1))
                qml.FermionicSingleExcitation(weight=th, wires=wires_up)
            # ↓ branch
            i_dn = self._qubit_dn(i)
            a_dn = self._qubit_dn(a)
            if i_dn != a_dn:
                if i_dn < a_dn:
                    wires_dn = list(range(i_dn, a_dn + 1))
                else:
                    wires_dn = list(range(a_dn, i_dn + 1))
                qml.FermionicSingleExcitation(weight=th, wires=wires_dn)
            # Intra-orbital ZZ on (i) and (a)
            qml.IsingZZ(phi=ph, wires=(self._qubit_up(i), self._qubit_dn(i)))
            qml.IsingZZ(phi=ph, wires=(self._qubit_up(a), self._qubit_dn(a)))

        # 2) UG block: spin-adapted nearest-neighbor orbital rotations
        if self.n_spatial >= 2:
            scale = 1.0 / math.sqrt(float(max(1, self.n_spatial - 1)))
            for p in range(self.n_spatial - 1):
                wires = [self._qubit_up(p), self._qubit_dn(p), self._qubit_up(p + 1), self._qubit_dn(p + 1)]
                qml.OrbitalRotation(phi=ug_param * scale, wires=wires)

        # 3) Pre-layer density (mag) terms across CAS (use distance buckets)
        for b_idx in range(self.n_bins):
            lam = lambda_mag[b_idx] if lambda_mag.size > b_idx else 0.0
            if lam != 0.0:
                for (p, q) in self.edges_by_bin[b_idx]:
                    self._apply_density_pair(lam=lam, p=p, q=q)

        # 4) Main layered structure
        for ell in range(1, self.L + 1):
            s_th = self._schedule_theta(ell)
            s_lm = self._schedule_lambda_mag(ell)
            s_ld = self._schedule_lambda_dist(ell)

            # Heisenberg blocks per (g,d)
            for g_idx, g in enumerate(self.groups):
                for b_idx in range(self.n_bins):
                    theta_base = base[g_idx, b_idx] if base.size > 0 else 0.0
                    edge_list = self.edges_by_group_bin[g][b_idx]
                    for (p, q) in edge_list:
                        e_idx = self.edge_index[(p, q)]
                        # Low-rank sum over r
                        lr_sum = 0.0
                        for r in range(self.R):
                            u_r_e = u_mat[r, e_idx] if u_mat.size > 0 else 0.0
                            v_r_l = v_mat[r, ell - 1] if v_mat.size > 0 else 0.0
                            lr_sum = lr_sum + u_r_e * v_r_l
                        # Sparse offset δ if in support
                        if (p, q) in self.delta_support_index:
                            j = self.delta_support_index[(p, q)]
                            delta = delta_mat[ell - 1, j] if delta_mat.size > 0 else 0.0
                        else:
                            delta = 0.0
                        Theta = theta_base * s_th + lr_sum + delta
                        if Theta != 0.0:
                            self._apply_HPQ(theta=Theta, p=p, q=q)

            # Jastrow-like ZZ terms (mag, by pair) and distance-binned sums
            for b_idx in range(self.n_bins):
                # per-pair mag
                lam_mag = s_lm * (lambda_mag[b_idx] if lambda_mag.size > b_idx else 0.0)
                if lam_mag != 0.0:
                    for (p, q) in self.edges_by_bin[b_idx]:
                        self._apply_density_pair(lam=lam_mag, p=p, q=q)
                # distance-binned additional
                lam_dist = s_ld * (lambda_dist[b_idx] if lambda_dist.size > b_idx else 0.0)
                if lam_dist != 0.0:
                    for (p, q) in self.edges_by_bin[b_idx]:
                        self._apply_density_pair(lam=lam_dist, p=p, q=q)

            # Echo pass
            for g_idx, g in enumerate(self.groups):
                for b_idx in range(self.n_bins):
                    theta_base = base[g_idx, b_idx] if base.size > 0 else 0.0
                    edge_list = self.edges_by_group_bin[g][b_idx]
                    for (p, q) in edge_list:
                        e_idx = self.edge_index[(p, q)]
                        lr_sum = 0.0
                        for r in range(self.R):
                            u_r_e = u_mat[r, e_idx] if u_mat.size > 0 else 0.0
                            v_r_l = v_mat[r, ell - 1] if v_mat.size > 0 else 0.0
                            lr_sum = lr_sum + u_r_e * v_r_l
                        if (p, q) in self.delta_support_index:
                            j = self.delta_support_index[(p, q)]
                            delta = delta_mat[ell - 1, j] if delta_mat.size > 0 else 0.0
                        else:
                            delta = 0.0
                        Theta = theta_base * s_th + lr_sum + delta
                        if Theta != 0.0:
                            self._apply_echo_HPQ(theta=Theta, rho=self.rho_main, p=p, q=q)

            # Optional bridging at the end of each layer
            if self.enable_bridges:
                s_bt = self._schedule_bridge_theta(ell)
                s_bl = self._schedule_bridge_lambda(ell)
                for b in range(2):
                    thb = theta_bridge[b] if theta_bridge.size > b else 0.0
                    lbv = lambda_bridge[b] if lambda_bridge.size > b else 0.0
                    if thb != 0.0:
                        for (p, q) in self.bridge_edges_b[b]:
                            self._apply_HPQ(theta=s_bt * thb, p=p, q=q)
                    if lbv != 0.0:
                        for (p, q) in self.bridge_edges_b[b]:
                            self._apply_density_pair(lam=s_bl * lbv, p=p, q=q)

        # 5) Booster for d >= 2 bins
        for rel_idx in range(max(0, self.n_bins - 1)):
            b_idx = rel_idx + 1  # skip nearest bin (index 0)
            kappa_raw = kappa_params[rel_idx] if kappa_params.size > rel_idx else 0.0
            lamb_raw = lambda_boost_params[rel_idx] if lambda_boost_params.size > rel_idx else 0.0
            # Safe caps with autograd-friendly ops (avoid float casts)
            kappa = qnp.minimum(qnp.maximum(kappa_raw, -self.cap_kappa), self.cap_kappa)
            lam_boost = qnp.minimum(qnp.maximum(lamb_raw, -self.cap_lambda_boost), self.cap_lambda_boost)
            # BCH validity: enforce |lam_boost| <= safety / max(kappa^2, tiny)
            max_lam = self.bch_safety / (kappa * kappa + 1e-12)
            lam_boost = qnp.minimum(qnp.maximum(lam_boost, -max_lam), max_lam)
            # Pre HPQ block
            if kappa != 0.0:
                for (p, q) in self.edges_by_bin[b_idx]:
                    self._apply_HPQ(theta=kappa, p=p, q=q)
            # Density boost on bin
            if lam_boost != 0.0:
                for (p, q) in self.edges_by_bin[b_idx]:
                    self._apply_density_pair(lam=lam_boost, p=p, q=q)
            # Echo HPQ
            if kappa != 0.0:
                for (p, q) in self.edges_by_bin[b_idx]:
                    self._apply_echo_HPQ(theta=kappa, rho=self.rho_boost, p=p, q=q)

        # Done (no measurements here)
        return None

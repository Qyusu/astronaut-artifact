from typing import List, Dict, Tuple, Optional, Sequence, cast

import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class DFBackbonedDualMatchingCoreAnsatz(BaseVQEAnsatz):
    """DF-Backboned Dual-Matching Core ansatz with shared-λ double DF ZZ blocks,
    r=2 geminals + mixer, cross-density couplings, Gutzwiller layer,
    and two dyadic passes, supporting optional NOization rotations and ACA-aware DF clustering.

    The ansatz is adaptive to the number of qubits (spin orbitals) and computes
    its parameter count accordingly.

    Args:
        device (BaseDevice): Backend device wrapper.
        hamiltonian (MolecularHamiltonian): Molecular Hamiltonian wrapper.
        layers (int, optional): Number of dual-sandwich layers L (>=2 recommended). Defaults to 2.
        df_mode (str, optional): 'auto'|'global'|'cluster'. Defaults to 'auto'.
        cluster_size (int, optional): Target cluster size for ACA-aware DF. Defaults to 6.
        df_rank_global (int, optional): DF rank for global mode. Defaults to None -> set automatically.
        df_rank_local (int, optional): DF rank per cluster for cluster mode. Defaults to 2.
        cross_density_distance (int, optional): Distance for cross-density ZZ pairs. Defaults to 2.
        num_bridges (int, optional): Number of bridge SWAP-like connectors near cluster boundaries. Defaults to 4.
        no_unitaries (Optional[List[np.ndarray]], optional): List of fixed NOization unitary matrices (one-body),
            each of shape (M, M), M = number of spin orbitals used (i.e., n_qubits). Applied via qml.BasisRotation before trainable layers.
            Defaults to None (no rotations).
        use_interleaved_spin (bool, optional): Assume interleaved spin ordering (α,β,α,β,...). Defaults to True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        df_mode: str = "auto",
        cluster_size: int = 6,
        df_rank_global: Optional[int] = None,
        df_rank_local: int = 2,
        cross_density_distance: int = 2,
        num_bridges: int = 4,
        no_unitaries: Optional[List[np.ndarray]] = None,
        use_interleaved_spin: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()

        # Basic problem descriptors (active-space aware if available)
        try:
            self.n_elec: int = self.hamiltonian.get_active_electrons()
        except Exception:
            self.n_elec = self.hamiltonian.get_electrons()
        try:
            self.n_spin_orbs: int = self.hamiltonian.get_active_spin_orbitals()
        except Exception:
            # Fallback if active space not set
            try:
                self.n_spin_orbs = self.hamiltonian.get_spin_orbitals()
            except Exception:
                self.n_spin_orbs = self.n_qubits

        # Hyperparameters
        self.layers: int = max(1, int(layers))
        if self.layers < 2:
            self.layers = 2  # per recipe, start with 2
        self.cross_density_distance: int = max(1, int(cross_density_distance))
        self.use_interleaved_spin: bool = bool(use_interleaved_spin)

        # NOization fixed basis rotations (classical, non-trainable)
        self.no_unitaries: List[np.ndarray] = []
        if no_unitaries is not None:
            # Filter/validate unitary shapes
            for U in no_unitaries:
                if isinstance(U, np.ndarray) and U.ndim == 2 and U.shape[0] == U.shape[1] == self.n_qubits:
                    self.no_unitaries.append(U)

        # DF mode selection
        if df_mode not in ("auto", "global", "cluster"):
            df_mode = "auto"
        if df_mode == "auto":
            self.df_mode: str = "global" if self.n_qubits <= 16 else "cluster"
        else:
            self.df_mode = df_mode

        # ACA-aware clustering (contiguous partition)
        self.cluster_size: int = max(4, int(cluster_size))
        self.clusters: List[List[int]] = self._build_contiguous_clusters(self.n_qubits, self.cluster_size)

        # DF ranks
        if df_rank_global is None:
            df_rank_global = max(2, min(3, self.n_qubits)) if self.n_qubits <= 16 else max(2, min(4, self.n_qubits))
        self.df_rank_global: int = int(df_rank_global)
        self.df_rank_local: int = max(2, int(df_rank_local))

        # DF principal components (sinusoidal basis proxies)
        # Each component is a tuple (wires, f_vector) where f_vector aligns with wires.
        if self.df_mode == "global":
            self.df_components: List[Tuple[List[int], np.ndarray]] = self._build_sinusoidal_components(
                wires=list(range(self.n_qubits)), rank=self.df_rank_global
            )
        else:
            comps: List[Tuple[List[int], np.ndarray]] = []
            for cl in self.clusters:
                r = min(self.df_rank_local, len(cl))
                comps.extend(self._build_sinusoidal_components(wires=cl, rank=r))
            self.df_components = comps

        # Bridge positions near cluster boundaries
        self.bridge_pairs: List[Tuple[int, int]] = self._default_bridges(self.clusters)
        self.num_bridges: int = max(0, min(int(num_bridges), len(self.bridge_pairs)))

        # Parameter layout (flat params vector)
        # Build slices in a fixed order to ensure deterministic layout
        self.param_slices: Dict[str, slice] = {}
        idx = 0

        # Shared DF lambdas across all DF components (and reused in the second DF block)
        self.n_df: int = len(self.df_components)
        if self.n_df > 0:
            self.param_slices["df_lambda"] = slice(idx, idx + self.n_df)
            idx += self.n_df
        else:
            self.param_slices["df_lambda"] = slice(idx, idx)

        # Ring entangler (zeta_A, zeta_B)
        self.param_slices["ring0"] = slice(idx, idx + 2)
        idx += 2

        # Geminal mixer and r=2 geminals
        self.param_slices["mixer_rho"] = slice(idx, idx + 1)
        idx += 1
        self.param_slices["gem_r2"] = slice(idx, idx + 2)  # (kappa1, kappa2)
        idx += 2

        # Cross-density
        self.param_slices["cross_mu"] = slice(idx, idx + 1)
        idx += 1

        # PD stir (epsilon_b, eta_b)
        self.param_slices["pd_stir"] = slice(idx, idx + 2)
        idx += 2

        # Gutzwiller
        self.param_slices["gutz_gamma"] = slice(idx, idx + 1)
        idx += 1

        # L1 full local rotations per qubit: (theta_e, lambda_e) each
        self.param_slices["l1_full"] = slice(idx, idx + 2 * self.n_qubits)
        idx += 2 * self.n_qubits

        # Minimal Givens pre-mix (chi1, chi2)
        self.param_slices["ug_min"] = slice(idx, idx + 2)
        idx += 2

        # Dual-sandwich layers (ell=2..L), each with (zeta_A, zeta_B)
        self.param_slices["dual_layers"] = slice(idx, idx + 2 * (self.layers - 1))
        idx += 2 * (self.layers - 1)

        # Four auxiliary BW stir angles
        self.param_slices["bw_4"] = slice(idx, idx + 4)
        idx += 4

        # Two dyadic passes
        self.param_slices["dyads_long"] = slice(idx, idx + 2)
        idx += 2

        # Bridges
        self.param_slices["bridges"] = slice(idx, idx + self.num_bridges)
        idx += self.num_bridges

        self.n_params: int = idx

    def _build_contiguous_clusters(self, n: int, csize: int) -> List[List[int]]:
        clusters: List[List[int]] = []
        if n <= 0:
            return clusters
        start = 0
        while start < n:
            end = min(n, start + csize)
            clusters.append(list(range(start, end)))
            start = end
        # Ensure minimum cluster size (merge small tail if needed)
        if len(clusters) >= 2 and len(clusters[-1]) < 4:
            clusters[-2].extend(clusters[-1])
            clusters.pop()
        return clusters

    def _build_sinusoidal_components(self, wires: List[int], rank: int) -> List[Tuple[List[int], np.ndarray]]:
        m = len(wires)
        comps: List[Tuple[List[int], np.ndarray]] = []
        if m <= 1 or rank <= 0:
            return comps
        # Orthonormal sine basis on a chain (proxy for DF principal vectors)
        for t in range(1, rank + 1):
            vec = np.array([np.sin(np.pi * t * (k + 1) / (m + 1)) for k in range(m)], dtype=float)
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                vec = vec / norm
            comps.append((list(wires), vec))
        return comps

    def _default_bridges(self, clusters: List[List[int]]) -> List[Tuple[int, int]]:
        pairs: List[Tuple[int, int]] = []
        if len(clusters) <= 1:
            # fallback: some long-range pairs
            for i in range(0, max(0, self.n_qubits - 2), max(2, self.n_qubits // 4 or 1)):
                j = min(self.n_qubits - 1, i + 2)
                if i < j:
                    pairs.append((i, j))
            return pairs
        for k in range(len(clusters) - 1):
            left = clusters[k]
            right = clusters[k + 1]
            if len(left) > 0 and len(right) > 0:
                pairs.append((left[-1], right[0]))
                # add one offset pair if possible
                if len(left) > 1 and len(right) > 1:
                    pairs.append((left[-2], right[1]))
        # deduplicate while preserving order
        seen = set()
        uniq: List[Tuple[int, int]] = []
        for a, b in pairs:
            key = (min(a, b), max(a, b))
            if key not in seen:
                seen.add(key)
                uniq.append((a, b))
        return uniq

    def _hf_bitstring(self) -> List[int]:
        n = self.n_qubits
        e = max(0, min(self.n_elec, n))
        bits = [1 if i < e else 0 for i in range(n)]
        return bits

    def _apply_no_rotations(self) -> None:
        if len(self.no_unitaries) == 0:
            return
        if self.n_qubits < 2:
            return
        wires = list(range(self.n_qubits))
        for U in self.no_unitaries:
            qml.BasisRotation(wires=wires, unitary_matrix=U, check=False)

    def _apply_givens_min(self, chi1: float, chi2: float) -> None:
        # Minimal pre-mix along adjacent spatial orbitals (if possible)
        if not self.use_interleaved_spin or self.n_qubits < 4:
            return
        norb = self.n_qubits // 2
        for i in range(0, norb - 1, 2):
            w = [2 * i, 2 * i + 1, 2 * (i + 1), 2 * (i + 1) + 1]
            if max(w) < self.n_qubits:
                qml.OrbitalRotation(phi=chi1, wires=w)
        for i in range(1, norb - 1, 2):
            w = [2 * i, 2 * i + 1, 2 * (i + 1), 2 * (i + 1) + 1]
            if max(w) < self.n_qubits:
                qml.OrbitalRotation(phi=chi2, wires=w)

    def _apply_l1_full(self, thetas: Sequence[float], lambdas: Sequence[float]) -> None:
        for q in range(self.n_qubits):
            qml.RY(phi=thetas[q], wires=q)
            qml.RZ(phi=lambdas[q], wires=q)

    def _apply_gutzwiller(self, gamma: float) -> None:
        for q in range(self.n_qubits):
            qml.RZ(phi=gamma, wires=q)

    def _apply_ring_entangler(self, zeta_a: float, zeta_b: float) -> None:
        n = self.n_qubits
        if n <= 1:
            return
        for i in range(n):
            j = (i + 1) % n
            phi = zeta_a if (i % 2 == 0) else zeta_b
            qml.IsingZZ(phi=phi, wires=[i, j])

    def _apply_cross_density(self, mu: float, distance: int) -> None:
        n = self.n_qubits
        if n <= 2:
            return
        d = max(1, distance)
        for i in range(n):
            j = (i + d) % n
            if i != j:
                qml.IsingZZ(phi=mu, wires=[i, j])

    def _apply_mixer(self, rho: float) -> None:
        # On-site alpha-beta mixing within each spatial orbital
        if not self.use_interleaved_spin:
            return
        norb = self.n_qubits // 2
        for i in range(norb):
            a, b = 2 * i, 2 * i + 1
            if b < self.n_qubits:
                qml.SingleExcitation(phi=rho, wires=[a, b])

    def _apply_geminal_r2(self, kappa1: float, kappa2: float) -> None:
        # r=2 geminals across neighboring spatial orbitals
        if not self.use_interleaved_spin or self.n_qubits < 4:
            return
        norb = self.n_qubits // 2
        for i in range(norb - 1):
            w = [2 * i, 2 * i + 1, 2 * (i + 1), 2 * (i + 1) + 1]
            if max(w) < self.n_qubits:
                qml.DoubleExcitation(phi=kappa1, wires=w)
        for i in range(norb - 1):
            w = [2 * i, 2 * i + 1, 2 * (i + 1), 2 * (i + 1) + 1]
            if max(w) < self.n_qubits:
                qml.DoubleExcitation(phi=kappa2, wires=w)

    def _apply_pd_stir(self, epsilon_b: float, eta_b: float) -> None:
        # Pair-density and exchange stirring: local phases + nearest-neighbor single-excitation ring
        for q in range(self.n_qubits):
            qml.RZ(phi=epsilon_b, wires=q)
        # Alternate single-excitation along chain
        n = self.n_qubits
        if n >= 2:
            for i in range(0, n - 1, 2):
                qml.SingleExcitation(phi=eta_b, wires=[i, i + 1])
            for i in range(1, n - 1, 2):
                qml.SingleExcitation(phi=-eta_b, wires=[i, i + 1])

    def _apply_df_block(self, lambdas: Sequence[float]) -> None:
        # exp(-i λ (Σ f_p Z_p)^2) => product over p<q of IsingZZ with φ = 4 λ f_p f_q
        lam_list = list(lambdas)
        for t, (wires, fvec) in enumerate(self.df_components):
            lam_t = lam_list[t]
            m = len(wires)
            if m <= 1:
                continue
            for a in range(m - 1):
                wa = wires[a]
                fa = float(fvec[a])
                for b in range(a + 1, m):
                    wb = wires[b]
                    fb = float(fvec[b])
                    phi = 4.0 * lam_t * fa * fb
                    qml.IsingZZ(phi=phi, wires=[wa, wb])

    def _apply_dyadic_pass(self, angle: float, parity: int) -> None:
        # Single-excitation passes on alternating edges
        n = self.n_qubits
        start = parity % 2
        for i in range(start, n - 1, 2):
            qml.SingleExcitation(phi=angle, wires=[i, i + 1])

    def _apply_bridges(self, thetas: Sequence[float]) -> None:
        for k, theta in enumerate(thetas):
            if k >= self.num_bridges:
                break
            a, b = self.bridge_pairs[k]
            if a != b and a < self.n_qubits and b < self.n_qubits:
                qml.FermionicSWAP(phi=theta, wires=[a, b])

    def _apply_bw4(self, varthetas: Sequence[float]) -> None:
        n = self.n_qubits
        if n < 2:
            return
        # Four lightweight mixers placed at quarters of the chain
        anchors = [0, max(1, n // 4), max(1, n // 2), max(1, (3 * n) // 4)]
        for k in range(4):
            i = anchors[k]
            j = min(n - 1, i + 1)
            if i < j:
                qml.SingleExcitation(phi=varthetas[k], wires=[i, j])

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the DF-Backboned Dual-Matching Core ansatz circuit.

        Args:
            params (qml.numpy.ndarray): flat parameter vector with length self.n_params.
        """
        # Reference HF determinant
        hf = self._hf_bitstring()
        qml.BasisState(state=hf, wires=list(range(self.n_qubits)))

        # Optional NOization rotations (fixed, non-trainable)
        self._apply_no_rotations()

        # Unpack parameter slices
        sl = self.param_slices
        p = params  # do not reassign p itself, only index it

        # Minimal Givens pre-mix
        chi1, chi2 = 0.0, 0.0
        if sl["ug_min"].stop - sl["ug_min"].start == 2:
            chi1 = p[sl["ug_min"]][0]
            chi2 = p[sl["ug_min"]][1]
        self._apply_givens_min(chi1=chi1, chi2=chi2)

        # Backbone L1 full
        l1 = p[sl["l1_full"]]
        if l1.size >= 2 * self.n_qubits:
            thetas = l1[: self.n_qubits]
            lambdas = l1[self.n_qubits : 2 * self.n_qubits]
            self._apply_l1_full(thetas=thetas, lambdas=lambdas)

        # Global Gutzwiller
        gamma = p[sl["gutz_gamma"]][0] if (sl["gutz_gamma"].stop - sl["gutz_gamma"].start) == 1 else 0.0
        self._apply_gutzwiller(gamma=gamma)

        # DF block #1 with PD stir
        pd = p[sl["pd_stir"]]
        if pd.size == 2:
            self._apply_pd_stir(epsilon_b=pd[0], eta_b=pd[1])
        if self.n_df > 0:
            self._apply_df_block(lambdas=p[sl["df_lambda"]])

        # Two dyadic passes
        dy = p[sl["dyads_long"]]
        if dy.size == 2:
            self._apply_dyadic_pass(angle=dy[0], parity=0)
            self._apply_dyadic_pass(angle=dy[1], parity=1)

        # Four BW mixers
        bw = p[sl["bw_4"]]
        if bw.size == 4:
            self._apply_bw4(varthetas=bw)

        # DF block #2 with same λ (shared)
        if self.n_df > 0:
            self._apply_df_block(lambdas=p[sl["df_lambda"]])

        # Cross-density
        mu = p[sl["cross_mu"]][0] if (sl["cross_mu"].stop - sl["cross_mu"].start) == 1 else 0.0
        self._apply_cross_density(mu=mu, distance=self.cross_density_distance)

        # r=2 geminals + mixer
        gr = p[sl["gem_r2"]]
        if gr.size == 2:
            self._apply_geminal_r2(kappa1=gr[0], kappa2=gr[1])
        rho = p[sl["mixer_rho"]][0] if (sl["mixer_rho"].stop - sl["mixer_rho"].start) == 1 else 0.0
        self._apply_mixer(rho=rho)

        # Initial ring entangler
        r0 = p[sl["ring0"]]
        if r0.size == 2:
            self._apply_ring_entangler(zeta_a=r0[0], zeta_b=r0[1])

        # Dual-sandwich layers (ell=2..L)
        dl = p[sl["dual_layers"]]
        if dl.size == 2 * (self.layers - 1):
            for ell in range(self.layers - 1):
                za = dl[2 * ell + 0]
                zb = dl[2 * ell + 1]
                self._apply_ring_entangler(zeta_a=za, zeta_b=zb)

        # Bridges
        br = p[sl["bridges"]]
        if br.size == self.num_bridges and self.num_bridges > 0:
            self._apply_bridges(thetas=br)

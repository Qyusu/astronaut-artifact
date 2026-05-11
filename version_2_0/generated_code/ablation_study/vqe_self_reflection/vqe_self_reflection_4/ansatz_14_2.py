from typing import List, Dict, Tuple, Optional, Sequence, cast

import numpy as np
import pennylane as qml
from qxmt.ansatze import BaseVQEAnsatz
from qxmt.devices import BaseDevice
from qxmt.hamiltonians.pennylane.molecular import MolecularHamiltonian

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.


class LeanDFPCVariantAnsatz(BaseVQEAnsatz):
    """Lean DF-PC Variant with Gutzwiller, Collective DF Exchange, Dual Dyadic Passes,
    r=2 Geminals+Mixer, shared-λ Double DF ZZ (TFHD-aware, connectivity-aware, Clifford-loader integrated).

    The ansatz adapts its parameter count to the number of spin-orbital qubits and
    provides sensible defaults for hyperparameters to achieve high accuracy with
    O(N^2) scaling.

    Args:
        device (BaseDevice): Backend device wrapper.
        hamiltonian (MolecularHamiltonian): Molecular Hamiltonian wrapper.
        layers (int, optional): Number of dual-sandwich ring layers L (>=2 recommended). Defaults to 2.
        tau_df (float, optional): Target cumulative DF mass used to auto-pick rank T (heuristic). Defaults to 0.995.
        df_rank (Optional[int], optional): If set, fixes DF rank T; otherwise chosen automatically. Defaults to None.
        D_b (Optional[int], optional): Brickwork max range. If None, set to min(4, n_qubits//8). Defaults to None.
        stir_epsilon (float, optional): Small fixed exchange stir applied before/after DF blocks. Defaults to 0.02.
        num_bridges (int, optional): Number of long-range fermionic SWAP bridges. Defaults to 2.
        use_interleaved_spin (bool, optional): Use interleaved spin ordering (α,β,α,β,...). Defaults to True.
    """

    def __init__(
        self,
        device: BaseDevice,
        hamiltonian: MolecularHamiltonian,
        layers: int = 2,
        tau_df: float = 0.995,
        df_rank: Optional[int] = None,
        D_b: Optional[int] = None,
        stir_epsilon: float = 0.02,
        num_bridges: int = 2,
        use_interleaved_spin: bool = True,
    ) -> None:
        super().__init__(device, hamiltonian)
        self.hamiltonian = cast(MolecularHamiltonian, self.hamiltonian)
        self.n_qubits: int = self.hamiltonian.get_n_qubits()

        # Electrons / spin orbitals (active if available)
        try:
            self.n_elec: int = self.hamiltonian.get_active_electrons()
        except Exception:
            self.n_elec = self.hamiltonian.get_electrons()
        try:
            self.n_spin_orbs: int = self.hamiltonian.get_active_spin_orbitals()
        except Exception:
            try:
                self.n_spin_orbs = self.hamiltonian.get_spin_orbitals()
            except Exception:
                self.n_spin_orbs = self.n_qubits

        # Hyperparameters
        self.layers: int = max(2, int(layers))
        self.tau_df: float = float(tau_df)
        self.use_interleaved_spin: bool = bool(use_interleaved_spin)
        self.stir_epsilon: float = float(stir_epsilon)

        # Brickwork distance cap
        if D_b is None:
            self.D_b: int = int(max(0, min(4, self.n_qubits // 8)))
        else:
            self.D_b = max(0, int(D_b))

        # Auto DF rank selection (heuristic proxy to TFHD mass rule)
        if df_rank is None:
            self.T: int = self._auto_df_rank(self.n_qubits)
        else:
            self.T = max(1, int(df_rank))

        # Build DF principal components (sinusoidal proxies on full active wires)
        self.df_components: List[Tuple[List[int], np.ndarray]] = self._build_sinusoidal_components(
            wires=list(range(self.n_qubits)), rank=min(self.T, self.n_qubits)
        )
        self.n_df: int = len(self.df_components)

        # Connectivity-aware bridge pairs (simple long-range connectors)
        self.bridge_pairs: List[Tuple[int, int]] = self._default_bridges()
        self.num_bridges: int = max(0, min(int(num_bridges), len(self.bridge_pairs)))

        # Parameter layout (flat vector)
        self.param_slices: Dict[str, slice] = {}
        idx = 0

        # Shared DF lambdas used in both DF placements
        self.param_slices["df_lambda"] = slice(idx, idx + self.n_df)
        idx += self.n_df

        # Collective DF exchange angle
        self.param_slices["theta_coll"] = slice(idx, idx + 1)
        idx += 1

        # Ring entangler (zeta_A, zeta_B)
        self.param_slices["ring0"] = slice(idx, idx + 2)
        idx += 2

        # Geminal mixer + r=2 geminals (rho, kappa1, kappa2)
        self.param_slices["mixer_rho"] = slice(idx, idx + 1)
        idx += 1
        self.param_slices["gem_r2"] = slice(idx, idx + 2)
        idx += 2

        # Pair-density stir (η1, η2)
        self.param_slices["pd_stir"] = slice(idx, idx + 2)
        idx += 2

        # Brickwork distances d=1..D_b (one angle per distance)
        self.param_slices["bw_db"] = slice(idx, idx + self.D_b)
        idx += self.D_b

        # Dual dyadic passes (long1, long2)
        self.param_slices["dyads_long"] = slice(idx, idx + 2)
        idx += 2

        # Gutzwiller
        self.param_slices["gutz_gamma"] = slice(idx, idx + 1)
        idx += 1

        # L1 full local (theta, lambda) per qubit
        self.param_slices["l1_full"] = slice(idx, idx + 2 * self.n_qubits)
        idx += 2 * self.n_qubits

        # Minimal Givens pre-mix (chi1, chi2)
        self.param_slices["ug_min"] = slice(idx, idx + 2)
        idx += 2

        # Dual-sandwich extra layers (ell=2..L), each (zeta_A, zeta_B)
        self.param_slices["dual_layers"] = slice(idx, idx + 2 * (self.layers - 1))
        idx += 2 * (self.layers - 1)

        # Bridges (fermionic SWAP angles)
        self.param_slices["bridges"] = slice(idx, idx + self.num_bridges)
        idx += self.num_bridges

        self.n_params: int = idx

    # ----------------- helpers -----------------

    def _auto_df_rank(self, n: int) -> int:
        if n <= 8:
            return 2
        if n <= 16:
            return 3
        return 4

    def _build_sinusoidal_components(self, wires: List[int], rank: int) -> List[Tuple[List[int], np.ndarray]]:
        m = len(wires)
        comps: List[Tuple[List[int], np.ndarray]] = []
        if m <= 1 or rank <= 0:
            return comps
        for t in range(1, rank + 1):
            vec = np.array([np.sin(np.pi * t * (k + 1) / (m + 1)) for k in range(m)], dtype=float)
            nrm = float(np.linalg.norm(vec))
            if nrm > 0:
                vec = vec / nrm
            comps.append((list(wires), vec))
        return comps

    def _default_bridges(self) -> List[Tuple[int, int]]:
        n = self.n_qubits
        pairs: List[Tuple[int, int]] = []
        if n < 4:
            return pairs
        step = max(2, n // 3)
        for i in range(0, n - step, step):
            j = i + step
            if j < n:
                pairs.append((i, j))
        # ensure unique
        uniq: List[Tuple[int, int]] = []
        seen = set()
        for a, b in pairs:
            key = (min(a, b), max(a, b))
            if key not in seen:
                seen.add(key)
                uniq.append((a, b))
        return uniq

    def _hf_bitstring(self) -> List[int]:
        n = self.n_qubits
        e = max(0, min(self.n_elec, n))
        return [1 if i < e else 0 for i in range(n)]

    # ----------------- blocks -----------------

    def _apply_ug_min(self, chi1: float, chi2: float) -> None:
        if not self.use_interleaved_spin or self.n_qubits < 4:
            return
        norb = self.n_qubits // 2
        # two staggered ladders
        for i in range(0, norb - 1, 2):
            w = [2 * i, 2 * i + 1, 2 * (i + 1), 2 * (i + 1) + 1]
            if max(w) < self.n_qubits:
                qml.OrbitalRotation(chi1, wires=w)
        for i in range(1, norb - 1, 2):
            w = [2 * i, 2 * i + 1, 2 * (i + 1), 2 * (i + 1) + 1]
            if max(w) < self.n_qubits:
                qml.OrbitalRotation(chi2, wires=w)

    def _apply_l1_full(self, thetas: Sequence[float], lambdas: Sequence[float]) -> None:
        for q in range(self.n_qubits):
            qml.RY(thetas[q], wires=q)
            qml.RZ(lambdas[q], wires=q)

    def _apply_gutzwiller(self, gamma: float) -> None:
        if not self.use_interleaved_spin:
            # fall back to local Z phases
            for q in range(self.n_qubits):
                qml.RZ(gamma, wires=q)
            return
        norb = self.n_qubits // 2
        for i in range(norb):
            a, b = 2 * i, 2 * i + 1
            if b < self.n_qubits:
                qml.IsingZZ(gamma, wires=[a, b])

    def _apply_ring_entangler(self, zeta_a: float, zeta_b: float) -> None:
        n = self.n_qubits
        if n <= 1:
            return
        for i in range(n):
            j = (i + 1) % n
            phi = zeta_a if (i % 2 == 0) else zeta_b
            qml.IsingZZ(phi, wires=[i, j])

    def _apply_mixer(self, rho: float) -> None:
        if not self.use_interleaved_spin:
            return
        norb = self.n_qubits // 2
        for i in range(norb):
            a, b = 2 * i, 2 * i + 1
            if b < self.n_qubits:
                qml.SingleExcitation(rho, wires=[a, b])

    def _apply_geminal_r2(self, kappa1: float, kappa2: float) -> None:
        if not self.use_interleaved_spin or self.n_qubits < 4:
            return
        norb = self.n_qubits // 2
        for i in range(norb - 1):
            w = [2 * i, 2 * i + 1, 2 * (i + 1), 2 * (i + 1) + 1]
            if max(w) < self.n_qubits:
                qml.DoubleExcitation(kappa1, wires=w)
        for i in range(norb - 1):
            w = [2 * i, 2 * i + 1, 2 * (i + 1), 2 * (i + 1) + 1]
            if max(w) < self.n_qubits:
                qml.DoubleExcitation(kappa2, wires=w)

    def _apply_pd_stir(self, eta1: float, eta2: float) -> None:
        n = self.n_qubits
        if n < 2:
            return
        for i in range(0, n - 1, 2):
            qml.SingleExcitation(eta1, wires=[i, i + 1])
        for i in range(1, n - 1, 2):
            qml.SingleExcitation(eta2, wires=[i, i + 1])

    def _apply_df_block(self, lambdas: Sequence[float]) -> None:
        # Implement product over t of exp(-i λ_t (Σ f_p Z_p)^2) as pairwise ZZs
        lam_list = list(lambdas)
        for t, (wires, fvec) in enumerate(self.df_components):
            if t >= len(lam_list):
                break
            lam_t = lam_list[t]
            m = len(wires)
            if m <= 1:
                continue
            for a in range(m - 1):
                wa = wires[a]
                fa = fvec[a]
                for b in range(a + 1, m):
                    wb = wires[b]
                    fb = fvec[b]
                    phi = 4.0 * lam_t * fa * fb
                    if wa != wb:
                        qml.IsingZZ(phi, wires=[wa, wb])

    def _apply_exchange_stirs_fixed(self) -> None:
        # small fixed particle-conserving stirs to break commutation around DF blocks
        eps = self.stir_epsilon
        n = self.n_qubits
        if n < 2 or eps == 0.0:
            return
        for i in range(0, n - 1, 2):
            qml.SingleExcitation(eps, wires=[i, i + 1])
        for i in range(1, n - 1, 2):
            qml.SingleExcitation(-eps, wires=[i, i + 1])

    def _apply_collective_df_exchange(self, theta_coll: float) -> None:
        # pick top-amplitude wires from first two DF components and couple via XY
        if self.n_df == 0:
            return
        # first mode
        wires1, f1 = self.df_components[0]
        i1 = int(np.argmax(np.abs(f1))) if len(f1) > 0 else 0
        w1 = wires1[i1] if len(wires1) > 0 else 0
        # second mode (fallback to different index)
        if self.n_df >= 2:
            wires2, f2 = self.df_components[1]
            i2 = int(np.argmax(np.abs(f2))) if len(f2) > 0 else 0
            w2 = wires2[i2] if len(wires2) > 0 else min(self.n_qubits - 1, w1 + 1)
        else:
            w2 = min(self.n_qubits - 1, w1 + 1)
        if w1 != w2:
            qml.IsingXY(theta_coll, wires=[w1, w2])

    def _apply_brickwork(self, varthetas: Sequence[float]) -> None:
        n = self.n_qubits
        if n < 2 or self.D_b == 0:
            return
        v = list(varthetas)
        for d in range(1, self.D_b + 1):
            if d - 1 >= len(v):
                break
            ang = v[d - 1]
            # even layer
            for i in range(0, n - d, 2):
                qml.FermionicSingleExcitation(ang, wires=list(range(i, i + d + 1)))
            # odd layer
            for i in range(1, n - d, 2):
                qml.FermionicSingleExcitation(-ang, wires=list(range(i, i + d + 1)))

    def _apply_dyadic_pass(self, angle: float, parity: int) -> None:
        n = self.n_qubits
        start = parity % 2
        for i in range(start, n - 1, 2):
            qml.FermionicSingleExcitation(angle, wires=[i, i + 1])

    def _apply_bridges(self, thetas: Sequence[float]) -> None:
        for k, theta in enumerate(thetas):
            if k >= self.num_bridges:
                break
        
            a, b = self.bridge_pairs[k]
            if a != b and a < self.n_qubits and b < self.n_qubits:
                qml.FermionicSWAP(theta, wires=[a, b])

    # ----------------- circuit -----------------

    def circuit(self, params: qml.numpy.ndarray) -> None:
        """Define the Lean DF-PC Variant ansatz.

        Args:
            params (qml.numpy.ndarray): parameters to be optimized. Shape (n_params,).
        """
        # HF reference (Clifford-loader external; here we prepare basis state)
        qml.BasisState(state=self._hf_bitstring(), wires=list(range(self.n_qubits)))

        # Unpack slices
        sl = self.param_slices
        p = params  # do not reassign; index only

        # Backbone pre-mix
        ug = p[sl["ug_min"]]
        self._apply_ug_min(chi1=ug[0], chi2=ug[1])

        # L1 full
        l1 = p[sl["l1_full"]]
        thetas = list(l1[: self.n_qubits])
        lambdas = list(l1[self.n_qubits : 2 * self.n_qubits])
        self._apply_l1_full(thetas=thetas, lambdas=lambdas)

        # Gutzwiller
        gamma = p[sl["gutz_gamma"]][0]
        self._apply_gutzwiller(gamma=gamma)

        # DF block #1 with fixed stirs
        self._apply_exchange_stirs_fixed()
        if self.n_df > 0:
            self._apply_df_block(lambdas=list(p[sl["df_lambda"]]))
        self._apply_exchange_stirs_fixed()

        # Dual dyadic passes
        dy = p[sl["dyads_long"]]
        self._apply_dyadic_pass(angle=dy[0], parity=0)
        self._apply_dyadic_pass(angle=dy[1], parity=1)

        # Brickwork ranges
        bw = p[sl["bw_db"]]
        if self.D_b > 0:
            self._apply_brickwork(varthetas=list(bw))

        # Collective DF exchange
        theta_coll = p[sl["theta_coll"]][0]
        self._apply_collective_df_exchange(theta_coll=theta_coll)

        # DF block #2 (shared λ)
        self._apply_exchange_stirs_fixed()
        if self.n_df > 0:
            self._apply_df_block(lambdas=list(p[sl["df_lambda"]]))
        self._apply_exchange_stirs_fixed()

        # PD stir
        pd = p[sl["pd_stir"]]
        self._apply_pd_stir(eta1=pd[0], eta2=pd[1])

        # r=2 geminals + mixer
        gr = p[sl["gem_r2"]]
        self._apply_geminal_r2(kappa1=gr[0], kappa2=gr[1])
        rho = p[sl["mixer_rho"]][0]
        self._apply_mixer(rho=rho)

        # Initial ring entangler
        r0 = p[sl["ring0"]]
        self._apply_ring_entangler(zeta_a=r0[0], zeta_b=r0[1])

        # Dual-sandwich additional layers
        dl = p[sl["dual_layers"]]
        for ell in range(self.layers - 1):
            za = dl[2 * ell + 0]
            zb = dl[2 * ell + 1]
            self._apply_ring_entangler(zeta_a=za, zeta_b=zb)

        # Bridges
        br = p[sl["bridges"]]
        if self.num_bridges > 0:
            self._apply_bridges(thetas=list(br))

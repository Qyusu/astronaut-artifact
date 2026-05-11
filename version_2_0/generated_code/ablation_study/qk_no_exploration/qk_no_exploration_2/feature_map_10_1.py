import numpy as np
from qxmt.constants import PENNYLANE_PLATFORM
from qxmt.feature_maps import BaseFeatureMap

# above are the default imports. DO NOT REMOVE THEM.
# new imports can be added below this line if needed.
import pennylane as qml
import math
from typing import Dict, List, Tuple


class TriAxisEPEv11bFeatureMap(BaseFeatureMap):
    """TriAxis‑EPE v11b: DAC‑EPE with Global Linear Scaling & Robust Cayley Matchings.

    Deterministic, linear-in-x embedding with tri-axial single-qubit rotations and
    echoed palindromic ZZ entanglers. Works for any number of qubits.

    Args:
        n_qubits (int): number of qubits
        depth (int, optional): number of sublayers T. Defaults to 6.
        alpha (float, optional): echo weighting in [0,1] for the echoed ZZ sublayer. Defaults to 0.5.
        use_entanglers (bool, optional): whether to apply ZZ entanglers. Defaults to True.
        shift (int | None, optional): active set shift; if None a coprime value is chosen. Defaults to None.
        theta_cap (float, optional): global angle cap used for deterministic scaling. Defaults to math.pi.
        beta (float, optional): frequency exponent beta_B. Defaults to 1.0.
    """

    # fixed sizes and constants for the 80-dim compressed input
    _N_FEATURES: int = 80
    _WRAP_Z: int = 37  # coprime to 80
    _WRAP_X: int = 29  # coprime to 80
    _WRAP_Y: int = 17  # coprime to 80

    def __init__(
        self,
        n_qubits: int,
        depth: int = 6,
        alpha: float = 0.5,
        use_entanglers: bool = True,
        shift: int | None = None,
        theta_cap: float = math.pi,
        beta: float = 1.0,
    ) -> None:
        super().__init__(PENNYLANE_PLATFORM, n_qubits)
        # hyperparameters
        self.n_qubits: int = n_qubits
        self.depth: int = int(depth)
        self.alpha: float = float(alpha)
        self.use_entanglers: bool = bool(use_entanglers)
        self.theta_cap: float = float(theta_cap)
        self.beta: float = float(beta)

        # choose an active-set shift coprime to n_qubits
        self.shift: int = self._choose_coprime_shift(n_qubits) if shift is None else int(shift)
        if math.gcd(self.shift, n_qubits) != 1:
            self.shift = self._choose_coprime_shift(n_qubits)

        # define sublayer active sizes (pyramid). Always <= n_qubits.
        s1 = min(16, n_qubits)
        s2 = min(8, n_qubits)
        self.S_choices: List[int] = []
        for s in (s1, s2):
            if s > 0 and s not in self.S_choices:
                self.S_choices.append(s)
        if len(self.S_choices) == 0:
            self.S_choices = [n_qubits]

        # build deterministic orthonormal 80x80 projections for each axis
        self.B_Z = self._orthonormal_dct(self._N_FEATURES)
        self.B_X = np.eye(self._N_FEATURES)
        self.B_Y = self._orthonormal_dst(self._N_FEATURES)

        # p99 floors (no dataset available, use deterministic floor of 1.0)
        self.p99_Z = np.ones(self._N_FEATURES)
        self.p99_X = np.ones(self._N_FEATURES)
        self.p99_Y = np.ones(self._N_FEATURES)

        # frequency scaling hat f_B (normalized). Defaults to 1.0 for all axes
        self.fhat_Z = 1.0
        self.fhat_X = 1.0
        self.fhat_Y = 1.0

        # row L1 norms for worst-case bounds
        self.l1_Z = self._row_l1_norms(self.B_Z)
        self.l1_X = self._row_l1_norms(self.B_X)
        self.l1_Y = self._row_l1_norms(self.B_Y)

        # global single-qubit linear scaling constants per axis (scale-independent here)
        # Lambda_{B} = Theta_cap * min_k p99[k] / ( (fhat_B)^beta * l1_B[k] ) = Theta_cap / ( (fhat_B)^beta * max_k l1_B[k] )
        self.Lambda_Z = self.theta_cap / (self.fhat_Z ** self.beta * float(np.max(self.l1_Z)))
        self.Lambda_X = self.theta_cap / (self.fhat_X ** self.beta * float(np.max(self.l1_X)))
        self.Lambda_Y = self.theta_cap / (self.fhat_Y ** self.beta * float(np.max(self.l1_Y)))

        # two-body global amplitude Theta_ZZ (conservative worst-case across axis families used below)
        # Family A: (Z, X); Family B: (Y, Z). Use p99 floors=1.
        gmax_zx = float(np.max(self.l1_Z)) + float(np.max(self.l1_X))
        gmax_yz = float(np.max(self.l1_Y)) + float(np.max(self.l1_Z))
        self.Theta_ZZ = self.theta_cap / max(gmax_zx, gmax_yz)

        # generator choices (deterministic) per active size
        self.generators: Dict[int, Tuple[int, int]] = {}
        for S in self.S_choices:
            self.generators[S] = self._select_generators(S)

    # ============== Public API ==============
    def feature_map(self, x: np.ndarray) -> None:
        """Create the TriAxis‑EPE v11b feature map circuit. No measurements are applied.

        Args:
            x (np.ndarray): input data shape is (80,). Values are expected in [0,1].
        """
        # ensure type/shape
        x_vec = np.asarray(x, dtype=float).reshape(self._N_FEATURES)

        # precompute linear standardized coordinates s^{B}_k(x) = (row_k(B) @ x) / p99_floor[k]
        sZ = (self.B_Z @ x_vec) / self.p99_Z
        sX = (self.B_X @ x_vec) / self.p99_X
        sY = (self.B_Y @ x_vec) / self.p99_Y

        # per-sublayer operations
        for t in range(self.depth):
            S_t = self.S_choices[t % len(self.S_choices)]
            active = self._active_qubits(t=t, S=S_t)
            g_main, g_echo = self.generators[S_t]

            # construct deterministic matchings on local indices 0..S_t-1 (apply sublayer-dependent shifts)
            M_echo = self._matching_from_generator(S=S_t, g=g_echo, shift=(t + 1) % S_t)
            M_main = self._matching_from_generator(S=S_t, g=g_main, shift=t % S_t)

            # first: echoed ZZ with +i sign in exponent -> qml.IsingZZ with phi = -alpha * theta_pair
            if self.use_entanglers:
                for (u, v) in M_echo:
                    iL = self._coord_index(axis='Y', t=t, local=u, S=S_t)  # left uses Y
                    iR = self._coord_index(axis='Z', t=t, local=v, S=S_t)  # right uses Z
                    theta_pair = self.Theta_ZZ * (sY[iL] + sZ[iR])  # sigma_{ij}=1
                    qml.IsingZZ(phi=-self.alpha * float(theta_pair), wires=[active[u], active[v]])

            # single-qubit block (tri-axial rotations)
            for local in range(S_t):
                idxZ = self._coord_index(axis='Z', t=t, local=local, S=S_t)
                idxX = self._coord_index(axis='X', t=t, local=local, S=S_t)
                idxY = self._coord_index(axis='Y', t=t, local=local, S=S_t)

                thetaZ = self.Lambda_Z * (self.fhat_Z ** self.beta) * sZ[idxZ]
                thetaX = self.Lambda_X * (self.fhat_X ** self.beta) * sX[idxX]
                thetaY = self.Lambda_Y * (self.fhat_Y ** self.beta) * sY[idxY]

                wire = active[local]
                qml.RZ(phi=float(thetaZ), wires=wire)
                qml.RX(phi=float(thetaX), wires=wire)
                qml.RY(phi=float(thetaY), wires=wire)

            # main ZZ layer with -i sign -> qml.IsingZZ with phi = +theta_pair
            if self.use_entanglers:
                for (u, v) in M_main:
                    iL = self._coord_index(axis='Z', t=t, local=u, S=S_t)  # left uses Z
                    iR = self._coord_index(axis='X', t=t, local=v, S=S_t)  # right uses X
                    theta_pair = self.Theta_ZZ * (sZ[iL] + sX[iR])  # sigma_{ij}=1
                    qml.IsingZZ(phi=float(theta_pair), wires=[active[u], active[v]])

            # second single-qubit block (palindromic)
            for local in range(S_t):
                idxZ = self._coord_index(axis='Z', t=t, local=local, S=S_t)
                idxX = self._coord_index(axis='X', t=t, local=local, S=S_t)
                idxY = self._coord_index(axis='Y', t=t, local=local, S=S_t)

                thetaZ = self.Lambda_Z * (self.fhat_Z ** self.beta) * sZ[idxZ]
                thetaX = self.Lambda_X * (self.fhat_X ** self.beta) * sX[idxX]
                thetaY = self.Lambda_Y * (self.fhat_Y ** self.beta) * sY[idxY]

                wire = active[local]
                qml.RZ(phi=float(thetaZ), wires=wire)
                qml.RX(phi=float(thetaX), wires=wire)
                qml.RY(phi=float(thetaY), wires=wire)

    # ============== Helpers ==============
    def _choose_coprime_shift(self, n: int) -> int:
        for cand in (3, 5, 7, 1, 9, 11):
            if math.gcd(cand, n) == 1:
                return cand
        # fallback
        for cand in range(1, n):
            if math.gcd(cand, n) == 1:
                return cand
        return 1

    def _active_qubits(self, t: int, S: int) -> List[int]:
        # active set: {(t*shift + r) mod n_q | r=0..S-1}
        return [int((t * self.shift + r) % self.n_qubits) for r in range(S)]

    def _coord_index(self, axis: str, t: int, local: int, S: int) -> int:
        # deterministic coverage mapping into 80-dim coordinates
        # base offset uses axis-specific wrap, step = N/S (integer) to tile disjoint coordinates per sublayer
        if axis == 'Z':
            wrap = self._WRAP_Z
        elif axis == 'X':
            wrap = self._WRAP_X
        else:
            wrap = self._WRAP_Y
        N = self._N_FEATURES
        step = N // S if S > 0 else N
        base = (t * wrap) % N
        return int((base + local * step) % N)

    def _row_l1_norms(self, B: np.ndarray) -> np.ndarray:
        return np.sum(np.abs(B), axis=1)

    def _orthonormal_dct(self, N: int) -> np.ndarray:
        # DCT-II orthonormal matrix
        n = np.arange(N, dtype=float)
        k = n[:, None]
        M = np.cos(np.pi / N * (n + 0.5) * k)
        M[0, :] /= np.sqrt(N)
        M[1:, :] *= np.sqrt(2.0 / N)
        return M

    def _orthonormal_dst(self, N: int) -> np.ndarray:
        # DST-II orthonormal matrix
        n = np.arange(N, dtype=float)
        k = (n + 1)[:, None]
        M = np.sin(np.pi / N * (n + 0.5) * k)
        M *= np.sqrt(2.0 / N)
        return M

    def _select_generators(self, S: int) -> Tuple[int, int]:
        # choose two distinct generators coprime with S, prefer small odd values
        candidates = [g for g in range(1, S) if math.gcd(g, S) == 1]
        # prefer 3 and 5 when possible
        preferred = [3, 5, 7, 9, 11, 1]
        chosen: List[int] = []
        for p in preferred:
            if p in candidates and p not in chosen:
                chosen.append(p)
            if len(chosen) == 2:
                break
        # fallback
        i = 0
        while len(chosen) < 2 and i < len(candidates):
            if candidates[i] not in chosen:
                chosen.append(candidates[i])
            i += 1
        if len(chosen) == 0:
            return (1, 1)
        if len(chosen) == 1:
            return (chosen[0], chosen[0])
        return (chosen[0], chosen[1])

    def _matching_from_generator(self, S: int, g: int, shift: int) -> List[Tuple[int, int]]:
        # build cycles for i -> (i+g) mod S
        visited = [False] * S
        cycles: List[List[int]] = []
        for start in range(S):
            if visited[start]:
                continue
            cur = start
            cyc = []
            while not visited[cur]:
                visited[cur] = True
                cyc.append(cur)
                cur = (cur + g) % S
            cycles.append(cyc)

        # alternating edges within cycles; collect leftovers for odd cycles
        edges: List[Tuple[int, int]] = []
        leftovers: List[int] = []
        for cyc in cycles:
            L = len(cyc)
            for i in range(0, L - 1, 2):
                u = cyc[i]
                v = cyc[i + 1]
                edges.append((u, v))
            if L % 2 == 1:
                leftovers.append(cyc[-1])

        # pair leftovers deterministically
        leftovers.sort()
        used_nodes = set([u for e in edges for u in e])
        for i in range(0, len(leftovers) - 1, 2):
            u = leftovers[i]
            v = leftovers[i + 1]
            if u not in used_nodes and v not in used_nodes:
                edges.append((u, v))
                used_nodes.add(u)
                used_nodes.add(v)

        # if odd leftover remains, connect via adjacency (h=1) avoiding overlap
        if len(leftovers) % 2 == 1:
            u_last = leftovers[-1]
            for adj in [(u_last, (u_last + 1) % S), (u_last, (u_last - 1) % S)]:
                if adj[0] not in used_nodes and adj[1] not in used_nodes:
                    edges.append(adj)
                    used_nodes.add(adj[0])
                    used_nodes.add(adj[1])
                    break

        # ensure perfect matching: fill any missed nodes deterministically
        unmatched = [i for i in range(S) if i not in used_nodes]
        for i in range(0, len(unmatched) - 1, 2):
            edges.append((unmatched[i], unmatched[i + 1]))

        # apply sublayer-dependent shift to node labels
        shifted_edges = [((u + shift) % S, (v + shift) % S) for (u, v) in edges]

        # remove duplicates and ensure each node appears once
        final_edges: List[Tuple[int, int]] = []
        seen_nodes = set()
        for (u, v) in shifted_edges:
            if u in seen_nodes or v in seen_nodes:
                continue
            final_edges.append((u, v))
            seen_nodes.add(u)
            seen_nodes.add(v)
        # If still not a perfect matching, greedily complete
        remaining = [i for i in range(S) if i not in seen_nodes]
        for i in range(0, len(remaining) - 1, 2):
            final_edges.append((remaining[i], remaining[i + 1]))
        return final_edges

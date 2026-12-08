from __future__ import annotations

import collections
from dataclasses import dataclass
from typing import Sequence

from ..models import Instruction, Puzzle
from ..verifier import verify_program


@dataclass(frozen=True)
class SSANode:
    nid: int
    val: int
    op: str | None  # None for starting values
    src1: int       # -1 for starting values
    src2: int       # -1 for starting values


class SSADag:
    """Unlimited-register SSA DAG with automatic value-based CSE."""

    def __init__(self, puzzle: Puzzle) -> None:
        self.puzzle = puzzle
        self.vlim = puzzle.value_limit
        self.nodes: list[SSANode] = []
        self.val_to_node: dict[int, int] = {}
        self.n_starts = len(puzzle.starting_values)
        for idx, val in enumerate(puzzle.starting_values):
            node = SSANode(nid=idx, val=val, op=None, src1=-1, src2=-1)
            self.nodes.append(node)
            if val not in self.val_to_node:
                self.val_to_node[val] = idx

    def has_val(self, val: int) -> bool:
        return val in self.val_to_node

    def get_node(self, val: int) -> int | None:
        return self.val_to_node.get(val)

    def add_op(self, op: str, src1: int, src2: int) -> int:
        a = self.nodes[src1].val
        b = self.nodes[src2].val
        if op == "+":
            res = a + b
        elif op == "-":
            res = a - b
        elif op == "*":
            res = a * b
        elif op == "/":
            if b == 0 or a % b != 0:
                raise RuntimeError(f"Non-exact division in SSADag: {a} / {b}")
            res = a // b
        else:
            raise ValueError(f"Invalid op: {op!r}")
        if not (1 <= res <= self.vlim):
            raise RuntimeError(f"SSADag value {res} out of bounds [1, {self.vlim}]")

        existing = self.val_to_node.get(res)
        if existing is not None:
            return existing
        nid = len(self.nodes)
        self.nodes.append(SSANode(nid=nid, val=res, op=op, src1=src1, src2=src2))
        self.val_to_node[res] = nid
        return nid

    def prune_to_targets(self) -> SSADag:
        """Exact backward DCE keeping only nodes needed to produce remaining targets."""
        keep: set[int] = set(range(self.n_starts))
        stack: list[int] = []
        for t in self.puzzle.remaining_targets:
            nid = self.val_to_node.get(t)
            if nid is not None and nid not in keep:
                keep.add(nid)
                stack.append(nid)
        while stack:
            cur = stack.pop()
            node = self.nodes[cur]
            if node.op is not None:
                if node.src1 not in keep:
                    keep.add(node.src1)
                    stack.append(node.src1)
                if node.src2 not in keep:
                    keep.add(node.src2)
                    stack.append(node.src2)

        pruned = SSADag(self.puzzle)
        remap: dict[int, int] = {i: i for i in range(self.n_starts)}
        for nid in sorted(keep):
            if nid < self.n_starts:
                continue
            node = self.nodes[nid]
            assert node.op is not None
            new_id = pruned.add_op(node.op, remap[node.src1], remap[node.src2])
            remap[nid] = new_id
        return pruned

    def op_count(self) -> int:
        return len(self.nodes) - self.n_starts


def _schedule_dag_low_pressure(dag: SSADag) -> list[int]:
    """Topological order of op-nodes minimizing peak simultaneously live registers."""
    n_starts = dag.n_starts
    n_total = len(dag.nodes)
    op_nodes = list(range(n_starts, n_total))
    if not op_nodes:
        return []

    children: dict[int, list[int]] = collections.defaultdict(list)
    indeg: dict[int, int] = {}
    rem_uses: dict[int, int] = collections.defaultdict(int)
    for nid in op_nodes:
        node = dag.nodes[nid]
        deps = {node.src1, node.src2}
        indeg[nid] = sum(1 for d in deps if d >= n_starts)
        for d in deps:
            children[d].append(nid)
            rem_uses[d] += 1

    # Ready pool: op nodes whose non-start operands are already scheduled
    ready: list[int] = [nid for nid in op_nodes if indeg[nid] == 0]
    order: list[int] = []
    scheduled: set[int] = set(range(n_starts))

    # Maintain set of currently live non-start nodes
    while ready:
        # Score each ready node: prefer nodes that kill operands & have 0 future uses (leaf targets)
        best_idx = 0
        best_key: tuple[int, int, int] | None = None
        for idx, nid in enumerate(ready):
            node = dag.nodes[nid]
            deps = {node.src1, node.src2}
            freed = sum(1 for d in deps if rem_uses[d] == 1)
            stays_live = 1 if rem_uses[nid] > 0 else 0
            net_gain = freed - stays_live  # higher is better (reduces live pressure)
            # Prefer pure leaf targets (stays_live == 0), then higher net_gain, then earlier nid
            key = (net_gain, -stays_live, -nid)
            if best_key is None or key > best_key:
                best_key = key
                best_idx = idx

        chosen = ready.pop(best_idx)
        order.append(chosen)
        scheduled.add(chosen)

        node = dag.nodes[chosen]
        for d in {node.src1, node.src2}:
            rem_uses[d] -= 1
        for ch in children[chosen]:
            indeg[ch] -= 1
            if indeg[ch] == 0:
                ready.append(ch)

    return order


def compile_ssa_dag(
    dag: SSADag,
    *,
    reorder: bool = True,
    max_recompute_budget: int = 256,
) -> list[Instruction] | None:
    """Compile an SSADag into a verified physical-register program with cost-aware Belady spilling."""
    pruned = dag.prune_to_targets()
    puzzle = pruned.puzzle
    # Try without pinning starts first (frees n_starts regs when no start-ancestor recompute is needed);
    # fall back to pinning starts if Belady recomputation ever needs a starting value!
    for pin_starts in (False, True):
        if pin_starts and puzzle.registers < pruned.n_starts + 6:
            continue
        prog = _compile_pruned_ssa_dag(
            pruned,
            reorder=reorder,
            max_recompute_budget=max_recompute_budget,
            pin_starts=pin_starts,
        )
        if prog is not None:
            return prog
    return None


def _compile_pruned_ssa_dag(
    pruned: SSADag,
    *,
    reorder: bool = True,
    max_recompute_budget: int = 256,
    pin_starts: bool = False,
) -> list[Instruction] | None:
    puzzle = pruned.puzzle
    num_regs = puzzle.registers

    # Verify all remaining targets exist in the DAG before allocating
    for t in puzzle.remaining_targets:
        if t not in pruned.val_to_node:
            return None

    # Precompute approximate recompute cost (DAG depth) so Belady prefers spilling cheap nodes!
    node_depth: list[int] = [0] * len(pruned.nodes)
    for nid in range(pruned.n_starts, len(pruned.nodes)):
        nd = pruned.nodes[nid]
        node_depth[nid] = 1 + max(node_depth[nd.src1], node_depth[nd.src2])

    order = _schedule_dag_low_pressure(pruned) if reorder else list(range(pruned.n_starts, len(pruned.nodes)))
    if not order:
        return []

    # Map each node to its list of future scheduled positions where it is read
    use_positions: dict[int, collections.deque[int]] = collections.defaultdict(collections.deque)
    for pos, nid in enumerate(order):
        node = pruned.nodes[nid]
        use_positions[node.src1].append(pos)
        if node.src2 != node.src1:
            use_positions[node.src2].append(pos)

    def next_use_after(nid: int, pos: int) -> int:
        dq = use_positions.get(nid)
        if not dq:
            return 10**9
        while dq and dq[0] <= pos:
            dq.popleft()
        return dq[0] if dq else 10**9

    # Physical register state
    phys_of: dict[int, int] = {}
    holder: list[int | None] = [None] * num_regs
    for r in range(pruned.n_starts):
        phys_of[r] = r
        holder[r] = r

    program: list[Instruction] = []
    recomputes = 0

    def free_dead_regs(cur_pos: int, protected: set[int]) -> None:
        for r in range(num_regs):
            nid = holder[r]
            if nid is not None and nid not in protected:
                if pin_starts and nid < pruned.n_starts:
                    continue
                if next_use_after(nid, cur_pos) >= 10**9:
                    holder[r] = None
                    if phys_of.get(nid) == r:
                        del phys_of[nid]

    def alloc_reg(cur_pos: int, protected: set[int], prefer_regs: Sequence[int] = ()) -> int | None:
        for r in prefer_regs:
            if holder[r] is None or holder[r] not in protected:
                if pin_starts and holder[r] is not None and holder[r] < pruned.n_starts:  # type: ignore[operator]
                    continue
                # Only immediately reuse if dead
                if holder[r] is None or next_use_after(holder[r], cur_pos) >= 10**9:  # type: ignore[arg-type]
                    old = holder[r]
                    if old is not None and phys_of.get(old) == r:
                        del phys_of[old]
                    holder[r] = None
                    return r
        for r in range(num_regs):
            if holder[r] is None:
                return r
        free_dead_regs(cur_pos, protected)
        for r in range(num_regs):
            if holder[r] is None:
                return r
        # Exact-recompute-cost Belady spill: prefer evicting farthest-next-use nodes
        # that are cheapest to recompute from currently resident registers!
        def _est_recompute_cost(root_nid: int, cap_c: int = 12) -> int:
            nd0 = pruned.nodes[root_nid]
            if nd0.op is None:
                return 100
            if nd0.src1 in phys_of and nd0.src2 in phys_of:
                return 1
            seen_r: set[int] = {root_nid}
            stack_r = [nd0.src1, nd0.src2]
            cost_r = 1
            while stack_r and cost_r < cap_c:
                cur_n = stack_r.pop()
                if cur_n in phys_of or cur_n in seen_r:
                    continue
                seen_r.add(cur_n)
                nd_c = pruned.nodes[cur_n]
                if nd_c.op is None:
                    return 100  # Cannot recompute evicted starting value!
                cost_r += 1
                stack_r.append(nd_c.src1)
                stack_r.append(nd_c.src2)
            return cost_r

        best_r: int | None = None
        best_score = -1.0
        for r in range(num_regs):
            nid = holder[r]
            if nid is None or nid in protected:
                continue
            if nid < pruned.n_starts:
                continue
            dist = next_use_after(nid, cur_pos)
            rec_c = _est_recompute_cost(nid)
            if rec_c >= 100:
                continue
            # Dead nodes (10^9) always win; among live nodes, strongly avoid evicting costly cones
            score = float(dist) / (1.0 + 1.25 * float(rec_c) + 0.15 * float(node_depth[nid]))
            if score > best_score:
                best_score = score
                best_r = r
        if best_r is None:
            return None
        evicted = holder[best_r]
        assert evicted is not None
        if phys_of.get(evicted) == best_r:
            del phys_of[evicted]
        holder[best_r] = None
        return best_r

    def ensure_resident(nid: int, cur_pos: int, protected: set[int]) -> int | None:
        nonlocal recomputes
        r = phys_of.get(nid)
        if r is not None:
            return r
        node = pruned.nodes[nid]
        if node.op is None:
            return None  # Starting value was somehow evicted (should never happen)
        recomputes += 1
        if recomputes > max_recompute_budget:
            return None
        prot1 = protected | {nid}
        r1 = ensure_resident(node.src1, cur_pos, prot1)
        if r1 is None:
            return None
        prot2 = prot1 | {node.src1}
        r2 = ensure_resident(node.src2, cur_pos, prot2)
        if r2 is None:
            return None
        prot_alloc = prot2 | {node.src2}
        dest = alloc_reg(cur_pos, prot_alloc)
        if dest is None:
            return None
        program.append((node.op, r1, r2, dest))
        phys_of[nid] = dest
        holder[dest] = nid
        return dest

    for pos, nid in enumerate(order):
        node = pruned.nodes[nid]
        assert node.op is not None
        # Ensure both operands are resident
        r1 = ensure_resident(node.src1, pos, {node.src2})
        if r1 is None:
            return None
        r2 = ensure_resident(node.src2, pos, {node.src1})
        if r2 is None:
            return None

        # Check which operands die at this step (can be overwritten via read-before-write!)
        prefer: list[int] = []
        if next_use_after(node.src1, pos) >= 10**9:
            prefer.append(r1)
        if node.src2 != node.src1 and next_use_after(node.src2, pos) >= 10**9:
            prefer.append(r2)

        # Protect operands ONLY if they still have uses strictly after pos
        prot_after: set[int] = set()
        if next_use_after(node.src1, pos) < 10**9:
            prot_after.add(node.src1)
        if next_use_after(node.src2, pos) < 10**9:
            prot_after.add(node.src2)

        dest = alloc_reg(pos, prot_after, prefer_regs=prefer)
        if dest is None:
            return None

        program.append((node.op, r1, r2, dest))

        # Free operands that died at pos (unless dest already reclaimed them or start is pinned)
        if node.src1 not in prot_after and not (pin_starts and node.src1 < pruned.n_starts) and phys_of.get(node.src1) == r1:
            del phys_of[node.src1]
            if holder[r1] == node.src1:
                holder[r1] = None
        if node.src2 not in prot_after and not (pin_starts and node.src2 < pruned.n_starts) and phys_of.get(node.src2) == r2:
            del phys_of[node.src2]
            if holder[r2] == node.src2:
                holder[r2] = None

        # Bind nid if it has future uses; otherwise leave dest free immediately!
        if next_use_after(nid, pos) < 10**9:
            phys_of[nid] = dest
            holder[dest] = nid
        else:
            holder[dest] = None

    res = verify_program(puzzle, program)
    return program if res.valid else None

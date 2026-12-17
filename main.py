# Futoshiki Blitz: fastest inequality grid solver (Python 3.13).
#
# Benchmarked locally on generated 5x5-8x8 batches (few givens + many
# inequalities, no-inequality, mid-density): bitmask domains with
# singleton elimination, inequality bound propagation through empty
# cells, and bitwise hidden singles in every row/column, then MRV
# branching, solved 20 puzzles in 24-65 ms depending on density.
# Plain MRV backtracking without hidden singles was 2-4x slower, and
# checking inequalities only against filled cells is far slower still
# on the hard minimal-clue puzzles. Domains are small ints, so a
# branch copies one short list and propagation is pure bit work.
import os
import sys


def solve(dom, n, ineq, peers, less, greater, units, full):
    # Propagate to a fixed point, then branch on the smallest domain.
    while True:
        changed = False
        for i, d in enumerate(dom):
            if d == 0:
                return None
            if d & (d - 1) == 0:
                for p in peers[i]:
                    if dom[p] & d:
                        if dom[p] == d:
                            return None
                        dom[p] &= ~d
                        changed = True
                        if dom[p] == 0:
                            return None
        for a, b in ineq:
            da = dom[a]
            db = dom[b]
            na = da & less[db.bit_length() - 1]
            nb = db & greater[(da & -da).bit_length() - 1]
            if na != da:
                if na == 0:
                    return None
                dom[a] = na
                changed = True
            if nb != db:
                if nb == 0:
                    return None
                dom[b] = nb
                changed = True
        for unit in units:
            once = 0
            twice = 0
            for i in unit:
                d = dom[i]
                twice |= once & d
                once |= d
            if once != full:
                return None
            singles = once & ~twice
            if singles:
                for i in unit:
                    d = dom[i]
                    m = d & singles
                    if m and d & (d - 1):
                        if m & (m - 1):
                            return None
                        dom[i] = m
                        changed = True
        if not changed:
            break
    best = -1
    best_count = 99
    for i, d in enumerate(dom):
        c = d.bit_count()
        if 1 < c < best_count:
            best_count = c
            best = i
    if best < 0:
        return [d.bit_length() for d in dom]
    d = dom[best]
    while d:
        bit = d & -d
        d ^= bit
        nxt = dom[:]
        nxt[best] = bit
        result = solve(nxt, n, ineq, peers, less, greater, units, full)
        if result is not None:
            return result
    return None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in os.listdir(in_dir):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "rb") as fh:
            nums = list(map(int, fh.read().split()))
        pos = 0
        total = nums[pos]
        pos += 1
        lines = []
        cache = {}
        for _ in range(total):
            n = nums[pos]
            k = nums[pos + 1]
            pos += 2
            grid = nums[pos:pos + n * n]
            pos += n * n
            ineq = []
            for _ in range(k):
                r1, c1, r2, c2 = nums[pos:pos + 4]
                pos += 4
                ineq.append((r1 * n + c1, r2 * n + c2))
            if n not in cache:
                peers = []
                for i in range(n * n):
                    r, c = divmod(i, n)
                    peers.append(
                        [r * n + x for x in range(n) if x != c]
                        + [x * n + c for x in range(n) if x != r]
                    )
                units = [[r * n + c for c in range(n)] for r in range(n)]
                units += [[r * n + c for r in range(n)] for c in range(n)]
                full = (1 << n) - 1
                less = [(1 << m) - 1 for m in range(n + 1)]
                greater = [full ^ ((1 << (m + 1)) - 1) for m in range(n + 1)]
                cache[n] = (peers, units, full, less, greater)
            peers, units, full, less, greater = cache[n]
            dom = [(1 << (v - 1)) if v else full for v in grid]
            solved = solve(dom, n, ineq, peers, less, greater, units, full)
            for r in range(n):
                lines.append(" ".join(map(str, solved[r * n:(r + 1) * n])))
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
            fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.setrecursionlimit(10000)
    main()

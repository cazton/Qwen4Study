"""Independent brute-force oracles for two problems where saved programs gave wrong answers.

Each oracle enumerates every small input exhaustively, so a disagreement is a concrete
counterexample rather than a judge quirk. Run `python -m qwen4study oracles` to reproduce
the mismatch counts stored in the evidence folder. No model call is made.
"""

from heapq import heappop, heappush
from itertools import combinations, product
from math import comb
from pathlib import Path
import json
import tempfile

from .cpp_grader import extract_code, integers
from .gnu_check import gcc_grader


def cheapest_pass(values):
    """The state is Leo's next cyclist and every cyclist's current agility."""
    n = len(values)
    first = (n - 1, values)
    seen = {first: 0}
    queue = [(0, first)]
    while queue:
        cost, current = heappop(queue)
        if cost != seen[current]:
            continue
        next_i, order = current
        if next_i < 0:
            return cost
        links = [(order[next_i], (next_i - 1, order))]
        for i, j in combinations(range(n), 2):
            swapped = list(order)
            swapped[i], swapped[j] = swapped[j], swapped[i]
            links.append((j - i, (next_i, tuple(swapped))))
        for weight, state in links:
            price = cost + weight
            if state not in seen or price < seen[state]:
                seen[state] = price
                heappush(queue, (price, state))
    raise AssertionError("Passing every cyclist is always possible")


def gem_expectation(n, m, decrees):
    """Every distinct red/blue draw order is equally likely."""
    modulus = 998244353
    total = 0
    for red in combinations(range(n + m), n):
        positions = set(red)
        r, b, carried = n, m, 0
        for i in range(n + m):
            if i in positions:
                r, carried = r - 1, carried + 2
            else:
                b, carried = b - 1, carried + 1
            if (r, b) in decrees:
                carried *= 2
        total += carried
    denominator = comb(n + m, n)
    return total * pow(denominator, -1, modulus) % modulus, total, denominator


def cycling_inputs():
    values = [a for n in range(1, 5) for a in product(range(1, 6), repeat=n)]
    rows = [f"{len(a)}\n" + " ".join(map(str, a)) for a in values]
    return values, rows, [cheapest_pass(a) for a in values]


def khayyam_inputs():
    values = []
    for n, m in product(range(1, 4), repeat=2):
        points = [(r, b) for r, b in product(range(n + 1), range(m + 1)) if 0 < r + b < n + m]
        for k in range(3):
            values.extend((n, m, rules) for rules in combinations(points, k))
    rows = ["\n".join([f"{n} {m} {len(rule)}", *[f"{r} {b}" for r, b in rule]]) for n, m, rule in values]
    return values, rows, [gem_expectation(*v) for v in values]


def checked_outputs(problem, row_batches, root):
    _, build, run = gcc_grader()
    for arm in ("stock", "trained_loop"):
        record = Path(root) / "attempts" / f"{problem}_{arm}" / "response.json"
        answer = json.loads(record.read_bytes())["choices"][0]["message"]["content"]
        code = extract_code(answer)
        if code is None:
            raise RuntimeError("No single original C++ program")
        with tempfile.TemporaryDirectory(prefix="qwen4_independent_oracle_") as folder:
            cwd = Path(folder).resolve()
            binary, (rc, _, stderr) = build(cwd, code)
            if rc:
                raise RuntimeError(stderr.decode(errors="replace"))
            output = []
            for batch in row_batches:
                stdio = (str(len(batch)) + "\n" + "\n".join(batch) + "\n").encode()
                rc, stdout, stderr = run(cwd, binary, stdio, 1 << 20)
                numeric = integers(stdout)
                if rc or numeric is None or len(numeric) != len(batch):
                    raise RuntimeError("Candidate did not produce one integer per small case")
                output.extend(numeric)
        yield arm, output


def verify(root):
    """Reproduce the saved diagnostic counts without changing any study receipt."""
    observed = {}
    for task, source, filename in (("10_2107F1", cycling_inputs, "cycling_counterexamples.json"),
                                   ("12_2034F1", khayyam_inputs, "khayyam_counterexamples.json")):
        cases, rows, expected = source()
        primary = [x[0] if isinstance(x, tuple) else x for x in expected]
        size = 1000 if task.startswith("10_") else 200
        batches = [rows[i:i + size] for i in range(0, len(rows), size)]
        expected_record = json.loads((Path(root) / filename).read_bytes())
        assert len(cases) == expected_record["complete_small_inputs"]
        for arm, result in checked_outputs(task, batches, root=root):
            wrong = [i for i, pair in enumerate(zip(primary, result)) if pair[0] != pair[1]]
            assert len(wrong) == expected_record["arms"][arm]["mismatches"]
            observed.setdefault(task, {})[arm] = len(wrong)
    return observed

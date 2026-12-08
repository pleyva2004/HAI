"""Symbolic verifier for generated SAT questions.

A question's solution is written as a VerificationSpec (see frontend/lib/api/types.ts):
the facts the question and figure give, as SymPy relations; the chain of reasoning steps;
the final answer; and each answer choice as a claim. The verifier

  1. solves the given facts for the unknowns (domain limits come from symbol assumptions
     and from inequality facts, e.g. positive=True for a time or a length),
  2. checks the problem is well posed: the quantity asked for has exactly one value
     (or, in "set" mode, a definite set of values),
  3. checks every reasoning step is a true statement at every solution
     (steps in a free variable, like "f(x) = 4x + 3", must hold identically),
  4. checks the stated answer equals the solved value,
  5. checks exactly one choice is true, and that the answer key names it.

It runs in the browser through Pyodide (public/verifier/worker.js calls verify_json) and
from the command line for checking spec files:

    uv run --with sympy python frontend/public/verifier/verify.py SPEC.json [...]

A spec file is a JSON object mapping question ids to specs. The exit status is 1 if any
spec fails, so it can gate data changes.
"""

import json
import sys
import time

from sympy import Eq, FiniteSet, Ge, Gt, Le, Lt, Ne, S, Set, Symbol, Tuple, N, simplify, solve, sympify
from sympy.core.relational import Relational

ASSUMPTIONS = ('positive', 'nonnegative', 'integer', 'real')
# Bound to the set of all values of the target in "set" mode, for answers like "2 and 3".
SET_NAME = 'SOLUTIONS'


def _relation(cls):
    # Keep relations unevaluated so a false numeric step keeps both sides for the report.
    return lambda lhs, rhs: cls(sympify(lhs, rational=True), sympify(rhs, rational=True), evaluate=False)


RELATIONS = {'Eq': _relation(Eq), 'Ne': _relation(Ne), 'Lt': _relation(Lt), 'Le': _relation(Le),
             'Gt': _relation(Gt), 'Ge': _relation(Ge)}


class SpecError(Exception):
    pass


def _symbols(spec):
    table = {}
    for entry in spec.get('symbols', []):
        flags = {a: True for a in entry.get('assumptions', []) if a in ASSUMPTIONS}
        if 'integer' not in flags:
            flags.setdefault('real', True)
        table[entry['name']] = Symbol(entry['name'], **flags)
    table[SET_NAME] = Symbol(SET_NAME)
    return table


def _parse(text, table, where):
    try:
        expr = sympify(text, locals={**table, **RELATIONS}, rational=True)
    except Exception as error:  # SymPy raises many kinds of parse errors
        raise SpecError(f'{where}: could not read "{text}" ({error})')
    unknown = {s.name for s in getattr(expr, 'free_symbols', set())} - set(table)
    if unknown:
        raise SpecError(f'{where}: undeclared symbol(s) {", ".join(sorted(unknown))} in "{text}"')
    return expr


def _is_zero(d):
    d = sympify(d)
    if d == 0:
        return True
    d = d.expand()
    if d == 0:
        return True
    d = simplify(d)
    if d == 0:
        return True
    return d.equals(0) is True


def _equal(a, b):
    if isinstance(a, Tuple) or isinstance(b, Tuple):
        return isinstance(a, Tuple) and isinstance(b, Tuple) and len(a) == len(b) and all(
            _is_zero(x - y) for x, y in zip(a, b))
    if isinstance(a, Set) or isinstance(b, Set):
        if not (isinstance(a, FiniteSet) and isinstance(b, FiniteSet)):
            return a == b
        return len(a) == len(b) and all(any(_is_zero(x - y) for y in b) for x in a)
    return _is_zero(a - b)


def _math(text):
    # Reports are read by people on the page: x**2 -> x^2, 2*x -> 2·x.
    return str(text).replace('**', '^').replace('*', '·')


def _show(value):
    value = sympify(value)
    if isinstance(value, (Tuple, Set)) or value.free_symbols:
        return _math(value)
    exact = _math(value)
    if value.is_Integer:
        return exact
    return f'{exact} ≈ {N(value, 8)}'


def _holds(rel, sol):
    """Whether a relation is true at one solution, and the two sides for the report."""
    if rel in (S.true, S.false):
        return bool(rel), str(rel)
    if not isinstance(rel, Relational):
        raise SpecError(f'"{rel}" is not a relation (use Eq, Lt, Le, Gt, Ge or Ne)')
    lhs = sympify(rel.lhs).subs(sol)
    rhs = sympify(rel.rhs).subs(sol)
    shown_op = {'==': '=', '!=': '≠', '<=': '≤', '>=': '≥'}.get(rel.rel_op, rel.rel_op)
    sides = f'{_show(lhs)} {shown_op} {_show(rhs)}'
    if rel.rel_op == '==':
        ok = _equal(lhs, rhs)
        # A failed equality reads as what is actually true: 14616.175 ≠ 14641.
        return ok, sides if ok else f'{_show(lhs)} ≠ {_show(rhs)}'
    if rel.rel_op == '!=':
        return not _equal(lhs, rhs), sides
    diff = simplify(lhs - rhs)
    if diff.free_symbols:
        raise SpecError(f'cannot decide inequality with free symbols: {rel}')
    return bool({'<': diff < 0, '<=': diff <= 0, '>': diff > 0, '>=': diff >= 0}[rel.rel_op]), sides


def _holds_everywhere(rel, sols):
    report = ''
    for sol in sols:
        ok, report = _holds(rel, sol)
        if not ok:
            return False, report
    return True, report


def _solve(spec, table):
    unknowns = [table[name] for name in spec.get('unknowns', [])]
    givens = [(_parse(g['expr'], table, f'Fact "{g.get("label", g["expr"])}"'), g) for g in spec.get('given', [])]
    equations = [rel for rel, _ in givens if isinstance(rel, Eq)]
    filters = [rel for rel, _ in givens if not isinstance(rel, Eq)]
    if not unknowns:
        return [{}], givens
    sols = solve(equations, unknowns, dict=True) if equations else []
    complete = [s for s in sols if all(u in s and not s[u].free_symbols for u in unknowns)]
    real = [s for s in complete if all(v.is_real is not False for v in s.values())]
    kept = [s for s in real if all(_holds(f, s)[0] for f in filters)]
    return kept, givens


def _distinct(values):
    out = []
    for value in values:
        if not any(_equal(value, seen) for seen in out):
            out.append(value)
    return out


def verify(spec, keyed=None):
    started = time.perf_counter()
    checks = []
    solution_text = ''
    choice_truth = {}

    def add(kind, label, status, detail, index=None):
        check = {'kind': kind, 'label': label, 'status': status, 'detail': detail}
        if index is not None:
            check['index'] = index
        checks.append(check)

    try:
        table = _symbols(spec)
        sols, _ = _solve(spec, table)
        target = _parse(spec['target'], table, 'Target')
        mode = spec.get('target_mode', 'value')

        if not sols:
            add('well_posed', 'The facts determine the unknowns', 'fail',
                'The given facts have no solution (or leave an unknown undetermined).')
            raise StopIteration
        values = _distinct([simplify(target.subs(s)) for s in sols])
        if mode == 'set':
            value = FiniteSet(*values)
            sols = [{**s, table[SET_NAME]: value} for s in sols]
            add('well_posed', 'The facts determine the answer', 'pass', f'{spec["target"]} ∈ {_show(value)}')
        elif len(values) == 1:
            value = values[0]
            add('well_posed', 'The problem has exactly one answer', 'pass', f'{spec["target"]} = {_show(value)}')
        else:
            add('well_posed', 'The problem has exactly one answer', 'fail',
                f'{spec["target"]} could be any of {", ".join(_show(v) for v in values)}.')
            raise StopIteration
        solution_text = f'{spec["target"]} {"∈" if mode == "set" else "="} {_show(value)}'

        for i, step in enumerate(spec.get('steps', [])):
            rel = _parse(step['expr'], table, f'Step {i + 1}')
            ok, sides = _holds_everywhere(rel, sols)
            add('step', step.get('text', step['expr']), 'pass' if ok else 'fail',
                f'Holds: {sides}' if ok else f'Fails: {sides}', i)

        answer = _parse(spec['answer'], table, 'Answer')
        ok = _equal(answer, value)
        add('answer', f'Final answer {spec["answer"]}', 'pass' if ok else 'fail',
            'Equals the solved value.' if ok else f'The solved value is {_show(value)}.')

        true_choices = []
        for key in ('A', 'B', 'C', 'D'):
            claim = _parse(spec['choices'][key], table, f'Choice {key}')
            if not isinstance(claim, Relational):
                claim = Eq(target, claim, evaluate=False)
            choice_truth[key] = _holds_everywhere(claim, sols)[0]
            if choice_truth[key]:
                true_choices.append(key)
        if len(true_choices) == 1:
            add('choices', 'Exactly one choice is correct', 'pass', f'Only {true_choices[0]} is true.')
        elif not true_choices:
            add('choices', 'Exactly one choice is correct', 'fail', 'None of the choices is true.')
        else:
            add('choices', 'Exactly one choice is correct', 'fail',
                f'{" and ".join(true_choices)} are {"both" if len(true_choices) == 2 else "all"} true.')

        if keyed is not None:
            ok = true_choices == [keyed]
            detail = (f'The key marks {keyed}, the verified choice.' if ok else
                      (f'The key marks {keyed}, but no choice is true.' if not true_choices else
                       f'The key marks {keyed}, but the true choice is {" / ".join(true_choices)}.'))
            add('key', 'The answer key matches', 'pass' if ok else 'fail', detail)
    except StopIteration:
        pass
    except SpecError as error:
        add('error', 'The solution could be read', 'error', str(error))
    except Exception as error:  # report, never crash the page
        add('error', 'The verifier finished', 'error', f'{type(error).__name__}: {error}')

    return {
        'verified': bool(checks) and all(c['status'] == 'pass' for c in checks),
        'solution': solution_text,
        'checks': checks,
        'choice_truth': choice_truth,
        'ms': round((time.perf_counter() - started) * 1000),
    }


def verify_json(spec_json, keyed=None):
    """Entry point for Pyodide: JSON in, JSON out."""
    return json.dumps(verify(json.loads(spec_json), keyed or None))


def _main(paths):
    failed = 0
    for path in paths:
        with open(path) as f:
            specs = json.load(f)
        for qid, spec in specs.items():
            result = verify(spec, spec.get('correct_answer'))
            mark = 'PASS' if result['verified'] else 'FAIL'
            print(f'{mark} {qid} ({result["ms"]} ms) {result["solution"]}')
            for c in result['checks']:
                if c['status'] != 'pass':
                    print(f'    {c["status"].upper()} [{c["kind"]}] {c["label"]}: {c["detail"]}')
            failed += not result['verified']
    print(f'{failed} failed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(_main(sys.argv[1:]))

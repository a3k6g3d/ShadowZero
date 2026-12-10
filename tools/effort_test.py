"""Which reasoning effort should be the default?  Runs the same 10 tasks at each effort level against a running `shadowzero serve` and
reports, per level: answers right, tokens spent thinking, and the seconds before the model first *does* anything (its first answer
word or its first tool call), which is the cost of thinking too long.

  py tools/effort_test.py [levels] [out.json] [port]
      levels   comma list of off,low,medium,high,xhigh (default: all five)
      out.json one line per task and a summary are written here as the run goes (default: effort_test.json beside the script's cwd)
      port     default 8091 (a test server; never the user's 8081)

The requests are the chat page's own: `reasoning_effort`, thinking on unless `off`, the Focused sampling preset (temperature 0.6, top_k 20,
top_p 0.95, min_p 0.05), a fixed seed per task, and no max_tokens (so the thinking budget by effort in engine.rs applies).
10 tasks, graded by the program, not by a person:
  6 short reasoning (two word problems, a deduction puzzle, a modular power, a counting problem, a string transformation)
  1 code (the longest valid parentheses; the reply's function is run against 6 tests in a subprocess with a timeout)
  3 agent steps with a long context (about 10k tokens: a file listing and a grep result, then 'fix this'): the right next action is to read
    or edit the file that defines the function, not to call another search.  This is the shape of the user's long agent chats."""
import itertools, json, os, random, re, statistics, subprocess, sys, tempfile, time, urllib.request

LEVELS = (sys.argv[1] if len(sys.argv) > 1 else 'off,low,medium,high,xhigh').split(',')
OUT = sys.argv[2] if len(sys.argv) > 2 else 'effort_test.json'
PORT = int(sys.argv[3]) if len(sys.argv) > 3 else 8091
SET = sys.argv[4] if len(sys.argv) > 4 else 'easy'   # 'easy': the 10 tasks below; 'hard': 6 harder ones (hard_tasks), where thinking can run long
SAMPLING = json.loads(os.environ.get('EFFORT_SAMPLING', '{"temperature": 0.6, "top_k": 20, "top_p": 0.95, "min_p": 0.05}'))   # the request's sampling parameters (default: the page's Focused preset); {"temperature": 0} is greedy
SHIFT = int(os.environ.get('EFFORT_SEED', '0'))   # another value gives other numbers, puzzles and sampling seeds (a repeat of the same run)
BUDGET = {'low': 1000, 'medium': 4000, 'high': 8000, 'xhigh': 12000}   # the thinking budgets of engine.rs: a run that ends at one was cut off by it
rng = random.Random(20261201 + SHIFT)
SUFFIX = '\nWork it out, then end your reply with one line: ANSWER: <value>'


def word1():
    while True:
        n = 20 * rng.randint(4, 20)
        p = 5 * rng.randint(3, 14)
        r = rng.randint(10, 80)
        left = n - n * p // 100 + r
        if left % 3 == 0 and n * p % 100 == 0:
            return (f'A warehouse holds {n} boxes. On Monday it ships {p}% of them. On Tuesday it receives {r} new boxes, then ships a third of everything it has. '
                    'How many boxes are left?' + SUFFIX, str(left - left // 3))


def word2():
    while True:
        v1, v2, g = rng.choice([48, 54, 60, 66, 72]), rng.choice([80, 84, 90, 96, 100]), rng.choice([20, 25, 30, 35, 40, 45])
        if (v1 * g) % (v2 - v1) == 0:
            mins = v1 * g // (v2 - v1)
            h, m = 8, 40
            start2 = h * 60 + m + g
            t = start2 + mins
            return (f'A train leaves a station at 08:40 going {v1} km/h. A second train leaves the same station {g} minutes later on the same track going {v2} km/h. '
                    'At what clock time (HH:MM, 24-hour) does the second train catch up with the first?' + SUFFIX, f'{t // 60:02d}:{t % 60:02d}')


def puzzle():
    people, pets = ['Ann', 'Ben', 'Cy', 'Dee'], ['cat', 'dog', 'fish', 'bird']
    sol = dict(zip(people, rng.sample(pets, 4)))
    perms = list(itertools.permutations(pets))

    def solutions(clues):
        return [p for p in perms if all(c(dict(zip(people, p))) for _, c in clues)]
    pool = []
    for x in people:
        for pet in pets:
            if sol[x] == pet:
                pool.append((f'{x} owns the {pet}.', lambda a, x=x, pet=pet: a[x] == pet))
            else:
                pool.append((f'{x} does not own the {pet}.', lambda a, x=x, pet=pet: a[x] != pet))
    rng.shuffle(pool)
    clues = []
    for c in pool:
        clues.append(c)
        if len(clues) >= 5 and len(solutions(clues)) == 1:
            break
    who = next(x for x in people if sol[x] == 'fish')
    return ('Ann, Ben, Cy and Dee each own exactly one pet, all different: a cat, a dog, a fish and a bird. Clues:\n' + '\n'.join('- ' + t for t, _ in clues) +
            '\nWho owns the fish?' + SUFFIX, who)


def modpow():
    a, e, m = rng.randint(3, 9), rng.randint(80, 220), rng.choice([11, 13, 17, 19, 23, 29])
    return f'What is the remainder when {a}^{e} is divided by {m}?' + SUFFIX, str(pow(a, e, m))


def count():
    n, a, b = rng.randint(300, 900), *rng.sample([3, 4, 5, 6, 7], 2)
    k = sum(1 for i in range(1, n + 1) if (i % a == 0) != (i % b == 0))
    return f'How many integers from 1 to {n} (inclusive) are divisible by {a} or by {b}, but not by both?' + SUFFIX, str(k)


def strops():
    w = ''.join(rng.choice('abcdefghijklmnopqrstuvwxyz') for _ in range(9))
    s = w[::-1]
    s = ''.join(c for c in s if c not in 'aeiou')
    s = ''.join(c * 2 for c in s).upper()
    return (f'Start with the word "{w}". Apply, in order: (1) reverse it; (2) delete every vowel (a, e, i, o, u); (3) double every remaining letter; '
            '(4) write it in uppercase. What is the final string?' + SUFFIX, s)


CODE_TESTS = [('(()', 2), (')()())', 4), ('', 0), ('()(())', 6), ('(()()', 4), ('())((())', 4)]
CODE_PROMPT = ('Write a Python function `longest_valid(s)` that takes a string of only "(" and ")" and returns the length of the longest substring '
               'that is a well-formed (balanced) parentheses sequence. For example longest_valid(")()())") is 4. Reply with the function in one ```python block and nothing else.')


def check_code(text, asserts=None):
    m = re.findall(r'```(?:python)?\n(.*?)```', text, re.S)
    if not m:
        return False
    asserts = asserts or [f'assert longest_valid({s!r}) == {want}' for s, want in CODE_TESTS]
    src = m[-1] + '\n' + '\n'.join(asserts) + '\nprint("ok")\n'
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 't.py')
        open(p, 'w', encoding='utf-8').write(src)
        try:
            r = subprocess.run([sys.executable, '-I', p], capture_output=True, text=True, timeout=10, cwd=d)
        except subprocess.TimeoutExpired:
            return False
        return r.stdout.strip().endswith('ok')


TOOLS = [{'type': 'function', 'function': {'name': n, 'description': d, 'parameters': {'type': 'object', 'properties': {k: {'type': 'string'} for k in ps}, 'required': ps[:1]}}}
         for n, d, ps in [('list_files', 'List the files of the project', ['path']), ('grep', 'Search the project for a pattern', ['pattern', 'path']),
                          ('read_file', 'Read a file', ['path']), ('edit_file', 'Replace oldText with newText in a file', ['path', 'oldText', 'newText'])]]
WORDS = 'core net api util model view store cache auth billing report export import sync queue worker config logging metrics parser render schema search session task user'.split()
EXTS = ['py', 'py', 'py', 'json', 'md', 'yaml', 'txt', 'toml']


def agent(i):
    sym, target, wrapper, caller, test, defline, complaint = [
        ('format_invoice_total', 'src/billing/money.py', 'src/legacy/money_compat.py', 'src/api/invoices.py', 'tests/test_money.py', 'def format_invoice_total(amount, currency="USD"):',
         'format_invoice_total prints 1,234.5 where it should print 1,234.50. Please fix it.'),
        ('parse_retry_after', 'src/net/http_util.py', 'src/net/__init__.py', 'src/worker/fetcher.py', 'tests/test_http_util.py', 'def parse_retry_after(value, now=None):',
         'parse_retry_after returns a wrong delay when the header holds a date instead of a number of seconds. Please fix it.'),
        ('slugify_title', 'src/content/text.py', 'src/content/__init__.py', 'src/export/markdown.py', 'tests/test_text.py', 'def slugify_title(title, max_len=60):',
         'slugify_title keeps a trailing dash when the title is cut at max_len. Please fix it.')][i]
    paths = set()
    while len(paths) < 1100:
        d1, d2 = rng.choice(WORDS), rng.choice(WORDS)
        paths.add(f'{rng.choice(["src", "src", "tests", "docs", "scripts"])}/{d1}/{d2}_{rng.choice(WORDS)}.{rng.choice(EXTS)}')
    paths |= {target, wrapper, caller, test}
    tree = '\n'.join(sorted(paths))
    hits = f'{target}:{rng.randint(40, 140)}:{defline}\n{wrapper}:{rng.randint(1, 9)}:from {target[4:-3].replace("/", ".")} import {sym}  # noqa re-export\n' \
           f'{caller}:{rng.randint(20, 90)}:    value = {sym}(item)\n{test}:{rng.randint(10, 60)}:def test_{sym}():'
    msgs = [{'role': 'system', 'content': 'You are ShadowZero, a coding agent with file tools, working in the project folder C:\\work\\app.'},
            {'role': 'user', 'content': complaint},
            {'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'c1', 'type': 'function', 'function': {'name': 'list_files', 'arguments': json.dumps({'path': '.'})}}]},
            {'role': 'tool', 'tool_call_id': 'c1', 'content': tree},
            {'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'c2', 'type': 'function', 'function': {'name': 'grep', 'arguments': json.dumps({'pattern': sym, 'path': '.'})}}]},
            {'role': 'tool', 'tool_call_id': 'c2', 'content': hits}]
    return msgs, target


def zebra():
    """Five houses in a row, three attributes each (nationality, pet, drink); clues are added until the solution is unique."""
    cats = {'nat': ['Brit', 'Swede', 'Dane', 'Norwegian', 'German'], 'pet': ['dog', 'bird', 'cat', 'horse', 'fish'], 'drink': ['tea', 'coffee', 'milk', 'beer', 'water']}
    who = {'nat': lambda v: f'the {v}', 'pet': lambda v: f'the {v} owner', 'drink': lambda v: f'the {v} drinker'}
    names = list(cats)
    perms = list(itertools.permutations(range(5)))
    sol = {c: rng.sample(range(5), 5) for c in names}   # sol[c][i]: the house (0-4, left to right) of the i-th value of attribute c
    clues = []

    def add():
        a, b = rng.sample(names, 2)
        i, j = rng.randrange(5), rng.randrange(5)
        ha, hb = sol[a][i], sol[b][j]
        X, Y = who[a](cats[a][i]), who[b](cats[b][j])
        cap = lambda s: s[0].upper() + s[1:]
        use = frozenset([a, b])
        if ha == hb:
            clues.append((cap(f'{X} lives in the same house as {Y}.'), use, lambda A, a=a, b=b, i=i, j=j: A[a][i] == A[b][j]))
        elif ha + 1 == hb:
            clues.append((cap(f'{X} lives immediately to the left of {Y}.'), use, lambda A, a=a, b=b, i=i, j=j: A[a][i] + 1 == A[b][j]))
        elif abs(ha - hb) == 1:
            clues.append((cap(f'{X} lives next to {Y}.'), use, lambda A, a=a, b=b, i=i, j=j: abs(A[a][i] - A[b][j]) == 1))
        elif rng.random() < 0.5:
            clues.append((cap(f'{X} does not live next to {Y}.'), use, lambda A, a=a, b=b, i=i, j=j: abs(A[a][i] - A[b][j]) != 1))
        else:
            k = rng.choice([h for h in range(5) if h != ha])
            clues.append((cap(f'{X} does not live in house {k + 1}.'), frozenset([a]), lambda A, a=a, i=i, k=k: A[a][i] != k))

    def count(limit=2):
        c1 = [f for _, u, f in clues if u <= {'nat'}]
        c2 = [f for _, u, f in clues if u <= {'nat', 'pet'} and not u <= {'nat'}]
        c3 = [f for _, u, f in clues if not u <= {'nat', 'pet'}]
        found = 0
        for pn in perms:
            A = {'nat': pn}
            if not all(f(A) for f in c1):
                continue
            for pp in perms:
                A['pet'] = pp
                if not all(f(A) for f in c2):
                    continue
                for pd in perms:
                    A['drink'] = pd
                    if all(f(A) for f in c3):
                        found += 1
                        if found >= limit:
                            return found
        return found
    for _ in range(14):
        add()
    while count() != 1:
        add()
    # the solution is unique, so the clues (all true of `sol`) pin it down
    fish_house = sol['pet'][4]
    answer = next(cats['nat'][i] for i in range(5) if sol['nat'][i] == fish_house)
    return ('Five houses stand in a row, numbered 1 to 5 from left to right. Each house has a different nationality of owner (Brit, Swede, Dane, Norwegian, German), '
            'a different pet (dog, bird, cat, horse, fish) and a different drink (tea, coffee, milk, beer, water). Clues:\n' + '\n'.join('- ' + t for t, _, _ in clues) +
            '\nWhich nationality owns the fish?' + SUFFIX, answer)


def digits():
    s = rng.randint(12, 18)
    k = sum(1 for n in range(100, 1000) if len(set(str(n))) == 3 and sum(map(int, str(n))) == s)
    return f'How many three-digit numbers (100 to 999) have three different digits that add up to {s}?' + SUFFIX, str(k)


def letters():
    word = rng.choice(['ALABAMA', 'BANANAS', 'COMMITTEE', 'TENNESSEE', 'MISSISSIPPI', 'BOOKKEEPER'])
    from functools import lru_cache
    letters_ = sorted(set(word))
    start = tuple(word.count(c) for c in letters_)

    @lru_cache(None)
    def ways(counts, last):
        if sum(counts) == 0:
            return 1
        t = 0
        for k, c in enumerate(counts):
            if c and k != last:
                nxt = list(counts)
                nxt[k] -= 1
                t += ways(tuple(nxt), k)
        return t
    return f'How many distinct arrangements of the letters of the word {word} have no two identical letters next to each other?' + SUFFIX, str(ways(start, -1))


def prob():
    from fractions import Fraction
    r, b, g = rng.randint(3, 6), rng.randint(3, 6), rng.randint(3, 6)
    marbles = ['R'] * r + ['B'] * b + ['G'] * g
    total = hit = 0
    for combo in itertools.combinations(range(len(marbles)), 4):
        total += 1
        hit += len({marbles[i] for i in combo}) == 2
    f = Fraction(hit, total)
    return (f'A bag holds {r} red, {b} blue and {g} green marbles. Four marbles are drawn at random without replacement. What is the probability that exactly two '
            'different colours are among the four? Give a reduced fraction a/b.' + SUFFIX, f'{f.numerator}/{f.denominator}')


REGEX_PROMPT = ('Write a Python function `is_match(s, p)` that returns True when the whole string s matches the pattern p, where "." matches any single character and '
                '"*" matches zero or more of the element before it (so "a*" is zero or more a, and ".*" is anything). For example is_match("aab", "c*a*b") is True. '
                'Reply with the function in one ```python block and nothing else.')
REGEX_CASES = [('aa', 'a'), ('aa', 'a*'), ('ab', '.*'), ('aab', 'c*a*b'), ('mississippi', 'mis*is*p*.'), ('mississippi', 'mis*is*ip*.'), ('', 'a*'), ('', ''), ('a', ''),
               ('ab', '.*c'), ('aaa', 'a*a'), ('abcd', 'd*'), ('aaa', 'ab*a*c*a'), ('bbbba', '.*a*a')]
MERGE_PROMPT = ('This Python function should merge overlapping intervals, where intervals that only touch (for example [1, 3] and [3, 5]) also count as overlapping. '
                'It returns a sorted list of [start, end] lists. It is wrong. Fix it and reply with the whole corrected function in one ```python block and nothing else.\n\n'
                '```python\ndef merge(intervals):\n    intervals.sort()\n    out = [intervals[0]]\n    for s, e in intervals[1:]:\n        if s < out[-1][1]:\n'
                '            out[-1][1] = e\n        else:\n            out.append([s, e])\n    return out\n```')


def merge_ref(iv):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


MERGE_CASES = [[], [[1, 3], [3, 5]], [[1, 10], [2, 3]], [[5, 6], [1, 2], [2, 4]], [[1, 4], [0, 4]], [[1, 4], [0, 1]], [[2, 3], [4, 5], [6, 7]], [[1, 5], [2, 3], [4, 8], [9, 10]],
               [[0, 0]], [[3, 4], [1, 2], [2, 3]]]


def hard_tasks():
    out = []
    for kind, gen in [('zebra', zebra), ('digits', digits), ('letters', letters), ('prob', prob)]:
        q, a = gen()
        out.append({'kind': kind, 'messages': [{'role': 'user', 'content': q}], 'tools': None, 'want': a})
    out.append({'kind': 'code2', 'messages': [{'role': 'user', 'content': REGEX_PROMPT}], 'tools': None, 'want': None,
                'asserts': [f'assert is_match({s!r}, {p!r}) == {re.fullmatch(p, s) is not None}' for s, p in REGEX_CASES]})
    out.append({'kind': 'debug', 'messages': [{'role': 'user', 'content': MERGE_PROMPT}], 'tools': None, 'want': None,
                'asserts': [f'assert [list(x) for x in merge({c!r})] == {merge_ref(c)!r}' for c in MERGE_CASES]})
    for n, t in enumerate(out):
        t['seed'] = 2000 + n + 100 * SHIFT
    return out


def tasks():
    if SET == 'hard':
        return hard_tasks()
    out = []
    for kind, gen in [('word', word1), ('word', word2), ('puzzle', puzzle), ('modpow', modpow), ('count', count), ('string', strops)]:
        q, a = gen()
        out.append({'kind': kind, 'messages': [{'role': 'user', 'content': q}], 'tools': None, 'want': a})
    out.append({'kind': 'code', 'messages': [{'role': 'user', 'content': CODE_PROMPT}], 'tools': None, 'want': None})
    for i in range(3):
        m, target = agent(i)
        out.append({'kind': 'agent', 'messages': m, 'tools': TOOLS, 'want': target})
    for n, t in enumerate(out):
        t['seed'] = 1000 + n
    return out


def ask(task, effort):
    body = {'messages': task['messages'], 'stream': True, 'reasoning_effort': effort, 'chat_template_kwargs': {'enable_thinking': effort != 'off'},
            'seed': task['seed']}
    body.update(SAMPLING)
    if task['tools']:
        body['tools'] = task['tools']
    req = urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
    t0 = time.time()
    first = None
    think_chunks = think_chars = 0
    content, calls, timings, finish, budget_hit = [], {}, {}, None, False
    with urllib.request.urlopen(req, timeout=1200) as r:
        for raw in r:
            line = raw.decode('utf-8', 'replace').strip()
            if not line.startswith('data: '):
                continue
            if line == 'data: [DONE]':
                break
            j = json.loads(line[6:])
            if j.get('timings'):
                timings = j['timings']
            for ch in j.get('choices') or []:
                if ch.get('finish_reason'):
                    finish = ch['finish_reason']
                d = ch.get('delta') or {}
                if d.get('reasoning_content'):
                    think_chunks += 1
                    think_chars += len(d['reasoning_content'])
                    if 'That is enough thinking' in d['reasoning_content']:
                        budget_hit = True
                if d.get('content'):
                    content.append(d['content'])
                    if first is None and d['content'].strip():
                        first = time.time() - t0
                for tc in d.get('tool_calls') or []:
                    c = calls.setdefault(tc.get('index', 0), {'name': '', 'args': ''})
                    f = tc.get('function') or {}
                    c['name'] += f.get('name') or ''
                    c['args'] += f.get('arguments') or ''
                    if first is None:
                        first = time.time() - t0
    total = time.time() - t0
    text = ''.join(content)
    if 'That is enough thinking' in text:
        budget_hit = True
    return {'text': text, 'calls': list(calls.values()), 'think_chunks': think_chunks, 'think_chars': think_chars, 'first_s': first if first is not None else total,
            'total_s': total, 'finish': finish, 'timings': timings, 'budget_hit': budget_hit}


def grade(task, res):
    text = res['text']
    if task['kind'] in ('code', 'code2', 'debug'):
        return check_code(text, task.get('asserts'))
    if task['kind'] == 'agent':
        calls = [(c['name'], c['args']) for c in res['calls']]
        calls += [(m[0], m[1]) for m in re.findall(r'<function=([\w.-]+)>(.*?)</function>', text, re.S)]
        if not calls:
            return False
        name, args = calls[0]
        return name in ('read_file', 'edit_file', 'replace_lines') and task['want'] in args.replace('\\/', '/').replace('\\\\', '/')
    m = re.findall(r'ANSWER:\s*(.+)', text)
    if not m:
        return False
    got = m[-1].strip().strip('*`" .').replace(',', '')
    return got.lower() == task['want'].lower()


def main():
    ts = tasks()
    results = []
    for effort in LEVELS:
        for n, t in enumerate(ts):
            try:
                res = ask(t, effort)
                ok = grade(t, res)
            except Exception as e:  # a timeout or a dropped connection counts as a miss and is shown
                res, ok = {'text': '', 'calls': [], 'think_chunks': 0, 'think_chars': 0, 'first_s': 0, 'total_s': 0, 'finish': 'error: %s' % e, 'timings': {}, 'budget_hit': False}, False
            row = {'effort': effort, 'n': n, 'kind': t['kind'], 'ok': ok, 'think_tokens': res['think_chunks'], 'think_chars': res['think_chars'], 'first_s': round(res['first_s'], 1),
                   'total_s': round(res['total_s'], 1), 'finish': res['finish'], 'budget_hit': res['budget_hit'] or res['think_chunks'] >= BUDGET.get(effort, 10 ** 9) - 30, 'reply_head': res['text'][:120],
                   'calls': [c['name'] for c in res['calls']]}
            results.append(row)
            print('%-6s %2d %-6s %-4s think %5d tok  first %6.1fs  total %6.1fs  %s%s' % (effort, n, t['kind'], 'ok' if ok else 'MISS', row['think_tokens'], row['first_s'],
                  row['total_s'], row['finish'], '  [budget hit]' if row['budget_hit'] else ''), flush=True)
            json.dump(results, open(OUT, 'w'), indent=1)
    print('\nlevel    right | thinking tokens: mean  median  max | seconds to first action: mean  max | seconds in all: mean  max | budget hit')
    for effort in LEVELS:
        r = [x for x in results if x['effort'] == effort]
        th = [x['think_tokens'] for x in r]
        print('%-8s %2d/%-2d |                  %5.0f  %5.0f %5d |                         %5.1f %5.1f |                  %5.1f %5.1f | %d' % (
            effort, sum(x['ok'] for x in r), len(r), statistics.mean(th), statistics.median(th), max(th), statistics.mean(x['first_s'] for x in r), max(x['first_s'] for x in r),
            statistics.mean(x['total_s'] for x in r), max(x['total_s'] for x in r), sum(x['budget_hit'] for x in r)))


if __name__ == '__main__':
    main()

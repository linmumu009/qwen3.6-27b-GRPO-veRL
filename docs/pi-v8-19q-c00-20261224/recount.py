"""Count repeat onsets in the three archived PI v8 tasks. Read only IDs and metadata.

Run on machine 05 with python3 -B <this file> Q OUT. Q is the 19-question run
directory next to the three-question replay. OUT receives only derived counts.
"""
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from tokenizers import Tokenizer


MODELS = ('sft', 'v130', 'v140', 'v170')
CASES = ('0854', '0990', '0862')


def read(path):
    return json.loads(path.read_bytes())


def emit(dst, name, data):
    with (dst / (name + '.csv')).open('w', encoding='utf-8', newline='') as fp:
        out = csv.DictWriter(fp, fieldnames=data[0], lineterminator='\n')
        out.writeheader()
        out.writerows(data)


def load(q, replay, record, digest):
    m, k, i = (record[f] for f in ('model', 'case', 'i'))
    name = f'{k}_base_{i}.json'
    if m == 'v140':
        r = read(q / 'q18/results' / ('F_' + name))
        assert r['batch'] == 'F' and r['key'] == k + '_base'
        assert r['check'] == digest and r['seed'] == 2312000 + int(i)
    else:
        r = read(replay / 'results' / m / name)
        alt = replay / 'results' / ('more' + m) / (m + '_' + name)
        assert alt.is_file() == bool(int(record['resumed']))
        if alt.is_file():
            old, r = r, read(alt)
            assert old['reason'] == 'unsupported' and len(old['turns']) <= len(r['turns'])
            for t, u in zip(old['turns'], r['turns']):
                assert t['a'] == u['a'] and ('fb' not in t or t['fb'] == u['fb'])
        assert r['k'] == k and r['tag'] == 'base'
    assert r['i'] == int(i) and r['reason'] == record['stop']
    assert r['n'] == int(record['n']) == sum(len(t['a']) for t in r['turns'])
    return [t['a'] for t in r['turns']]


def onset(rounds, tk):
    """Use unmodified generated IDs for thoughts. Report first hit, with no future filter."""
    end = tk.token_to_id('</think>')
    position = 0
    result = {s: 0 for s in ('t2', 't3', 't5', 'cmd2', 'cmd3')}
    seen = Counter()
    first_round = 0
    follow = 'none'
    first_command = ''
    first_command_round = 0
    first_command_kind = 'none'
    next_command = 'none'
    repeated_in_window = 0
    clean_close = 0
    for num, ids in enumerate(rounds, 1):
        length = ids.index(end) if end in ids else len(ids)
        occ = defaultdict(list)
        for j in range(12, length + 1):
            seq = tuple(ids[j - 12:j])
            offsets = occ[seq]
            if offsets and j - offsets[-1] < 12:
                continue
            offsets.append(j)
            f = 't' + str(len(offsets))
            if f in result and not result[f]:
                result[f] = position + j
                if f == 't2':
                    first_round = num
                    mark, phrase = j, seq
        if num == first_round:
            times = occ[phrase]
            # Only count an exact third copy of the first doubled span within 256 tokens.
            # If generation finishes the thought first, normal termination is observable.
            again = len(times) >= 3 and times[2] - mark <= 256
            ended = end in ids and length + 1 - mark <= 256
            censored = end not in ids and length - mark < 256
            follow = ('third' if again else 'closed' if ended else
                      'censored' if censored else 'ongoing')
            repeated_in_window = int(any(len(t) >= 3 and t[2] <= mark + 256 for t in occ.values()))
            clean_close = int(ended and not repeated_in_window)
        decoded = tk.decode(ids, skip_special_tokens=False)
        for mat in re.finditer(r'<parameter=command>(.*?)</parameter>', decoded, re.S):
            cmd = mat[1].strip()
            if first_command and next_command == 'none':
                next_command = 'same' if cmd == first_command else 'different'
            seen[cmd] += 1
            key = 'cmd' + str(seen[cmd])
            if key not in result or result[key]:
                continue
            # Locate the ID that closes a complete parameter, even in a truncated call.
            target = decoded[:mat.end()]
            lo, hi = 1, len(ids)
            while lo < hi:
                mid = (lo + hi) // 2
                if tk.decode(ids[:mid], skip_special_tokens=False).startswith(target):
                    hi = mid
                else:
                    lo = mid + 1
            result[key] = position + lo
            if key == 'cmd2':
                first_command = cmd
                first_command_round = num
                first_command_kind = 'within' if sum(
                    1 for m in re.finditer(r'<parameter=command>(.*?)</parameter>',
                                           target, re.S) if m[1].strip() == cmd
                ) > 1 else 'across'
        position += len(ids)
    result.update(t2_round=first_round, t2_next256=follow,
                  any_third_256=repeated_in_window, closed_clean_256=clean_close,
                  cmd2_round=first_command_round, cmd2_kind=first_command_kind,
                  next_command=next_command)
    return result


def main(q, dst):
    replay = q.parent / 'pi-v8-three-replay-20261223-01'
    tk = Tokenizer.from_file(str(q / 'q18/weights/hf_140/tokenizer.json'))
    with (q / 'q18/b07/runs.csv').open(encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    entry = read(q / 'q18/work/data.json')
    common = read(replay / 'work/in.json')
    dig = {}
    for k in CASES:
        x = k + '_base'
        assert entry[x] == common[x]
        dig[k] = hashlib.sha256(json.dumps(entry[x]).encode()).hexdigest()
    data = {}
    for r in rows:
        m, k, i = r['model'], r['case'], int(r['i'])
        turns = load(q, replay, r, dig[k])
        a = onset(turns, tk)
        a.update(model=m, case=k, i=i, n=int(r['n']), stop=r['stop'],
                 result=r['result'], b07=int(r['hit_token']), first=r['first'])
        assert bool(a['cmd2']) == (int(r['peak_cmd']) >= 2)
        assert not a['cmd3'] or a['cmd3'] > a['cmd2']
        assert not a['t5'] or a['t5'] > a['t3'] > a['t2'] > 0
        data[m, k, i] = a
    assert len(rows) == len(data) == 384
    for k in CASES:
        for i in range(32):
            group = [data[m, k, i] for m in MODELS]
            for a in group:
                a['shortest'] = min(b['n'] for b in group)
                a['covered'] = int(all(b['result'] != 'unknown' for b in group))
                a['weak'] = min([j for j in [a['t2'], a['cmd2']] if j] or [0])
                a['strong'] = min([j for j in [a['t5'], a['cmd2']] if j] or [0])
    dst.mkdir(parents=True, exist_ok=True)
    emit(dst, 'onsets', list(data.values()))
    summarize(data, dst)


def summarize(data, dst):
    """Compare same tasks and seeds jointly, excluding unknowns only in the coverage view."""
    import numpy as np

    # Each resampled index brings the same three fixed tasks and all four models.
    rng = np.random.default_rng(241224)
    weights = rng.multinomial(32, [1 / 32] * 32, size=20000)
    reports, compare = [], []
    for selected, cases in [('all', CASES), *((k, [k]) for k in CASES), ('covered', CASES)]:
        for window in ('full', 'shortest', '512', '1024'):
            matrices = {}
            for m in MODELS:
                counts = defaultdict(lambda: np.zeros(32, dtype=np.int64))
                for k in cases:
                    for i in range(32):
                        r = data[m, k, i]
                        if selected == 'covered' and not r['covered']:
                            continue
                        end = (r['n'] if window == 'full' else
                               r['shortest'] if window == 'shortest' else min(int(window), r['n']))
                        counts['N'][i] += 1
                        counts['tokens'][i] += end
                        for f in ('t2', 't3', 't5', 'cmd2', 'cmd3', 'weak', 'strong', 'b07'):
                            counts[f][i] += int(0 < r[f] <= end)
                        # The selection window applies only to onset. Then observe up to
                        # 256 tokens of the same thought, even after the selection window.
                        if 0 < r['t2'] <= end:
                            counts['after2_256'][i] += int(r['t2_next256'] != 'censored')
                            counts['same3_256'][i] += int(r['t2_next256'] == 'third')
                            counts['other3_256'][i] += int(r['any_third_256']
                                                         and r['t2_next256'] != 'third')
                            counts['closed_256'][i] += int(r['t2_next256'] == 'closed')
                            counts['clean_256'][i] += r['closed_clean_256']
                        for f in ('after2_256', 'same3_256', 'other3_256', 'closed_256', 'clean_256'):
                            counts[f][i] += 0
                totals = {f: int(v.sum()) for f, v in counts.items()}
                assert totals['after2_256'] == totals['t2']
                reports.append(dict(scope=selected, window=window, model=m, **totals))
                matrices[m] = counts
            if selected not in ('all', 'covered'):
                continue
            for a, b in [('sft', 'v170'), ('v140', 'v170')]:
                for var in ('t2', 't3', 't5', 'cmd2', 'cmd3', 'weak', 'strong', 'b07',
                            'same3_256', 'closed_256', 'clean_256'):
                    denom = 'after2_256' if var.endswith('_256') else 'N'
                    row = dict(scope=selected, window=window, before=a, after=b, metric=var)
                    reps, obs = [], []
                    for m, label in [(a, 'a'), (b, 'b')]:
                        x, n = matrices[m][var], matrices[m][denom]
                        row[label], row[label + '_n'] = int(x.sum()), int(n.sum())
                        obs.append(x.sum() / n.sum())
                        den = weights @ n
                        reps.append((weights @ x) / np.where(den, den, np.nan))
                    lo, hi = np.nanquantile((reps[1] - reps[0]) * 100, [.025, .975])
                    row.update(diff_pp=round(float((obs[1] - obs[0]) * 100), 2),
                               low=round(float(lo), 2), high=round(float(hi), 2))
                    compare.append(row)
    emit(dst, 'counts', reports)
    emit(dst, 'comparisons', compare)


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))

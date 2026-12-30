"""Post hoc check of Table 9 with v4 excluded. Uses only archived decision rates."""
from pathlib import Path
from statistics import mean
import json


def accuracy(rows, versions, encoder):
    """Weight each revision equally after averaging over its available splits."""
    values = []
    for version in versions:
        subset = [r for r in rows if r['policy'].startswith(f'v{version}_')]
        if encoder:
            assert len(subset) == 5 and {r['seed'] for r in subset} == set(range(5, 10))
        else:
            assert len(subset) == 1
        values.append(mean(r['correct'] for r in subset))
    return 100 * mean(values)


def main():
    results = Path(__file__).resolve().parents[1] / 'results'
    records = json.loads((results / 'ft/test.json').read_text())
    guards = json.loads((results / 'dynaguard/test_records.json').read_text())
    for corpus in ('thai', 'nemotron'):
        print(corpus, 'accuracy (%)')
        for model in ('e5', 'distilmbert', 'mmbert', 'DynaGuard-1.7B', 'Kev-0.8B'):
            encoder = model in ('e5', 'distilmbert', 'mmbert')
            if encoder:
                data = [r for r in records if r['set'] == corpus and r['stage'] == 'tuned'
                        and r['rows'] == 'all' and r['det'] == model and r['arm'] == 'facts_rules']
            else:
                data = [r for r in guards if r['set'] == corpus and r['model'] == model]
            all_versions, without_v4, v4 = (accuracy(data, v, encoder) for v in ('12345', '1235', '4'))
            print(f"{model:16} all {all_versions:6.2f}    excluding v4 {without_v4:6.2f}    v4 {v4:6.2f}")


if __name__ == '__main__':
    main()

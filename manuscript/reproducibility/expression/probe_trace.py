"""Check full-fit overlap and recurrence of either CA12 probe (Table S47).

Usage from expression/ after train_adaptive.py: python -B probe_trace.py run
Reads only the 'chosen' fields. No outcomes or test data are used.
"""
from pathlib import Path
import argparse
import json

PAIR = {'204508_s_at', '215867_x_at'}

def trace(panels):
    result = {}
    for name, fits in panels.items():
        if len(fits) != 6:
            raise ValueError('Expected one full fit and five refits')
        full = fits[0]
        refits = fits[1:]
        out = {
            'size_only_shared': len(set(full['adaptive']) & set(full['random'])),
            'grouped_and_adaptive_shared':len(set(full['adaptive']) & set(full['grouped_seed'])),
            'size_only_identical_refits':sum(set(r['random'])==set(r['adaptive']) for r in refits)
        }
        for method in ('grouped_seed', 'adaptive'):
            out[method+'_any_CA12'] = sum(bool(PAIR & set(r[method])) for r in refits)
            for probe in sorted(PAIR):
                out[method+'_'+probe] = sum(probe in r[method] for r in refits)
        result[name]=out
    return result

def verify(result):
    ref=Path(__file__).resolve().parent/'reference'/'probe_trace.json'
    if result!=json.loads(ref.read_bytes()):
        raise ValueError('Rebuilt summary differs from the recorded trace')
    print('Verified probe-level and gene-symbol summaries for both Hatzis analyses.')

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('training_folder',type=Path)
    args=cli.parse_args()
    panels={name:[json.loads((args.training_folder / f'{name}_{i}.json').read_bytes())['chosen']
                  for i in range(6)] for name in ('hatzis','hatzis_no_esr1')}
    result=trace(panels)
    print(json.dumps(result, indent=2))
    verify(result)


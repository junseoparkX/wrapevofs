"""Save both synthetic branches from the same training inputs, then verify the records."""
from rules import *
import sys,subprocess
if __name__=='__main__':
    folder=Path(sys.argv[1])
    assert __debug__
    for k in ['start','vote']:
        subprocess.run([sys.executable,'-B',str(ROOT/'panel_example.py'),'--out',str(folder/k),'--rule',k],check=True)
    a,b=[read(folder/k/'decision.json') for k in ['start','vote']]
    for k in ['screen','grouped_seed','scenario','replicate','representatives']:assert a[k]==b[k]
    assert b['rescoring_seed']==342 and a['panel']==b['grouped_seed']
    print('Branch',b['mode'],'candidate codes',b['panel_codes'],'common initial panel',a['panel'])

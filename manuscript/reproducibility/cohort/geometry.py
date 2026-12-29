"""Check the proposition and the observed winners on public GSE7390 records."""
from pathlib import Path
from collections import Counter
from fractions import Fraction
from itertools import combinations
import sys,json
def verify(root):
    out=Counter()
    for f in json.loads((root/'bank_audit.json').read_bytes()):
        out[f['automatic_branch']]+=1
        for b in f['banks']:
            op=b['operator']
            D=b['distance']
            if op!='single':continue
            s=b['dev']; m=b['code']; e=[i for i,t in enumerate(s) if max(s)-t<=.01]
            c=Counter(m[i] for i in e)
            n={i:sum(D[i][j]==1 for j in e) for i in c}
            T={i:sum(8-D[i][j] for j in e) for i in c}
            J={i:sum(Fraction(8-D[i][j],8+D[i][j]) for j in e) for i in c}
            for i,j in combinations(c,2):
                assert max(D[i])<=2
                assert (J[i]>J[j])==((T[i],c[i])>(T[j],c[j]))
                assert (J[i]==J[j])==((T[i],c[i])==(T[j],c[j]))
            h=b['indices']['run']
            assert J[h]==max(J.values()) and T[h]==max(T.values())
            exception=(len(e)==5 and max(c.values())==2 and any(c[i]==1 and n[i]==4 for i in c)
                       and all(n[i]==1 for i in c if c[i]==2))
            assert (c[h]<max(c.values()))==exception
            label='cv' if f['repeat']<3 else 'site'
            out[label+'_single']+=1
            out[label+'_exception']+=int(exception)
    assert out['cv_single']==200 and out['site_single']==100
    print(json.dumps(out,indent=2))
if __name__=='__main__':verify(Path(sys.argv[1] if len(sys.argv)>1 else 'results'))


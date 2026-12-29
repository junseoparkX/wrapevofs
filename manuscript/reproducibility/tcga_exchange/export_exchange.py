"""Convert the locked training records into anonymous within-bank distances
and aggregate pairwise overlap counts. No participant data in these files.
"""
from train_exchange import *
from itertools import combinations,product
def main():
    seal=read(HERE/'decision_lock.json')
    assert read(HERE/'protocol.json')==provenance()
    assert seal['inputs']==sha(HERE/'protocol.json')
    check(P,seal['files'])
    output=HERE/'public'
    output.mkdir(exist_ok=True)
    banks=[]; sets={};overlaps=[]
    for i,(r,f,b) in enumerate(keys):
        trained=read(record(i))
        baseline=read(PRIOR/'control_private'/f'c{i}.json')
        assert trained['key']==baseline['key']==[r,f,b]
        for new,oldrow in zip(trained['rows'][1:],baseline['rows'][1:]):
            assert new['first']==oldrow['first']
            for op,row,sel in [('double',new,new['selection']),('single',oldrow,new['single'])]:
                start=set(sel['start'])
                masks=list(map(set,row['masks']))
                k=len(start)
                assert all(len(x)==k for x in masks)
                ids=[masks.index(x) for x in masks]
                dist=[[len(x-y) for y in masks] for x in masks]
                ds=[len(x-start) for x in masks]
                assert all(d in (0,1 if op=='single' else 2) for d in ds)
                first=new['first']
                choice={m:masks.index(set(sel[m])) for m in RULES if m!='start'}
                banks.append(dict(operator=op,repeat=r,fold=f,screen=b,first=first,k=k,panel=ids,
                                  distance=dist,start_distance=ds,scores=row['scores'],selection=choice))
                for m in RULES:sets[op,m,r,f,b,first]=set(sel[m])
    for op,m,r,b in product(['double','single'],RULES,[1,2],plan['screens']):
        def add(kind,fixed,left,right,x,y):
            overlaps.append([kind,op,m,r,b,fixed,left,right,len(x&y),len(x|y)])
        for f in range(1,6):
            for s,t in combinations(FIRST[1:],2):
                add('seed',f,s,t,sets[op,m,r,f,b,s],sets[op,m,r,f,b,t])
        for s in FIRST[1:]:
            for f,g in combinations(range(1,6),2):
                add('fold',s,f,g,sets[op,m,r,f,b,s],sets[op,m,r,g,b,s])
    assert len(overlaps)==69000 and len(banks)==1200
    save(output/'banks.json',banks)
    pd.DataFrame(overlaps,columns='comparison operator rule repeat screen fixed left right intersection union'.split()).to_csv(output/'pairs.csv',index=False)
    print(now(),'Anonymous training records:',len(banks),len(overlaps),flush=True)
if __name__=='__main__':main()


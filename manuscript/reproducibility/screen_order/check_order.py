"""Rebuild TCGA Boruta-RF input order, Table S48. Run without -O."""
import csv,json
from pathlib import Path
HERE=Path(__file__).parent

def capped_columns(features,cap=100):
    """features is in matrix-column order or archived eligible table order.
    Rows are (column ID, ranking, confirmed, tentative). Python sort is stable.
    """
    eligible=[row for row in features if row[2] or row[3]]
    return [row[0] for row in sorted(eligible,key=lambda x:x[1])[:cap]]

def check():
    recorded=json.loads((HERE/'encoded.json').read_bytes())
    with (HERE/'boruta_counts.csv').open(encoding='utf-8-sig',newline='') as f:
        refs=[list(map(int,x)) for x in list(csv.reader(f))[1:]]
    assert [(row['repeat'],row['fold']) for row in recorded]==[(r,i) for r in [1,2] for i in range(1,6)]
    for t,expected in zip(recorded,refs,strict=True):
        table=t['rows']
        assert len(table)==len({x[0] for x in table})==t['recorded']
        assert all(x[2]==(x[4] or x[5]) for x in table)
        mask=[(x[0],x[1],x[4],x[5]) for x in table]
        cut=capped_columns(mask)
        assert len(cut)==100 and cut==[x[0] for x in table if x[3]]==t['prefix']
        rank=sorted(x[1] for x in table)[99]
        assert [t['repeat'],t['fold'],len(table),sum(x[4] for x in table),sum(x[5] for x in table),len(cut),rank,
                sum(x[1]==rank for x in table),sum(x[1]==rank and x[3] for x in table),1]==expected
        assert rank==1 and all(x[4] for x in table if x[3])
    assert capped_columns([('b',1,True,False),('a',1,True,False),('c',2,False,True)],2)==['b','a']
    print('Table S48: ordered Boruta-RF prefixes and selected flags match all ten saved inputs.')
if __name__=='__main__':check()

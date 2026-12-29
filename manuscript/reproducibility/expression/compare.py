from pathlib import Path
import argparse
import pandas as pd
root=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument("--out",type=Path,default=root/"run")
args=p.parse_args()
for filename,keys in [("summary.csv",["dataset","method"]),("paired.csv",["dataset","method","reference"])]:
    fresh=pd.read_csv(args.out/filename).set_index(keys).sort_index()
    ref=pd.read_csv(root/"reference"/filename).set_index(keys)
    assert fresh.index.is_unique and ref.index.is_unique and len(fresh)==18
    pd.testing.assert_frame_equal(fresh,ref.loc[fresh.index,fresh.columns],check_dtype=False,check_exact=False,rtol=0,atol=1e-12)
    print("Verified",len(fresh),filename,"rows")

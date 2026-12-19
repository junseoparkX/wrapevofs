from pathlib import Path
import pandas as pd
root=Path(__file__).resolve().parent
for name in ("summary.csv","scores.csv"):
    current=pd.read_csv(root/"run"/name)
    reference=pd.read_csv(root/"reference"/name)
    pd.testing.assert_frame_equal(current, reference, check_dtype=False, check_exact=False, rtol=0, atol=1e-12)
    print("Verified",len(current),name,"rows")

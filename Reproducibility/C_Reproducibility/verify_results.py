"""Verify the rerun against the originally supplied summaries."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
F=ROOT/'ICP_6x3_local_results'/'formal'
S=F.parent/'formal_supplement_v2'
raw=pd.read_csv(F/'replicates.csv'); four=pd.read_csv(S/'four_environment_replicates.csv')
assert len(raw)==13800 and raw.status.eq('ok').all() and not raw.duplicated(['model','strategy','n','r']).any()
assert len(four)==600 and four.status.eq('ok').all() and not four.duplicated(['strategy','r']).any()
assert raw.groupby(['model','strategy','n']).size().eq(300).all()
a=pd.read_csv(F/'summary.csv'); b=pd.read_csv(ROOT/'original_reference/ICP_6x3_Formal_Summary.csv')
keys=['model','strategy','n']; a=a.sort_values(keys).reset_index(drop=True); b=b.sort_values(keys).reset_index(drop=True)
columns=[x for x in a.columns if '_sec' not in x and x not in ['AllAttemptSeconds','AllICPSeconds']]
pd.testing.assert_frame_equal(a[columns],b[columns],check_exact=True)
c=pd.read_csv(F/'paired_contrasts.csv'); d=pd.read_csv(ROOT/'original_reference/ICP_6x3_Formal_Contrasts.csv')
pd.testing.assert_frame_equal(c,d,check_exact=True)
smoke=pd.read_csv(F/'smoke_checks.csv'); checks=pd.read_csv(S/'replay_checks.csv'); audit=pd.read_csv(F/'generator_audit.csv')
assert len(smoke)==46 and smoke.max_pvalue_difference.max()<1e-8
assert len(checks)==38 and checks.max_pvalue_error.max()<1e-8
assert audit[['max_mean_z','max_cov_z']].to_numpy().max()<8
report={'main_rows':len(raw),'four_environment_rows':len(four),'failed_rows':int((raw.status!='ok').sum()+(four.status!='ok').sum()),'formal_configurations':len(a),'non_timing_summary_columns_exact_match':len(columns),'contrasts_rows_exact_match':len(c),'contrasts_byte_identical':(F/'paired_contrasts.csv').read_bytes()==(ROOT/'original_reference/ICP_6x3_Formal_Contrasts.csv').read_bytes(),'smoke_checks':len(smoke),'smoke_max_pvalue_difference':float(smoke.max_pvalue_difference.max()),'replay_checks':len(checks),'replay_max_pvalue_difference':float(checks.max_pvalue_error.max()),'generator_audit_max_z':float(audit[['max_mean_z','max_cov_z']].to_numpy().max())}
(ROOT/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))

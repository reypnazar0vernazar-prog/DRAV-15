"""Regenerate numeric content of Figures 4–8; not a pixel-identical rendering."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]; R=ROOT/'results'; T=R/'transfer_full'; O=ROOT/'generated_figures'; O.mkdir(exist_ok=True)
def save(n):
    plt.tight_layout(); plt.savefig(O/f'Figure{n}_regenerated.png',dpi=600); plt.close()
b=pd.read_csv(R/'confirmatory_budget_metrics.csv')
for p in ['adaptive_DRAV','static_DRAV','source_disagreement','random']:
    x=b[b.policy==p].sort_values('budget'); plt.plot(x.budget,x.mean_regret,marker='o',label=p)
plt.xlabel('Verification budget'); plt.ylabel('Mean regret'); plt.legend(); save(4)
m=pd.read_csv(R/'confirmatory_policy_means_budget10.csv').sort_values('mean',ascending=False); plt.barh(m.policy,m['mean']); plt.xlabel('Mean regret'); save(5)
h=pd.read_csv(T/'WP2C_heldout_by_city.csv'); h.set_index('city')[['sel_adapt','sel_static']].plot.bar(); plt.ylabel('Mean regret'); save(6)
s=pd.read_csv(T/'WP2C_sensitivity_summary.csv'); labels=[]
for x in s.itertuples():
    labels.append(f'k={x.evsi_cap}, q={x.outage_prior}, shift={x.prior_logit_shift}, g={x.model_group_m}, sites={x.max_sites}')
plt.figure(figsize=(9,5)); plt.barh(labels,s.mean_gain); plt.xlabel('Static minus adaptive mean regret'); save(7)
r=pd.read_csv(T/'WP2C_sensitivity_results.csv'); r=r[(r.policy=='adaptive_DRAV')&(r.outage_prior==.08)&(r.prior_logit_shift==0)&(r.model_group_m==800)&(r.max_sites==80)]; v=r.groupby('evsi_cap').runtime_seconds.mean(); plt.plot(v.index,v.values,marker='o'); plt.xlabel('EVSI shortlist size'); plt.ylabel('Mean runtime (s)'); save(8)

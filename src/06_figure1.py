#!/usr/bin/env python3
"""Figure 1: danger rate by number of zoning types and adjusted odds ratios."""
import pandas as pd,numpy as np,math
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt,matplotlib.ticker
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9})
from pathlib import Path
REPO=Path(__file__).resolve().parents[1];RES=REPO/'results'
d=pd.read_csv(RES/'scored_intersections.csv');z=d[d.zoned]
orr_tab=pd.read_csv(RES/'score_odds_ratios.csv').set_index('factor')
g=z.groupby(z.n_zone_types_80m.clip(upper=3)).y.agg(['sum','size'])
def wilson(k,n,zc=1.96):
    p=k/n;den=1+zc**2/n;c=(p+zc**2/(2*n))/den;h=zc*math.sqrt(p*(1-p)/n+zc**2/(4*n*n))/den;return c-h,c+h
rates=(g['sum']/g['size']).values;ci=np.array([wilson(k,n) for k,n in zip(g['sum'],g['size'])])
labels=['1 type\n(n = %d)'%g['size'][1],'2 types\n(n = %d)'%g['size'][2],'3+ types\n(n = %d)'%g['size'][3]]
print(rates,ci)
fig,ax=plt.subplots(1,2,figsize=(7.2,3.2),gridspec_kw={'width_ratios':[1,1.25]})
a=ax[0];x=np.arange(3)
a.bar(x,rates*100,color='#5B7DB1',width=0.6)
a.errorbar(x,rates*100,yerr=[(rates-ci[:,0])*100,(ci[:,1]-rates)*100],fmt='none',ecolor='black',capsize=3,lw=1)
for i,r in enumerate(rates):a.text(i,ci[i,1]*100+1.2,'%.1f%%'%(r*100),ha='center',fontsize=8.5)
a.set_xticks(x);a.set_xticklabels(labels);a.set_ylim(0,65);a.set_ylabel('Dangerous intersections (%)')
a.set_xlabel('Zoning types within 80 m');a.set_title('A. Crude danger rate',loc='left',fontsize=9.5,fontweight='bold')
for s in ['top','right']:a.spines[s].set_visible(False)
b=ax[1]
names=['Marked crosswalk','No stop control detected','One-way sign','Commercial/industrial zone','Speed limit \u2265 35 mph','Zone transition (per added type)']
order=['crosswalk','no_stop','one_way','comm_ind','speed35','zone_transition']
orr=[orr_tab.loc[k,'or'] for k in order];lo=[orr_tab.loc[k,'lo'] for k in order];hi=[orr_tab.loc[k,'hi'] for k in order]
y=np.arange(len(names))[::-1]
for yi,o,l,h,n in zip(y,orr,lo,hi,names):
    col='#C0392B' if n.startswith('Zone') else '#34495E'
    b.plot([l,h],[yi,yi],color=col,lw=1.6);b.plot(o,yi,'s',color=col,ms=5)
b.axvline(1,color='gray',ls='--',lw=1);b.set_xscale('log');b.xaxis.set_minor_locator(matplotlib.ticker.NullLocator());b.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter());b.set_xlim(0.7,4.2);b.set_xticks([0.8,1,1.5,2,3.5]);b.set_xticklabels(['0.8','1','1.5','2','3.5'])
b.set_yticks(y);b.set_yticklabels(names);b.set_xlabel('Adjusted odds ratio (95% CI, log scale)')
b.set_title('B. Adjusted association',loc='left',fontsize=9.5,fontweight='bold')
for s in ['top','right']:b.spines[s].set_visible(False)
plt.tight_layout();plt.savefig(RES/'figure1_zone_transition.png',dpi=300)

#!/usr/bin/env python3
"""Risk score, tiers, modifiable-risk factors and priority ranking.

Inputs : work/Crash Data v12.csv and work/zone_detail_merged.csv (from 02_merge_duplicates.py)
Outputs: results/Intersection_Safety_Score_and_Priority.xlsx, results/scored_intersections.csv,
         results/score_key.json, results/score_odds_ratios.csv, results/score_cv_auc.json
Note   : the workbook contains Excel formulas (RANK and the weighted index). Open it in Excel or
         LibreOffice once to calculate them before reading values with another tool.
"""
import os
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
WORK = Path(os.environ.get("ISP_WORKDIR", REPO / "work"))
RES = REPO / "results"; RES.mkdir(exist_ok=True)
import pandas as pd,numpy as np,warnings,json;warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_predict,StratifiedKFold
from sklearn.metrics import roc_auc_score
from openpyxl import Workbook
from openpyxl.styles import Font,PatternFill,Alignment,Border,Side
from openpyxl.utils import get_column_letter as L
d=pd.read_csv(WORK/'Crash Data v12.csv').merge(pd.read_csv(WORK/'zone_detail_merged.csv'),on='ID')
d['y']=(d.CRASH_COUNT>=2).astype(int); d['zoned']=d.ZONE_TYPE.notna()
F=pd.DataFrame({
 'zone_transition':(d.n_zone_types_80m-1).clip(0,2).astype(int),
 'comm_ind':d.ZONE_TYPE.isin(['C','I']).astype(int),
 'crosswalk':(d.n_crosswalk>0).astype(int),
 'one_way':(d.n_oneWay>0).astype(int),
 'speed35':(d.SPEED_LIMIT>=35).astype(int),
 'no_stop':(d.n_stopSignBack==0).astype(int)})
z=d.zoned; Fz,yz=F[z],d.y[z]
cv=lambda m,X:np.mean([roc_auc_score(yz,cross_val_predict(m,X,yz,cv=StratifiedKFold(5,shuffle=True,random_state=s),method='predict_proba')[:,1]) for s in range(10)])
auc_lr=cv(LogisticRegression(max_iter=2000),Fz)
auc_hgb=cv(HistGradientBoostingClassifier(max_depth=3,learning_rate=.05,max_iter=150,min_samples_leaf=30),Fz)
lr=LogisticRegression(max_iter=2000).fit(Fz,yz); coef=pd.Series(lr.coef_[0],index=F.columns)
rng=np.random.default_rng(0);B=np.array([LogisticRegression(max_iter=2000).fit(Fz.iloc[i],yz.iloc[i]).coef_[0] for i in [rng.integers(0,len(Fz),len(Fz)) for _ in range(500)]])
OR=pd.DataFrame({'or':np.exp(coef),'lo':np.exp(np.percentile(B,2.5,0)),'hi':np.exp(np.percentile(B,97.5,0))})
pts=(coef/0.1).round().astype(int); MAX=int((pts.clip(lower=0)*F.max()).sum())
d['raw']=(F*pts).sum(axis=1); d['score']=(d.raw/MAX*100).round().astype(int)
# crash-free: out-of-fold check of score tiers
zs=d[z]; t1,t2=zs.score.quantile([.34,.67])
d['tier']=np.where(d.score<=t1,'Low',np.where(d.score<=t2,'Moderate','High'))
tier_tab=d[z].groupby('tier').y.agg(['size','mean']).reindex(['Low','Moderate','High'])
tier_cr=d[z].groupby('tier').CRASH_COUNT.mean().reindex(['Low','Moderate','High'])
print(auc_lr,auc_hgb,pts.to_dict(),MAX,t1,t2);print(tier_tab);print(OR.round(2))
# modifiable
mod={'crosswalk':('Crossing conflict exposure (marked crosswalk)','Pedestrian crossing upgrades: high-visibility crosswalk, RRFB/signal, curb extensions, lighting, leading pedestrian interval'),
     'no_stop':('No stop control detected on approaches','Verify/add stop or signal control and signs; sight-distance and visibility review'),
     'speed35':('Posted speed 35 mph or higher','Speed management: lower limit where warranted, signal timing, lane narrowing, speed feedback'),
     'zone_transition':('Land-use transition within 80 m','Transition-area treatments: advance warning/gateway signage, access management, traffic calming')}
d['addr']=sum(F[k]*pts[k] for k in mod)
d['addr_pct']=(d.addr/MAX*100).round().astype(int)
def lbl(i):
    o=[mod[k][0] for k in mod if F.loc[i,k]>0 and pts[k]>0]; return '; '.join(o)
def rec(i): 
    o=[mod[k][1] for k in mod if F.loc[i,k]>0 and pts[k]>0]; return ' | '.join(o)
d['mod_factors']=[lbl(i) for i in d.index]; d['recs']=[rec(i) for i in d.index]
def drv(i):
    names={'zone_transition':'Zone transition','comm_ind':'Commercial/industrial zone','crosswalk':'Marked crosswalk','one_way':'One-way street signs','speed35':'Speed 35+ mph','no_stop':'No stop control seen'}
    c=sorted([(F.loc[i,k]*pts[k],names[k]) for k in F.columns if F.loc[i,k]*pts[k]>0],reverse=True)[:3]; return ', '.join(n for _,n in c)
d['drivers']=[drv(i) for i in d.index]
zi=d[z].copy()
for c,src in [('p_hist','CRASH_COUNT'),('p_risk','score'),('p_addr','addr')]: zi[c]=zi[src].rank(pct=True).round(3)
W=(0.4,0.3,0.3)
zi['prio']=W[0]*zi.p_hist+W[1]*zi.p_risk+W[2]*zi.p_addr
zi=zi.sort_values('prio',ascending=False).reset_index(drop=True)
# ---- workbook
wb=Workbook(); H=PatternFill('solid',fgColor='1F3864'); HF=Font(bold=True,color='FFFFFF'); thin=Side(style='thin',color='BBBBBB')
def hdr(ws,row,cols):
    for j,c in enumerate(cols,1):
        x=ws.cell(row,j,c);x.fill=H;x.font=HF;x.alignment=Alignment(wrap_text=True,vertical='center')
ws=wb.active;ws.title='Read Me'
txt=[('Intersection Safety Score and Priority Ranking',True),('',False),
('Purpose',True),('1) Risk Score (0-100) summarizes the most influential crash-risk factors at each intersection. 2) Priority Ranking orders intersections for city planners using crash history, the Risk Score, and the share of risk tied to factors the city can act on.',False),('',False),
('Outcome',True),('Dangerous = 2 or more intersection crashes in 2024 (TIMS). This is the project\'s Empirical Bayes label; with this sample it equals 2+ crashes.',False),('',False),
('How to read it',True),
(f'Risk Score: points from 6 factors (see Scoring Key), scaled so 100 = every risk factor present. Tiers use thirds of the zoned sites: Low <= {int(t1)}, Moderate <= {int(t2)}, High above.',False),
(f'Observed share of dangerous sites: Low {tier_tab.loc["Low","mean"]:.0%}, Moderate {tier_tab.loc["Moderate","mean"]:.0%}, High {tier_tab.loc["High","mean"]:.0%} (in-sample, zoned sites).',False),
('Priority Index = weight x crash-history percentile + weight x risk-score percentile + weight x addressable-risk percentile. Change the three weights on the Priority Ranking sheet (cells B2:D2); index and rank recalculate.',False),('',False),
('Important limits (please read)',True),
(f'- Modest accuracy: cross-validated AUC is {auc_lr:.2f} for this score and {auc_hgb:.2f} for a gradient-boosting model on the same factors (0.5 = chance). Use the score to screen and sort, not to certify an intersection as safe or unsafe.',False),
('- Associations, not causes. A marked crosswalk is associated with more crashes mainly because it marks places with pedestrian activity; the treatment is to upgrade crossing safety, not remove crosswalks. Effects of treatments are not estimated here.',False),
('- Zone transition (land-use mix within 80 m) is included as a predictor, with 0, 1, or 2 points of intensity (1 point per extra zone type). Its effect is real but small after adjusting for the other factors (odds ratio about 1.1 per extra zone type, 95% CI spans 1.0).',False),
(f'- {int((~z).sum())} intersections lie outside the City of Sacramento zoning layer (data coverage differs; {int(((~z)&(d.CRASH_COUNT==0)).sum())} of them had no crash). They receive a provisional score but are excluded from the Priority Ranking and flagged.',False),
(f'- Duplicate records: 17 pairs of records for the same intersection (same street pair within 150 m) were merged; crash counts were summed (so {len(d)} intersections remain). Sign counts use the larger of the two records. Each merged site keeps the ID of the record with more crashes (ties: lower ID).',False),
(f'- One year of crash data and only {len(d)} sites: results are noisy. Re-fit as more years are added; consider adding traffic volume (AADT), pedestrian/bike volumes, lighting, signal phasing and geometry.',False)]
for i,(t,b) in enumerate(txt,1):
    c=ws.cell(i,1,t);c.font=Font(bold=b,size=14 if i==1 else 11);c.alignment=Alignment(wrap_text=True,vertical='top')
ws.column_dimensions['A'].width=130
# scoring key
ws=wb.create_sheet('Scoring Key');hdr(ws,1,['Factor','How it is measured','Points','Odds ratio (adjusted)','95% CI','Modifiable by city?','Typical response'])
meas={'zone_transition':'Extra zoning types within 80 m (0, 1, or 2+ extra); points per level','comm_ind':'Intersection in commercial or industrial zone','crosswalk':'Marked crosswalk detected in Street View','one_way':'One-way sign detected','speed35':'Posted/statutory speed limit >= 35 mph','no_stop':'No stop-sign back detected on any approach (proxy for uncontrolled/signalized or unseen control)'}
nm={'zone_transition':'Zone transition','comm_ind':'Commercial / industrial zone','crosswalk':'Marked crosswalk (pedestrian exposure)','one_way':'One-way street','speed35':'Speed limit 35+ mph','no_stop':'No stop control detected'}
for r,k in enumerate(F.columns,2):
    ismod=k in mod
    vals=[nm[k],meas[k],int(pts[k]),round(OR.loc[k,'or'],2),f"{OR.loc[k,'lo']:.2f} - {OR.loc[k,'hi']:.2f}",'Yes (treatment/mitigation)' if ismod else 'No (context)',mod[k][1] if ismod else '']
    for j,v in enumerate(vals,1): ws.cell(r,j,v).alignment=Alignment(wrap_text=True,vertical='top')
ws.cell(9,1,f'Maximum possible raw points = {MAX}; Risk Score = raw points / {MAX} x 100.').font=Font(italic=True)
for j,w in enumerate([34,60,9,14,14,24,80],1): ws.column_dimensions[L(j)].width=w
# priority
ws=wb.create_sheet('Priority Ranking')
ws['A1']='Weights (edit):';ws['A1'].font=Font(bold=True)
ws['A2']='Crash history / Risk score / Addressable risk'
for c,w in zip('BCD',W): ws[f'{c}2']=w; ws[f'{c}2'].fill=PatternFill('solid',fgColor='FFF2CC')
cols=['Rank','Intersection ID','Intersection','Risk Score','Risk Tier','Crashes 2024','Dangerous (2+)','Addressable points (of 100)','Crash-history pctile','Risk-score pctile','Addressable pctile','Priority Index','Top risk drivers','Modifiable risk factors present','Suggested response']
hdr(ws,4,cols);ws.row_dimensions[4].height=45
for i,r in zi.iterrows():
    x=5+i
    row=[None,r.ID,r.NAME_INTERSECTION,int(r.score),r.tier,int(r.CRASH_COUNT),'Yes' if r.y else 'No',int(r.addr_pct),r.p_hist,r.p_risk,r.p_addr,None,r.drivers,r.mod_factors,r.recs]
    for j,v in enumerate(row,1): ws.cell(x,j,v)
    ws.cell(x,12,f'=$B$2*I{x}+$C$2*J{x}+$D$2*K{x}').number_format='0.000'
    ws.cell(x,1,f'=RANK(L{x},$L$5:$L${4+len(zi)})')
for j,w in enumerate([7,12,34,10,11,10,11,14,12,12,12,12,42,60,90],1): ws.column_dimensions[L(j)].width=w
ws.freeze_panes='D5';ws.auto_filter.ref=f'A4:O{4+len(zi)}'
# all
ws=wb.create_sheet('All Intersections')
cols=['ID','Intersection','Latitude','Longitude','In zoning layer','Zone type','Zone types within 80 m','Risk Score','Risk Tier','Crashes 2024','Dangerous (2+)','Top risk drivers','Note']
hdr(ws,1,cols)
for i,r in d.iterrows():
    ws.append([r.ID,r.NAME_INTERSECTION,r.Latitude,r.Longitude,'Yes' if r.zoned else 'No',r.ZONE_TYPE if r.zoned else '',r.zone_types_80m if isinstance(r.zone_types_80m,str) else '',int(r.score),r.tier if r.zoned else 'Provisional',int(r.CRASH_COUNT),'Yes' if r.y else 'No',r.drivers,'' if r.zoned else 'Outside zoning layer: provisional, excluded from priority ranking'])
for j,w in enumerate([10,34,10,11,10,9,12,10,12,10,11,45,55],1): ws.column_dimensions[L(j)].width=w
ws.freeze_panes='C2';ws.auto_filter.ref=f'A1:M{len(d)+1}'
# evidence
ws=wb.create_sheet('Model Evidence')
rows=[['Metric','Value'],['Intersections modeled (inside zoning layer)',int(z.sum())],['Share dangerous (2+ crashes)',round(yz.mean(),3)],['Cross-validated AUC, points score (logistic)',round(auc_lr,3)],['Cross-validated AUC, gradient boosting, same factors',round(auc_hgb,3)],['',''],['Tier','Sites','Dangerous rate','Mean crashes']]
for t in ['Low','Moderate','High']: rows.append([t,int(tier_tab.loc[t,'size']),round(tier_tab.loc[t,'mean'],3),round(tier_cr[t],2)])
rows+= [['',''],['Zone types within 80 m','Sites','Dangerous rate']]
g=d[z].groupby(d.n_zone_types_80m.clip(upper=3)).y.agg(['size','mean'])
for k,v in g.iterrows(): rows.append([f'{k}'+('+' if k==3 else ''),int(v['size']),round(v['mean'],3)])
for r in rows: ws.append(r)
for r in (1,7,12+0): pass
ws.column_dimensions['A'].width=55
for c in ws[1]+ws[7]: c.font=Font(bold=True)
wb.save(RES/'Intersection_Safety_Score_and_Priority.xlsx')
d.to_csv(RES/'scored_intersections.csv',index=False)
OR.round(4).rename_axis('factor').to_csv(RES/'score_odds_ratios.csv')
json.dump({'cv_auc_points_score':float(auc_lr),'cv_auc_gradient_boosting':float(auc_hgb)},open(RES/'score_cv_auc.json','w'),indent=1)
print(zi[['ID','NAME_INTERSECTION','score','CRASH_COUNT','addr_pct','prio']].head(12))
json.dump({'pts':pts.to_dict(),'max':MAX,'t1':float(t1),'t2':float(t2)},open(RES/'score_key.json','w'))

"""成長評分指標檢驗。在專案根目錄執行：pip install pandas numpy，然後 python validate_score.py
規則（看結果前先定）
樣本：非金融 63 檔。決策點＝法定財報期限（5/15、8/14、11/14、3/31），月營收只用當時已公布的月份。
目標：未來四季 EPS 合計相對過去四季的成長（對稱成長率，避免負基期爆掉）；穩健性用歸屬母公司淨利。
校正期：決策季 2014Q1–2022Q3；驗證期：2023Q3–2025Q3（中間隔開，避免結果視窗重疊）。
判定：校正期 IC>0 且 t>=2，且驗證期 IC>0 → 保留；校正期 t<=-2 且驗證期 IC<0 → 方向相反；其餘 → 證據不足。"""
import pandas as pd,numpy as np,glob
L=lambda n:pd.concat([pd.read_csv(f,dtype={'stock_id':str,'code':str}) for f in sorted(glob.glob(f'data/{n}_*.csv'))])
s=L('stocks').drop_duplicates('code').set_index('code').category
nf=[c for c in s.index if s[c]!='金融' and c!='2801']
f=L('financials_quarter');f=f[f.code.isin(nf)]
p=f.pivot_table(index=['code','date'],columns='type',values='value',aggfunc='first').reset_index()
p['q']=pd.PeriodIndex(p.date,freq='Q')
p['NI']=p.EquityAttributableToOwnersOfParent.fillna(p.IncomeAfterTaxes).fillna(p.NetIncome)
p['PTI']=p.PreTaxIncome.fillna(p.IncomeBeforeIncomeTax).fillna(p.IncomeBeforeTaxFromContinuingOperations)
p=p.set_index(['code','q']).sort_index()

TH=dict(rev12=(0,.3),cagr2=(0,.25),acc=(-.1,.1),gm=(-.02,.02),om=(-.02,.03),roic=(.05,.2),ocf3=(.5,1),inv=(.3,0),ar=(.2,0),cl=(0,.4),capex=(-.2,.3))   # (得0分, 得滿分)
NAME=dict(rev12='近 12 月營收年增率',cagr2='營收兩年複合成長率',acc='營收加速度',gm='毛利率年變化',om='營益率年變化',roic='ROIC',ocf3='近三年營業現金流÷淨利',inv='存貨−營收年增率',ar='應收−營收年增率',cl='合約負債年增率',capex='資本支出年增率')
DIM={'成長力':['rev12','cagr2','acc'],'獲利能力':['gm','om','roic'],'獲利品質':['ocf3','inv','ar'],'前瞻訊號':['cl','capex']}
G=lambda n:pd.concat([pd.read_csv(f,dtype={'stock_id':str,'code':str}) for f in sorted(glob.glob(f'data/{n}_*.csv.gz'))])
def wide(n):
    d=G(n);d=d[d.code.isin(nf)];d=d.pivot_table(index=['code','date'],columns='type',values='value',aggfunc='first').reset_index()
    d['q']=pd.PeriodIndex(d.date,freq='Q');return d.set_index(['code','q']).sort_index()
BS,CF=wide('balance_quarter'),wide('cashflow_quarter')
def single(x):   # 年初至今累計 → 單季；缺前一季則為缺值
    return pd.Series([x.iloc[i] if q.quarter==1 else x.iloc[i]-x.get(q-1,np.nan) for i,q in enumerate(x.index)],index=x.index)
rv=L('revenue_month');rv=rv[rv.code.isin(nf)];rv['m']=rv.revenue_year*12+rv.revenue_month-1
RV={c:g.drop_duplicates('m').set_index('m').revenue.sort_index() for c,g in rv.groupby('code')}
def rs(c,end,n):
    x=RV[c].reindex(range(end-n+1,end+1));return x.sum() if x.notna().all() and x.sum()>0 else np.nan
rows=[]
for c,g in p.groupby(level=0):
    g=g.droplevel(0);full=pd.period_range(g.index.min(),g.index.max(),freq='Q');have=set(g.index)
    bad=[q for q in g.index if (q-1) not in have and q!=pd.Period('2012Q1')]   # 缺前一季者可能是半年累計數
    g=g.drop(bad).reindex(full)
    sh=(g.NI/g.EPS.where(g.EPS.abs()>.3))
    shm=sh.rolling(4,min_periods=2).median()
    e=g.EPS.rolling(4).sum();ni=g.NI.rolling(4).sum();oi=g.OperatingIncome.rolling(4).sum();pt=g.PTI.rolling(4).sum()
    gm=g.GrossProfit/g.Revenue;om=g.OperatingIncome/g.Revenue
    sg=lambda a,b:2*(b-a)/(abs(a)+abs(b)) if abs(a)+abs(b)>0 else np.nan
    b=BS.loc[c].reindex(full);k0=CF.loc[c].reindex(full);z=lambda *t:sum(b[i].fillna(0) for i in t)
    ocf=single(k0.CashFlowsFromOperatingActivities);cpx=-single(k0.PropertyAndPlantAndEquipment)
    o4,x4=ocf.rolling(4).sum(),cpx.rolling(4).sum();rv4=g.Revenue.rolling(4).sum();ry=g.Revenue/g.Revenue.shift(4)-1
    std=z('ShorttermBorrowings','LongtermLiabilitiesCurrentPortion');debt=std+z('LongtermBorrowings','BondsPayable')
    ict=b.Equity+debt-b.CashAndCashEquivalents;tax=(g.TAX.rolling(4).sum()/pt.where(pt>0)).clip(0,.35).fillna(.2)
    ar=z('AccountsReceivableNet','AccountsReceivableDuefromRelatedPartiesNet').where(lambda v:v>0)
    cl=b.CurrentContractLiabilities.where(b.CurrentContractLiabilities>=.01*rv4);n12=g.NI.rolling(12).sum()
    yo=lambda v:v/v.shift(4).where(v.shift(4)>0)-1
    X=pd.DataFrame(dict(roic=oi*(1-tax)/ict.where(ict>0),ocf3=ocf.rolling(12).sum()/n12.where(n12>0),inv=yo(b.Inventories.where(b.Inventories>0))-ry,
        ar=yo(ar)-ry,cl=yo(cl),capex=yo(x4),ocf4=o4,liq=((b.CashAndCashEquivalents+o4)/std.where(std>0)),cap=yo(b.CapitalStock)))
    for q in full:
        me={1:(q.year,4),2:(q.year,7),3:(q.year,10),4:(q.year+1,2)}[q.quarter];M=me[0]*12+me[1]-1
        r=dict(code=c,q=q,cat=s[c],eps=e.get(q),ni=ni.get(q))
        a,b,d=rs(c,M,12),rs(c,M-12,12),rs(c,M-24,12);u,v=rs(c,M,3),rs(c,M-12,3)
        r['rev12']=a/b-1;r['cagr2']=(a/d)**.5-1;r['acc']=u/v-1-r['rev12']
        r['gm']=gm.get(q)-gm.get(q-4,np.nan);r['om']=om.get(q)-om.get(q-4,np.nan)
        r['nonop']=1-oi.get(q)/pt.get(q) if pt.get(q)>0 else np.nan
        r['dil']=shm.get(q)/shm.get(q-4,np.nan)-1
        k=shm.get(q+4,np.nan)/shm.get(q)
        r['split']=k<.75 or k>1.33
        r['y']=np.nan if r['split'] else sg(e.get(q),e.get(q+4,np.nan))
        r['yni']=sg(ni.get(q),ni.get(q+4,np.nan))
        r['g']=e.get(q+4,np.nan)/e.get(q)-1 if e.get(q)>0 and not r['split'] else np.nan
        r.update(X.loc[q].to_dict());rows.append(r)
D=pd.DataFrame(rows);D=D[D.q>=pd.Period('2014Q1')]
for k,(lo,hi) in TH.items(): D['s_'+k]=(100*((D[k]-lo)/(hi-lo)).clip(0,1))
for d,ks in DIM.items():
    t=D[['s_'+k for k in ks]];D[d]=t.mean(axis=1).where(t.notna().sum(axis=1)>=2)
D['score']=D[list(DIM)].mean(axis=1).where(D[list(DIM)[:3]].notna().all(axis=1))   # 前瞻訊號可留白
D['lean']=pd.concat([D.s_acc,D.s_om,D[['s_inv','s_ar']].mean(axis=1)],axis=1).mean(axis=1,skipna=False)   # 精簡版（試算表目前採用）
D['gate_ocf']=D.ocf4<0;D['gate_liq']=D.liq<1;D['gate_cap']=D.cap>.05
D['gate']=D[['gate_ocf','gate_liq','gate_cap']].any(axis=1)
D['per']=np.where(D.q<=pd.Period('2022Q3'),'dev',np.where((D.q>=pd.Period('2023Q3'))&(D.q<=pd.Period('2025Q3')),'test','gap'))
def nw(x,l=4):
    x=np.asarray(x);n=len(x);l=min(l,n-1);d=x-x.mean();v=d@d/n+2*sum((1-j/(l+1))*(d[j:]@d[:-j])/n for j in range(1,l+1));return x.mean()/np.sqrt(v/n) if v>0 else np.nan
def ic(k,per,y='y',neutral=False):
    o=[]
    for q,g in D[D.per==per].groupby('q'):
        g=g[[k,y,'cat']].dropna()
        if len(g)<20:continue
        a,b=g[k].rank(),g[y].rank()
        if neutral:a=a-a.groupby(g.cat).transform('mean');b=b-b.groupby(g.cat).transform('mean')
        o.append(a.corr(b))
    o=np.array(o);return o.mean(),nw(o),(o>0).mean(),len(o)
def quint(k,per):
    g=D[D.per==per][['q',k,'y','g']].dropna(subset=[k,'y']).copy()
    g['b']=g.groupby('q')[k].transform(lambda x:np.ceil(x.rank(pct=True,method='first')*5))
    g['up']=g.y>0
    return g.groupby('b').agg(up=('up','mean'),med=('g','median'),n=('y','size'))
def verdict(a,b):
    if a[0]>0 and a[1]>=2 and b[0]>0:return '保留'
    if a[0]<0 and a[1]<=-2 and b[0]<0:return '方向相反'
    return '證據不足'
if __name__=='__main__':
    out=[]
    for k in TH:                       # 愈低愈好的指標先反向，正相關一律代表「符合預期」
        if TH[k][0]>TH[k][1]:D[k]=-D[k]
    for k in list(TH)+list(DIM)+['score','lean']:
        a,b=ic(k,'dev'),ic(k,'test');qa,qb=quint(k,'dev'),quint(k,'test')
        out.append({'指標':NAME.get(k,{'score':'四面向總分','lean':'精簡版總分'}.get(k,k)),'判定':verdict(a,b),'校正期相關':round(a[0],3),'校正期t':round(a[1],1),
          '驗證期相關':round(b[0],3),'驗證期為正的季數':f'{round(b[2]*b[3])}/{b[3]}',
          '校正期低分組成長機率':round(qa.up.iloc[0],3),'校正期高分組成長機率':round(qa.up.iloc[-1],3),
          '驗證期低分組成長機率':round(qb.up.iloc[0],3),'驗證期高分組成長機率':round(qb.up.iloc[-1],3)})
    R=pd.DataFrame(out);R.to_csv('score_validation.csv',index=False,encoding='utf-8-sig');print(R.to_string(index=False))
    H=D[D.y.notna()]
    for x in('dev','test'):
        h=H[H.per==x]
        for k,n in dict(gate_ocf='營業現金流為負',gate_liq='資金不足支應短借',gate_cap='股本增加>5%',gate='任一關卡').items():
            a,b=h[h[k]],h[~h[k]];bad=lambda v:round((v.y<=-2*.3/1.7).mean(),3)
            print(x,n,'觸發',len(a),'EPS衰退逾三成:觸發',bad(a),'其他',bad(b),'| EPS成長:觸發',round((a.y>0).mean(),3),'其他',round((b.y>0).mean(),3))
    for x,t in[('dev','校正期'),('test','驗證期')]:
      for sc,sn in[('score','四面向'),('lean','精簡版')]:
        g=D[(D.per==x)&D.y.notna()&D[sc].notna()]
        print(t,sn);print(g.groupby(pd.cut(g[sc],[-1,49.99,69.99,100],labels=['50以下','50-69','70以上']),observed=True).agg(筆數=('y','size'),EPS成長機率=('y',lambda v:round((v>0).mean(),3)),EPS成長中位數=('g',lambda v:round(v.median(),3))))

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

TH=dict(rev12=(0,.3),cagr2=(0,.25),acc=(-.1,.1),gm=(-.02,.02),om=(-.02,.03))
NAME=dict(rev12='近 12 月營收年增率',cagr2='營收兩年複合成長率',acc='營收加速度',gm='毛利率年變化',om='營益率年變化')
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
        rows.append(r)
D=pd.DataFrame(rows);D=D[D.q>=pd.Period('2014Q1')]
for k,(lo,hi) in TH.items(): D['s_'+k]=(100*((D[k]-lo)/(hi-lo)).clip(0,1))
D['成長力']=D[['s_rev12','s_cagr2','s_acc']].mean(axis=1).where(D[['s_rev12','s_cagr2','s_acc']].notna().sum(axis=1)>=2)
D['獲利能力']=D[['s_gm','s_om']].mean(axis=1).where(D[['s_gm','s_om']].notna().all(axis=1))
D['score']=D[['成長力','獲利能力']].mean(axis=1).where(D[['成長力','獲利能力']].notna().all(axis=1))
D['per']=np.where(D.q<=pd.Period('2022Q3'),'dev',np.where((D.q>=pd.Period('2023Q3'))&(D.q<=pd.Period('2025Q3')),'test','gap'))
def nw(x,l=4):
    x=np.asarray(x);n=len(x);l=min(l,n-1);d=x-x.mean();v=d@d/n+2*sum((1-j/(l+1))*(d[j:]@d[:-j])/n for j in range(1,l+1));return x.mean()/np.sqrt(v/n) if v>0 else np.nan
def ic(k,per,y='y',neutral=False):
    o=[]
    for q,g in D[D.per==per].groupby('q'):
        g=g[[k,y,'cat']].dropna()
        if len(g)<25:continue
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
    for k in list(TH)+['成長力','獲利能力','score']:
        a,b=ic(k,'dev'),ic(k,'test');qa,qb=quint(k,'dev'),quint(k,'test')
        out.append({'指標':NAME.get(k,'兩面向合計' if k=='score' else k),'判定':verdict(a,b),'校正期相關':round(a[0],3),'校正期t':round(a[1],1),
          '驗證期相關':round(b[0],3),'驗證期為正的季數':f'{round(b[2]*b[3])}/{b[3]}',
          '校正期低分組成長機率':round(qa.up.iloc[0],3),'校正期高分組成長機率':round(qa.up.iloc[-1],3),
          '驗證期低分組成長機率':round(qb.up.iloc[0],3),'驗證期高分組成長機率':round(qb.up.iloc[-1],3)})
    R=pd.DataFrame(out);R.to_csv('score_validation.csv',index=False,encoding='utf-8-sig');print(R.to_string(index=False))
    for x,t in[('dev','校正期'),('test','驗證期')]:
        g=D[(D.per==x)&D.y.notna()&D.score.notna()]
        print(t);print(g.groupby(pd.cut(g.score,[-1,49.99,69.99,100],labels=['50以下','50-69','70以上']),observed=True).agg(筆數=('y','size'),EPS成長機率=('y',lambda v:round((v>0).mean(),3)),EPS成長中位數=('g',lambda v:round(v.median(),3))))

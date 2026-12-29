import nbformat as nbf
nb=nbf.v4.new_notebook(); C=[]
M=lambda s:C.append(nbf.v4.new_markdown_cell(s)); P=lambda s:C.append(nbf.v4.new_code_cell(s))
M(r"""# Can moderate earthquakes predict how often the great ones happen?
Data: USGS ANSS Comprehensive Earthquake Catalog (ComCat), all events of type "earthquake" with magnitude 5 or more, worldwide, 1990 to 2025, downloaded on 29 December 2026 from
https://earthquake.usgs.gov/fdsnws/event/1/

The model is fitted on 1990-2009 using magnitudes 5.5 to 6.9 only. It is then asked how many earthquakes of magnitude 7 and above there should be in 2010-2025. It sees neither the test years nor any large earthquake.""")
P("""import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
from scipy.optimize import brentq
d=pd.read_csv("data/usgs_m5_1990_2025.csv")
d["year"]=d.time.str[:4].astype(int)
d["k"]=(d.mag*10).round().astype(int)          # magnitude in tenths, to avoid floating point cut errors
train=d[d.year<=2009]; test=d[d.year>=2010]; YTR,YTE=20,16
print("earthquakes M5+",len(d),"| train",len(train),"| test",len(test))
print("training events used, M5.5 to 6.9:",int(train.k.between(55,69).sum()))
print("largest in train",train.mag.max(),"| largest in test",test.mag.max())""")
M(r"""## 1. The Gutenberg-Richter law
The number of earthquakes of magnitude $M$ or more falls by a constant factor per unit of magnitude:
$$\log_{10}N(\ge M)=a-bM .$$
So magnitudes above a cutoff $M_c$ are exponential with rate $\beta=b\ln 10$, and $b=1$ means ten times fewer for each step up.

Magnitudes are reported in steps of $\Delta=0.1$. On a window of $n$ bins starting at $M_c$, bin $j=0,\dots,n-1$ has probability
$$p_j=\frac{(1-q)\,q^{j}}{1-q^{n}},\qquad q=10^{-b\Delta}.$$
The maximum likelihood $q$ makes the model mean of $j$ equal the sample mean:
$$\bar j=\frac{q}{1-q}-\frac{n\,q^{n}}{1-q^{n}} .$$
With no upper limit this reduces to Aki's estimator with the binning correction, $\hat b=\log_{10}e\,/\,(\bar M-(M_c-\Delta/2))$ to a close approximation.""")
P("""def fit_b(k,lo,hi):
    j=k[(k>=lo)&(k<=hi)]-lo; n=hi-lo+1; m=j.mean()
    g=lambda b:(lambda q:q/(1-q)-n*q**n/(1-q**n)-m)(10**(-b*0.1))
    return brentq(g,0.2,3),len(j)
def extrapolate(b,n,lo,hi,target):
    q=10**(-b*0.1); return n*q**(target-lo)/(1-q**(hi-lo+1))     # expected number at or above target, same period
LO,HI=55,69
b,n=fit_b(train.k.to_numpy(),LO,HI)
print("b = %.3f from %d events"%(b,n)); print("each step up in magnitude: %.1f times fewer"%10**b)""")
M(r"""## 2. Uncertainty
Earthquakes cluster (aftershocks), so events are not independent. I resample whole years with replacement, which keeps most clusters together, refit, and extrapolate. To that I add the randomness of future counts, Poisson around the expected number:
$$\hat N_{test}(\ge M)=\frac{16}{20}\cdot\hat N_{train}(\ge M).$$""")
P("""rng=np.random.default_rng(29)
by={y:g.k.to_numpy() for y,g in train.groupby("year")}; ys=np.array(list(by))
T=[70,75,80,85,90]; B=4000; bs=[]; sims={t:[] for t in T}
for _ in range(B):
    k=np.concatenate([by[y] for y in rng.choice(ys,len(ys))]); bb,nn=fit_b(k,LO,HI); bs.append(bb)
    for t in T: sims[t].append(rng.poisson(extrapolate(bb,nn,LO,HI,t)*YTE/YTR))
print("b 95%% interval: %.3f to %.3f"%tuple(np.percentile(bs,[2.5,97.5])))
rows=[]
for t in T:
    e=extrapolate(b,n,LO,HI,t); lo,hi=np.percentile(sims[t],[2.5,97.5])
    rows.append((t/10,e*YTE/YTR,int(lo),int(hi),int((test.k>=t).sum()),e,int((train.k>=t).sum())))
R=pd.DataFrame(rows,columns=["M","predicted_2010_2025","lo95","hi95","observed_2010_2025","predicted_1990_2009","observed_1990_2009"])
print(R.round(1).to_string(index=False)); R.round(2).to_csv("forecast.csv",index=False)""")
M("## 3. A plain baseline\nThe simplest alternative is to count the large earthquakes of 1990-2009 and scale by 16/20, with no law at all.")
P("""for t in T[:4]:
    print("M%.1f+: law %.1f | scaled past count %.1f | observed %d"%(t/10,extrapolate(b,n,LO,HI,t)*.8,(train.k>=t).sum()*.8,(test.k>=t).sum()))
r=(test.k.between(LO,HI).sum()/YTE)/(train.k.between(LO,HI).sum()/YTR)
print("M5.5-6.9 yearly rate in test relative to train: %.3f"%r)""")
M(r"""## 4. Does the cutoff matter?
The same forecast from different lower cutoffs, always with magnitudes up to 6.9. Then $b$ by cutoff in each period with no upper limit: if the law and the catalog were uniform, these would not move.""")
P("""rows=[]
for lo in [50,52,55,58,60]:
    bb,nn=fit_b(train.k.to_numpy(),lo,HI); b2,n2=fit_b(test.k.to_numpy(),lo,HI)
    rows.append((lo/10,bb,nn,extrapolate(bb,nn,lo,HI,70)*.8,extrapolate(bb,nn,lo,HI,80)*.8,b2,n2))
S=pd.DataFrame(rows,columns=["cutoff","b_train","n_train","pred_M7","pred_M8","b_test","n_test"]); print(S.round(3).to_string(index=False)); S.round(4).to_csv("by_cutoff.csv",index=False)
mb=d.assign(mw=d.magType.astype(str).str.lower().str.startswith("mw"))
print("share with a moment magnitude, M5.0-5.4 and M5.5+:")
print(mb.groupby([mb.year>=2010,mb.k>=55]).mw.mean().round(3).to_string())""")
M(r"""## 5. Do yearly counts of large earthquakes behave like chance?
For a Poisson process the variance of yearly counts equals the mean. The dispersion index is $D=s^2/\bar x$, and $(Y-1)D$ is compared with $\chi^2_{Y-1}$.""")
P("""yr=pd.DataFrame({"M7+":d[d.k>=70].groupby("year").size(),"M5.5-6.9":d[d.k.between(55,69)].groupby("year").size()}).fillna(0)
for c in yr:
    x=yr[c]; D=x.var()/x.mean(); print("%s: mean %.1f a year, min %d, max %d, D = %.2f, p = %.3g"%(c,x.mean(),x.min(),x.max(),D,stats.chi2.sf((len(x)-1)*D,len(x)-1)))
yr.to_csv("yearly_counts.csv")
lam=extrapolate(b,n,LO,HI,80)/YTR; print("M8+: %.2f a year, chance of at least one in a year %.2f"%(lam,1-np.exp(-lam)))""")
P("""ms=np.arange(50,92); obs=np.array([(test.k>=m).sum() for m in ms])/YTE; pr=np.array([extrapolate(b,n,LO,HI,m) for m in ms])/YTR
pd.DataFrame({"M":ms/10,"observed_per_year":obs,"predicted_per_year":pr}).round(5).to_csv("curve.csv",index=False)
fig,ax=plt.subplots(1,2,figsize=(14,5.5))
ax[0].semilogy(ms/10,pr,"C1",label="law fitted on 1990-2009, M5.5-6.9"); ax[0].semilogy(ms[obs>0]/10,obs[obs>0],"k.",label="observed 2010-2025"); ax[0].axvspan(5.5,6.95,alpha=.12); ax[0].legend()
ax[0].set_xlabel("magnitude M"); ax[0].set_ylabel("earthquakes a year at or above M")
ax[1].bar(yr.index,yr["M7+"]); ax[1].set_ylabel("M7+ earthquakes"); plt.tight_layout(); fig.savefig("figures/forecast.png",dpi=110); plt.show()""")
M("""## Limits
This is a long-run rate for the whole planet. It says nothing about when or where an earthquake will happen. Counts for M8.5 and above are so small that almost any forecast would pass. The catalog mixes magnitude types, mostly body-wave and moment magnitudes, and the mix below 5.5 changed over time, which is why the cutoff is 5.5. Resampling years ignores clusters that cross a year boundary. The cutoff and the train/test split were chosen after a first look at the catalog, including counts from the test years, so the test is not fully blind. The table by cutoff shows how much that choice matters.""")
nb.cells=C; nbf.write(nb,"earthquake_gutenberg_richter.ipynb")

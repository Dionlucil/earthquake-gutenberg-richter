import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
os.chdir(os.path.dirname(os.path.abspath(__file__)))
NAVY="#111b2e"; BG="#f7f8fc"; INK="#1c2942"; GREY="#5b6b87"; OR="#e2552f"
SRC="Data: USGS ANSS Comprehensive Earthquake Catalog (ComCat), worldwide, M5+, 1990 to 2025"
def T(f,x,y,s,size,c=INK,w="normal",ha="left"): f.text(x/1080,1-y/1080,s,fontsize=size*0.98,color=c,fontweight=w,ha=ha,va="center",linespacing=1.55)
def card(n,title,sub):
    f=plt.figure(figsize=(10.8,10.8),dpi=100,facecolor=BG)
    f.add_artist(Rectangle((0,1-38/1080),1,38/1080,color=NAVY,transform=f.transFigure))
    T(f,65,110,title,29,NAVY,"bold"); T(f,65,205,sub,17.5,GREY); T(f,65,1032,SRC,11.5,GREY); T(f,1015,1032,f"{n}/4",12.5,GREY,ha="right"); return f
def save(f,name):
    f.savefig("cards/"+name+".png",dpi=100,facecolor=BG); plt.close(f); Image.open("cards/"+name+".png").convert("RGB").save("cards/"+name+".jpg",quality=95)
def axes(f,r):
    a=f.add_axes(r,facecolor=BG); a.spines[["top","right"]].set_visible(False); a.tick_params(labelsize=13); return a
R=pd.read_csv("forecast.csv"); K=pd.read_csv("curve.csv"); Y=pd.read_csv("yearly_counts.csv")
def H(f,y_,s): T(f,65,y_,s,19.5,OR,"bold")
f=card(1,"Can moderate earthquakes predict\nhow often the great ones happen?","Fitted on 1990-2009, tested on 2010-2025.")
for xx,big,small in [(65,"61,087","earthquakes of M5+\n1990 to 2025"),(415,"9,712","used for the fit\nM5.5 to 6.9"),(765,"244","of M7+ to predict\n2010 to 2025")]:
    T(f,xx,330,big,34,OR,"bold"); T(f,xx,420,small,16,INK)
a=axes(f,[0.11,0.12,0.84,0.36]); a.bar(Y.year,Y["M7+"],color=[NAVY if y<=2009 else OR for y in Y.year],width=.75)
a.set_ylabel("M7+ earthquakes a year",fontsize=14); a.set_ylim(0,29)
a.text(1999.5,26,"training years",color=NAVY,fontsize=14,ha="center"); a.text(2017.5,26,"test years",color=OR,fontsize=14,ha="center")
save(f,"card1_question")
f=card(2,"Method and equations","The Gutenberg-Richter law, fitted by maximum likelihood.")
H(f,285,"The law")
T(f,65,365,r"$\log_{10}N(\geq M)=a-bM$",25)
T(f,65,430,"If b = 1, each step up in magnitude is ten times rarer.",16,GREY)
H(f,515,"Fit on a window of n bins of width 0.1")
T(f,65,605,r"$p_j=\frac{(1-q)\,q^{\,j}}{1-q^{\,n}},\quad q=10^{-0.1\,b},\quad j=0,\ldots,n-1$",23)
T(f,65,675,"Only M5.5 to 6.9 is used, so the fit never sees a large earthquake.",16,GREY)
H(f,760,"Forecast for 16 years from 20")
T(f,65,840,r"$\hat{N}_{test}(\geq M)=\frac{16}{20}\,\hat{N}_{train}(\geq M)$",23)
T(f,65,940,"Intervals: resample whole years 4,000 times (aftershocks cluster),\nthen add Poisson noise to the future count.",16.5)
save(f,"card2_equations")
f=card(3,"The line, extended","Earthquakes a year at or above each magnitude, log scale.")
a=axes(f,[0.12,0.2,0.83,0.55]); a.axvspan(5.5,6.95,color="#dfe4f0",lw=0); a.semilogy(K.M,K.predicted_per_year,color=OR,lw=2.5,label="law fitted on 1990-2009")
o=K[K.observed_per_year>0]; a.semilogy(o.M,o.observed_per_year,"o",color=NAVY,ms=5,label="observed 2010-2025"); a.set_xlim(4.95,9.2)
a.text(6.22,.045,"magnitudes\nused in the fit",fontsize=13,color=GREY,ha="center"); a.legend(fontsize=14,frameon=False,loc="upper right")
a.set_xlabel("magnitude M",fontsize=14); a.set_ylabel("earthquakes a year, M or more",fontsize=14)
T(f,65,940,"b = 1.03 (95% interval 1.00 to 1.06): about 10.7 times rarer per step.",17.5)
T(f,65,983,"M7+: 230 predicted, 244 observed.",15,GREY)
save(f,"card3_chart")
f=card(4,"All five counts fall inside\nthe forecast intervals","Predicted from 1990-2009 against observed in 2010-2025.")
a=axes(f,[0.12,0.42,0.83,0.35]); x=np.arange(len(R)); p=R.predicted_2010_2025
lo=R.lo95.clip(lower=.5); a.vlines(x,lo,R.hi95,color=OR,lw=9,alpha=.3,label="95% interval"); a.plot(x,p,"_",color=OR,ms=24,mew=3,label="predicted"); a.plot(x,R.observed_2010_2025,"o",color=NAVY,ms=9,label="observed")
a.set_yscale("log"); a.set_ylim(.5,900); a.set_xlim(-.5,4.7); a.set_xticks(x); a.set_xticklabels([f"M{m}+" for m in R.M]); a.set_yticks([1,10,100]); a.set_yticklabels(["1","10","100"]); a.set_ylabel("earthquakes in 16 years",fontsize=14); a.legend(fontsize=13,frameon=False,loc="upper right")
for i,(q,ob,h) in enumerate(zip(p,R.observed_2010_2025,R.hi95)): a.text(i+.1,h*1.12,f"{q:.0f} / {ob}",fontsize=12.5,color=INK,ha="center")
T(f,65,712,"M7+: 230 predicted, 244 observed.  M8+: 22 and 15.",18,OR,"bold")
T(f,65,825,"Limits: simply scaling the 1990-2009 counts of M7+ and M8+ came\ncloser (238 and 15). This is a long-run world rate. It does not say\nwhen or where an earthquake will happen.",16,GREY)
T(f,65,955,"github.com/Dionlucil/earthquake-gutenberg-richter",20,NAVY,"bold")
save(f,"card4_results")

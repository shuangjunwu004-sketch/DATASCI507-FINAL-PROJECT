import json, decimal, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"serif","font.serif":["Liberation Serif"],"font.size":8,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
N=json.load(open('/home/claude/final/final_numbers.json'))
r1=lambda v: float(decimal.Decimal(str(v)).quantize(decimal.Decimal("0.1"),rounding=decimal.ROUND_HALF_UP))
groups=[("No news","no news",N["gain_by_news_group"]),("1–4 headlines","few headlines (1-4)",N["gain_by_news_group"]),
        ("5+ headlines","many headlines (5+)",N["gain_by_news_group"]),("Top-20% vol.","top-20% volatility",N["gain_by_vol_group"]),
        ("COVID crash","COVID crash",N["gain_by_regime"])]
tick=["TSLA","JPM","NVDA","INTC","NFLX"]
fig,axes=plt.subplots(1,2,figsize=(3.5,2.05),sharey=True)
def panel(ax,labels,ql,ms,title):
    x=range(len(labels)); w=0.38
    ax.bar([i-w/2 for i in x],ql,w,color="#1f4e79",label="QLIKE")
    ax.bar([i+w/2 for i in x],ms,w,color="#9dbbd9",label="MSE")
    ax.axhline(0,color="black",lw=0.6)
    ax.set_xticks(list(x)); ax.set_xticklabels(labels,rotation=35,ha="right",fontsize=7)
    ax.set_title(title,fontsize=8)
    for i,v in enumerate(ql):
        ax.text(i-w/2,v+(0.15 if v>=0 else -0.15),f"{r1(v):+.1f}",ha="center",va="bottom" if v>=0 else "top",fontsize=6)
panel(axes[0],[g[0] for g in groups],[g[2][g[1]]["QLIKE"] for g in groups],[g[2][g[1]]["MSE"] for g in groups],"(a) By day type")
panel(axes[1],tick,[N["gain_by_ticker"][t]["QLIKE"] for t in tick],[N["gain_by_ticker"][t]["MSE"] for t in tick],"(b) By stock")
axes[0].set_ylabel("Error reduction (%)",fontsize=7.5)
axes[0].set_ylim(-4.2,6.2)
axes[1].legend(fontsize=6.5,frameon=False,loc="upper right")
plt.tight_layout(pad=0.2,w_pad=0.5)
plt.savefig("fig_gain_groups.pdf",bbox_inches="tight",pad_inches=0.02); plt.savefig("fig_gain_groups.png",dpi=200,bbox_inches="tight",pad_inches=0.02)

"""Regenerate report Figures 1–3 from the saved formal C study summary."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
out=root/'figures'; out.mkdir(exist_ok=True)
fs=pd.read_csv(root/'ICP_6x3_local_results/formal/summary.csv')
assert len(fs)==46 and fs.R_success.eq(300).all()
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':10,'legend.fontsize':9,'pdf.fonttype':42,'axes.titleweight':'bold'})
blue='#185b88'; orange='#b76027'; gray='#637381'; teal='#147d77'
def finish(fig,name):fig.tight_layout(pad=1.15);fig.savefig(out/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
def wilson(p,n):
 z=norm.ppf(.975);den=1+z*z/n;c=(p+z*z/(2*n))/den;h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den;return np.maximum(0,c-h),np.minimum(1,c+h)
fig,ax=plt.subplots(1,2,figsize=(7.1,2.65))
for g,color in [('A',gray),('B',blue)]:
 s=fs[(fs.model=='M0')&(fs.strategy==g)].sort_values('n');
 for a,metric in zip(ax,['Power_X2','Power_X3']):
  y=s[metric].to_numpy();lo,hi=wilson(y,300);a.plot(s.n,y,'o-',color=color,label=g);a.fill_between(s.n,lo,hi,color=color,alpha=.15);a.set(xscale='log',ylim=(-.04,1.04),xlabel='Samples per environment');a.grid(alpha=.16)
ax[0].set(title='(a) Parent $X_2$',ylabel='Selection probability');ax[1].set(title='(b) Parent $X_3$');ax[1].legend(title='Strategy',loc='lower right');finish(fig,'sample_size')
fig,ax=plt.subplots(1,2,figsize=(7.1,2.65));s=fs[(fs.model=='M0')&(fs.n==500)].sort_values('strategy');x=np.arange(6);y=s.Power_X2.to_numpy();lo,hi=wilson(y,300);ax[0].bar(x,y,color=[gray,gray,gray,orange,teal,blue]);ax[0].errorbar(x,y,yerr=np.maximum(0,[y-lo,hi-y]),fmt='none',ecolor='black',capsize=3,lw=.9);ax[0].set(xticks=x,xticklabels=s.strategy,ylim=(0,1.08),ylabel='Selection probability',title='(a) $X_2$ power');ax[1].bar(x,s.BlockingX2,color=[gray,gray,gray,orange,teal,blue]);ax[1].set(xticks=x,xticklabels=s.strategy,ylabel='Mean count',title='(b) Accepted sets omitting $X_2$');finish(fig,'targeted')
# DAG generated as vector drawing, with visible and hidden edges distinguished.
fig,ax=plt.subplots(figsize=(6.8,1.95));ax.axis('off');pos={'$X_1$':(0,0),'$X_2$':(1.3,0),'$Y$':(2.6,0),'$X_4$':(3.9,0),'$X_6$':(1.3,-.85),'$X_3$':(2.6,-.85),'$X_5$':(4.7,-.85),'$X_7$':(1.95,.9)}
for a,c in [('$X_1$','$X_2$'),('$X_2$','$Y$'),('$Y$','$X_4$'),('$X_2$','$X_6$'),('$X_3$','$Y$'),('$X_7$','$X_2$'),('$X_7$','$Y$')]:
 hidden=a=='$X_7$';ax.annotate('',xy=pos[c],xytext=pos[a],arrowprops=dict(arrowstyle='->',color=gray if hidden else blue,lw=1.35,linestyle='--' if hidden else '-',shrinkA=15,shrinkB=16))
for lab,(x,y) in pos.items():ax.text(x,y,lab,ha='center',va='center',fontsize=12,bbox=dict(boxstyle='round,pad=.35',facecolor='#eef3f8' if lab!='$X_7$' else '#f4f4f4',edgecolor=gray if lab=='$X_7$' else blue))
ax.text(1.42,.47,r'$\gamma$',color=gray);ax.text(2.43,.47,r'$\theta$',color=gray);ax.set(xlim=(-.45,5.15),ylim=(-1.2,1.25));finish(fig,'dag')

print('Generated DAG, sample-size and targeted-intervention figures.')

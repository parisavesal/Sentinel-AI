"""Generate self-contained dashboard and a static evaluation figure."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .model import ARTIFACTS

def main():
    docs=ARTIFACTS.parent/'docs'; r=json.loads((ARTIFACTS/'metrics.json').read_text())
    template=(docs/'dashboard.template.html').read_text()
    (docs/'dashboard.html').write_text(template.replace('__METRICS__',json.dumps(r,separators=(',',':'))).replace('__SAMPLES__',(ARTIFACTS/'demo.json').read_text()))
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(1,2,figsize=(11,4.1),layout='constrained')
    names={'logistic':'Logistic regression','gradient_boosting':'Gradient boosting','temporal_cnn':'Temporal CNN'}
    for n,c in r['curves'].items():
        ax[0].plot(c['recall'],c['precision'],label=f"{names[n]} ({r['test'][n]['average_precision']:.3f})")
        ax[1].plot(c['estimated'],c['observed'],marker='o',label=names[n])
    ax[0].axhline(r['splits']['test']['positives']/r['splits']['test']['windows'],ls='--',color='grey',label='Prevalence')
    ax[0].set(xlabel='Recall',ylabel='Precision',title='Held-out precision–recall',xlim=(0,1),ylim=(0,1.02));ax[0].legend(fontsize=8)
    ax[1].plot([0,1],[0,1],ls='--',color='grey');ax[1].set(xlabel='Mean predicted risk',ylabel='Observed event frequency',title='Calibration (quantile bins)',xlim=(0,1),ylim=(0,1));ax[1].legend(fontsize=8)
    fig.suptitle('SENTINEL AI  /  Synthetic machine benchmark',fontweight='bold');fig.savefig(docs/'evaluation.png',dpi=170);plt.close(fig)
if __name__=='__main__': main()

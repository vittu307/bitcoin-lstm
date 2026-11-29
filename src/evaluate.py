"""Métricas do retorno previsto e do preço reconstruído."""
from __future__ import annotations
import csv,json
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_error,mean_squared_error
from .config import GRAPHS,METRICS,PREDICTIONS
from .preprocessing import inverse_target

def mape(a,p):
    mask=np.abs(a)>1e-8; return float(np.mean(np.abs((a[mask]-p[mask])/a[mask]))*100) if mask.any() else 0.0
def direction(a,p): return float(np.mean(np.sign(a)==np.sign(p))*100)
def evaluate_model(model,data,history,symbol='BTC-USD',walk_forward=None):
    ar=inverse_target(data.y_test,data.target_scaler); pr=inverse_target(model.predict(data.X_test,verbose=0).ravel(),data.target_scaler); base=data.last_close_test; actual=base*(1+ar); pred=base*(1+pr)
    def met(a,p,ar_,pr_): return {'mae':float(mean_absolute_error(a,p)),'rmse':float(np.sqrt(mean_squared_error(a,p))),'mape':mape(a,p),'directional_accuracy':direction(ar_,pr_),'return_mae':float(mean_absolute_error(ar_,pr_)),'return_rmse':float(np.sqrt(mean_squared_error(ar_,pr_)))}
    b={'mae':float(mean_absolute_error(actual,base)),'rmse':float(np.sqrt(mean_squared_error(actual,base))),'mape':mape(actual,base),'directional_accuracy':None,'return_mae':float(mean_absolute_error(ar,np.zeros_like(ar))),'return_rmse':float(np.sqrt(mean_squared_error(ar,np.zeros_like(ar))))}
    out={'lstm':met(actual,pred,ar,pr),'baseline':b,'test_observations':len(actual),'symbol':symbol,'target':'Next_Return','target_description':'retorno percentual do fechamento do dia seguinte'}
    if walk_forward is not None: out['walk_forward']=walk_forward
    for d in (METRICS,PREDICTIONS,GRAPHS): d.mkdir(parents=True,exist_ok=True)
    (METRICS/'metrics.json').write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding='utf-8')
    with (METRICS/'metrics.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['model','mae','rmse','mape','directional_accuracy','return_mae','return_rmse']);
        for name in ('lstm','baseline'): v=out[name]; w.writerow([name,v['mae'],v['rmse'],v['mape'],v['directional_accuracy'] if v['directional_accuracy'] is not None else 'n/a',v['return_mae'],v['return_rmse']])
    records=[{'date':d.strftime('%Y-%m-%d'),'actual':float(a),'predicted':float(p),'baseline':float(b),'actual_return':float(x),'predicted_return':float(y)} for d,a,p,b,x,y in zip(data.test_dates,actual,pred,base,ar,pr)]
    (PREDICTIONS/'predictions.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    fig,ax=plt.subplots(figsize=(12,5)); ax.plot(data.test_dates,actual,label='Real'); ax.plot(data.test_dates,pred,label='LSTM retorno'); ax.plot(data.test_dates,base,label='Baseline',alpha=.7); ax.set_title('Preços reais, LSTM de retorno e baseline — teste'); ax.set_ylabel('USD'); ax.legend(); fig.tight_layout(); fig.savefig(GRAPHS/'predictions_vs_actual.png',dpi=140); plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4)); ax.axhline(0,color='black'); ax.scatter(data.test_dates,actual-pred,s=10,alpha=.7); ax.set_title('Resíduos da LSTM — preço reconstruído'); ax.set_ylabel('USD'); fig.tight_layout(); fig.savefig(GRAPHS/'residuals.png',dpi=140); plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4)); ax.plot(history.get('loss',[]),label='Treino'); ax.plot(history.get('val_loss',[]),label='Validação'); ax.set_title('Perda durante o treinamento do retorno'); ax.set_ylabel('MSE do retorno'); ax.legend(); fig.tight_layout(); fig.savefig(GRAPHS/'training_loss.png',dpi=140); plt.close(fig)
    return out,records

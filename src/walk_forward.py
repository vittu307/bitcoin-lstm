"""Validação walk-forward com treinamento separado por origem temporal."""
from __future__ import annotations
import json
import numpy as np
from sklearn.metrics import mean_absolute_error,mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from tensorflow import keras
from .config import FEATURES,METRICS,WINDOW_SIZE
from .feature_engineering import TARGET,add_technical_features
from .model import build_model,set_seed
from .preprocessing import inverse_target

def walk_forward_validate(frame,folds=3,window=WINDOW_SIZE,epochs=18):
    f=add_technical_features(frame); total=len(f); origins=[int(total*x) for x in (0.55,0.67,0.79)][:folds]; block=max(30,(total-window)//(folds+2)); fold_out=[]; pooled=[[],[],[],[]]
    for fold,origin in enumerate(origins,1):
        end=min(total,origin+block); xs=MinMaxScaler().fit(f.iloc[:origin][FEATURES]); ys=MinMaxScaler().fit(f.iloc[:origin][[TARGET]]); sx=xs.transform(f.iloc[:end][FEATURES]); sy=ys.transform(f.iloc[:end][[TARGET]]).ravel(); train_x=[];train_y=[];test_x=[];test_y=[];closes=[]
        for i in range(window-1,end):
            seq=sx[i-window+1:i+1]
            if i<origin: train_x.append(seq);train_y.append(sy[i])
            else: test_x.append(seq);test_y.append(sy[i]);closes.append(f['Close'].iloc[i])
        if not test_x: continue
        train_x,train_y,test_x,test_y=np.asarray(train_x),np.asarray(train_y),np.asarray(test_x),np.asarray(test_y); set_seed(); model=build_model(window,len(FEATURES)); split=max(1,int(len(train_x)*.85)); model.fit(train_x[:split],train_y[:split],validation_data=(train_x[split:],train_y[split:]),epochs=epochs,batch_size=32,shuffle=False,verbose=0,callbacks=[keras.callbacks.EarlyStopping(monitor='val_loss',patience=4,restore_best_weights=True)])
        ar=inverse_target(test_y,ys); pr=inverse_target(model.predict(test_x,verbose=0).ravel(),ys); closes=np.asarray(closes); actual=closes*(1+ar); pred=closes*(1+pr); result={'fold':fold,'train_observations':len(train_x),'test_observations':len(test_x),'origin_date':f.index[origin].strftime('%Y-%m-%d'),'mae':float(mean_absolute_error(actual,pred)),'rmse':float(np.sqrt(mean_squared_error(actual,pred))),'directional_accuracy':float(np.mean(np.sign(ar)==np.sign(pr))*100),'return_mae':float(mean_absolute_error(ar,pr))}; fold_out.append(result)
        for target,values in zip(pooled,(actual,pred,ar,pr)): target.extend(values.tolist())
    a,p,ar,pr=map(np.asarray,pooled); aggregate={'mae':float(mean_absolute_error(a,p)),'rmse':float(np.sqrt(mean_squared_error(a,p))),'directional_accuracy':float(np.mean(np.sign(ar)==np.sign(pr))*100),'return_mae':float(mean_absolute_error(ar,pr))} if len(a) else {}
    out={'method':'expanding_window','folds':fold_out,'aggregate':aggregate}; METRICS.mkdir(parents=True,exist_ok=True); (METRICS/'walk_forward.json').write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding='utf-8'); return out

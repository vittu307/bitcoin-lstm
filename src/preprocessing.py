"""Janelas temporais e escalonamento sem vazamento do futuro."""
from __future__ import annotations
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from .config import DATA_PROCESSED, FEATURES, RAW_FEATURES, WINDOW_SIZE
from .feature_engineering import TARGET, add_technical_features
@dataclass
class PreparedData:
    X_train: np.ndarray; y_train: np.ndarray; X_val: np.ndarray; y_val: np.ndarray; X_test: np.ndarray; y_test: np.ndarray
    train_dates: pd.DatetimeIndex; val_dates: pd.DatetimeIndex; test_dates: pd.DatetimeIndex; last_close_test: np.ndarray
    feature_scaler: MinMaxScaler; target_scaler: MinMaxScaler; feature_frame: pd.DataFrame

def prepare_data(frame: pd.DataFrame, window: int=WINDOW_SIZE)->PreparedData:
    feature_frame=add_technical_features(frame)
    if len(feature_frame)<=window+10: raise ValueError('Dados insuficientes para criar sequências técnicas.')
    n=len(feature_frame); train_end,val_end=int(n*.70),int(n*.85)
    feature_scaler,target_scaler=MinMaxScaler(),MinMaxScaler(); feature_scaler.fit(feature_frame.iloc[:train_end][FEATURES]); target_scaler.fit(feature_frame.iloc[:train_end][[TARGET]])
    sx=feature_scaler.transform(feature_frame[FEATURES]); sy=target_scaler.transform(feature_frame[[TARGET]]).ravel()
    X=[]; y=[]; dates=[]; closes=[]
    for i in range(window-1,len(feature_frame)):
        X.append(sx[i-window+1:i+1]); y.append(sy[i]); dates.append(feature_frame.index[i]); closes.append(feature_frame['Close'].iloc[i])
    X,y,dates,closes=np.asarray(X),np.asarray(y),pd.DatetimeIndex(dates),np.asarray(closes)
    train=dates<feature_frame.index[train_end]; val=(dates>=feature_frame.index[train_end])&(dates<feature_frame.index[val_end]); test=dates>=feature_frame.index[val_end]
    return PreparedData(X[train],y[train],X[val],y[val],X[test],y[test],dates[train],dates[val],dates[test],closes[test],feature_scaler,target_scaler,feature_frame)

def save_processed_data(data:PreparedData,output_dir:Path=DATA_PROCESSED)->dict:
    output_dir.mkdir(parents=True,exist_ok=True)
    for name,x,y,dates in [('train',data.X_train,data.y_train,data.train_dates),('validation',data.X_val,data.y_val,data.val_dates),('test',data.X_test,data.y_test,data.test_dates)]:
        np.savez_compressed(output_dir/f'{name}_sequences.npz',X=x,y=y); pd.DataFrame({'target_date':dates.strftime('%Y-%m-%d')}).to_csv(output_dir/f'{name}_dates.csv',index=False)
    payload={'feature_names':FEATURES,'raw_features':RAW_FEATURES,'target_name':TARGET,'target_description':'retorno percentual do fechamento do dia seguinte','window_size':int(data.X_train.shape[1]),'feature_scaler':{'data_min':data.feature_scaler.data_min_.tolist(),'data_max':data.feature_scaler.data_max_.tolist(),'scale':data.feature_scaler.scale_.tolist(),'min':data.feature_scaler.min_.tolist()},'target_scaler':{'data_min':data.target_scaler.data_min_.tolist(),'data_max':data.target_scaler.data_max_.tolist(),'scale':data.target_scaler.scale_.tolist(),'min':data.target_scaler.min_.tolist()}}
    (output_dir/'scalers.json').write_text(json.dumps(payload,indent=2,ensure_ascii=False),encoding='utf-8')
    summary={'window_size':int(data.X_train.shape[1]),'feature_count':int(data.X_train.shape[2]),'feature_names':FEATURES,'raw_features':RAW_FEATURES,'target':TARGET,'target_description':'retorno percentual do fechamento do dia seguinte','split_sizes':{'train':len(data.X_train),'validation':len(data.X_val),'test':len(data.X_test)},'saved_files':['train_sequences.npz','validation_sequences.npz','test_sequences.npz','train_dates.csv','validation_dates.csv','test_dates.csv','scalers.json']}
    (output_dir/'processed_data_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8'); return summary

def inverse_target(values,scaler): return scaler.inverse_transform(np.asarray(values).reshape(-1,1)).ravel()

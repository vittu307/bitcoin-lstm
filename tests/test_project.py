import numpy as np
import pandas as pd
from src.config import FEATURES
from src.feature_engineering import add_technical_features
from src.preprocessing import prepare_data,save_processed_data

def sample_frame(n=220):
    dates=pd.date_range('2024-01-01',periods=n,freq='D'); base=np.linspace(100,200,n)
    return pd.DataFrame({'Open':base,'High':base+2,'Low':base-2,'Close':base+1,'Volume':np.linspace(1000,2000,n)},index=dates)

def test_feature_engineering_is_causal_and_complete():
    f=add_technical_features(sample_frame()); assert set(FEATURES).issubset(f.columns); assert 'Next_Return' in f.columns; assert f.index.is_monotonic_increasing

def test_preprocessing_has_technical_features():
    p=prepare_data(sample_frame()); assert p.X_train.shape[1:]==(30,len(FEATURES)); assert len(p.X_test)>0; assert p.test_dates.is_monotonic_increasing

def test_target_is_next_day_return():
    frame=sample_frame(); p=prepare_data(frame); f=add_technical_features(frame); actual=p.target_scaler.inverse_transform(p.y_train[:1].reshape(-1,1))[0,0]; assert np.isclose(actual,f['Next_Return'].iloc[29])

def test_processed_sequences_and_scalers_are_saved(tmp_path):
    s=save_processed_data(prepare_data(sample_frame()),tmp_path); assert s['split_sizes']['train']>0; assert (tmp_path/'train_sequences.npz').exists(); assert (tmp_path/'scalers.json').exists()

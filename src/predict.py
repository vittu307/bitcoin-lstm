"""Previsão do retorno e reconstrução do fechamento futuro."""
from __future__ import annotations
import json
from .config import FEATURES,PREDICTIONS,WINDOW_SIZE
from .feature_engineering import add_technical_features
from .preprocessing import inverse_target

def predict_next_day(model,frame,feature_scaler,target_scaler):
    features=add_technical_features(frame); recent=features[FEATURES].tail(WINDOW_SIZE)
    if len(recent)<WINDOW_SIZE: raise ValueError('Dados insuficientes para previsão.')
    ret=float(inverse_target(model.predict(feature_scaler.transform(recent).reshape(1,WINDOW_SIZE,len(FEATURES)),verbose=0).ravel(),target_scaler)[0]); last=float(frame['Close'].iloc[-1]); result={'reference_date':frame.index[-1].strftime('%Y-%m-%d'),'last_close':last,'estimated_return_pct':ret*100,'estimated_close':last*(1+ret),'estimated_change_pct':ret*100,'target':'retorno percentual do próximo dia','disclaimer':'Previsão do modelo, não garantia de comportamento do mercado nem recomendação de investimento.'}
    PREDICTIONS.mkdir(parents=True,exist_ok=True); (PREDICTIONS/'next_day.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8'); return result

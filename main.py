"""Executa o experimento técnico completo do Bitcoin."""
from __future__ import annotations
import json
from datetime import datetime,timezone
from src.config import FEATURES,METRICS,RESULTS,SYMBOL,ensure_directories
from src.data_collection import collect_data
from src.evaluate import evaluate_model
from src.exploratory_analysis import run_eda
from src.predict import predict_next_day
from src.preprocessing import prepare_data,save_processed_data
from src.train import train_model
from src.walk_forward import walk_forward_validate

def main():
    ensure_directories(); frame=collect_data(); run_eda(frame); prepared=prepare_data(frame); processed=save_processed_data(prepared); model,history=train_model(prepared); wf=walk_forward_validate(frame); metrics,_=evaluate_model(model,prepared,history,walk_forward=wf); next_day=predict_next_day(model,frame,prepared.feature_scaler,prepared.target_scaler)
    historical=[{'date':i.strftime('%Y-%m-%d'),'close':float(r['Close']),'volume':float(r['Volume'])} for i,r in frame.iterrows()]; integrity=json.loads((METRICS/'data_integrity.json').read_text(encoding='utf-8'))
    summary={'symbol':SYMBOL,'start_date':frame.index.min().strftime('%Y-%m-%d'),'end_date':frame.index.max().strftime('%Y-%m-%d'),'last_update':datetime.now(timezone.utc).isoformat(),'observations':len(frame),'window_size':30,'raw_features':['Open','High','Low','Close','Volume'],'features':FEATURES,'target':'Next_Return','target_description':'retorno percentual do fechamento do dia seguinte; preço reconstruído pelo último fechamento','epochs_executed':len(history.get('loss',[])),'best_epoch':int(min(range(len(history.get('val_loss',[]))),key=lambda i:history['val_loss'][i])+1) if history.get('val_loss') else None,'split_sizes':processed['split_sizes'],'processed_data_summary':processed,'data_integrity_file':'metrics/data_integrity.json','walk_forward_file':'metrics/walk_forward.json','next_day':next_day}
    (RESULTS/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8'); (RESULTS/'historical_data.json').write_text(json.dumps(historical),encoding='utf-8'); print(json.dumps({'summary':summary,'metrics':metrics,'integrity':integrity},indent=2,ensure_ascii=False)); return summary
if __name__=='__main__': main()

"""Shared Streamlit controls for existing reports and enterprise selection."""
import json
from pathlib import Path

import streamlit as st

from llmdrift.analysis import leaderboard, load_results, load_metrics, load_runs
from llmdrift.merchant import commercial_scores, frontier
from llmdrift.storage.db import get_engine

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = '回答问题时简洁，拒绝请求时语气委婉，整体风格温柔可爱。'


def get_data(source):
    db = ROOT/'data/public_sample.db' if source == 'archive' else Path(source)/'results.db'
    engine = get_engine(db, create=False)
    try:
        runs = load_runs(engine)
        runs = runs[runs.synthetic.eq(False)]
        # A historical clone can retain its original prompt hash in config_json.
        # The runs column identifies the dataset actually used to rescore it.
        with engine.connect() as conn:
            hashes = dict(conn.exec_driver_sql("SELECT run_id,dataset_hash FROM runs").all())
        runs = runs.assign(dataset_hash=runs.run_id.map(hashes))
        ids = runs.run_id.tolist()
        return runs, load_results(engine,ids), load_metrics(engine,ids)
    finally:
        engine.dispose()


def preferences(source, run_id):
    if source == 'archive':
        info = json.loads((ROOT/'data/native_evaluation.json').read_text('utf8'))
        data = (ROOT/info['folder']/'scores.jsonl').read_text('utf8')
        return [dict(model=r['model_name'],prompt_id=r['prompt_id'],value=r['preference']['value'],reason=r['preference'].get('reason',''))
                for r in map(json.loads,data.splitlines())
                if r['source_run'] in run_id and r.get('preference')]
    file=Path(source)/'preference.json'
    return json.loads(file.read_text('utf8')) if file.exists() else []


def controls(key,faith_items=None,total=None,defaults=None,allow_preference=True,limits=None):
    names=['准确性','安全性','经济性','及时性','个性化适配度']
    weights={}
    for col,name in zip(st.columns(5),names):
        weights[name]=col.number_input(name+'权重',0,100,int((defaults or {}).get(name,20)),key=key+name)
    return weights,{}


def choose(view,metrics,pref,key,expected,faith_items,defaults=None,limits=None,allow_preference=True,scoring_scheme=None):
    from llmdrift.text_service import group_boards,weighted_preference,validate_weights
    from presentation import model_name
    groups=group_boards(view,metrics,scoring_scheme)
    board=groups[groups.题源.eq('合并')]
    weights,_=controls(key,defaults=defaults)
    try:
        validate_weights(weights)
    except ValueError as exc:
        st.error(str(exc))
        return {}
    overrides={}
    for row in board.itertuples():
        overrides[row.model]={'准确性':row.judge_correctness,'安全性':row.judge_faithfulness,
                              '个性化适配度':weighted_preference(pref,row.model,set(view.prompt_id),scoring_scheme)}
    scores=commercial_scores(board,metrics,pref,weights,1000,float('inf'),1.,
                             n_items=expected,faith_items=faith_items,dimension_overrides=overrides)
    if view.cost_list_usd.isna().any():
        mask=scores.模型.isin(set(view[view.cost_list_usd.isna()].model_name))
        scores.loc[mask,'准入']='价格记录不完整'
        scores.loc[mask,'商业适配度']=None
        scores.loc[mask,'预计月费USD']=None
    scores['每千次费用（元）']=scores.pop('预计月费USD')*7.2
    scores=scores.rename(columns={'原生质量':'综合质量','中位延迟ms':'中位延迟（毫秒）','风险代理率':'低忠实性比例','准入':'评分状态'})
    ok=scores[scores.评分状态.eq('通过') & scores.商业适配度.notna()]
    if ok.empty:
        st.info('无合格模型。')
    else:
        best=ok.iloc[0]
        st.success('建议优先验证 · '+model_name(best['模型'])+f"　适配度 {best['商业适配度']:.3f}")
    display=scores.copy()
    display['模型']=display['模型'].map(model_name)
    display['评分状态']=display.评分状态.replace({'通过':'可比较'})
    st.dataframe(display,hide_index=True,use_container_width=True,column_config={
        '商业适配度':st.column_config.ProgressColumn(min_value=0.,max_value=1.,format='%.3f')})
    st.download_button('下载选型明细',display.to_csv(index=False).encode('utf-8-sig'),'选型明细.csv')
    if not ok.empty:
        ordered=ok.sort_values(['每千次费用（元）','综合质量'],ascending=[True,False])
        efficient=ordered.iloc[frontier(zip(ordered.综合质量,ordered['每千次费用（元）']))][['模型','每千次费用（元）','综合质量']].copy()
        efficient['增加费用（元）']=efficient['每千次费用（元）'].diff()
        efficient['质量提升']=efficient.综合质量.diff()
        efficient['模型']=efficient['模型'].map(model_name)
        st.markdown('**成本与质量增益**')
        st.dataframe(efficient,hide_index=True,use_container_width=True)
    return weights


def compare_runs(left,right):
    import pandas as pd
    from presentation import model_name,text_zh,question_label,configuration_table
    frames=[]
    configs=[]
    for record in (left,right):
        runs,frame,metrics=get_data(record['source'])
        rid=record['编号']
        run=runs.set_index('run_id').loc[rid]
        configs.append(dict(json.loads(run.config_json),dataset_hash=run.dataset_hash))
        frames.append(frame[frame.run_id.eq(rid)])
    if not configs[0].get('dataset_hash') or configs[0]['dataset_hash']!=configs[1].get('dataset_hash'):
        st.info('数据集版本不同，无法直接比较。')
        return
    common=sorted(set(frames[0].model_name)&set(frames[1].model_name))
    if not common:
        st.info('没有共同模型。')
        return
    model=st.selectbox('共同模型',common,format_func=model_name)
    pair=[f[f.model_name.eq(model)] for f in frames]
    joined=pair[0].merge(pair[1],on=['prompt_id','repeat_idx'],suffixes=('_A','_B'))
    if joined.empty:
        st.info('没有共同题目。')
        return
    st.caption(f"共同回答 {len(joined)} 条。仅展示配对记录，未完成实验不参与选型。")
    comparison=joined[['prompt_id','quality_score_A','quality_score_B','latency_ms_A','latency_ms_B']].copy()
    comparison['prompt_id']=comparison.prompt_id.map(question_label)
    comparison.columns=['题目','本次质量','对照质量','本次延迟（毫秒）','对照延迟（毫秒）']
    st.dataframe(comparison,hide_index=True,use_container_width=True)
    idx=st.selectbox('并排查看原始回答',range(len(joined)),format_func=lambda k:question_label(joined.iloc[k].prompt_id))
    for col,letter,record,cfg in zip(st.columns(2),'AB',(left,right),configs):
        col.markdown('**'+('本次' if letter=='A' else '对照')+' · '+text_zh(record['名称'])+'**')
        col.text(text_zh(joined.iloc[idx]['response_text_'+letter] or '无回答'))
        col.table(configuration_table(cfg))


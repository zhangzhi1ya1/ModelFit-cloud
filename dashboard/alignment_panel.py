"""Enterprise report stage: blind human review, criteria refinement and held-out judge checks."""
import json,random,hashlib
from pathlib import Path
import streamlit as st
import pandas as pd
from filelock import FileLock
from llmdrift.alignment import split_questions,evaluate,validation,approved


def panel(source,rid,data,items,draft):
    st.subheader('人工偏好评价与裁判可信度验证')
    st.caption('原始评分仅为基线。匿名评价使用已保存回答，不重复调用客服模型。')
    key='alignment-'+rid
    path=Path(source)/('alignment-'+hashlib.sha256(rid.encode()).hexdigest()[:16]+'.json')
    initial={'labels':{},'tests':[],'prompt':'','criteria':'','version':0,'automatic':{}}
    if key not in st.session_state:
        st.session_state[key]=json.loads(path.read_text('utf8')) if path.exists() else initial
    state=st.session_state[key]
    def save():
        with FileLock(str(path)+'.lock'):
            tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(state,ensure_ascii=False),encoding='utf8'); tmp.replace(path)
    train,hold=split_questions(items)
    pairs={}
    for pid,g in data.groupby('prompt_id'):
        rows=[r for r in g.itertuples() if isinstance(r.response_text,str) and r.response_text.strip() and pd.isna(r.error_type)]
        random.Random(rid+pid).shuffle(rows)
        for i in range(0,len(rows)-1,2):
            a,b=rows[i:i+2]; pairs[f'{pid}/{i//2+1}']=(pid,a,b)
    if not pairs:
        st.info('暂无可比较回答。'); return {}
    prefs=draft['snapshot']['body']['preferences']
    st.write('企业偏好',prefs)
    choice=st.selectbox('匿名样本',list(pairs),format_func=lambda k:k+' · '+('校准' if pairs[k][0] in train else '独立验证'),key=key+'pair')
    pid,a,b=pairs[choice]
    st.write(items[pid].prompt)
    for col,label,row in zip(st.columns(2),('A','B'),(a,b)):
        col.markdown('**回答 '+label+'**'); col.text(row.response_text)
    old=state['labels'].get(choice,{})
    with st.form(key+choice):
        aa=st.checkbox('A 符合企业偏好',value=old.get('A',False)); bb=st.checkbox('B 符合企业偏好',value=old.get('B',False))
        winner=st.radio('相对偏好',['A','B','平局','均不符合'],index=['A','B','平局','均不符合'].index(old.get('winner','平局')))
        reason=st.text_area('原因 / 需要补充的评价标准',value=old.get('reason',''))
        if st.form_submit_button('保存人工标注'):
            state['labels'][choice]={'A':aa,'B':bb,'winner':winner,'reason':reason}; state['tests']=[]; state['automatic']={}; save(); st.rerun()
    st.caption(f'已标注 {len(state["labels"])} / {len(pairs)} 组。校准与验证按题目隔离。')
    training={k:v for k,v in state['labels'].items() if pairs[k][0] in train}
    held={k:v for k,v in state['labels'].items() if pairs[k][0] in hold}
    st.markdown('**评价标准迭代（Criteria Drift）**')
    criteria=st.text_area('确认后的偏好规则',value=state['criteria'] or str(prefs),key=key+'criteria')
    if st.button('确认标准新版本',key=key+'confirm'):
        state.update(criteria=criteria,version=state['version']+1,labels={},tests=[],prompt='',automatic={}); save(); st.rerun()
    st.caption('修改标准后须重新标注，避免混用旧标准。')
    from llmdrift.enterprise import ask,JUDGE
    def call(system,payload): return ask(system,payload,1200,JUDGE)
    def payload(k):
        p,x,y=pairs[k]; return {'question':items[p].prompt,'preferences':prefs,'A':x.response_text,'B':y.response_text}
    if st.button('根据校准反馈生成候选 Prompt（调用裁判API）',disabled=not training or not state['version'],key=key+'generate'):
        try:
            examples=[dict(payload(k),human=v) for k,v in training.items()]
            result=call('根据人工标注归纳偏好判断边界，保持已确认标准不变。返回 {"prompt":"候选判定细则"}。',{'criteria':state['criteria'],'examples':examples})
            state['prompt']=str(result['prompt']); state['tests']=[]; state['automatic']={}; save()
        except Exception as e: st.error(str(e))
    st.text(state['prompt'] or '尚无候选 Prompt')
    st.caption(f'独立验证已标注 {len(held)} 组；每组将调用裁判3次（基线、候选、重复候选）。')
    if st.button('执行独立验证（调用裁判API）',disabled=not held or not state['prompt'],key=key+'validate'):
        state['tests']=[]; state['automatic']={}; save()
        try:
            for k,v in held.items():
                p=payload(k); base=state['criteria']; candidate=base+'\n'+state['prompt']
                state['tests'].append(dict(sample=k,human=v,baseline=evaluate(base,p,call),candidate=evaluate(candidate,p,call),repeat=evaluate(candidate,p,call)))
        except Exception as e: st.error(str(e))
        save()
    passed=False
    if state['tests']:
        report=validation(state['tests']); st.json(report)
        passed=len(state['tests'])==len(held) and approved(report,len({pairs[r['sample']][0] for r in state['tests']}))
        st.write('试验门槛通过' if passed else '验证不足或未通过')
        for r in state['tests']:
            if any(r['human'][k]!=r['candidate'][k] for k in ('A','B')): st.write('Bad Case',r)
    st.download_button('下载人工标注、标准版本与验证记录',json.dumps(dict(state,run_id=rid),ensure_ascii=False,indent=2),'alignment.json',key=key+'export')
    if st.button('使用通过验证的裁判评分剩余回答（调用API）',disabled=not passed,key=key+'remaining'):
        try:
            for k in pairs:
                if k not in state['labels'] and k not in state.get('automatic',{}):
                    state.setdefault('automatic',{})[k]=evaluate(state['criteria']+'\n'+state['prompt'],payload(k),call)
                    save()
        except Exception as e: st.error(str(e))
    scores={}
    for k,(p,x,y) in pairs.items():
        v=state['labels'].get(k) or (state.get('automatic',{}).get(k) if passed else None)
        if v:
            for label,row in [('A',x),('B',y)]: scores[(row.model_name,p)]=v[label]
    st.caption(f'已获得人工或验证后偏好判定 {len(scores)} 条。')
    return scores

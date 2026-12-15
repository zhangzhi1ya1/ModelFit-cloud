"""Enterprise workflow. Each paid action requires a separate button press."""
import json
import math
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st
from access_key import key_ready, current_key

from llmdrift.config import load_models
from llmdrift.cost_estimate import estimate_cost
from llmdrift.enterprise import (evidence_issue,evidence_options,audit_candidates, manual_review, AXES, TYPES, METHODS, GEN, JUDGE, ROOT, VERSION, LIMIT,
    budget, check, classify, digest, dump, generate, knowledge, price, recommend, slots, unique, validate, passages, norm, prepare_rules)
from llmdrift.merchant import fetch_page, save_draft
from llmdrift.uploads import SCENES
from presentation import model_name

SOURCE_MTIME = Path(__file__).stat().st_mtime_ns
state=st.session_state


def paid(label,cost,key):
    st.caption(f"预计费用约 {cost:.3f} 元，按配置列价及预留输出估算，实际以服务商账单为准。")
    ready=key_ready()
    if ready and label=="提取二级标签":
        if st.button("检查模型访问（仅查询模型列表）"):
            from llmdrift.enterprise import check_access
            try:
                with st.spinner("正在查询硅基流动模型列表"):
                    missing=check_access(current_key())
                if missing:
                    st.warning("列表中未找到以下模型，请核对可用性："+ "、".join(missing))
                else:
                    st.success("模型列表可访问，已找到出题与裁判模型。未检查余额或实际推理权限。")
            except ValueError as exc:
                st.error(str(exc))
    ok=st.checkbox("同意将本次资料发送至硅基流动并承担调用费用",key="pay"+key)
    return st.button(label,key="call"+key,type="primary",disabled=not ready or not ok) and ok and ready


def sources():
    st.subheader("02　企业知识库")
    st.caption("网址导入、文件上传、手动输入任选一种即可，也可以组合使用。")
    urls=st.text_area("公开网页地址（每行一个）",height=80)
    if st.button("读取网页",disabled=not urls.strip()):
        pages=[]
        for url in dict.fromkeys(urls.split()):
            try:
                text,_,final=fetch_page(url)
                if not text.strip():
                    raise ValueError()
                pages.append(dict(source=final,original=url,text=text))
            except Exception:
                st.error("网页无法读取，请检查地址或粘贴正文。")
                return None
        state["pages"]=(urls,pages)
    previous,docs=state.get("pages",("",[]))
    docs=list(docs) if previous==urls else []
    files=st.file_uploader("上传资料（可多选）",type=["txt","md","csv","json","jsonl","html"],accept_multiple_files=True)
    manual=st.text_area("手动输入或补充业务资料",height=140)
    if urls.strip() and not docs:
        st.info("请先读取网址，或清空地址后使用其他资料。")
        return None
    for f in files:
        try:
            docs.append(dict(source=f.name,text=f.getvalue().decode("utf-8-sig")))
        except UnicodeError:
            st.error("请将文本文件另存为 UTF-8。")
            return None
    if manual.strip():
        docs.append(dict(source="手动输入",text=manual))
    if not docs:
        return None
    if any(not d["text"].strip() for d in docs):
        raise ValueError("资料中存在空文件。")
    kb=knowledge(docs)
    with st.expander("查看完整资料与来源"):
        st.text(kb)
    size=budget(kb,12000)
    st.caption(f"{len(docs)} 份资料 · 预计 {size-12000:,} 词元 · 平台预算 {LIMIT:,}，预留 12,000 用于问题、指令与输出。")
    return docs


def preferences():
    st.subheader("03　客服偏好")
    a,b=st.columns(2)
    values={}
    for col,k,options in [(a,"回复长度",["简短直接","适中","详细分步"]),(b,"沟通语气",["专业正式","自然亲切","温柔可爱","其他"]),
                          (a,"推荐策略",["仅按需推荐","主动推荐合适选项","不主动推荐"]),(b,"追问策略",["缺少必要信息才追问","先追问再建议","给出条件式建议并追问"])]:
        choice=col.selectbox(k,options,index=None,placeholder="请选择")
        if choice=="其他":
            choice=col.text_input("自定义沟通语气",placeholder="请手动填写，例如：耐心、克制，避免使用网络流行语",max_chars=200).strip()
        values[k]=choice
    extra=st.text_area("自定义要求（选填）",max_chars=800)
    if not all(values.values()):
        return None
    return "；".join(k+"："+v for k,v in values.items())+("；"+extra if extra else "")


def quotas(title,counts,key):
    st.markdown("**"+title+"**")
    table=pd.DataFrame([dict(类别=k,题数=v) for k,v in counts.items()])
    edited=st.data_editor(table,disabled=["类别"],hide_index=True,key=key,
        column_config={"题数":st.column_config.NumberColumn(min_value=0,max_value=60,step=1,required=True)})
    result=dict(zip(edited.类别,map(int,edited.题数)))
    st.caption(f"合计 {sum(result.values())} 题")
    return result


def resolve_pending(pool,kb,key):
    pending=[q for q in pool["items"] if q["audit"].get("status")=="pending"]
    if not pending:
        return False
    st.warning("候选题核验暂停 · "+pending[0]["audit"]["reason"])
    st.info(f"当前会话已保留 {len(pending)} 道待核验题。请勿刷新页面。仅重试核验不会重新出题。")
    with st.expander("查看待核验题目"):
        st.dataframe([{"问题":q["prompt"],"参考答案":q["answer"],"依据":" / ".join(q["quotes"])} for q in pending],hide_index=True)
        st.download_button("下载待核验草稿",dump(pending).encode(),"待核验草稿.json")
    others=[q for q in pool["items"] if q["audit"].get("status")!="pending"]
    fee=price(JUDGE,budget(kb)+8000,2000)
    retry_key="audit"+key+digest(pending)+str(pool.get("attempts",0))
    if paid("仅重试核验",fee,retry_key):
        pool["attempts"]=pool.get("attempts",0)+1
        with st.spinner("正在核验已保存的候选题"):
            audit_candidates(kb,pending,others,api_key=current_key())
        st.rerun()
    if st.button("本批转为人工审核（不调用模型）",key="manual"+key):
        manual_review(pending)
        st.rerun()
    return True


def review(pool,kb,prefs,key,fee):
    items=pool["items"]
    if not items:
        st.info("已删除全部题目，请重新生成。")
        if st.button("重新配置"):
            state.pop("pool_key",None)
            del state["pool"]
            st.rerun()
        return
    count=sum(bool(q.get("approved")) for q in items)
    st.subheader("05　逐题审核")
    if len(items)<pool["generated"]:
        st.caption(f"原配额 {pool['generated']} 题，已删除 {pool['generated']-len(items)} 题。发布时只保留已确认的题目。")
    st.progress(count/len(items),text=f"已确认 {count} / {len(items)}")
    with st.expander("查看保留题目的分布"):
        st.table(pd.crosstab(pd.Series([q["scene"] for q in items],name="场景"),pd.Series([q["kind"] for q in items],name="类型")))
    index=st.selectbox("审核题目",range(len(items)),format_func=lambda i:
        f"{i+1} · {'已确认' if items[i].get('approved') else '待审核'} · {items[i]['prompt'][:50]}",key="pick"+key)
    q=items[index]
    token=key+str(index)+digest({k:v for k,v in q.items() if k!="approved"})
    with st.container(border=True):
        st.write(" · ".join(q[k] for k in ("scene","tag","kind")))
        st.caption("切换题目前请先保存或确认。")
        with st.expander("核对商户偏好与原始资料"):
            st.text(prefs)
            st.text(kb)
        audit=q["audit"]
        if audit.get("status")=="manual":
            st.warning("人工审核 · "+audit["reason"])
        else:
            (st.info if audit["ok"] else st.warning)("生成时核验 · "+audit["reason"])
        edited=q.copy()
        edited["prompt"]=st.text_area("用户问题",q["prompt"],key="p"+token)
        edited["answer"]=st.text_area("参考答案",q["answer"],key="a"+token)
        if q["kind"]=="多知识推理":
            options=evidence_options(kb)
            edited["quotes"]=st.multiselect("知识依据（至少选择两段不同原文）",options,
                default=[s for s in q["quotes"] if s in options],key="q"+token)
            for n,quote in enumerate(edited["quotes"],1):
                st.text(f"{n}. {quote}")
        else:
            edited["quotes"]=st.text_area("知识依据（每行一段原文）","\n".join(q["quotes"]),key="q"+token).splitlines()
        issue=evidence_issue(edited,kb)
        if issue:
            st.warning(issue)
        st.markdown("**原子评分规则**")
        for note in q.get("rule_notes",[]):
            st.caption(note)
        if q.get("rule_error"):
            st.warning("生成时待修正 · "+q["rule_error"])
        df=st.data_editor(pd.DataFrame(q["rules"]).reindex(columns=["axis","method","criterion"]),hide_index=True,num_rows="dynamic",
            column_config={"axis":st.column_config.SelectboxColumn("能力指标",options=AXES,required=True),
            "method":st.column_config.SelectboxColumn("方式",options=METHODS,required=True),
            "criterion":st.column_config.TextColumn("通过条件或匹配值",required=True,width="large")},key="r"+token)
        edited["rules"],changes=prepare_rules(df.fillna("").to_dict("records"),edited["answer"])
        for note in changes:
            st.info(note)
        if changes:
            st.dataframe(edited["rules"],hide_index=True,column_config={"axis":"能力指标","method":"方式","criterion":"保存后的规则"})
        edited.pop("rule_error",None)
        if edited!=q and q.get("approved"):
            q["approved"]=False
            st.warning("内容已有变化，请重新确认。")
        ok=st.checkbox("已核对问题、参考答案、依据及每条评分规则",key="ok"+token+digest(edited))
        a,b,c=st.columns(3)
        if a.button("确认本题",disabled=not ok or bool(issue),key="accept"+token,type="primary"):
            check(edited,kb)
            if any(not any(text in d["text"] for d in pool["sources"]) for text in edited["quotes"]):
                raise ValueError("依据须来自资料正文。")
            unique(items[:index]+[edited]+items[index+1:])
            if audit["ok"] is False and digest([edited[k] for k in ("answer","prompt","quotes")])==audit.get("original"):
                raise ValueError("核验存在疑点，请修订题目、答案或知识依据，或重新生成。")
            items[index]=dict(edited,approved=True)
            st.rerun()
        if b.button("保存为待审核",key="save"+token):
            check(edited,kb,draft=True)
            items[index]=dict(edited,approved=False)
            st.rerun()
        if c.button("删除本题",key="del"+token):
            items.pop(index)
            st.rerun()
        with st.expander("重新生成本题"):
            if paid("按原场景与类型重新生成",fee,token):
                spec={k:q[k] for k in ("scene","tag","kind")}
                items[index]=generate(kb,prefs,[spec],items,api_key=current_key())[0]
                st.rerun()
    if st.button("发布黄金评测集",disabled=not all(x.get("approved") for x in items),type="primary"):
        body=json.loads(dump(pool))
        body["retained_scenes"]=dict(Counter(x["scene"] for x in items))
        body["retained_types"]=dict(Counter(x["kind"] for x in items))
        snapshot=dict(body=body,version=digest(body))
        validate(snapshot)
        state.setdefault("published",{})[snapshot["version"]]=snapshot
        state["released"]=(key,snapshot["version"])
        st.rerun()


def configure(docs,prefs):
    kb=knowledge(docs)
    kid=digest(docs)
    cache=state.get("analysis",{})
    st.subheader("04　场景与题型配额")
    if cache.get("id")!=kid:
        cache=dict(id=kid,tags=[],issues={})
    tags=cache["tags"]
    if not tags:
        if paid("提取二级标签",price(GEN,budget(kb)+600,3500),kid):
            with st.spinner("正在读取完整知识库"):
                issues={}
                found=classify(kb,api_key=current_key(),issues=issues)
                state["analysis"]=dict(id=kid,tags=found,issues=issues,attempted=True)
            st.rerun()
    if cache.get("issues"):
        st.warning("已跳过未通过校验的标签："+"、".join(f"{k} {v} 条" for k,v in cache["issues"].items())+"。")
    if not tags and cache.get("attempted"):
        st.info("本次没有可用标签。可直接选择知识库原文手动添加，无需重新调用模型。")
    with st.expander("手动补充标签（不调用模型）",expanded=not tags and bool(cache.get("attempted"))):
        lines=passages(kb)
        with st.form("manual-tag-"+kid,clear_on_submit=True):
            scene=st.selectbox("一级场景",SCENES)
            label=st.text_input("二级标签",max_chars=80).strip()
            quotes=st.multiselect("选择对应的知识库原文",list(dict.fromkeys(lines)))
            if st.form_submit_button("添加标签"):
                if not norm(label) or not quotes:
                    st.error("请填写标签并选择至少一段原文。")
                else:
                    entry=next((t for t in tags if t["scene"]==scene and norm(t["tag"])==norm(label)),None)
                    if entry is None:
                        tags.append(dict(scene=scene,tag=label,quotes=quotes))
                    else:
                        entry["quotes"]=list(dict.fromkeys(entry["quotes"]+quotes))
                    state["analysis"]=cache
                    st.rerun()
    if not tags:
        return None
    st.caption("频次为标签对应的去重原文片段数，用于推荐题数，不代表真实咨询量。")
    st.dataframe([{"一级场景":t["scene"],"二级标签":t["tag"],"频次":len(t["quotes"]),"原文":"；".join(t["quotes"])} for t in tags],hide_index=True)
    a,b=st.columns(2)
    with a:
        scenes=quotas("业务场景",recommend(tags),"scenes"+kid)
    with b:
        types=quotas("问题类型",dict(zip(TYPES,[10,7,5,4,4])),"types"+kid)
    if types.get("多知识推理",0) and len(evidence_options(kb))<2:
        st.warning("知识库不足两段不同原文。请补充独立业务事实，或将多知识推理设为 0 并把题数分配到其他类型。")
        return None
    plan=slots(scenes,types,tags)
    config=dict(sources=docs,preferences=prefs,tags=tags,scenes=scenes,types=types,prompt_version=VERSION,
                generator=GEN.model,judge=JUDGE.model,slots=plan)
    key=digest(config)
    if state.get("pool_key") not in (None,key) and state.get("pool",{}).get("items"):
        st.warning("配置已变化。重新出题将替换未发布的候选题，已发布的版本不受影响。")
        if not st.button("按新配置重建候选题"):
            return None
    if state.get("pool_key")!=key:
        state.update(pool_key=key,pool=dict(config,items=[],generated=0))
        state.pop("released",None)
    pool=state["pool"]
    if resolve_pending(pool,kb,key):
        return None
    generation_fee=price(GEN,budget(kb)+3500,6000)
    fee=generation_fee+price(JUDGE,budget(kb)+8000,2000)
    if pool["generated"]<len(plan):
        batches=math.ceil((len(plan)-pool["generated"])/5)
        st.caption(f"已生成 {pool['generated']} / {len(plan)} 题 · 剩余 {batches} 批")
        manual=st.toggle("剩余候选题由我逐题核验，跳过自动核验",key="manual-rest"+key)
        if manual:
            st.caption("仅调用出题模型，正式评测仍使用原有裁判。")
        if paid("仅生成候选题" if manual else "生成并核验候选题",
                (generation_fee if manual else fee)*batches,"gen"+key+str(pool["generated"])+str(manual)):
            bar=st.progress(pool["generated"]/len(plan))
            while pool["generated"]<len(plan):
                offset=pool["generated"]
                pool["items"].extend(generate(kb,prefs,plan[offset:offset+5],pool["items"],api_key=current_key(),manual=manual))
                pool["generated"]=len(pool["items"])
                bar.progress(pool["generated"]/len(plan))
                if any(q["audit"].get("status")=="pending" for q in pool["items"][offset:]):
                    break
            st.rerun()
        return None
    if state.get("released",(None,))[0]==key:
        version=state["released"][1]
        if st.button("继续编辑并创建新版本"):
            del state["released"]
            st.rerun()
        return state["published"][version]
    review(pool,kb,prefs,key,fee)


def create():
    docs=sources()
    if not docs:
        return
    prefs=preferences()
    if prefs:
        return configure(docs,prefs)


def run(name,go):
    snapshot=create()
    if not snapshot:
        return
    items=validate(snapshot)
    body=snapshot["body"]
    version=snapshot["version"]
    prefs=body["preferences"]
    st.success(f"黄金评测集 · {version[:12]} · {len(items)} 题")
    st.download_button("下载版本快照（含完整知识库，请妥善保管）",dump(snapshot).encode(),f"golden-{version[:12]}.json")
    with st.expander("核对版本与内容"):
        st.text(prefs)
        st.text(knowledge(body["sources"]))
        st.dataframe([{"问题":q["prompt"],"参考答案":q["answer"],"评分规则":dump(q["rules"])} for q in body["items"]])
    available=[m for m in load_models(ROOT/"config/siliconflow.yaml") if m.enabled]
    models=st.multiselect("候选模型",[m.name for m in available],default=[m.name for m in available],format_func=model_name)
    if not models:
        return
    cost=estimate_cost(items,[m for m in available if m.name in models],prefs,snapshot=snapshot)
    st.write(f"预计评测费用 {cost['lower_cny']:.2f}—{cost['upper_cny']:.2f} 元")
    confirmed=st.checkbox("确认使用此版本的知识库、客服指令及已审核的黄金评测集",key="reuse"+version)
    if st.button("保存并前往执行评测",type="primary",disabled=not confirmed or not name.strip()):
        from datetime import datetime,timezone
        draft=dict(enterprise=True,name=name.strip(),industry="企业客服",snapshot=snapshot,
            tests=[i.model_dump(mode="json") for i in items],knowledge=items[0].context,preferences=prefs,
            weights=dict.fromkeys(AXES,20),models=models,status="planned",scoring_scheme=VERSION,
            cost_estimate=cost,created_at=datetime.now(timezone.utc).isoformat())
        folder=save_draft(draft)
        state.setdefault("own_plans",[]).append(folder.name)
        go("execute")

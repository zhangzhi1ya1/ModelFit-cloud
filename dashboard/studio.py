"""Enterprise workflow. Each paid action requires a separate button press."""
import json
import math
import secrets
import re
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st
from access_key import key_ready, current_key

from llmdrift.config import load_models
from llmdrift.cost_estimate import estimate_cost
from llmdrift.enterprise import (align_kind,question_rules,QUESTION_AXES,axis_coverage,review_row,check_review_format,METHODS,evidence_options,missing_slots, AXES, TYPES, GEN, JUDGE, ROOT, VERSION, LIMIT,
    budget, classify, digest, dump, generate, dedup_fee, knowledge, price, recommend, slots, validate, passages, norm)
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


ARCHIVE=ROOT/"data"/"merchants"/"datasets"


def store_version(code,stage,body):
    snapshot=dict(body=body,version=digest(body))
    folder=ARCHIVE/digest(code)
    target=folder/(stage+"-"+snapshot["version"]+".json")
    try:
        folder.mkdir(parents=True,exist_ok=True)
        if not target.exists():
            temp=folder/(secrets.token_hex(16)+".tmp")
            temp.write_text(dump(snapshot),"utf8")
            temp.replace(target)
    except OSError:
        raise ValueError("本次保存失败，题目仍在当前会话中。请勿刷新，稍后重试。") from None
    return snapshot


def recover():
    pool=state.get("pool")
    if pool and pool.get("items") and "restored" not in state:
        # Preserve a pre-upgrade session even if the input widgets have reset.
        active=state.setdefault("dataset_codes",{}).setdefault(state["pool_key"],secrets.token_hex(16))
        if state.get("checkpoint")!=active:
            store_version(active,"progress",pool)
            state["checkpoint"]=active
    with st.expander("恢复已保存的评测集"):
        if pool and pool.get("items") and "restored" not in state:
            if st.button("继续上次生成的评测集"):
                state.update(restored=dict(body=pool,version=digest(pool)),restore_code=active)
                st.rerun()
        code=st.text_input("恢复码",type="password",max_chars=32).strip()
        backup=st.file_uploader("或上传初始集、黄金集备份",type=["json"])
        if st.button("恢复评测集"):
            if backup is not None:
                snap=json.loads(backup.getvalue())
                code=secrets.token_hex(16)
            else:
                if not re.fullmatch("[0-9a-f]{32}",code):
                    raise ValueError("请输入有效恢复码或上传备份。")
                folder=ARCHIVE/digest(code)
                latest=max(folder.glob("*.json"),key=lambda f:f.stat().st_mtime_ns,default=None)
                if latest is None:
                    raise ValueError("未找到记录，请检查恢复码或上传备份。")
                snap=json.loads(latest.read_text("utf8"))
            body=snap["body"]
            if snap["version"]!=digest(body) or body["prompt_version"]!=VERSION:
                raise ValueError("备份版本或内容校验失败。")
            if "retained_types" in body and body.get("release_mode")!="automatic":
                validate(snap)
            else:
                if not 1<=len(body["slots"])<=60 or len(body["items"])>len(body["slots"]):
                    raise ValueError("备份题量无效。")
                budget(knowledge(body["sources"]),12000)
                if len(body["items"])+len(missing_slots(body["slots"],body["items"]))!=len(body["slots"]):
                    raise ValueError("备份与题目配额不匹配。")
            state.update(restored=snap,restore_code=code)
            st.rerun()
    if "restored" in state:
        if st.button("返回新建评测"):
            del state["restored"]
            st.rerun()
        snap=state["restored"]
        if "retained_types" in snap["body"] and snap["body"].get("release_mode")!="automatic":
            st.caption("恢复码（仅供本人使用）")
            st.code(state["restore_code"],language=None)
            return store_version(state["restore_code"],"golden",snap["body"])
        return finish(snap["body"],state["restore_code"])


def supplement(pool,code,kb):
    items=pool["items"]
    missing=missing_slots(pool["slots"],items)
    if not missing:
        if state.get("fillreport"+digest(code)):
            st.dataframe(state["fillreport"+digest(code)],hide_index=True,use_container_width=True)
        return
    st.markdown(f"**补充题目 · 当前 {len(items)} 题，目标 {len(pool['slots'])} 题**")
    st.caption("待补题型 · "+"、".join(f"{kind} {n} 题" for kind,n in Counter(s["kind"] for s in missing).items()))
    # One slot per request avoids ambiguous slot mapping; no hidden paid retries.
    fee=dedup_fee(kb,items)*len(missing)
    report_key="fillreport"+digest(code)
    if paid(f"补充生成 {len(missing)} 题",fee,"fill"+digest([code,items])):
        start=len(items)
        avoid=[{"prompt":p,"rules":[]} for p in dict.fromkeys(pool.get("excluded_questions",[])+state.get("excluded"+digest(code),[]))]
        report=[]
        bar=st.progress(0)
        for pos,spec in enumerate(missing,1):
            details={}
            with st.spinner(f"正在补充 {pos}/{len(missing)}：{spec['kind']} · {spec['tag']}"):
                try:
                    rows=generate(kb,pool["preferences"],[spec],items+avoid,api_key=current_key(),diagnostics=details)
                except ValueError as exc:
                    rows=[]
                    details["失败原因"]=str(exc)
                items.extend(review_row(q) for q in rows)
                pool["generated"]=len(items)
                report.append({"题型":spec["kind"],"标签":spec["tag"],"加入":len(rows),"详情":"；".join(f"{k}: {v}" for k,v in details.items()) or "无返回题目"})
                state[report_key]=report
                store_version(code,"progress",pool)
            bar.progress(pos/len(missing))
        if len(items)>start:
            state["next"+digest(code)]=start
            st.rerun()
    if state.get(report_key):
        report=state[report_key]
        st.caption(f"上次补题：尝试 {len(report)} 次，加入 {sum(r['加入'] for r in report)} 题。已有审核进度已保留。")
        st.dataframe(report,hide_index=True,use_container_width=True)


def review(pool,code,kb):
    items=pool["items"]
    key=digest(code)
    if pool.get("release_mode")=="manual" and "retained_types" in pool:
        return store_version(code,"golden",pool)
    store_version(code,"progress",pool)
    st.subheader("05　逐题人工审核")
    st.download_button("下载审核进度",dump(dict(body=pool,version=digest(pool))).encode(),"审核进度.json")
    if not items:
        supplement(pool,code,kb)
        return
    count=sum(bool(q.get("approved")) for q in items)
    st.progress(count/len(items),text=f"已确认 {count} / {len(items)}")
    st.caption("各能力覆盖题数 · "+"、".join(f"{k} {v}" for k,v in axis_coverage(items).items()))
    if any(q.get("requested_kind") for q in items):
        st.caption("实际题型 · "+"、".join(f"{k} {n} 题" for k,n in Counter(q["kind"] for q in items).items()))
    pick="pick"+key
    if "next"+key in state:
        state[pick]=min(state.pop("next"+key),len(items)-1)
    index=st.selectbox("审核题目",range(len(items)),format_func=lambda i:
        f"{i+1} · {'已确认' if items[i].get('approved') else '待审核'} · {items[i]['prompt'][:50]}",key=pick)
    q=items[index]
    token=key+str(index)+digest(q)
    def persist(target):
        store_version(code,"progress",pool)
        state["next"+key]=target
        st.rerun()
    with st.container(border=True):
        st.write(" · ".join(q[k] for k in ("scene","tag","kind")))
        edited=q.copy()
        edited["prompt"]=st.text_area("用户问题",q["prompt"],key="p"+token)
        edited["answer"]=st.text_area("参考答案",q["answer"],key="a"+token)
        st.markdown("**知识依据**")
        for quote in q["quotes"]:
            st.text(quote)
        if not q["quotes"]:
            st.caption("缺少原文依据")
        st.markdown("**业务评分规则**")
        df=st.data_editor(pd.DataFrame(q["rules"],columns=["axis","method","criterion"]),
            hide_index=True,num_rows="dynamic",column_config={
            "axis":st.column_config.SelectboxColumn("能力指标",options=QUESTION_AXES,required=True),
            "method":st.column_config.SelectboxColumn("方式",options=METHODS,required=True),
            "criterion":st.column_config.TextColumn("通过条件或匹配值",required=True,width="large")},key="r"+token)
        edited["rules"]=df.fillna("").to_dict("records")
        business=edited["rules"]
        if business:
            left,right=st.columns([4,1],vertical_alignment="bottom")
            selected=left.multiselect("选择要删除的规则",range(len(business)),
                format_func=lambda i:f"{i+1} · {business[i]['axis']} · {str(business[i]['criterion'])[:45]}",
                key="remove-rules"+token+digest(business))
            if right.button("删除选中行",disabled=not selected,key="drop"+token):
                edited["rules"]=[r for i,r in enumerate(business) if i not in selected]
                items[index]=dict(edited,approved=False)
                persist(index)
        changed=edited!=q
        a,b,c=st.columns(3)
        if a.button("确认本题",key="accept"+token,type="primary"):
            try:
                check_review_format(edited,kb)
            except ValueError as exc:
                st.error(str(exc))
            else:
                items[index]=dict(edited,approved=True)
                target=next((j%len(items) for j in range(index+1,index+len(items)) if not items[j%len(items)].get("approved")),index)
                persist(target)
        if b.button("保存为待审核",key="save"+token):
            items[index]=dict(edited,approved=False)
            persist(index)
        if c.button("删除本题",key="del"+token):
            pool.setdefault("excluded_questions",[]).append(items[index]["prompt"])
            state.setdefault("excluded"+key,[]).append(items[index]["prompt"])
            items.pop(index)
            persist(index)
        with st.expander("重新生成本题"):
            if changed:
                st.caption("请先保存当前修改。")
            elif paid("按当前场景重新生成",dedup_fee(kb,items),token):
                spec={k:q[k] for k in ("scene","tag","kind")}
                try:
                    rows=generate(kb,pool["preferences"],[spec],items+[{"prompt":p,"rules":[]} for p in pool.get("excluded_questions",[])],api_key=current_key())
                except ValueError as exc:
                    st.error(f"{exc} 原题已保留。")
                else:
                    if not rows or not rows[0]["quotes"]:
                        st.warning("未返回有原文依据的新题，原题已保留。")
                    else:
                        replacement=align_kind(review_row(rows[0]),kb)
                        if q.get("requested_kind"):
                            replacement["requested_kind"]=q["requested_kind"]
                        items[index]=replacement
                        persist(index)
    if changed and len(items)<len(pool["slots"]):
        st.caption("请先保存或确认当前修改，再补充题目。")
    else:
        supplement(pool,code,kb)
    if st.button("发布黄金评测集",disabled=changed or count!=len(items),type="primary"):
        body=dict(pool,release_mode="manual",ability_axes=AXES,
                  retained_scenes=dict(Counter(x["scene"] for x in items)),
                  retained_types=dict(Counter(x["kind"] for x in items)))
        validate(dict(body=body,version=digest(body)))
        store_version(code,"golden",body)
        pool.update(body)
        st.rerun()


def finish(pool,code):
    plan=pool["slots"]
    kb=knowledge(pool["sources"])
    key=digest(code)
    if pool.get("release_mode")=="automatic" or not pool.get("review_started"):
        for field in ("release_mode","retained_scenes","retained_types"):
            pool.pop(field,None)
        pool["items"]=[review_row(q) for q in pool["items"]]
        pool["generated"]=len(pool["items"])
    if "retained_types" not in pool:
        pool["items"]=[align_kind(q,kb) for q in pool["items"]]
        for q in pool["items"]:
            q["rules"]=question_rules(q)
            if not q["rules"]:
                q["approved"]=False
    st.caption("恢复码仅供本人使用，请妥善保存。云端重建后请使用下载的备份恢复。")
    st.code(code,language=None)
    if not pool.get("review_started") and pool["generated"]<len(plan):
        fee=dedup_fee(kb,pool["items"])
        batches=math.ceil((len(plan)-pool["generated"])/5)
        st.caption(f"已保存 {pool['generated']} / {len(plan)} 题")
        if state.get("dedup_initial"+key):
            st.write(state["dedup_initial"+key])
        if pool["items"]:
            st.download_button("下载当前进度",dump(dict(body=pool,version=digest(pool))).encode(),"进度.json")
            if st.button("审核已有题目"):
                pool["review_started"]=True
                st.rerun()
        if paid("继续生成剩余题目" if pool["generated"] else "生成候选题",fee*batches,"gen"+key+str(pool["generated"])):
            bar=st.progress(pool["generated"]/len(plan))
            for _ in range(batches):
                remaining=missing_slots(plan,pool["items"])
                if not remaining:
                    break
                details={}
                rows=generate(kb,pool["preferences"],remaining[:5],pool["items"],api_key=current_key(),diagnostics=details)
                state["dedup_initial"+key]=details
                if not rows:
                    break
                pool["items"].extend(review_row(q) for q in rows)
                pool["generated"]=len(pool["items"])
                store_version(code,"progress",pool)
                bar.progress(pool["generated"]/len(plan))
            st.rerun()
        return None
    pool["review_started"]=True
    if not pool.get("initial_version"):
        pool["initial_version"]=store_version(code,"initial",pool)["version"]
    version=pool["initial_version"]
    if isinstance(version,str) and re.fullmatch("[a-f0-9]{64}",version):
        initial=ARCHIVE/key/("initial-"+version+".json")
        if initial.exists():
            st.download_button("下载初始评测集",initial.read_bytes(),"初始评测集.json")
    return review(pool,code,kb)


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
        st.caption("知识库不足两段不同原文，多知识推理配额将用于单段可回答的题目。")
    plan=slots(scenes,types,tags)
    config=dict(sources=docs,preferences=prefs,tags=tags,scenes=scenes,types=types,prompt_version=VERSION,
                generator=GEN.model,judge=JUDGE.model,slots=plan)
    key=digest(config)
    if state.get("pool_key") not in (None,key) and state.get("pool",{}).get("items"):
        st.warning("配置已变化。重新出题将替换未发布的候选题，已发布的版本不受影响。")
        if not st.button("按新配置重建候选题"):
            return None
    if state.get("pool_key")!=key:
        state.setdefault("dataset_codes",{})[key]=secrets.token_hex(16)
        state.update(pool_key=key,pool=dict(config,items=[],generated=0))
        state.pop("released",None)
    pool=state["pool"]
    code=state.setdefault("dataset_codes",{}).setdefault(key,secrets.token_hex(16))
    return finish(pool,code)


def create():
    restored=recover()
    if "restored" in state:
        return restored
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
    st.caption("模型作答后，裁判结合完整知识库和客服偏好判断业务可信度与偏好符合度。")
    st.success(f"黄金评测集已保存 · {version[:12]} · {len(items)} 题")
    st.download_button("下载黄金评测集（含完整知识库）",dump(snapshot).encode(),f"golden-{version[:12]}.json")
    if body.get("release_mode")=="manual":
        extend=len(body["items"])<len(body["slots"]) and st.button("补充题目并创建新版本")
        if extend:
            working=json.loads(dump(body))
            for field in ("retained_types","retained_scenes","release_mode"):
                working.pop(field,None)
            working.pop("initial_version",None)
            working["review_started"]=True
            state.update(restored=dict(body=working,version=digest(working)),restore_code=secrets.token_hex(16))
            st.rerun()
    with st.expander("核对版本与内容"):
        st.text(prefs)
        st.text(knowledge(body["sources"]))
        st.dataframe([{"问题":q["prompt"],"参考答案":q["answer"],"知识依据":"\n".join(q["quotes"]),"评分规则":dump(question_rules(q))} for q in body["items"]],hide_index=True)
    available=[m for m in load_models(ROOT/"config/siliconflow.yaml") if m.enabled]
    models=st.multiselect("候选模型",[m.name for m in available],default=[m.name for m in available],format_func=model_name)
    if not models:
        return
    cost=estimate_cost(items,[m for m in available if m.name in models],prefs,snapshot=snapshot)
    st.write(f"预计评测费用 {cost['lower_cny']:.2f}—{cost['upper_cny']:.2f} 元")
    if st.button("前往执行评测",type="primary",disabled=not name.strip()):
        from datetime import datetime,timezone
        draft=dict(enterprise=True,name=name.strip(),industry="企业客服",snapshot=snapshot,
            tests=[i.model_dump(mode="json") for i in items],knowledge=items[0].context,preferences=prefs,
            weights=dict.fromkeys(AXES,25),models=models,status="planned",scoring_scheme=VERSION,
            cost_estimate=cost,created_at=datetime.now(timezone.utc).isoformat())
        folder=save_draft(draft)
        state.setdefault("own_plans",[]).append(folder.name)
        go("execute")

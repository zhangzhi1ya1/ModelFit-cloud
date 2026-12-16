"""ModelFit text support workspace. Paid execution requires explicit confirmation."""
import hashlib
import json
import os
import runpy
import sys
import subprocess
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "1")
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"src"),str(ROOT/"dashboard")]
from llmdrift.enterprise import VERSION, AXES
from llmdrift.config import load_models
from llmdrift.text_service import ENTERPRISE_SCHEME
from llmdrift.cost_estimate import estimate_cost
from selection import get_data
from presentation import model_name, text_zh
from execution import report_ready

st.set_page_config(page_title="ModelFit",layout="wide")
st.markdown("""<style>
.block-container{padding-top:3.3rem;max-width:1480px;padding-bottom:5rem}
[data-testid="stSidebar"]{background:#edf2f7}
[data-testid="stMetric"]{background:white;border:1px solid #dce4ec;border-radius:12px;padding:16px}
[data-testid="stMetricValue"]{color:#123e57;font-weight:650}
h1{font-size:32px!important}h2{font-size:24px!important}h3{font-size:20px!important}p{font-size:16px} [data-testid="stCaptionContainer"] p{font-size:13px}h1,h2,h3{color:#14324b;letter-spacing:-.02em}
[data-testid="stTabs"] button{font-weight:600}
body,p,input,textarea,button{font-family:"Microsoft YaHei","PingFang SC",sans-serif}
[data-testid="stFileUploaderDropzoneInstructions"]>div>span{font-size:0}
[data-testid="stFileUploaderDropzoneInstructions"]>div>span:after{content:"拖拽文件到此处";font-size:16px}
[data-testid="stFileUploaderDropzoneInstructions"] small{font-size:0}
[data-testid="stFileUploaderDropzoneInstructions"] small:after{content:"或点击右侧按钮上传";font-size:13px}
[data-testid="stFileUploaderDropzone"] button{font-size:0}
[data-testid="stFileUploaderDropzone"] button:after{content:"选择文件";font-size:16px}
[data-testid="stElementToolbar"],#MainMenu,[data-testid="stToolbar"]{display:none}
</style>""",unsafe_allow_html=True)

def go(route,source=None,rid=None):
    st.session_state.update(route=route,source=source,report_run=rid)
    st.rerun()

def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False).encode()).hexdigest()

def read(path):
    return json.loads(path.read_text("utf8"))

def inventory():
    catalog={}
    drafts=[]
    if (ROOT/"data/public_sample.db").exists():
        catalog["archive"]={"name":"甜虾派示例","industry":"服饰"}
    for file in sorted((ROOT/"data/merchants").glob("*/draft.json"),key=lambda f:f.stat().st_mtime,reverse=True):
        folder=file.parent
        if folder.name not in st.session_state.get("own_plans", []):
            continue
        try:
            d=read(file)
            if not d.get("enterprise"):
                continue
            d["name"]=d.get("name") or d.get("scope") or folder.name
            if report_ready(folder):
                catalog[str(folder)]=d
            else:
                drafts.append((folder,d))
        except (OSError,ValueError):
            st.warning("有一条本地记录无法读取，已跳过。")
    return catalog,drafts

with st.sidebar.expander("恢复评测计划"):
    recovery=st.text_input("计划恢复码",type="password")
    if st.button("恢复计划"):
        from hmac import compare_digest
        parts=recovery.strip().split(".")
        if len(parts)==2 and len(parts[0])==12 and all(c in "0123456789abcdef" for c in parts[0]):
            target=ROOT/"data/merchants"/parts[0]
            try:
                expected=(target/"recovery.sha256").read_text("ascii")
                if (target/"draft.json").exists() and compare_digest(expected,hashlib.sha256(parts[1].encode()).hexdigest()):
                    own=st.session_state.setdefault("own_plans",[])
                    if target.name not in own: own.append(target.name)
                    st.session_state.update(route="runs" if report_ready(target) else "execute",search_name="",query_input="")
                    st.rerun()
            except OSError: pass
        st.error("恢复码无效，或云端文件已不存在。")
catalog,drafts=inventory()
route=st.session_state.get("route","new")
with st.sidebar:
    st.markdown("## ModelFit")
    st.caption("企业智能文本客服 · 评测与选型")
    if st.button("新建评测",type="primary" if route=="new" else "secondary",use_container_width=True):
        go("new")
    if st.button("执行评测",type="primary" if route=="execute" else "secondary",use_container_width=True):
        go("execute")
    if st.button("评测结果",type="primary" if route in ("runs","results") else "secondary",use_container_width=True):
        go("runs")

if route=="results" and st.session_state.get("source") in catalog:
    if st.button("返回评测结果"):
        go("runs")
    runpy.run_path(str(ROOT/"dashboard/results.py"),run_name="__main__")
    st.stop()

if route=="execute":
    st.title("执行评测")
    if not drafts:
        st.info("暂无待执行计划。")
        if st.button("新建评测计划"):
            go("new")
        st.stop()
    from execution import archive_plan,busy,monitor
    from filelock import Timeout
    chooser,remove=st.columns([5,1],vertical_alignment="bottom")
    plans=dict(drafts)
    folder=chooser.selectbox("选择评测计划",list(plans),format_func=lambda f:
        f"{plans[f]['name']} · {plans[f]['industry']} · {len(plans[f]['tests'])} 题 · {str(plans[f].get('created_at',''))[:19].replace('T',' ')}")
    d=plans[folder]
    job="job-"+folder.name
    process=st.session_state.get(job)
    running=(process is not None and process.poll() is None) or busy(folder)
    if not running: st.session_state.pop(job,None)
    from secrets import token_urlsafe
    recovery_key="recovery-"+folder.name
    if recovery_key not in st.session_state:
        secret=token_urlsafe(32)
        (folder/"recovery.sha256").write_text(hashlib.sha256(secret.encode()).hexdigest(),"ascii")
        st.session_state[recovery_key]=folder.name+"."+secret
    st.caption("请保存恢复码；刷新或会话断开后可找回仍在服务器上的计划。新会话生成的新码会替换旧码。")
    st.code(st.session_state[recovery_key])

    @st.dialog("删除计划")
    def confirm_delete(target):
        st.text("确认删除「"+plans[target]["name"]+"」？")
        st.caption("删除后计划将移出待执行列表，历史评测结果不受影响。")
        cancel,accept=st.columns(2)
        if cancel.button("取消",use_container_width=True):
            st.rerun()
        if accept.button("确认删除",type="primary",use_container_width=True,key="delete-"+target.name):
            try:
                archive_plan(target)
            except (Timeout,ValueError,OSError):
                st.error("计划正在执行或已发生变化，请刷新后重试。")
                return
            st.rerun()

    if remove.button("删除计划",disabled=running,use_container_width=True,key="remove-"+folder.name):
        confirm_delete(folder)
    with st.expander("预览"):
        st.write("候选模型 · "+"、".join(model_name(m) for m in d.get("models",[])))
        st.text("客服偏好 · "+d["preferences"])
        weights=d.get("weights",{})
        if "snapshot" in d and set(weights)!=set(AXES):
            cache=folder/"preference.jsonl"
            if not cache.exists() or not cache.stat().st_size or "业务可信度" in cache.read_text("utf8"):
                weights=dict.fromkeys(AXES,25)
            else:
                st.caption("已有部分评分，本次续跑沿用原五项指标。")
        st.table(pd.DataFrame([{"指标":k,"权重":v} for k,v in weights.items()]))
        st.dataframe([{"题源":"企业题" if t["id"].startswith("custom-") else "行业题","问题":text_zh(t["prompt"]),"参考答案":text_zh(t["reference_answer"])} for t in d["tests"]],hide_index=True)
        st.download_button("下载计划",(folder/"draft.json").read_bytes(),"评测计划.json",key=folder.name)
    if not running and d.get("snapshot",{}).get("body",{}).get("release_mode")=="automatic":
        st.info("这份计划尚未逐题人工确认，可直接复用原题。")
        if st.button("进入人工审核"):
            import secrets
            st.session_state.update(restored=d["snapshot"],restore_code=secrets.token_hex(16))
            go("new")
        st.stop()
    if d.get("scoring_scheme") not in (ENTERPRISE_SCHEME,VERSION):
        st.warning("该计划使用旧版评分方式，请在新建评测中重新保存。")
        st.stop()
    from llmdrift.datasets.schema import load_dataset
    try:
        candidates=[m for m in load_models(ROOT/"config/siliconflow.yaml") if m.enabled and m.name in d["models"]]
        if set(m.name for m in candidates)!=set(d["models"]):
            raise ValueError
        cost=estimate_cost(load_dataset(folder/"golden.jsonl"),candidates,d["preferences"],snapshot=d.get("snapshot"))
    except (ValueError,OSError,KeyError):
        st.error("无法核对题库、模型或价格，请检查计划。")
        st.stop()
    a,b,c=st.columns(3)
    a.metric("预计回答次数",sum(m["answer_calls"] for m in cost["models"]))
    b.metric("预计裁判次数",sum(m["judge_calls"] for m in cost["models"]))
    c.metric("预计总费用（元）",f"{cost['lower_cny']:.2f}—{cost['upper_cny']:.2f}")
    st.caption("按完整计划估算，实际费用随文本长度和重试次数变化，可能超出估算范围。")
    if running:
        monitor(folder,len(d["tests"])*len(candidates),len(candidates))
        st.stop()
    if st.session_state.get("interrupted")==folder.name or (folder/"execution-status.json").exists():
        st.error("评测未完成，请检查计划、密钥和账户余额。已有记录会保留。")
    status_path=folder/"execution-status.json"
    if status_path.exists():
        try: st.caption("最近执行状态："+str(read(status_path).get("message","未知")))
        except (OSError,ValueError): pass
    if (folder/"metadata.json").exists():
        st.error("报告标记存在但校验未通过。为避免重复收费，暂时禁止再次执行；请下载计划并联系维护者。")
        st.stop()
    from access_key import key_ready, current_key
    if not key_ready():
        st.stop()
    if (folder/"results.db").exists():
        st.warning("该计划存在未完成的记录，继续执行可能产生额外费用。")
    token=folder.name+digest([d,cost])
    consent=st.checkbox("我已确认费用，同意将评测内容发送至硅基流动并进行真实付费评测",key="confirm-"+token)
    if st.button("开始执行评测",type="primary",disabled=not consent,key="run-"+token) and consent:
        try:
            st.session_state[job]=subprocess.Popen(
                [sys.executable,"-X","utf8",str(ROOT/"scripts/modelfit.py"),str(folder),"--confirm-paid-run"],
                cwd=ROOT,env={**os.environ,"MODELFIT_API_KEY":current_key()},stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        except OSError:
            st.error("无法启动评测，请检查本机运行环境。")
        else:
            st.session_state.pop("interrupted",None)
            st.rerun()
    st.stop()

if route=="runs":
    st.title("评测结果")
    if "query_input" not in st.session_state:
        st.session_state["query_input"]=st.session_state.get("search_name","")
    with st.form("search",border=False):
        left,right=st.columns([6,1],vertical_alignment="bottom")
        query=left.text_input("评测名称",placeholder="输入评测名称",label_visibility="collapsed",
                              key="query_input")
        if right.form_submit_button("查询",type="primary",use_container_width=True):
            st.session_state["search_name"]=query.strip()
    term=st.session_state.get("search_name","").casefold()
    records=[]
    for source,d in catalog.items():
        try:
            runs,frame,_=get_data(source)
        except Exception as exc:
            st.warning("报告读取失败："+d["name"]+"（"+type(exc).__name__+"）")
            continue
        for run in runs.itertuples():
            if source=="archive" and run.run_id=="20261212T140119-3c2989-native-716645":
                continue
            title=text_zh(run.label if source=="archive" else d["name"])
            if term not in title.casefold() and term not in d["name"].casefold():
                continue
            group=frame[frame.run_id.eq(run.run_id)]
            records.append(dict(名称=title,行业=d["industry"],状态="已完成" if run.status=="completed" else "未完成",
                                时间=str(run.started_at)[:19],题目数=json.loads(run.config_json).get("n_items") or group.prompt_id.nunique(),
                                模型数=group.model_name.nunique(),编号=run.run_id,source=source))
    records.sort(key=lambda r:r["时间"],reverse=True)
    if not records:
        st.info("暂无符合条件的评测结果。" if term else "暂无评测结果。")
    else:
        widths=[3,1,1,1,1.2,2,1.3]
        fields=["名称","行业","题目数","模型数","状态","时间"]
        for col,title in zip(st.columns(widths),fields+["操作"]):
            col.markdown("**"+title+"**")
        for record in records:
            cols=st.columns(widths,vertical_alignment="center")
            for col,field in zip(cols,fields):
                col.write(str(record[field]))
            if cols[-1].button("查看报告",key="open-"+record["source"]+record["编号"]):
                go("results",record["source"],record["编号"])
        if len(records)>1:
            with st.expander("对比两次评测"):
                def label(i):
                    return records[i]["名称"]+" · "+records[i]["时间"]
                first=st.selectbox("选择评测",range(len(records)),format_func=label)
                other=st.selectbox("对照评测",[i for i in range(len(records)) if i!=first],format_func=label)
                from selection import compare_runs
                compare_runs(records[first],records[other])
    st.stop()

st.title("新建文本客服评测")
st.subheader("01　项目命名")
name=st.text_input("项目名称",value="文本客服选型",max_chars=80)
from studio import run
try:
    run(name,go)
except ValueError as exc:
    st.error(str(exc) if type(exc) is ValueError else "资料格式或模型返回内容无效，请检查后重试。")
except (KeyError,IndexError,TypeError,AttributeError,RecursionError) as exc:
    st.exception(exc)

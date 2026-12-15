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
from llmdrift.merchant import save_draft
from llmdrift.config import load_models
from llmdrift.text_service import compose, source_group, ENTERPRISE_SCHEME
from llmdrift.cost_estimate import estimate_cost
from llmdrift.uploads import parse_upload, build_items, template, SCENES, FIELDS, EXAMPLE
from selection import DEFAULT, get_data
from presentation import model_name, text_zh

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
            if (folder/"results.db").exists() and (folder/"metadata.json").exists():
                if read(folder/"metadata.json").get("source")=="real API":
                    catalog[str(folder)]=d
            else:
                drafts.append((folder,d))
        except (OSError,ValueError):
            st.warning("有一条本地记录无法读取，已跳过。")
    return catalog,drafts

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
    running=job in st.session_state or busy(folder)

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
        st.table(pd.DataFrame([{"指标":k,"权重":v} for k,v in d.get("weights",{}).items()]))
        st.dataframe([{"题源":"企业题" if t["id"].startswith("custom-") else "行业题","问题":text_zh(t["prompt"]),"参考答案":text_zh(t["reference_answer"])} for t in d["tests"]],hide_index=True)
        st.download_button("下载计划",(folder/"draft.json").read_bytes(),"评测计划.json",key=folder.name)
    if d.get("scoring_scheme")!=ENTERPRISE_SCHEME:
        st.warning("该计划使用旧版评分方式，请在新建评测中重新保存。")
        st.stop()
    from llmdrift.datasets.schema import load_dataset
    try:
        candidates=[m for m in load_models(ROOT/"config/siliconflow.yaml") if m.enabled and m.name in d["models"]]
        if set(m.name for m in candidates)!=set(d["models"]):
            raise ValueError
        cost=estimate_cost(load_dataset(folder/"golden.jsonl"),candidates,d["preferences"])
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
    if st.session_state.get("interrupted")==folder.name:
        st.error("评测未完成，请检查计划、密钥和账户余额。已有记录会保留。")
    from dotenv import dotenv_values
    if not (os.getenv("MODELFIT_API_KEY") or dotenv_values(ROOT/".env").get("MODELFIT_API_KEY")):
        st.error("请先配置硅基流动密钥。")
        st.stop()
    if (folder/"results.db").exists():
        st.warning("该计划存在未完成的记录，继续执行可能产生额外费用。")
    token=folder.name+digest([d,cost])
    consent=st.checkbox("我已确认费用，同意将评测内容发送至硅基流动并进行真实付费评测",key="confirm-"+token)
    if st.button("开始执行评测",type="primary",disabled=not consent,key="run-"+token) and consent:
        try:
            st.session_state[job]=subprocess.Popen(
                [sys.executable,"-X","utf8",str(ROOT/"scripts/modelfit.py"),str(folder),"--confirm-paid-run"],
                cwd=ROOT,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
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
        runs,frame,_=get_data(source)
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
industry="未指定"  # Keep the saved plan compatible with existing readers.
st.subheader("02　企业知识库")
knowledge_template="""企业知识库
请将方括号中的提示替换为真实资料，删除不适用的条目和本行说明。

一、业务范围
[企业提供哪些产品或服务？适用哪些客户、地区和渠道？]

二、产品与服务
[逐项填写名称、价格、计费单位、功能及适用条件。]

三、办理流程与业务政策
[按业务场景填写受理条件、所需资料、办理步骤、时限、费用和例外情况。]

四、客服权限与人工转接
[哪些事项可直接答复？哪些需要核实或转人工？哪些结果禁止承诺？]

五、信息不足时的处理
[哪些情况需要追问？应确认哪些必要信息？无法核实时如何答复？]
"""
st.download_button("下载企业知识库模板",knowledge_template.encode("utf-8-sig"),"企业知识库模板.txt",mime="text/plain")
kb=st.file_uploader("上传企业知识库（必填，TXT / MD）",type=["txt","md"],key="knowledge")
knowledge=None
if kb is not None:
    try:
        knowledge=kb.getvalue().decode("utf-8-sig").strip()
        if not knowledge or len(knowledge)>30000 or any(ord(c)<32 and c not in "\n\r\t" for c in knowledge):
            raise ValueError()
    except (UnicodeError,ValueError):
        knowledge=None
        st.error("知识库须为非空 UTF-8 文本，最多 30,000 字。")

if not knowledge:
    st.stop()
if not set(knowledge.splitlines()).difference(knowledge_template.splitlines()) or any(
    line.startswith("[") and line in knowledge for line in knowledge_template.splitlines()
):
    st.error("请填写企业知识库模板，删除提示文字后重新上传。")
    st.stop()

from golden_draft import draft_excel
st.subheader("03　审核黄金评测集")
kb_id=digest(knowledge)
if st.session_state.get("draft_kb")!=kb_id:
    st.session_state["draft_sheet"]=draft_excel(knowledge)
    st.session_state["draft_kb"]=kb_id
st.download_button("下载黄金评测集草稿（30 题）",st.session_state["draft_sheet"],"黄金评测集草稿.xlsx",
                   mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
st.caption("请下载草稿，审核问题、填写参考答案后回传。")
with st.expander("黄金评测集填写说明"):
    st.markdown("""根据知识库中的业务主题和通用客服场景生成草稿。部分问题的批注附有相关原文。

- 请替换不适用的问题，保留 **30 道不重复的题目**，逐题填写参考答案。
- 场景可修改。必要关键词选填，仅填写必须原样出现的内容，多个用 `|` 分隔。
- 保留首张工作表的表头，上传前删除个人信息和公式。支持 XLSX、CSV、JSONL，最大 5 MB。""")
upload=st.file_uploader("上传已审核的黄金评测集（必填）",type=["xlsx","csv","jsonl"],key="golden-"+kb_id)
if upload is None:
    st.stop()
content=upload.getvalue()
try:
    rows=parse_upload(upload.name,content)
    if len(rows)!=30:
        raise ValueError(f"黄金评测集需填写 30 道题，当前为 {len(rows)} 道。")
except ValueError as exc:
    st.error(str(exc))
    st.stop()
except Exception:
    st.error("文件无法读取，请用模板重新保存。")
    st.stop()

table=pd.DataFrame(rows)
table.insert(0,"编号",list(range(1,len(rows)+1)))
edited=st.data_editor(table,disabled=["编号"],hide_index=True,key="data-"+kb_id+hashlib.sha256(content).hexdigest(),
                      column_config={"场景":st.column_config.SelectboxColumn(options=SCENES,required=True)})
try:
    own=build_items(edited.fillna("").to_dict("records"),knowledge)
    selected=compose(own,industry)
except ValueError as exc:
    st.error(str(exc))
    st.stop()
tests=[i.model_dump(mode="json") for i in selected]
faith=sum(bool(i.context) for i in selected)
confirmed=st.checkbox("我已审核参考答案、知识库及客观匹配规则",key="approved-"+digest(tests))
st.subheader("04　客服偏好与候选模型")
prefs=st.text_area("文本客服偏好",DEFAULT,max_chars=400).strip() or DEFAULT
st.caption("偏好规则需明确适用条件及通过标准；以下为本地候选规则，可编辑后确认。")
from llmdrift.uploads import preference_candidates
rules=st.text_area("偏好判定规则（每行一条）",value="\n".join(preference_candidates(prefs)),key="pref-rules-"+digest(prefs))
confirmed=confirmed and bool(rules.strip()) and st.checkbox("确认偏好判定规则")
prefs=prefs+"\n具体服务要求：\n"+rules.strip()
names=["准确性","安全性","经济性","及时性","个性化适配度"]
weights={k:c.number_input(k+"权重",0,100,20,key="weight-"+k) for k,c in zip(names,st.columns(5))}
limits={}
if sum(weights.values())!=100:
    st.error("权重之和须为一百，当前为"+str(sum(weights.values()))+"。")
available=[m for m in load_models(ROOT/"config/siliconflow.yaml") if m.enabled]
models=st.multiselect("候选模型",[m.name for m in available],default=[m.name for m in available],format_func=model_name)
try:
    estimate=estimate_cost(selected,[m for m in available if m.name in models],prefs)
except ValueError as exc:
    st.error(str(exc))
    st.stop()
st.write(f"预计本次测试费用约 {estimate['lower_cny']:.2f}—{estimate['upper_cny']:.2f} 元")
with st.expander("费用明细"):
    st.table(pd.DataFrame([{'模型':model_name(r['model']),
                           '回答费用（元）':f"{r['answer_lower_cny']:.3f}—{r['answer_upper_cny']:.3f}",
                           '裁判费用（元）':f"{r['judge_lower_cny']:.3f}—{r['judge_upper_cny']:.3f}"}
                          for r in estimate['models']]))
    st.caption('按已配置价格估算，包含回答与裁判费用；文本长度和重试会影响实际扣费。')
plan=dict(enterprise=True,industry=industry,name=name.strip(),scope=industry+" · "+str(len(selected))+" 题",
          tests=tests,knowledge=knowledge,
          preferences=prefs,weights=weights,limits=limits,models=models,status="planned",
          scoring_scheme=ENTERPRISE_SCHEME,source_weights={'enterprise':1.0},cost_estimate=estimate)
signature=digest(plan)
existing=next((folder for folder,d in drafts if d.get("signature")==signature),None)
if existing:
    st.success("这份计划已经保存，可在执行评测中查看。")
elif st.button("保存并前往执行评测",type="primary",disabled=not(confirmed and name.strip() and sum(weights.values())==100 and models)):
    saved = save_draft(dict(plan,signature=signature,created_at=datetime.now(timezone.utc).isoformat()))
    st.session_state.setdefault("own_plans", []).append(saved.name)
    go("execute")


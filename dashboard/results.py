"""ModelFit results: original dashboard plots/interactions, without drift/live calls."""
import json,sys
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from llmdrift.analysis import category_matrix,leaderboard

from presentation import PALETTE as SERIES, METRICS, configuration_table, metric_feedback, model_name, question_label, text_zh
from llmdrift.text_service import SCORING_SCHEME, BENCH
CRITICAL="#d03b3b";GOOD="#0ca30c"
INK,INK_2,MUTED="#0b0b0b","#52514e","#898781"
GRID,AXIS,SURFACE="#e1e0d9","#c3c2b7","#fcfcfb"
BLUE_RAMP=["#cde2fb","#9ec5f4","#6da7ec","#3987e5","#256abf","#184f95","#0d366b"]
from typing import Any
def color_map(models: list[str]) -> dict[str, str]:
    """Fixed colour per model (by sorted name over the whole DB, so filters never repaint)."""
    return {m: SERIES[i % len(SERIES)] for i, m in enumerate(sorted(models))}


def style(fig: go.Figure, height: int = 420) -> go.Figure:
    """Recessive axes and grid, consistent fonts."""
    fig.update_layout(
        height=height,
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font={"color": INK_2, "size": 13},
        margin={"l": 10, "r": 10, "t": 40, "b": 10},
        legend={"orientation": "h", "y": 1.08, "x": 0, "title": None},
        hoverlabel={"bgcolor": "white", "font_color": INK},
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False, tickfont_color=MUTED)
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False, tickfont_color=MUTED)
    return fig


def fmt_money(value: Any) -> str:
    """Small 美元 amounts, or 暂无."""
    if value is None or pd.isna(value):
        return "暂无"
    return f"${value:.6f}" if value < 0.01 else f"${value:.4f}"



from selection import choose, get_data, preferences
from llmdrift.datasets.schema import load_dataset
from llmdrift.text_service import group_boards, source_group, CUSTOM

source=st.session_state.source
rid=st.session_state.report_run
runs,results,metrics=get_data(source)
run=runs.set_index("run_id").loc[rid]
cfg=json.loads(run.config_json)
archive=source=="archive"
if archive:
    dataset=ROOT/"datasets/fashion_native.jsonl"
    draft={}
else:
    dataset=Path(source)/"golden.jsonl"
    draft=json.loads((Path(source)/"draft.json").read_text("utf8"))
items={i.id:i for i in load_dataset(dataset)}
from llmdrift.runner import dataset_hash
if dataset_hash(list(items.values()))!=run.dataset_hash:
    st.error("当前题库与实测版本不同。为避免展示错误参考答案，请恢复实验时保存的题库。")
    st.stop()
pref=preferences(source,rid)
st.title(text_zh(draft.get("name") or run.label or "评测报告"))
st.caption(f"{run.started_at} · 裁判模型　{model_name(cfg.get('judge',{}).get('model'))}")
scheme=draft.get('scoring_scheme')
def origin_name(pid):
    return BENCH if scheme==SCORING_SCHEME and not pid.startswith('custom-') else source_group(pid)
if run.status!="completed":
    st.warning("仅展示已保存的部分评分，不参与推荐。")
data=results[results.run_id.eq(rid)]
all_models=sorted(data.model_name.unique())
COLORS=color_map(all_models)
models=st.multiselect("对比模型",all_models,default=all_models,format_func=model_name)
if not models:
    st.info("至少选择一个模型。")
    st.stop()
view=data[data.model_name.isin(models)]
view_metrics=metrics[metrics.result_id.isin(view.result_id)]
groups=group_boards(view,view_metrics,scheme)
board=groups[groups["题源"].eq("合并")].copy()
from html import escape

titles={"quality":"综合质量","n_prompts":"题数","judge_correctness":"准确性",
        "judge_faithfulness":"忠实性","latency_p50_ms":"中位延迟（毫秒）","latency_p95_ms":"第95百分位延迟（毫秒）",
        "error_rate":"调用错误率","cost_list_per_query_usd":"每千次列价（元）"}
weighted=scheme==SCORING_SCHEME
mix=" 企业题占 70%，行业题占 30%。" if weighted else ""
notes={
    "quality":"每条回答的规则分和裁判分按可用指标等权平均。同题多次回答先取平均，再按题汇总。调用失败或缺少质量分的回答不计入。满分 1。"+mix,
    "n_prompts":"该模型有记录的不同题目数，包含调用失败或自动跳过的题目。同题重复回答只计一次。",
    "judge_correctness":"裁判根据问题与参考答案，评估回答是否正确、是否覆盖必要信息。取有效评分的平均值，满分 1。"+mix,
    "judge_faithfulness":"裁判检查回答中的事实是否有提供的业务知识支持。仅统计有知识上下文且评分有效的回答，满分 1。"+mix+(" 企业题没有有效忠实性评分时，仅使用行业题评分。" if weighted else ""),
    "error_rate":"有调用错误记录的次数占全部记录的比例，包括连续失败后自动跳过的请求。此指标衡量调用可靠性，不判断回答内容是否正确。",
    "latency_p50_ms":"成功调用中约 50% 的响应在该时间内完成。第 95 百分位延迟表示约 95% 的响应在该时间内完成，可用于观察较慢请求。数值越低越好。",
    "cost_list_per_query_usd":"按成功调用中有价格记录的平均单次列价乘以 1,000，再按 1 美元兑 7.2 元折算。只计算客服模型回答费用，不含裁判费用。"
}
st.html("""<style>
.mf-help summary{cursor:pointer;list-style:none;font-weight:600;color:#14324b}
.mf-help summary::-webkit-details-marker{display:none}
.mf-help summary span{display:inline-block;text-align:center;vertical-align:middle;border:1px solid #60809d;border-radius:50%;font:600 12px/15px Georgia;color:#486d91;width:17px;height:17px;margin-left:5px}
.mf-help summary:hover span,.mf-help[open] summary span{background:#2a78d6;color:white;border-color:#2a78d6}
.mf-help div{font-size:14px;line-height:1.6;font-weight:400;color:#324960;text-align:left;white-space:normal;padding:9px 0}
.mf-summary{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}
.mf-summary article{border:1px solid #dce4ec;border-radius:12px;background:white;padding:16px}
.mf-summary strong{display:block;font-size:30px;color:#123e57;margin-top:6px}
.mf-board{overflow-x:auto;border:1px solid #dce4ec;border-radius:10px;background:white}
.mf-board table{width:100%;border-collapse:collapse;table-layout:fixed;min-width:740px;font-variant-numeric:tabular-nums}
.mf-board th,.mf-board td{text-align:left;border:0;border-bottom:1px solid #e5ebf1;padding:11px 8px;font-size:15px}
.mf-board th{vertical-align:top;background:#edf2f7;color:#14324b}
.mf-board th:first-child{width:26%}
.mf-board th:nth-child(2){width:10%}
.mf-board tbody tr:hover{background:#f3f8ff}
.mf-board progress{width:44%;height:10px;accent-color:#2a78d6;margin-right:7px}
</style>""")

def info(label,note):
    return f'<details class="mf-help"><summary>{escape(label)}<span>i</span></summary><div>{escape(note)}</div></details>'

def show_table(df):
    fields=["n_prompts","quality","judge_correctness","judge_faithfulness","error_rate"]
    headers="".join("<th>"+info(titles[f],notes[f])+"</th>" for f in fields)
    rows=[]
    for row in df.itertuples():
        values=[]
        for field in fields:
            value=getattr(row,field)
            if pd.isna(value):
                cell="暂无"
            elif field=="n_prompts":
                cell=str(int(value))
            elif field=="error_rate":
                cell=f"{value:.1%}"
            elif field=="quality":
                cell=f'<progress max="1" value="{value}"></progress>{value:.3f}'
            else:
                cell=f"{value:.3f}"
            values.append("<td>"+cell+"</td>")
        rows.append("<tr><td>"+escape(model_name(row.model))+"</td>"+"".join(values)+"</tr>")
    st.html('<div class="mf-board"><table><thead><tr><th>模型</th>'+headers+'</tr></thead><tbody>'+"".join(rows)+'</tbody></table></div>')

cards=[
    ("对比模型",str(len(models)),"当前选中并参与本页对比的模型数量。"),
    ("已记录题目",f"{view.prompt_id.nunique()} / {len(items)}","左侧为所选模型至少有一条记录的不同题目数，右侧为评测集总题数。含失败记录。"),
    ("最高综合质量",f"{board.quality.max():.3f}" if board.quality.notna().any() else "暂无","所选模型中的最高综合质量分。"+notes["quality"])
]
st.html('<div class="mf-summary">'+"".join("<article>"+info(label,note)+"<strong>"+value+"</strong></article>" for label,value,note in cards)+"</div>")
if "snapshot" in draft:
    st.info("正式选型前请完成匿名偏好评价与裁判验证；原始评分仅为实验基线。")
tabs=st.tabs(["模型对比","场景适应性","评测详情与问题分析","商业选型","实验配置","人工评价与裁判校准"])
with tabs[0]:
    if "snapshot" in draft:
        from ability_report import comparison
        comparison(board,pref,items)
    st.subheader("模型表现")
    show_table(board)
    st.subheader("成本与速度")
    for col,(field,title) in zip(st.columns(2),[("latency_p50_ms","中位延迟（毫秒）· 越低越好"),("cost_list_per_query_usd","每千次列价（元）· 越低越好")]):
        with col:
            st.html(info(title,notes[field]))
            plot=board.dropna(subset=[field]).copy()
            if plot.empty:
                st.info(title+" 暂无数据")
                continue
            plot["展示值"]=plot[field]*(7200 if field.startswith("cost") else 1)
            plot=plot.sort_values("展示值")
            fig=px.bar(plot,x="展示值",y="model",color="model",orientation="h",color_discrete_map=COLORS,
                       text=plot["展示值"].map(lambda x:f"{x:.2f}"))
            fig.update_traces(hovertemplate="数值 %{x:.3f}<extra></extra>",textposition="outside",textfont_size=12,cliponaxis=False)
            fig.update_yaxes(categoryorder="array",categoryarray=plot.model.tolist(),tickmode="array",tickvals=plot.model.tolist(),ticktext=plot.model.map(model_name).tolist())
            fig.update_layout(showlegend=False,xaxis_title=None,yaxis_title=None,
                              yaxis_autorange="reversed",xaxis_range=[0,max(.01,plot["展示值"].max()*1.36)])
            st.plotly_chart(style(fig,330),use_container_width=True)
    if board.empty or not board.latency_p50_ms.notna().any():
        st.info("当前筛选条件下暂无结果。")
    else:
        latency_col = st.radio(
            "延迟",
            ["latency_p50_ms", "latency_p95_ms"],
            horizontal=True,
            format_func=lambda c: titles[c],
        )
        plot = board.copy()
        plot["cost_for_size"] = plot["cost_list_per_query_usd"].fillna(0)
        max_cost = plot["cost_for_size"].max() or 1.0
        plot["bubble"] = 14 + 46 * plot["cost_for_size"] / max_cost
        plot["cost_label"] = plot["cost_list_per_query_usd"].map(fmt_money)
        fig = go.Figure()
        for row in plot.itertuples():
            fig.add_trace(
                go.Scatter(
                    x=[getattr(row, latency_col)],
                    y=[row.quality],
                    mode="markers+text",
                    name=model_name(row.model),
                    text=[model_name(row.model)],
                    textposition="top center",
                    textfont={"color": INK_2},
                    marker={
                        "size": row.bubble,
                        "color": COLORS[str(row.model)],
                        "opacity": 0.85,
                        "line": {"color": SURFACE, "width": 2},
                    },
                    hovertemplate=(
                        f"<b>{model_name(row.model)}</b><br>质量 %{{y:.3f}}<br>"
                        f"延迟 %{{x:.0f}} 毫秒<br>单次列价 {row.cost_label}"
                        "<extra></extra>"
                    ),
                )
            )
        fig.update_layout(
            xaxis_title=f"{titles[latency_col]}· 越低越好",
            yaxis_title="综合质量 · 越高越好",
            yaxis_range=[0, 1.1],
            xaxis_range=[0, float(plot[latency_col].max()) * 1.25],
        )
        st.plotly_chart(style(fig, 480), use_container_width=True)
        st.caption(
            "气泡越大代表单次列价越高。"
            "左上区域代表较高质量与较低延迟，未知价格以最小气泡显示。"
        )


    st.download_button("下载分组与合并数据",groups.to_csv(index=False).encode("utf-8-sig"),"by_source.csv")

with tabs[1]:
    matrix = category_matrix(view)
    if scheme==SCORING_SCHEME:
        for column in matrix.columns:
            part=view[view.category.eq(column)]
            if part.prompt_id.map(origin_name).nunique()==2:
                by_scene=group_boards(part,view_metrics,scheme)
                matrix[column]=by_scene[by_scene.题源.eq("合并")].set_index("model").quality
    matrix=matrix.rename(index=model_name)
    if matrix.empty:
        st.info("当前筛选条件下暂无结果。")
    else:
        fig = px.imshow(
            matrix,
            text_auto=".2f",
            zmin=0,
            zmax=1,
            aspect="auto",
            color_continuous_scale=BLUE_RAMP,
            labels={"x": "场景", "y": "模型", "color": "质量"},
        )
        fig.update_traces(xgap=2, ygap=2, hovertemplate="%{y} · %{x}: %{z:.3f}<extra></extra>")
        st.plotly_chart(style(fig, 120 + 60 * len(matrix)), use_container_width=True)



with tabs[2]:
    st.subheader("逐题对照")
    a,b,c=st.columns([1,1,2])
    origins=view.prompt_id.map(origin_name)
    origin=a.selectbox("题目来源",["全部",*origins.unique()])
    scene=b.selectbox("业务场景",["全部",*sorted(view.category.unique())])
    term=c.text_input("搜索问题或模型回答").strip().lower()
    options=["全部","未满分","规则未通过","裁判未满分","评分缺失","调用异常"]
    mode=st.radio("筛选回答",options,horizontal=True)
    matched=view.copy()
    if origin!="全部":
        matched=matched[origins.eq(origin)]
    if scene!="全部":
        matched=matched[matched.category.eq(scene)]
    if term:
        matched=matched[matched.prompt_id.map(lambda p:term in items[p].prompt.lower()) |
                        matched.response_text.fillna("").str.lower().str.contains(term,regex=False)]
    if mode=="未满分":
        matched=matched[matched.quality_score.lt(1)]
    elif mode=="调用异常":
        matched=matched[matched.error_type.notna()]
    elif mode=="评分缺失":
        matched=matched[matched.quality_score.isna() | matched.result_id.isin(view_metrics[view_metrics.value.isna()].result_id)]
    elif mode=="规则未通过" and "snapshot" in draft:
        failures={(r["model"],r["prompt_id"]) for r in pref if any(not v["passed"] for v in r["details"])}
        matched=matched.loc[[(m,p) in failures for m,p in zip(matched.model_name,matched.prompt_id)]]
    elif mode!="全部":
        judge=view_metrics.name.str.startswith("judge_")
        failed=view_metrics[view_metrics.value.lt(1)&(judge if mode=="裁判未满分" else ~judge)]
        matched=matched[matched.result_id.isin(failed.result_id)]
    if matched.empty:
        st.info("当前条件下没有匹配回答。")
    else:
        ids=matched.prompt_id.unique().tolist()
        st.caption(f"匹配 {len(ids)} 题、{len(matched)} 条回答。同题各模型并排展示。未满分只表示存在扣分，需结合依据判断。")
        comparison=view[view.prompt_id.isin(ids)].pivot_table(index="prompt_id",columns="model_name",values="quality_score",aggfunc="mean").reindex(ids)
        comparison=comparison.rename(index=question_label,columns=model_name).rename_axis(index="题号",columns="模型")
        comparison.insert(0,"问题",[text_zh(items[p].prompt) for p in ids])
        st.dataframe(comparison,use_container_width=True,height=min(320,70+36*len(ids)))
        pid=st.selectbox("问题编号",ids,format_func=lambda p:question_label(p)+" · "+text_zh(items[p].prompt[:60]))
        item=items[pid]
        if "snapshot" in draft:
            q=draft["snapshot"]["body"]["items"][list(items).index(pid)]
            st.text(" · ".join([q["scene"],q["tag"],q["kind"]]))
            st.text("知识依据 · "+" / ".join(q["quotes"]))
        st.markdown("**用户问题**")
        st.text(text_zh(item.prompt))
        st.markdown("**参考答案**")
        st.text(text_zh(item.reference_answer))
        with st.expander("业务知识、检查规则及来源"):
            st.text(text_zh(item.context or "未提供"))
            st.write("检查规则 · "+"、".join(METRICS.get("format:"+c.type,"内容检查") for c in item.checks))
            st.text("来源 · "+question_label(item.id))
        same=view[view.prompt_id.eq(pid)]
        rep=st.selectbox("回答轮次",sorted(same.repeat_idx.unique()))
        for start in range(0,len(models),2):
            for col,model in zip(st.columns(2),models[start:start+2]):
                with col.container(border=True):
                    st.markdown("**"+model_name(model)+"**")
                    subset=same[same.model_name.eq(model)&same.repeat_idx.eq(rep)]
                    if subset.empty:
                        st.caption("无对应记录")
                        continue
                    row=subset.iloc[0]
                    if pd.notna(row.error_type):
                        st.error("本次调用失败")
                        continue
                    st.text(text_zh(row.response_text))
                    quality=f"{row.quality_score:.3f}" if pd.notna(row.quality_score) else "暂无"
                    st.caption(f"质量 {quality} · {row.latency_ms} 毫秒 · {row.input_tokens} / {row.output_tokens} 字元 · {fmt_money(row.cost_list_usd)}")
                    detail=view_metrics[view_metrics.result_id.eq(row.result_id)]
                    for metric in detail.itertuples():
                        score=metric.value
                        label="未评分" if pd.isna(score) else f"{score:.3f}"
                        line=METRICS.get(metric.name,"规则检查")+"　"+label
                        if pd.isna(score) or score<1:
                            st.warning(line)
                        else:
                            st.caption(line)
                        if metric.reason:
                            st.text(metric_feedback(metric))
                    for record in pref:
                        if record.get("model")==model and record.get("prompt_id")==pid:
                            for v in record.get("details",[]):
                                st.text(("通过" if v["passed"] else "未通过")+" · "+v["axis"]+" · "+v["method"]+" · "+v["criterion"])
                                if v.get("error_types"):
                                    st.text("错误类型 · "+"、".join(v["error_types"]))
                                st.text("理由 · "+v["reason"]+"\n回答证据 · "+(v["evidence"] or "未找到对应内容"))
                            st.caption("独立偏好评分　"+str(record.get("value")))
                            if record.get("reason") and not __import__("re").search("[a-zA-Z]",record["reason"]):
                                st.text(record["reason"])
        export=matched.copy()
        export["question"]=export.prompt_id.map(lambda p:items[p].prompt)
        export["reference_answer"]=export.prompt_id.map(lambda p:items[p].reference_answer)
        reasons=view_metrics[view_metrics.value.lt(1)|view_metrics.value.isna()]
        evidence={
            k:" | ".join(str(r.name)+" "+str(r.reason or "") for r in g.itertuples()) for k,g in reasons.groupby("result_id")}
        export["reasons"]=export.result_id.map(evidence)
        st.download_button("下载筛选结果",export.to_json(orient="records",lines=True,force_ascii=False),"cases.jsonl")
aligned={}
with tabs[5]:
    if "snapshot" in draft and run.status=="completed":
        from alignment_panel import panel
        aligned=panel(source,rid,data,items,draft)
    else:
        st.info("仅支持已完成的企业评测。")
with tabs[3]:
    if run.status!="completed":
        st.info("评测未完成，暂不推荐。")
    elif "snapshot" in draft:
        from ability_report import select
        import copy
        records=copy.deepcopy(pref)
        needed={(r['model'],r['prompt_id']) for r in records}
        if not needed or not needed.issubset(aligned):
            st.warning("偏好判定尚未覆盖全部回答，暂不提供正式选型。请在人工评价与裁判校准中完成标注或验证后评分。")
        else:
            for r in records:
                for v in r['details']:
                    if v['axis']=='偏好符合度':
                        v['passed']=aligned[(r['model'],r['prompt_id'])]
            st.warning("偏好已对齐；其他语义维度仍是未经独立校准的基线，以下仅供探索，不构成正式推荐。")
            select(board,records,items,rid,provisional=True)
    elif not archive and scheme!=SCORING_SCHEME and sum(source_group(p)==CUSTOM for p in items)<=len(items)/2:
        st.info("历史实验的企业题未占多数，仅供查看。")
    else:
        if archive:
            st.caption("仅根据本次历史实测调整权重，不能代表上传企业的预期表现。")
        choose(view,view_metrics,pref,"fit-"+rid,len(items),sum(bool(i.context) for i in items.values()),
               defaults=draft.get("weights"),limits=draft.get("limits"),allow_preference=bool(pref),scoring_scheme=scheme)
with tabs[4]:
    st.subheader("运行快照")
    st.table(configuration_table(cfg))
    if "snapshot" in draft:
        st.text("黄金评测集版本 · "+draft["snapshot"]["version"][:12])
        st.download_button("下载黄金评测集快照",json.dumps(draft["snapshot"],ensure_ascii=False).encode(),"golden.json")
        st.download_button("下载逐条规则判定",(Path(source)/"preference.json").read_bytes(),"verdicts.json")
    if archive:
        report=ROOT/"docs/NATIVE_EXPERIMENT_REPORT.md"
        if report.exists():
            st.download_button("下载历史实验报告",report.read_bytes(),"report.md")

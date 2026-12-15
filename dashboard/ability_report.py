"""Read only published rule verdicts, never invoke a provider."""
import pandas as pd
import streamlit as st
from llmdrift.enterprise import AXES, abilities, ranking, report_axes
from presentation import model_name


def comparison(board,records,items):
    source=board.set_index("model")
    by_question=abilities(records)
    scores=by_question.groupby(level="model").mean().reindex(source.index)
    table=scores.copy()
    table["中位延迟（毫秒）"]=source.latency_p50_ms
    table["单次列价（元）"]=source.cost_list_per_query_usd*7.2
    table["有效题数"]=by_question.groupby(level="model").size().reindex(source.index,fill_value=0)
    table.index=table.index.map(model_name)
    axes=report_axes(records)
    st.subheader("四项能力" if axes==AXES else "五项能力（历史口径）")
    st.dataframe(table.style.format({**dict.fromkeys(axes,"{:.1%}"),"单次列价（元）":"{:.6f}"},na_rep="不适用"),use_container_width=True)
    st.caption("先按题计算各能力的规则通过率，再对适用题等权平均。下方为原始引擎评分。")


def select(board,records,items,rid,provisional=False):
    st.subheader("能力权重")
    axes=report_axes(records)
    weights={axis:col.slider(axis,0,100,100//len(axes),key=rid+axis) for col,axis in zip(st.columns(len(axes)),axes)}
    if not sum(weights.values()):
        st.warning("至少为一项能力设置正权重。")
        return
    a,b=st.columns(2)
    cap=a.number_input("单次列价上限（元）",min_value=0.,value=None,format="%.6f",step=.001,placeholder="不限")
    delay=b.number_input("中位延迟上限（毫秒）",min_value=0,value=None,placeholder="不限")
    source=board.set_index("model")
    parts=abilities(records)
    table=parts.groupby(level="model").mean().reindex(source.index)
    table["综合得分"]=ranking(table,weights)
    table["单次列价（元）"]=source.cost_list_per_query_usd*7.2
    table["中位延迟（毫秒）"]=source.latency_p50_ms
    def reason(m):
        reasons=[]
        if {p for name,p in parts.index if name==m}!=set(items) or source.loc[m,"error_rate"]>0:
            reasons.append("评测不完整")
        if pd.isna(table.loc[m,"综合得分"]):
            reasons.append("无适用权重")
        for col,limit in [("单次列价（元）",cap),("中位延迟（毫秒）",delay)]:
            if limit is not None and not table.loc[m,col]<=limit:
                reasons.append(col+"超限或缺失")
        return "、".join(reasons) or "符合"
    table["准入"]=table.index.map(reason)
    table["排名"]=table["综合得分"].where(table["准入"]=="符合").rank(ascending=False,method="min").astype("Int64")
    table=table.sort_values(["排名","综合得分"],ascending=[True,False])
    table.index=table.index.map(model_name)
    top=table.index[table["排名"].eq(1).fillna(False)]
    if len(top):
        st.success(("探索性排序 · " if provisional else "推荐模型 · ")+"、".join(top))
    else:
        st.info("无合格模型")
    st.caption("综合得分按适用能力的权重之和归一化。成本与延迟独立筛选，调权不会调用模型。")
    st.dataframe(table[["排名","综合得分","准入",*axes,"单次列价（元）","中位延迟（毫秒）"]],use_container_width=True)
    st.download_button("下载选型结果",table.to_csv().encode("utf-8-sig"),"模型选型.csv")

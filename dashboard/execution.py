"""Read progress from saved answer and preference checkpoints without calling providers."""
import math
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timedelta

from filelock import FileLock, Timeout
import streamlit as st


def report_ready(folder):
    import json
    try:
        meta=json.loads((folder/"metadata.json").read_text("utf8"))
        if meta.get("source")!="real API": return False
        with closing(sqlite3.connect((folder/"results.db").resolve().as_uri()+"?mode=ro",uri=True)) as conn:
            row=conn.execute("SELECT status FROM runs WHERE run_id=?",(meta["run_id"],)).fetchone()
            count=conn.execute("SELECT count(*) FROM results WHERE run_id=?",(meta["run_id"],)).fetchone()[0]
        draft=json.loads((folder/"draft.json").read_text("utf8"))
        pref=json.loads((folder/"preference.json").read_text("utf8"))
        return bool(row and row[0]=="completed" and count>=len(draft["tests"])*len(draft["models"]) and isinstance(pref,list))
    except (OSError,ValueError,KeyError,sqlite3.Error):
        return False


def busy(folder):
    try:
        with FileLock(folder/"execution.lock", timeout=0):
            return False
    except Timeout:
        return True


def archive_plan(folder):
    # A reversible deletion keeps partial evidence and excludes the draft from CLI and UI.
    with FileLock(folder/"execution.lock", timeout=0):
        if (folder/"metadata.json").exists() or (folder/"deleted.json").exists():
            raise ValueError("计划状态已更新")
        (folder/"draft.json").rename(folder/"deleted.json")


def counts(folder):
    db=folder/"results.db"
    done=errors=preferences=skipped=balance=0
    if db.exists():
        with closing(sqlite3.connect(db.resolve().as_uri()+"?mode=ro",uri=True,timeout=.3)) as conn:
            done,errors,skipped,balance=conn.execute(
                "SELECT count(*),count(error_type),count(CASE WHEN error_type='circuit_open' THEN 1 END),"
                "count(CASE WHEN lower(error_message) LIKE '%balance%insufficient%' OR "
                "lower(error_message) LIKE '%insufficient%balance%' OR error_message LIKE '%余额不足%' THEN 1 END) "
                "FROM results WHERE run_id="
                "(SELECT run_id FROM runs ORDER BY started_at DESC LIMIT 1)"
            ).fetchone()
    path=folder/"preference.jsonl"
    if path.exists():
        with path.open("rb") as stream:
            preferences=sum(line.endswith(b"\n") for line in stream)
    return done,errors,preferences,skipped,balance


def progress(total,models,completed,errors,preferences,history,now):
    # Models run concurrently, then the separate preference judge runs serially.
    # Until a phase has observable throughput use a rough planning estimate.
    remaining=max(0,total-completed)
    pending=max(0,total-errors-preferences)
    phase="回答与质量评分" if remaining else ("规则与偏好评分" if pending else "保存报告")
    observed=preferences if not remaining else completed
    if history.get("phase")!=phase or observed<history["start"]:
        history.update(phase=phase,start=observed,since=now)
    delta=observed-history["start"]
    seconds=(now-history["since"])/delta if delta>=2 else None
    generation=remaining*(seconds or 15/models) if remaining else 0
    judging=pending*(seconds if not remaining and seconds else 6)
    fraction=min(.99,(completed+preferences+errors)/(2*total))
    return phase,fraction,max(1,math.ceil((generation+judging)/60))


@st.fragment(run_every=3)
def monitor(folder,total,models):
    key="job-"+folder.name
    process=st.session_state.get(key)
    active=process is not None and process.poll() is None
    if not active and not busy(folder):
        st.session_state.pop(key,None)
        st.session_state.pop("timer-"+folder.name,None)
        if report_ready(folder):
            st.session_state.update(route="runs",search_name="",query_input="")
        else:
            st.session_state["interrupted"]=folder.name
        st.rerun()
        return
    try:
        done,errors,prefs,skipped,balance=counts(folder)
    except (sqlite3.Error,OSError):
        st.info("正在准备评测记录，稍后自动更新。")
        return
    timer=st.session_state.setdefault("timer-"+folder.name,{})
    phase,fraction,minutes=progress(total,models,done,errors,prefs,timer,time.monotonic())
    st.progress(fraction,text=f"{phase} · {int(fraction*100)}%")
    st.caption(f"已处理回答 {done}/{total} · 调用失败 {errors-skipped} · 自动跳过 {skipped} · 已完成规则与偏好评分 {prefs}/{total-errors}")
    if balance:
        st.warning("硅基流动返回余额不足，部分回答或评分缺失。连续失败后会自动跳过该模型的后续题目。")
    if phase=="保存报告":
        st.info("正在保存报告，完成后将自动打开评测结果。")
    else:
        due=(datetime.now()+timedelta(minutes=minutes)).strftime("%H时%M分")
        st.info(f"预计还需约 {minutes} 分钟，可在 {due} 左右前往「评测结果」查看。")
        st.caption("初始时间为粗估，随后按当前阶段的实际速度更新。可以切换页面，请保持本机服务运行。")

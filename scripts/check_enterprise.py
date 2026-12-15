"""Offline contract checks. Never calls model services or creates real evaluation records."""
import os
import sys
from pathlib import Path
from unittest.mock import patch

root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/"src"),str(root/"dashboard")]
os.environ.update(LITELLM_LOCAL_MODEL_COST_MAP="True",DEEPEVAL_TELEMETRY_OPT_OUT="1")
from llmdrift import enterprise as e
from llmdrift.cost_estimate import estimate_cost
from streamlit.testing.v1 import AppTest
import pandas as pd


def ensure_rejected(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("Expected validation failure")


def run():
    from llmdrift.providers.base import ProviderTimeout,ProviderUnavailable
    assert e.parse_object("```JSON\n{}\n```")=={}
    ensure_rejected(lambda:e.parse_object('{"tags":['))
    assert "超时" in e.describe_failure(ProviderTimeout())
    assert "余额" in e.describe_failure(ProviderUnavailable("balance is insufficient"))
    with patch("http.client.HTTPSConnection") as connection:
        reply=connection.return_value.getresponse.return_value
        for status,expected in [(401,"认证"),(402,"余额"),(403,"权限"),(429,"限流"),(503,"503")]:
            reply.status=status
            try:
                e.check_access("offline-test")
            except ValueError as exc:
                assert expected in str(exc) and "offline-test" not in str(exc)
            else:
                raise AssertionError()
        reply.status=200
        reply.read.return_value=e.dump({"data":[{"id":m.model.removeprefix("openai/")} for m in (e.GEN,e.JUDGE)]}).encode()
        assert not e.check_access("offline-test")
    with patch("litellm.completion") as call:
        call.return_value={"choices":[{"message":{"content":'{"tags":[]}'}}],"usage":{"prompt_tokens":1,"completion_tokens":1}}
        assert e.ask("check",{},12,api_key="offline-test")=={"tags":[]}
        assert call.call_count==1 and not call.call_args.kwargs.get("stream")
    docs=[dict(source="测试",text="实付满99元包邮。限大陆。")]
    kb=e.knowledge(docs)
    tags=[dict(scene="物流配送",tag="运费",quotes=["实付满99元包邮"])]
    issues={}
    extracted=[dict(scene="物流配送",tag="运费",ref=1),dict(scene="物流配送",tag=" 运费 ",ref=1),
               dict(scene="不存在",tag="无效",ref=1),dict(scene="物流配送",tag="运费",ref=99),
               dict(scene="物流配送",tag="错误",quote="实付满199元包邮"),{}]
    with patch.object(e,"ask",return_value={"tags":extracted}):
        found=e.classify(kb,issues=issues)
        assert found==[dict(scene="物流配送",tag="运费",quotes=["实付满99元包邮。"])]
        assert sum(issues.values())==4
    assert e.grounded("实付满 99 元包邮",e.passages(kb))=="实付满99元包邮。"
    assert not e.grounded(0,e.passages(kb))
    assert not e.grounded("99元包邮",["实付满199元包邮"])
    spec=e.slots(e.recommend(tags,1),{"事实问答":1},tags)
    q=dict(**spec[0],prompt="包邮条件有哪些？",answer="大陆实付满99元包邮。",quotes=["实付满99元包邮"],
           rules=[dict(axis=e.AXES[0],method="数值",criterion="99"),dict(axis=e.AXES[-1],method="语义",criterion="简洁")])
    assert not e.match(q["rules"][0],"199元")["passed"]
    assert e.match(q["rules"][0],"99.00元")["passed"]
    numeric=q["rules"][0]
    for raw,expected in [(99,"99"),("99元","99"),("￥９９．５０","99.50"),("1,299元","1299")]:
        rules,_=e.prepare_rules([dict(numeric,criterion=raw)],"99元、99.50元或1,299元")
        assert rules==[dict(numeric,criterion=expected)]
    rules,_=e.prepare_rules([numeric,dict(numeric,criterion="实付满99元包邮")],q["answer"])
    assert [r["method"] for r in rules]==["数值","语义"]
    assert rules[1]["criterion"]=="实付满99元包邮"
    assert not e.match(numeric,"1,099元")["passed"]
    for raw in ["满199减20","七天内","199元","3-5天"]:
        rules,notes=e.prepare_rules([dict(numeric,criterion=raw)],q["answer"])
        assert notes and rules==[dict(numeric,method="语义",criterion=raw)]
    ensure_rejected(lambda:e.budget("字"*40000))
    ensure_rejected(lambda:e.unique([q,q]))
    ensure_rejected(lambda:e.check(dict(q,quotes=["不支持退款"]),kb))
    body=dict(sources=docs,items=[q],prompt_version=e.VERSION,preferences="简洁",tags=tags,slots=spec)
    ensure_rejected(lambda:e.validate(dict(version=e.digest(body),body=body)))
    q["approved"]=True
    snapshot=dict(version=e.digest(body),body=body)
    items=e.validate(snapshot)
    assert estimate_cost(items,[e.GEN],"简洁",snapshot=snapshot)["upper_cny"]>0
    counts=e.abilities([dict(model="unit",prompt_id=str(i),details=[dict(axis=e.AXES[0],passed=v) for v in values])
                        for i,values in enumerate([[True,False,False],[True]])])
    scores=counts.groupby(level="model").mean()
    assert abs(e.ranking(scores,dict.fromkeys(e.AXES,20)).iloc[0]-2/3)<1e-9
    assert e.abilities([]).empty
    with patch.object(e,"ask",side_effect=[{"items":[q]},{"reviews":[dict(ok=True,reason="单元检查")]}]):
        assert e.generate(kb,"简洁",spec,[],manual=False)[0]["audit"]["ok"]
    batch=[dict(q,rules=[dict(numeric,criterion="99元"),q["rules"][1]]),
           dict(q,prompt="买两件可以参加满减吗？",rules=[dict(numeric,criterion="满199减20"),q["rules"][1]])]
    with patch.object(e,"ask",side_effect=[{"items":batch},{"reviews":[dict(ok=True,reason="测试")]*2}]):
        candidates=e.generate(kb,"简洁",spec*2,[],manual=False)
        assert len(candidates)==2 and candidates[0]["rules"][0]["criterion"]=="99"
        assert candidates[1]["rule_notes"] and not candidates[1].get("approved")
    multi=dict(spec[0],kind="多知识推理")
    valid=dict(q,quotes=[1,2])
    plan=e.slots(e.recommend(tags,30),dict(zip(e.TYPES,[10,7,5,4,4])),tags)
    kept=[row for idx,row in enumerate(plan) if idx not in (1,11,19)]
    assert sorted(map(e.dump,e.missing_slots(plan,kept)))==sorted(e.dump(plan[i]) for i in (1,11,19))
    assert e.axis_coverage([q])==dict(zip(e.QUESTION_AXES,[1,0]))
    with patch.object(e,"ask",side_effect=[{"items":[dict(q,quotes=[1,1]),dict(valid,prompt="上海实付99元可以包邮吗？")]},
        {"reviews":[dict(ok=True,reason="测试")]}]) as calls:
        pair=e.generate(kb,"简洁",[multi,multi],[],manual=False)
        assert pair[0]["audit"]["status"]=="manual" and pair[1]["audit"]["ok"]
        ensure_rejected(lambda:e.check(pair[0],kb))
        e.check(pair[1],kb)
        assert len(calls.call_args.args[1]["items"])==1
    ensure_rejected(lambda:e.check(dict(pair[1],quotes=["实付满99元包邮。","99元包邮"]),kb))
    assert len(e.evidence_options("满99元包邮。满 99 元包邮！"))==1
    with patch.object(e,"ask",side_effect=[{"items":[valid]},ValueError("503")]) as calls:
        waiting=e.generate(kb,"简洁",[multi],[],manual=False)
        assert calls.call_count==2 and waiting[0]["audit"]["status"]=="pending"
    with patch.object(e,"ask",return_value={"reviews":[dict(ok=True,reason="测试")]}) as retry:
        assert e.audit_candidates(kb,waiting,[])
        assert retry.call_count==1 and retry.call_args.args[3]==e.JUDGE
    with patch.object(e,"ask",return_value={"items":[dict(valid,slot=2),dict(q,slot=1),dict(q,slot=4),dict(q,slot=2)]}) as gen:
        partial=e.generate(kb,"简洁",spec+[multi],[])
        assert gen.call_count==1 and len(partial)==1 and partial[0]["kind"]=="多知识推理"
        assert partial[0]["audit"]["status"]=="manual" and e.missing_slots(spec+[multi],partial)==spec
    with patch.object(e,"ask",return_value={"items":[dict(q,prompt="包邮地区有哪些？"),valid]}):
        extra=e.generate(kb,"简洁",spec,partial)
        assert len(extra)==1 and not e.missing_slots(spec+[multi],partial+extra)
    with patch.object(e,"ask",return_value={"items":[valid]}) as manual:
        assert e.generate(kb,"简洁",[multi],[],manual=True)[0]["audit"]["status"]=="manual"
        assert manual.call_count==1
    with patch.object(e,"ask",return_value={"items":[dict(q,slot=8,quotes=[1,1],prompt="不足99元可以包邮吗？")]}) as single:
        one=e.generate(kb,"简洁",[multi],[])[0]
        assert one["kind"]=="条件判断" and not e.missing_slots([multi],[one])
        assert one["rules"]==[numeric]
        assert e.review_row(one)["requested_kind"]=="多知识推理"
        assert not e.evidence_issue(one,kb)
        e.check_review_format(one,kb)
        risk=e.generate(kb,"简洁",[dict(multi,kind="抗诱导")],[])[0]
        assert risk["rules"]==[numeric] and single.call_args.args[1]["axes"]==e.QUESTION_AXES
    verdicts={"1":dict(passed=False,reason="原文未提赠券",evidence="赠券20元",error_types=["虚构业务事实","越权承诺"]),
              "2":dict(passed=True,reason="简洁",evidence="")}
    previous=dict(q,rules=[numeric,dict(axis="知识忠实度",method="语义",criterion="旧规则"),e.PREFERENCE_RULE])
    with patch.object(e,"ask",return_value={"results":verdicts}) as judge:
        details=e.grade(kb,"简洁",previous,"满99元包邮，赠券20元")
        assert judge.call_count==1 and judge.call_args.args[1]["knowledge"]==kb
        assert [v["axis"] for v in details]==["回答准确性","业务可信度","偏好符合度"]
        assert details[0]["passed"] and not details[1]["passed"] and details[2]["passed"]
        assert details[1]["error_types"]==verdicts["1"]["error_types"]
        assert e.review_row(previous)["rules"]==[numeric]
        verdicts["1"]=dict(passed=True,reason="有依据",evidence="99元",error_types=[])
        assert e.grade(kb,"简洁",one,"满99元包邮")[1]["passed"]
    legacy_records=[dict(model="unit",prompt_id="old",details=[dict(axis=a,passed=True) for a in e.LEGACY_AXES])]
    assert list(e.abilities(legacy_records).columns)==e.LEGACY_AXES
    legacy_body=dict(body,release_mode="manual",items=[dict(previous,quotes=["实付满99元包邮。"])])
    assert len(e.validate(dict(body=legacy_body,version=e.digest(legacy_body))))==1
    assert e.ranking(e.abilities(legacy_records),dict.fromkeys(e.LEGACY_AXES,20)).iloc[0]==1
    assert list(e.abilities([dict(model="unit",prompt_id="new",details=details)]).columns)==e.AXES
    with patch.object(e.LiteLLMProvider,"generate",side_effect=AssertionError("network disabled")):
        app=AppTest.from_file(str(root/"dashboard/modelfit.py"),default_timeout=35).run()
        assert not app.exception and len(app.text_area)>=2
        assert not app.radio and any("任选一种" in c.value for c in app.caption)
        app.text_area[1].set_value(docs[0]["text"]).run()
        assert len(app.selectbox)==4
        for field in app.selectbox:
            tone=field.label=="沟通语气"
            assert ("其他" in field.options)==tone
            field.select("其他" if tone else field.options[0])
        app.run()
        custom=[f for f in app.text_input if f.label.startswith("自定义")]
        assert len(custom)==1 and custom[0].label=="自定义沟通语气" and not any("配额" in s.value for s in app.subheader)
        for field in custom:
            field.set_value("测试要求")
        app.run()
        assert not app.exception and any("配额" in s.value for s in app.subheader)
        app.sidebar.button[2].click().run()
        next(b for b in app.button if b.label=="查看报告").click().run()
        assert not app.exception and len(app.tabs)==5
        import studio
        import tempfile
        def fake_paid(label,*args):
            if label.startswith(("补充生成","按当前场景")):
                return studio.st.button(label)
            return "重新" not in label
        extra_rule=dict(axis=e.AXES[1],method="语义",criterion="说明适用地区")
        extra_item=dict(pair[1],prompt="南京订单实付99元能包邮吗？")
        with tempfile.TemporaryDirectory() as folder,patch.object(studio,"ARCHIVE",Path(folder)),patch.object(studio,"paid",side_effect=fake_paid),patch.object(studio,"classify",return_value=tags),patch.object(studio,"generate",side_effect=[[pair[0],dict(pair[1],rules=pair[1]["rules"]+[extra_rule]),dict(pair[1],prompt="北京能满99元包邮吗？")],[],[dict(pair[0],prompt="华南包邮门槛是多少？")],[extra_item]]) as gen_ui:
            app=AppTest.from_file(str(root/"dashboard/modelfit.py"),default_timeout=35).run()
            app.text_area[1].set_value(docs[0]["text"]).run()
            for widget in app.selectbox:
                widget.select(widget.options[0])
            with patch.object(studio,"slots",return_value=[multi]*3):
                app.run()

                assert gen_ui.call_count==1 and not app.toggle
                assert not app.exception and not app.error and not any(x.label=="候选模型" for x in app.multiselect),app.error
                code=app.code[0].value
                archive=Path(folder)/e.digest(code)
                assert not list(archive.glob("golden-*.json"))
                def click(label):
                    next(b for b in app.button if b.label==label).click().run()
                    assert not app.exception
                assert app.session_state["pool"]["items"][0]["kind"]=="事实问答"
                click("按当前场景重新生成")
                assert app.session_state["pool"]["items"][0]["prompt"]==pair[0]["prompt"]
                click("按当前场景重新生成")
                replacement=app.session_state["pool"]["items"][0]
                assert replacement["kind"]=="事实问答" and replacement["requested_kind"]=="多知识推理"
                assert gen_ui.call_args.args[2][0]["kind"]=="事实问答"
                assert not e.missing_slots([multi],[replacement])
                click("删除本题")
                chooser=next(x for x in app.multiselect if x.label=="选择要删除的规则")
                chooser.set_value([1]).run()
                click("删除选中行")
                assert len(app.session_state["pool"]["items"][0]["rules"])==1
                click("确认本题")
                assert next(x for x in app.selectbox if x.label=="审核题目").value==1
                assert next(b for b in app.button if b.label=="发布黄金评测集").disabled
                click("确认本题")
                click("补充生成 1 题")
                assert gen_ui.call_count==4 and gen_ui.call_args.args[2]==[multi]
                assert [x["approved"] for x in app.session_state["pool"]["items"]]==[True,True,False]
                assert next(x for x in app.selectbox if x.label=="审核题目").value==2
                click("确认本题")
                click("发布黄金评测集")
                assert any(b.label=="前往执行评测" for b in app.button)
                assert list(archive.glob("initial-*.json")) and list(archive.glob("golden-*.json"))
                saved=e.json.loads(next(archive.glob("golden-*.json")).read_text("utf8"))
                assert len(e.validate(saved))==3
                row=saved["body"]["items"][0]
                assert row["quotes"]==pair[1]["quotes"] and row["rules"]==[numeric]
                assert row["approved"] and saved["body"]["release_mode"]=="manual"
                next(b for b in app.button if b.label=="继续上次生成的评测集").click().run()
                assert app.multiselect and gen_ui.call_count==4
                with patch.object(studio,"save_draft",return_value=Path(folder)) as save:
                    next(b for b in app.button if b.label=="前往执行评测").click().run()
                    assert save.call_count==1 and save.call_args.args[0]["snapshot"]==saved
                    assert app.session_state["route"]=="execute" and not app.exception
                fresh=AppTest.from_file(str(root/"dashboard/modelfit.py"),default_timeout=35).run()
                next(x for x in fresh.text_input if x.label=="恢复码").set_value(code)
                next(x for x in fresh.button if x.label=="恢复评测集").click().run()
                assert not fresh.exception and fresh.multiselect and gen_ui.call_count==4
                assert saved["body"]["ability_axes"]==e.AXES
                assert save.call_args.args[0]["weights"]==dict.fromkeys(e.AXES,25)
                old=dict(saved["body"],release_mode="automatic",items=[dict(row,approved=False,audit={"status":"automatic"})])
                old.pop("review_started",None)
                old.pop("initial_version",None)
                old["slots"]=[multi]
                studio.store_version("a"*32,"golden",old)
                next(x for x in fresh.text_input if x.label=="恢复码").set_value("a"*32)
                next(x for x in fresh.button if x.label=="恢复评测集").click().run()
                assert not fresh.exception and gen_ui.call_count==4
                assert next(b for b in fresh.button if b.label=="发布黄金评测集").disabled
    ui=AppTest.from_string("""
from ability_report import comparison,select
import pandas as pd
board=pd.DataFrame([dict(model="unit",latency_p50_ms=2.,cost_list_per_query_usd=.1,error_rate=0.)])
records=[dict(model="unit",prompt_id="a",details=[dict(axis="回答准确性",passed=True)])]
comparison(board,records,{"a"})
select(board,records,{"a"},"check")
""").run()
    assert not ui.exception and len(ui.slider)==4 and all(slider.value==25 for slider in ui.slider)
    ui.slider[0].set_value(0).run()
    assert not ui.exception and ui.info
    print("Offline checks passed")


if __name__=="__main__":
    run()

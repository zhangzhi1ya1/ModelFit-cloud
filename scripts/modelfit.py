"""Inspect or run an explicitly approved enterprise plan. Default: offline validation only."""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
os.environ.setdefault('LITELLM_LOCAL_MODEL_COST_MAP','True')
os.environ.setdefault('DEEPEVAL_TELEMETRY_OPT_OUT','1')
from llmdrift.datasets.schema import load_dataset
from llmdrift.text_service import compose,source_group,CUSTOM,ENTERPRISE_SCHEME,validate_weights
from llmdrift.config import load_models


def validate_legacy(draft,parser):
    try:
        validate_weights(draft.get('weights',{}))
    except ValueError as exc:
        parser.error(str(exc))
    if draft.get('scoring_scheme') != ENTERPRISE_SCHEME:
        parser.error('该计划使用旧版评分方式，请重新保存计划')


def main():
    parser=argparse.ArgumentParser(description="检查企业文本评测计划，默认不调用模型")
    parser.add_argument('plan',type=Path,help='data/merchants/ 下已核对的计划目录')
    parser.add_argument('--confirm-paid-run',action='store_true',help='仅在单独确认费用后运行真实评测')
    args=parser.parse_args()
    path=args.plan.resolve()
    if path.parent!=(ROOT/'data/merchants').resolve() or not (path/'draft.json').is_file():
        parser.error("请指定本地计划目录")
    draft=json.loads((path/'draft.json').read_text('utf8'))
    if not draft.get('enterprise') or draft.get('status') not in ('planned','merchant_confirmed'):
        parser.error('仅接受已核对的企业评测计划')
    if "snapshot" in draft:
        from llmdrift.enterprise import verify_plan
        try:
            verify_plan(draft,load_dataset(path/'golden.jsonl'))
        except (ValueError,KeyError,TypeError):
            parser.error("黄金评测集与快照不一致")
    else:
        validate_legacy(draft,parser)
    items=load_dataset(path/'golden.jsonl')
    own=[i for i in items if source_group(i.id)==CUSTOM]
    if not own or (not draft.get("snapshot") and compose(own,draft['industry'])!=items) or draft['tests']!=[i.model_dump(mode='json') for i in items]:
        parser.error('题目与已核对计划不一致')
    choices=draft.get('models',[])
    models=[m for m in load_models(ROOT/'config/siliconflow.yaml') if m.enabled and m.name in choices]
    if not models or len(set(choices))!=len(choices) or any(m.provider!='openai_compatible' for m in models) or set(m.name for m in models)!=set(choices):
        parser.error('模型配置与计划不符')
    calls=len(items)*len(models)
    judges=2*calls+sum(bool(i.context) for i in items)*len(models)
    print(f'企业题 {len(own)} · 行业题 {len(items)-len(own)} · 预计回答 {calls} · 裁判 {judges} 次，不含重试')
    if not args.confirm_paid_run:
        print('离线检查完成，未调用模型服务。')
        return
    from filelock import FileLock, Timeout
    try:
        with FileLock(path/'execution.lock', timeout=0):
            status=path/'execution-status.json'
            def mark(message):
                tmp=status.with_suffix('.tmp')
                tmp.write_text(json.dumps({'message':message},ensure_ascii=False),'utf8')
                tmp.replace(status)
            mark('执行中')
            try:
                execute_plan(path,draft,parser)
            except BaseException as exc:
                mark('执行中断或失败：'+type(exc).__name__+(' / '+type(exc.__cause__).__name__ if exc.__cause__ else ''))
                raise
            else:
                mark('报告已保存')
    except Timeout:
        parser.error('该计划正在执行，请勿重复提交')


def execute_plan(path,draft,parser):
    if not (path/'draft.json').is_file() or json.loads((path/'draft.json').read_text('utf8'))!=draft:
        parser.error('计划已被删除或更改，请重新选择')
    if (path/'metadata.json').exists():
        parser.error('该计划已有结果，请勿重复执行')
    from dotenv import load_dotenv
    from llmdrift.merchant import evaluate_merchant
    load_dotenv(ROOT/'.env')
    if not os.getenv('MODELFIT_API_KEY'):
        parser.error('未配置本地密钥')
    draft['status']='merchant_confirmed'
    (path/'draft.json').write_text(json.dumps(draft,ensure_ascii=False,indent=2),'utf8')
    try:
        print(evaluate_merchant(path,draft['weights']))
    except Exception as exc:
        raise RuntimeError('评测未完成，已保留本地记录。'+type(exc).__name__) from exc


if __name__=='__main__':
    main()

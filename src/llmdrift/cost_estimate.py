"""Offline request-cost estimates using the versioned local price configuration."""
import math
from pathlib import Path

from llmdrift.config import load_eval_config, load_pricing
from llmdrift.prompting import render_prompt

ROOT = Path(__file__).resolve().parents[2]
CNY_PER_USD = 7.2


def estimate_tokens(text):
    # No tokenizer download or provider request. Chinese characters count as 1.5
    # tokens, ASCII as one token per three characters; actual billing can differ.
    return math.ceil(sum(1.5 if ord(c) > 127 else 1/3 for c in text))


def estimate_cost(items, models, preferences, prices=None, cfg=None, snapshot=None):
    cfg = cfg or load_eval_config(ROOT/'config/eval.yaml')
    prices = prices or load_pricing(ROOT/'config/pricing.yaml')
    judge_price = prices.get(cfg.judge.model)
    rows = []
    for model in models:
        price = prices.get(model.model)
        if not price or not judge_price or any(v is None for p in (price, judge_price) for v in (p.input_per_1m, p.output_per_1m)):
            raise ValueError('所选模型或裁判缺少计价配置，暂不能预估费用。')
        totals = []
        judge_count = sum(2 + bool(i.context) for i in items)
        for ratio, response, judge_output in ((.8, min(128, cfg.generation.max_tokens), 200),
                                               (1.2, cfg.generation.max_tokens, 1200)):
            answer_cost = judge_cost = 0.
            for ix,item in enumerate(items):
                prompt = render_prompt(item)
                answer_input = math.ceil(ratio * estimate_tokens(cfg.generation.system_prompt + preferences + prompt)) + 32
                answer_cost += (answer_input*price.input_per_1m + response*price.output_per_1m)/1e6
                contents = [prompt+item.reference_answer, item.prompt+preferences]
                if snapshot:
                    import json
                    contents[1]=prompt+preferences+json.dumps(snapshot["body"]["items"][ix],ensure_ascii=False)
                    if ratio>1:
                        judge_cost+=(3200-judge_output)*judge_price.output_per_1m/1e6
                if item.context:
                    contents.append(prompt+item.context)
                for content in contents:
                    judge_input = math.ceil(ratio*estimate_tokens(content)) + response + 900
                    judge_cost += (judge_input*judge_price.input_per_1m + judge_output*judge_price.output_per_1m)/1e6
            totals.append((answer_cost*CNY_PER_USD, judge_cost*CNY_PER_USD))
        rows.append(dict(model=model.name, answer_calls=len(items), judge_calls=judge_count,
                         lower_cny=sum(totals[0]), upper_cny=sum(totals[1]),
                         answer_lower_cny=totals[0][0], answer_upper_cny=totals[1][0],
                         judge_lower_cny=totals[0][1], judge_upper_cny=totals[1][1],
                         price=price.model_dump(mode='json'), judge_price=judge_price.model_dump(mode='json')))
    return dict(lower_cny=sum(r['lower_cny'] for r in rows), upper_cny=sum(r['upper_cny'] for r in rows),
                models=rows, currency='CNY', cny_per_usd=CNY_PER_USD,
                assumptions='按本地价格及中英文字符估算输入，输出按每条128至配置上限、裁判200至1200个词元估算。裁判输入附加900词元模板开销。不含重试，非账单上限。')

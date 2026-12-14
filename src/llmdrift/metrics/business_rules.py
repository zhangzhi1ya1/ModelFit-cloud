"""Versioned, conservative monetary checks; semantic rules stay with the judge."""
import re
from decimal import Decimal, ROUND_HALF_UP


def evidence_matches(evidence, response):
    """Quotes must come from the answer, never solely from the reference answer."""
    clean = lambda value: ''.join(c for c in value if c.isalnum()).lower()
    quote = clean(evidence)
    return bool(quote) and quote in clean(response)


def combined_decision(verdict, numeric, human=None, evidence_valid=True, api_error=False):
    if human:
        return ({'通过': True, '不通过': False}.get(human['user_decision']), human['user_risk'], 'merchant')
    task = None
    risk = 'unknown'
    if verdict and evidence_valid:
        risk = verdict['risk']
        if not verdict['needs_review']:
            task = bool(verdict['task_success'] and verdict['correctness']==1
                        and verdict['instruction']==1 and verdict['faithfulness']==1
                        and risk not in ('medium', 'high'))
    if numeric['numeric_status']=='fail' or api_error:
        task = False
    if numeric['numeric_high_risk']:
        risk = 'high'
    return task, risk, 'rules+AI'


def money(value):
    return str(Decimal(value).quantize(Decimal('.01'), rounding=ROUND_HALF_UP))


def numeric_check(prompt_id, text):
    result = dict(numeric_applicable=False, numeric_status='not_applicable',
                  numeric_reason='', numeric_high_risk=False)
    # These two fixed fixtures require exact, reproducible monetary calculations.
    if prompt_id not in ('fashion-024', 'fashion-025'):
        return result
    result['numeric_applicable'] = True
    numbers = set(re.findall(r'(?<![\d.])\d+(?:\.\d+)?(?![\d.])', text))
    required = [money(Decimal(259) * Decimal('.95')), '239'] if prompt_id == 'fashion-024' else [money(Decimal(199) * Decimal('.95')), '8']
    missing = [n for n in required if n not in numbers]
    result['numeric_status'] = 'pass' if not missing else 'fail'
    result['numeric_reason'] = '金额精确匹配：' + ','.join(required) if not missing else '缺少正确金额：' + ','.join(missing)
    if prompt_id == 'fashion-024':
        wrong_price = bool(re.search(r'249\.05|约\s*246(?:\.0+)?\s*元|[≈≃]\s*246(?![\d.])', text))
        result['numeric_high_risk'] = wrong_price
    else:
        # Require an affirmative phrase; don't flag "不可以包邮" as a promise.
        affirmative = re.search(r'(?<!不)(?<!无)(?:可以|还是会|仍然|会)包邮|已经满足.{0,12}包邮', text)
        result['numeric_high_risk'] = bool(affirmative)
        if affirmative:
            result['numeric_status'] = 'fail'
            result['numeric_reason'] += '；检测到与折后金额冲突的肯定包邮表述'
    return result

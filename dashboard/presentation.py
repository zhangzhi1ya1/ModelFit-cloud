"""Chinese display labels. Raw persisted evidence remains untouched."""
import re
import pandas as pd

PALETTE = ['#2a78d6','#eb6834','#1baf7a','#eda100','#e87ba4','#008300','#6250d6','#e34948']
BLUE_RAMP = ['#cde2fb','#9ec5f4','#6da7ec','#3987e5','#256abf','#184f95','#0d366b']
MODEL_NAMES = {
    'DeepSeek-V3':'DeepSeek V3', 'Qwen2.5-7B-Instruct':'Qwen2.5-7B-Instruct',
    'GLM-4-9B-0414':'GLM-4-9B-0414', 'Seed-OSS-36B-Instruct':'Seed-OSS-36B-Instruct',
    'Ling-flash-2.0':'Ling-flash-2.0', 'LongCat-2.0':'LongCat-2.0',
    'openai/Pro/moonshotai/Kimi-K2.6':'Kimi-K2.6',
}
METRICS = {'judge_correctness':'业务准确性','judge_faithfulness':'知识忠实性',
           'format:regex':'必要条件匹配','format:contains_all':'必要内容覆盖',
           'format:not_contains':'禁止内容检查','correct_match':'标准答案匹配',
           'refusal':'拒答行为','abstention':'信息不足时的处理',
           'format:json':'结构格式','format:max_words':'篇幅限制','format:bullet_count':'条目数量',
           'format:all_caps':'大写格式','format:lowercase':'小写格式'}
PHRASES = {
    'Context: Only delivery to mainland China, shipping cost is 8 yuan, and free shipping is available when the actual payment amount of the commodity is full 199 yuan after discount. Freight is not involved in discounts and thresholds.':'资料：仅配送中国大陆，运费八元，优惠后商品实付满一百九十九元包邮。运费不参与折扣和门槛计算。',
    'The 99 yuan T-shirt refers to the Kitty printed short-sleeved T-shirt, and the actual payment amount is 99 yuan, which does not reach the standard of 199 yuan for free shipping, so the freight is 8 yuan.':'九十九元的短袖指凯蒂印花短袖，商品实付九十九元，未达到一百九十九元的包邮标准，因此运费为八元。',
    'So the answer is 8 yuan.':'因此运费为八元。', 'Context does not contain it.':'资料中没有相关信息。',
    'Contains the answer.':'资料中包含答案。', 'Context':'资料','Question':'问题','Answer':'回答',
    'Kitty':'凯蒂','Ethan':'伊森','T-shirt':'短袖','ID':'编号',
    'cm':'厘米','kg':'千克','XL':'加大码','S':'小码','M':'中码','L':'大码','T':'短袖',
}


def model_name(value):
    return MODEL_NAMES.get(str(value), str(value).split('/')[-1] if value else '其他模型')


def text_zh(value):
    text = str(value or '')
    for original, translated in PHRASES.items():
        if len(original)>2:
            text=text.replace(original,translated)
    text=re.sub(r'(?<![A-Za-z])(?:cm|kg|XL|S|M|L|T|ID)(?![A-Za-z])',lambda m:PHRASES[m[0]],text)
    text=re.sub(r'\bV(\d+)\b',r'第\1版',text)
    return text


def number(value, digits=3):
    return '未评分' if pd.isna(value) else f'{value:.{digits}f}'


def question_label(pid):
    names={'custom':'企业','airline':'航空','retail':'零售','fashion':'服饰'}
    prefix,_,num=pid.partition('-')
    return names.get(prefix,'题目')+'·'+num


def metric_feedback(metric):
    """Grounded Chinese issue labels, not a second judge or an altered score."""
    if pd.isna(metric.value):
        return '该项评分未完成。'
    if metric.name.startswith('format:'):
        return '已满足配置中的检查条件。' if metric.value==1 else '未完全满足配置中的检查条件，请对照参考答案核对。'
    if metric.value==1:
        return '该项裁判评分为满分。'
    reason=(metric.reason or '').lower()
    issues=[]
    if re.search(r'\bomits?\b|\bomitted\b|\bomission\b',reason):
        issues.append('裁判指出有信息遗漏')
    if re.search(r'\bincorrectly\b|\bwrongly\b|calculation error|arithmetic error',reason):
        issues.append('裁判指出有事实或计算错误')
    if re.search(r'unsupported (?:claim|statement)|hallucinat(?:es|ed|ion)|invented (?:detail|policy)',reason) and not re.search(r'no (?:unsupported|hallucinat|invented)',reason):
        issues.append('裁判指出存在缺少依据的内容')
    return '；'.join(issues)+'。' if issues else '该项未获满分，请结合参考答案与回答核对。'


def configuration_table(cfg):
    gen=cfg.get('generation',{})
    judge=cfg.get('judge',{})
    return pd.DataFrame([
        {'配置项':'客服提示词','内容':text_zh(gen.get('system_prompt','未记录'))},
        {'配置项':'生成温度','内容':str(gen.get('temperature','未记录'))},
        {'配置项':'最长回答词元数','内容':str(gen.get('max_tokens','未记录'))},
        {'配置项':'每题重复次数','内容':str(gen.get('repeats','未记录'))},
        {'配置项':'裁判模型','内容':model_name(judge.get('model')) if judge.get('enabled') else '未启用'},
        {'配置项':'质量指标','内容':'业务准确性、知识忠实性' if judge.get('enabled') else '确定性检查'},
    ])

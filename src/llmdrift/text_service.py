"""Dataset composition and reporting adapters for single-turn text support."""
from pathlib import Path

import pandas as pd

from llmdrift.analysis import leaderboard
from llmdrift.datasets.schema import load_dataset

ROOT = Path(__file__).resolve().parents[2]
INDUSTRIES = {"航空": "airline", "零售": "retail", "服饰": "fashion", "其他行业": None}
SCORING_SCHEME = "enterprise70_industry30_v1"
CUSTOM = "企业题"
BENCH = "行业题"
LEGACY = "历史服饰题"


def source_group(prompt_id):
    return {"custom": CUSTOM, "airline": BENCH, "retail": BENCH,
            "fashion": LEGACY}.get(prompt_id.split("-")[0], "其他历史题")


def compose(own, industry):
    if not own or any(source_group(i.id) != CUSTOM for i in own):
        raise ValueError("新实验必须上传企业评测集。")
    domain = INDUSTRIES[industry]
    pool = load_dataset(ROOT / "datasets/industry_benchmarks.jsonl")
    if domain:
        extra = [i for i in pool if i.id.startswith(domain + "-")]
    else:
        extra = []
        for prefix in ("airline", "retail", "fashion"):
            groups = {}
            for item in pool:
                if item.id.startswith(prefix + "-"):
                    groups.setdefault(item.category, []).append(item)
            balanced = [g[n] for n in range(max(map(len, groups.values())))
                        for g in groups.values() if n < len(g)]
            extra.extend(balanced[:10])
    if len(extra) != 30:
        raise ValueError("行业题库数量异常，请检查题库配置。")
    return list(own) + extra


def group_boards(frame, metrics, scoring_scheme=None):
    """Reuse native aggregation on the union and each source independently."""
    if frame.empty:
        return pd.DataFrame()
    weighted = scoring_scheme == SCORING_SCHEME
    groups = frame.prompt_id.map(lambda p: CUSTOM if p.startswith("custom-") else BENCH) if weighted else frame.prompt_id.map(source_group)
    parts = []
    for label in ["合并", *groups.unique()]:
        subset = frame if label == "合并" else frame[groups.eq(label)]
        scores = metrics[metrics.result_id.isin(subset.result_id)]
        board = leaderboard(subset, scores)
        board.insert(0, "题源", label)
        for name in ("judge_correctness", "judge_faithfulness"):
            means = scores[scores.name.eq(name)].groupby("model_name").value.mean()
            board[name] = board.model.map(means)
        parts.append(board)
    result = pd.concat(parts, ignore_index=True)
    result['native_quality'] = result.quality
    if weighted:
        for idx, row in result[result.题源.eq('合并')].iterrows():
            by_source = result[result.model.eq(row.model)].set_index('题源')
            for field in ('quality', 'judge_correctness', 'judge_faithfulness'):
                left = by_source.loc[CUSTOM, field] if CUSTOM in by_source.index else None
                right = by_source.loc[BENCH, field] if BENCH in by_source.index else None
                if field=='judge_faithfulness' and pd.isna(left) and CUSTOM in by_source.index:
                    # Only grounded prompts have a native faithfulness score.
                    result.at[idx,field]=right
                else:
                    result.at[idx, field] = .7 * left + .3 * right if pd.notna(left) and pd.notna(right) else float('nan')
    return result


def validate_weights(weights):
    names = {'准确性', '安全性', '经济性', '及时性', '个性化适配度'}
    if set(weights) != names or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 100 for v in weights.values()) or abs(sum(weights.values()) - 100) > 1e-9:
        raise ValueError('五项权重之和须为一百。')


def weighted_preference(records, model, prompt_ids, scoring_scheme=None):
    records = [r for r in records if r.get('model', r.get('model_name')) == model and r.get('prompt_id') in prompt_ids]
    if not records:
        return None
    if scoring_scheme != SCORING_SCHEME:
        values = [r['value'] for r in records if pd.notna(r.get('value'))]
        return sum(values) / len(values) if values else None
    values = []
    for custom, weight in ((True, .7), (False, .3)):
        part = [r['value'] for r in records if r['prompt_id'].startswith('custom-') == custom and pd.notna(r.get('value'))]
        if not part:
            return None
        values.append(weight * sum(part) / len(part))
    return sum(values)

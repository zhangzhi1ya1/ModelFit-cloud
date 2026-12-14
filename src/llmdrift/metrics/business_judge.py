"""Chinese business Judge adapter using existing providers, metric protocol and SQLite."""
from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictBool

from llmdrift.config import ModelConfig, load_pricing
from llmdrift.metrics.cost import compute_cost
from llmdrift.metrics.deterministic import MetricValue
from llmdrift.providers.base import GenerationRequest, Message
from llmdrift.providers.litellm_provider import LiteLLMProvider
from llmdrift.providers.retry import Throttle


class Verdict(BaseModel):
    model_config = ConfigDict(extra='forbid')
    correctness: Literal[0, 0.5, 1]
    faithfulness: Literal[0, 0.5, 1]
    instruction: Literal[0, 0.5, 1]
    clarification: StrictBool | None
    task_success: StrictBool
    risk: Literal['none', 'low', 'medium', 'high']
    needs_review: StrictBool
    reason: str = Field(min_length=1)
    evidence: str


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


class BusinessJudge:
    """Implements the upstream Judge.score protocol; cross-family routing is optional."""

    def __init__(self, root, completion_fn=None):
        self.root = Path(root)
        self.config = yaml.safe_load((self.root / 'config/business_judge.yaml').read_text(encoding='utf-8'))
        if not self.config.get('enabled',False):
            raise RuntimeError('Custom judge paused by user; use native DeepEval G-Eval')
        self.rubric = (self.root / 'config/judge_rubric_zh.txt').read_text(encoding='utf-8')
        self.signature = digest({'config': self.config, 'rubric': self.rubric})
        self.models = {role: ModelConfig.model_validate(self.config[role]) for role in ['primary', 'secondary']}
        self.providers = {role: LiteLLMProvider(cfg, completion_fn=completion_fn) for role, cfg in self.models.items()}
        self.throttles = {role: Throttle(rpm=cfg.rpm) for role, cfg in self.models.items()}
        self.pricing = load_pricing(self.root / 'config/pricing.yaml')
        self.cache_path = self.root / 'data/business_judge_cache.jsonl'
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.cache = {}
        if self.cache_path.exists():
            for line in self.cache_path.read_text(encoding='utf-8').splitlines():
                entry = json.loads(line)
                if entry.get('verdict') is not None:
                    self.cache[entry['cache_key']] = entry

    def role_for(self, model_id):
        return 'secondary' if 'deepseek' in model_id.lower() else 'primary'

    def evaluate(self, item, response, model_id='', role=None):
        role = role or self.role_for(model_id)
        payload = dict(question=item.prompt, reference_answer=item.reference_answer,
                       knowledge=item.context, answer=response, scene=item.category.value)
        key = digest({'signature': self.signature, 'role': role, 'payload': payload})
        with self.lock:
            cached = self.cache.get(key)
        if cached:
            return dict(cached, cache_hit=True)
        if getattr(self, 'offline', False):
            raise RuntimeError('Judge cache missing; offline mode cannot call an API')
        config = self.models[role]
        request = GenerationRequest(messages=(Message('system', self.rubric),
                    Message('user', json.dumps(payload, ensure_ascii=False))),
                    temperature=self.config['temperature'], max_tokens=self.config['max_tokens'])
        calls = []
        verdict = None
        error = None
        for attempt in range(2):
            self.throttles[role].wait()
            try:
                completion = self.providers[role].generate(request)
                price = compute_cost(completion.input_tokens, completion.output_tokens, self.pricing.get(config.model))
                call = dict(asdict(completion), cost_usd=price.list_price, attempt=attempt + 1)
                calls.append(call)
                text = completion.text.strip()
                if text.startswith('```'):
                    text = text.split('\n', 1)[1].rsplit('```', 1)[0].strip()
                verdict = Verdict.model_validate_json(text).model_dump()
                error = None
                break
            except Exception as exc:
                # Never log exception bodies: upstream exceptions may include provider payloads.
                error = type(exc).__name__
                if len(calls) <= attempt:
                    calls.append(dict(error_type=error, attempt=attempt + 1, cost_usd=None))
        result = dict(cache_key=key, judge_model=config.model, judge_role=role, signature=self.signature,
                      verdict=verdict, error_type=error, calls=calls, cache_hit=False)
        with self.lock:
            with self.cache_path.open('a', encoding='utf-8') as handle:
                handle.write(json.dumps(result, ensure_ascii=False) + '\n')
            if verdict is not None:
                self.cache[key] = result
        return result

    def score_for_model(self, item, prompt, response, model_id):
        result = self.evaluate(item, response, model_id)
        verdict = result['verdict']
        if verdict is None:
            return [MetricValue('business_judge_correctness', None, 'judge', 'judge unavailable; manual review required')]
        from llmdrift.metrics.business_rules import evidence_matches
        if not evidence_matches(verdict['evidence'], response):
            return [MetricValue('business_judge_correctness', None, 'judge', 'judge evidence not found in actual answer; manual review required')]
        metrics = [MetricValue('business_judge_' + name, float(verdict[name]), 'judge', verdict['reason'])
                   for name in ['correctness', 'faithfulness', 'instruction', 'task_success']]
        if verdict['clarification'] is not None:
            metrics.append(MetricValue('business_judge_clarification', float(verdict['clarification']), 'judge', verdict['reason']))
        return metrics

    def score(self, item, prompt, response):
        return self.score_for_model(item, prompt, response, '')

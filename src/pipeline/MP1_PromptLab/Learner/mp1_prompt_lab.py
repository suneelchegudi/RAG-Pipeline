import asyncio
import json
import os
import re
import time
from pathlib import Path

import pandas as pd
from openai import AsyncOpenAI

# Make sure your OPENAI_API_KEY is set in the environment

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# load_dotenv(PROJECT_ROOT / '.env')
assert os.environ.get('OPENAI_API_KEY'), 'Set OPENAI_API_KEY first'
client = AsyncOpenAI()

MODEL = 'gpt-4o-mini'
JUDGE_MODEL = 'gpt-4o'
TEMPERATURE = 0.0

# Cost rates ($ per token) — from W4 cost.py
RATES = {
    'gpt-4o-mini': {'in': 0.15 / 1_000_000, 'out': 0.60 / 1_000_000},
    'gpt-4o':      {'in': 2.50 / 1_000_000, 'out': 10.00 / 1_000_000},
}

print("Set-up Completed")

DATA_DIR = PROJECT_ROOT / 'data'

snippets = [json.loads(line) for line in (DATA_DIR / 'job_snippets.jsonl').read_text().splitlines() if line.strip()]
golden = {row['id']: row for row in (json.loads(line) for line in (DATA_DIR / 'golden_set.jsonl').read_text().splitlines() if line.strip())}

print(f'Loaded {len(snippets)} snippets, {len(golden)} golden entries.')
print('Sample snippet:', snippets[0])


def prompt_zero_shot(snippet_text: str) -> list[dict]:
    return [{
        'role': 'user',
        'content': (
            "Extract the following fields from the job posting snippet and return ONLY a JSON object with keys: "
            "company, role, years_experience_required. Use an integer for years_experience_required, or null if the snippet does not state a minimum years requirement. Return valid JSON only.\n\nSnippet:\n"
            + snippet_text
        )
    }]


def prompt_few_shot(snippet_text: str) -> list[dict]:
    examples = """
Example 1:
Snippet: "Acme Corp is hiring a Senior Software Engineer ... ideal candidate has 5+ years of backend development experience."
Output: {"company": "Acme Corp", "role": "Senior Software Engineer", "years_experience_required": 5}

Example 2:
Snippet: "Hooli is looking for a Junior Frontend Developer. Fresh grads welcome — no prior experience required."
Output: {"company": "Hooli", "role": "Junior Frontend Developer", "years_experience_required": 0}

Example 3:
Snippet: "Cyberdyne Systems is hiring. AI/ML Research Scientist. We don't list a specific years requirement."
Output: {"company": "Cyberdyne Systems", "role": "AI/ML Research Scientist", "years_experience_required": null}
"""
    return [{
        'role': 'user',
        'content': (
            "Extract the company, role, and years_experience_required from the job posting snippet. "
            "Use null when no minimum experience is stated. Return valid JSON only.\n\n"
            f"{examples}\n\nSnippet:\n{snippet_text}"
        )
    }]


def prompt_structured(snippet_text: str) -> list[dict]:
    return [
        {
            'role': 'system',
            'content': (
                "You are an expert recruiter and data extraction specialist. Read each job posting snippet carefully and extract exactly three fields: company, role, and years_experience_required. "
                "If the snippet gives a minimum experience requirement, convert it to an integer representing the minimum years. If no minimum is stated, set years_experience_required to null. "
                "Do not infer years beyond what is explicitly stated unless the text clearly states a numeric minimum such as 5+ years or 'at least 4 years'. Return valid JSON with keys exactly company, role, years_experience_required."
            )
        },
        {'role': 'user', 'content': f'Snippet:\n{snippet_text}'},
    ]


def prompt_cot(snippet_text: str) -> list[dict]:
    return [{
        'role': 'user',
        'content': (
            "Read the job posting snippet carefully. Think step by step: identify the company, identify the title, and determine whether the posting states a minimum years requirement. "
            "If no numerical minimum is stated, return null. Then provide your final answer as valid JSON with exactly these keys: company, role, years_experience_required. Output only the final JSON, not your intermediate reasoning.\n\nSnippet:\n"
            + snippet_text
        )
    }]


STRATEGIES = {
    'zero_shot': prompt_zero_shot,
    'few_shot': prompt_few_shot,
    'structured': prompt_structured,
    'cot': prompt_cot,
}

def parse_response(text: str) -> dict | None:
    cleaned = text.strip()
    if not cleaned:
        return None
    match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', cleaned, flags=re.DOTALL | re.IGNORECASE)
    if match:
        cleaned = match.group(1)
    else:
        start = cleaned.find('{')
        end = cleaned.rfind('}')
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start:end + 1]
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        return None
    return None

async def run_one(strategy_name: str, snippet: dict) -> dict:
    strategy_fn = STRATEGIES[strategy_name]
    messages = strategy_fn(snippet['snippet'])
    start = time.perf_counter()
    completion = await client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=TEMPERATURE,
        response_format={'type': 'json_object'},
    )
    latency = time.perf_counter() - start
    raw_text = completion.choices[0].message.content or ''
    parsed = parse_response(raw_text)
    usage = completion.usage
    input_tokens = getattr(usage, 'prompt_tokens', 0) or 0
    output_tokens = getattr(usage, 'completion_tokens', 0) or 0
    rate = RATES[MODEL]
    cost_usd = (input_tokens * rate['in']) + (output_tokens * rate['out'])
    return {
        'strategy': strategy_name,
        'snippet_id': snippet['id'],
        'raw_response': raw_text,
        'parsed_extraction': parsed,
        'cost_usd': cost_usd,
        'latency_s': latency,
        'model': MODEL,
        'input_tokens': input_tokens,
        'output_tokens': output_tokens,
    }


async def run_all() -> list[dict]:
    tasks = []
    for strategy_name in STRATEGIES:
        for snippet in snippets:
            tasks.append(asyncio.create_task(run_one(strategy_name, snippet)))
    return await asyncio.gather(*tasks)


def score_accuracy(extracted: dict | None, gold: dict) -> int:
    if not isinstance(extracted, dict):
        return 0

    def normalize(value):
        if value is None:
            return None
        if isinstance(value, str):
            return value.strip().lower()
        return value

    score = 0
    for field in ['company', 'role', 'years_experience_required']:
        if field not in extracted:
            continue
        if normalize(extracted.get(field)) == normalize(gold.get(field)):
            score += 1
    return score

async def score_llm_judge(snippet_text: str, extracted: dict | None, gold: dict) -> int:
    prompt = (
        "You are a strict evaluator. Score how well the extracted JSON matches the gold answer for a job posting snippet.\n"
        "Judging rubric: 4 = all three fields correct; 3 = two of three correct and no fabricated data; "
        "2 = one of three correct or there is fabricated data; 1 = none correct or the extraction is unparsable.\n"
        "Return only an integer 1, 2, 3, or 4.\n\n"
        f"Snippet:\n{snippet_text}\n\nGold JSON:\n{json.dumps(gold, ensure_ascii=False)}\n\nExtracted JSON:\n{json.dumps(extracted, ensure_ascii=False) if extracted is not None else 'null'}\n"
    )
    completion = await client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[{'role': 'user', 'content': prompt}],
        temperature=0.0,
    )
    text = completion.choices[0].message.content or ''
    match = re.search(r'\b([1-4])\b', text)
    return int(match.group(1)) if match else 1

async def main() -> None:
    results = await run_all()
    scored = []
    for result in results:
        snippet = next(item for item in snippets if item['id'] == result['snippet_id'])
        gold = golden[result['snippet_id']]
        extracted = result['parsed_extraction']
        result['accuracy'] = score_accuracy(extracted, gold)
        result['parse_success'] = 1 if extracted is not None else 0
        result['llm_judge_score'] = await score_llm_judge(snippet['snippet'], extracted, gold)
        scored.append(result)

    df = pd.DataFrame(scored)
    summary = df.groupby('strategy').agg({
        'accuracy': 'mean',
        'parse_success': 'mean',
        'llm_judge_score': 'mean',
        'cost_usd': 'sum',
        'latency_s': 'median',
    }).round(3)
    summary.columns = ['Accuracy (mean of 3)', 'Parse rate', 'Judge score', 'Total cost ($)', 'Latency p50 (s)']
    print(summary)
if __name__ == '__main__':
    asyncio.run(main())
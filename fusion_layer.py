import asyncio
import json
import os
import re
from dotenv import load_dotenv

load_dotenv()

from groq import Groq
from agents import AGENT_SPECS, HIGH_CERTAINTY_OVERRIDE
from rag_utils import retrieve_context

client = Groq(api_key=os.getenv("GROQ_API_KEY"))


async def run_analyst(agent_key, shared_event, context):
    spec = AGENT_SPECS[agent_key]
    prompt = f"""{spec['instruction']}
EVENT: {shared_event}
HISTORY: {context}

You MUST respond with ONLY a valid JSON object like this exact format:
{{"score": 0.85, "reason": "your explanation here"}}
No markdown, no code blocks, no extra text. Just the JSON object."""

    try:
        response = await asyncio.to_thread(
            client.chat.completions.create,
            model=spec["model"],
            messages=[
                {"role": "system", "content": "You are a fraud detection agent. You only respond with valid JSON objects. Never use markdown or code blocks."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1
        )
        raw_text = response.choices[0].message.content.strip()

        # Resilient JSON extraction
        json_match = re.search(r"\{.*\}", raw_text, re.DOTALL)
        if json_match:
            raw_text = json_match.group(0)
        else:
            if raw_text.startswith("```"):
                raw_text = raw_text.split("\n", 1)[1].rsplit("\n", 1)[0].strip()
            raw_text = raw_text.replace("```json", "").replace("```", "").strip()

        return json.loads(raw_text)

    except Exception as e:
        print(f"[{agent_key}] ERROR: {e}")
        return {"score": 0.5, "reason": f"System error: {str(e)}"}


async def generate_explanation(verdict, fusion_score, reports, disagreement):
    prompt = f"""
You are a senior fraud analyst writing a clear explanation.

Transaction verdict: {verdict}
Fusion score: {fusion_score}

Agent reports:
- Threat Agent: {reports['threat']['score']} → {reports['threat']['reason']}
- Behavioral Agent: {reports['behavioral']['score']} → {reports['behavioral']['reason']}
- Governance Agent: {reports['governance']['score']} → {reports['governance']['reason']}

Write 2-3 short, professional sentences explaining the decision. Plain text only.
"""
    try:
        response = await asyncio.to_thread(
            client.chat.completions.create,
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"[explanation] ERROR: {e}")
        return "Transaction analysis completed."


async def process_transaction(log_data: dict):
    """Main fusion engine - STRICTER version to catch malicious logs"""
    
    # Normalize input
    if not isinstance(log_data, dict):
        log_data = log_data.dict() if hasattr(log_data, 'dict') else dict(log_data)

    shared_event = json.dumps(log_data, default=str)

    # Retrieve RAG context
    context_list = retrieve_context(shared_event)
    context = "\n".join(context_list) if isinstance(context_list, list) else str(context_list)

    # Run all three agents in parallel
    tasks = [run_analyst(k, shared_event, context) for k in AGENT_SPECS.keys()]
    results = await asyncio.gather(*tasks)
    reports = dict(zip(AGENT_SPECS.keys(), results))

    # Calculate scores
    scores = [float(reports[k].get("score", 0.5)) for k in reports]
    fusion_score = round(sum(scores) / len(scores), 2)
    disagreement = round(max(scores) - min(scores), 2)
    top_agent = max(reports, key=lambda k: reports[k].get("score", 0.5))

    # ==================== STRICT DECISION LOGIC ====================
    force_block = any(float(reports[k].get("score", 0)) >= HIGH_CERTAINTY_OVERRIDE for k in reports)

    if force_block or fusion_score >= 0.62:        # Stricter threshold
        verdict = "BLOCK"
        binary = 1
    else:
        verdict = "ALLOW"
        binary = 0

    # Confidence level
    if fusion_score >= 0.85 or fusion_score <= 0.20:
        confidence = "HIGH"
    elif fusion_score >= 0.55:
        confidence = "MEDIUM"
    else:
        confidence = "LOW"

    # Generate explanation
    explanation = await generate_explanation(verdict, fusion_score, reports, disagreement)

    return {
        "verdict": verdict,
        "binary": binary,                    # 1 = BLOCK, 0 = ALLOW
        "fusion_score": fusion_score,
        "confidence": confidence,
        "disagreement": disagreement,
        "top_signal": top_agent,
        "plain_english": explanation,
        "individual_reports": reports
    }
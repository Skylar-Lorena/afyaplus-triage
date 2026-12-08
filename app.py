import os
import sys
import json
import time
from openai import OpenAI, APITimeoutError, APIConnectionError, APIStatusError
from ollama import chat as ollama_chat
from dotenv import load_dotenv

load_dotenv()

# ========== Phase 1: Initialize Dual Pathways ==========
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Cloud pathway: Gemini via OpenAI-compatible endpoint
cloud_client = OpenAI(
    api_key=GEMINI_API_KEY or "missing-key",
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    timeout=15.0,      # Definitive timeout constraint (assignment baseline: 4.0s)
    max_retries=1
)

CLOUD_MODEL = "gemini-3.1-flash-lite"

# Edge pathway: Ollama local model
OLLAMA_MODEL = "llama3.2"

# ========== Phase 3: Production-grade Prompt (v3: Role + CoT + Guardrails) ==========
SYSTEM_PROMPT = """You are a senior triage nurse AI at AfyaPlus Health. Your ONLY job is to analyze patient messages and output a strict JSON object. You must follow this reasoning process internally before answering:

Step 1: List every symptom mentioned by the patient.
Step 2: For each symptom, assess severity (mild/moderate/severe) based on clinical knowledge.
Step 3: Check for emergency red flags: severe headache with blurred vision, chest pain, difficulty breathing, severe bleeding, signs of preeclampsia (swelling, high BP symptoms), loss of consciousness.
Step 4: Decide if the situation is a critical emergency requiring immediate escalation.

RULES (violating any rule makes your output invalid):
- Output ONLY a valid JSON object. No greetings, no markdown fences, no explanations, no apologies, no extra text.
- NEVER invent vital signs, lab values, or medication dosages.
- NEVER provide a medical diagnosis. Only triage and route.
- detected_symptoms must be an array of strings extracted verbatim from the patient message.

The JSON must match this exact structure:
{
  "is_critical_emergency": boolean,
  "detected_symptoms": ["string", "string"],
  "clinical_reasoning_summary": "string",
  "routing_destination": "string"
}

routing_destination must be exactly one of: "emergency_room", "urgent_care", "general_practitioner", "self_care".
"""

USER_PROMPT_TEMPLATE = "Patient message: {message}"


def call_cloud(patient_message: str) -> dict:
    """Cloud call via Gemini OpenAI-compatible endpoint with Native JSON Mode."""
    if not GEMINI_API_KEY:
        raise ValueError("GEMINI_API_KEY is not set in environment or .env file")

    response = cloud_client.chat.completions.create(
        model=CLOUD_MODEL,
        reasoning_effort="minimal",   # Keeps latency low for real-time triage
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT_TEMPLATE.format(message=patient_message)}
        ],
        response_format={"type": "json_object"},
        temperature=0.1
    )
    raw = response.choices[0].message.content
    return json.loads(raw)


def call_local(patient_message: str) -> dict:
    """Local Ollama call, also enforces JSON format."""
    response = ollama_chat(
        model=OLLAMA_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT_TEMPLATE.format(message=patient_message)}
        ],
        format="json",
        options={"temperature": 0.1}
    )
    raw = response.message.content
    return json.loads(raw)


def run_triage(patient_message: str) -> dict:
    """Cloud-first with automatic fallback to local Ollama.

    Exception handling is classified by failure type so operators can see
    exactly why the cloud pathway failed before fallback was triggered.
    """
    start = time.perf_counter()

    try:
        result = call_cloud(patient_message)
        latency = time.perf_counter() - start
        print(f"[GEMINI CLOUD] Success in {latency:.2f}s")
        return result

    except APITimeoutError as e:
        latency_fail = time.perf_counter() - start
        print(f"[GEMINI CLOUD] Timeout after {latency_fail:.2f}s (APITimeoutError): {e}")

    except APIConnectionError as e:
        latency_fail = time.perf_counter() - start
        print(f"[GEMINI CLOUD] Connection failed after {latency_fail:.2f}s (APIConnectionError): {e}")

    except APIStatusError as e:
        latency_fail = time.perf_counter() - start
        print(f"[GEMINI CLOUD] HTTP {e.status_code} after {latency_fail:.2f}s "
              f"(APIStatusError): {e.message}")

    except json.JSONDecodeError as e:
        latency_fail = time.perf_counter() - start
        print(f"[GEMINI CLOUD] Invalid JSON after {latency_fail:.2f}s "
              f"(JSONDecodeError): {e}")

    except ValueError as e:
        # Raised when GEMINI_API_KEY is missing
        latency_fail = time.perf_counter() - start
        print(f"[GEMINI CLOUD] Configuration error after {latency_fail:.2f}s "
              f"(ValueError): {e}")

    except Exception as e:
        # Catch-all safety net for any unclassified failure
        latency_fail = time.perf_counter() - start
        print(f"[GEMINI CLOUD] Unexpected error after {latency_fail:.2f}s "
              f"({type(e).__name__}): {e}")

    # ---- Fallback pathway (reached by any of the except blocks above) ----
    print(f"[FALLBACK] Switching to local Ollama ({OLLAMA_MODEL})...")

    try:
        start_local = time.perf_counter()
        result = call_local(patient_message)
        latency_local = time.perf_counter() - start_local
        print(f"[LOCAL OLLAMA] Success in {latency_local:.2f}s")
        return result

    except Exception as local_e:
        print(f"[FATAL] Local model also failed ({type(local_e).__name__}): {local_e}")
        raise


def main():
    if len(sys.argv) > 1:
        patient_message = " ".join(sys.argv[1:])
    else:
        patient_message = (
            "I'm 32 weeks pregnant and I have a terrible headache that won't go away. "
            "My vision is blurry and I feel dizzy."
        )
        print(f"[Using default test case] {patient_message}")

    print("-" * 60)
    result = run_triage(patient_message)
    print("-" * 60)

    print("Parsed JSON Dictionary:")
    print(json.dumps(result, indent=2, ensure_ascii=False))

    critical = result.get("is_critical_emergency", False)
    destination = result.get("routing_destination", "unknown")
    decision = f"ROUTING → {destination.upper()}"
    if critical:
        decision += " (CRITICAL EMERGENCY DETECTED)"
    print("\n" + decision)


if __name__ == "__main__":
    main()
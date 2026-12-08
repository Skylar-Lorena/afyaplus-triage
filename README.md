


# AfyaPlus Triage Engine 

**Author:** Lorenah-M  
**Date:** December 2026  
**Environment:** Ubuntu 24.04, Python 3.12, CPU-only local inference

---

## 1. Overview
A Python triage pipeline that converts unstructured patient messages into strict JSON routing decisions using a cloud-first (`gemini-3.1-flash-lite`), local-fallback (`llama3.2` via Ollama) architecture.

```bash
python app.py "I'm 32 weeks pregnant and I have a terrible headache and blurred vision."

```

## 2. Architecture



```
Patient Message
       │
       ▼
  call_cloud() ──► Gemini (OpenAI-compat, 15s timeout, json_object)
       │ on ANY error (timeout, 404, 429, parse failure)
       ▼
  call_local() ──► Ollama (llama3.2, format="json", temp=0.1)
       │
       ▼
  json.loads() ──► Parsed dict + routing decision

```

## 3. Prompt Engineering (v1 → v3)

-   **v1 (Zero-shot):** Returned conversational filler and markdown fences that broke `json.loads()`, plus hallucinated vital signs.
    
-   **v2 (Role + Few-shot):** Reduced filler, but still leaked prose on edge cases and invented clinical values.
    
-   **v3 (Final — Role + CoT + Guardrails):** Enforces a 4-step internal reasoning sequence (symptoms →\rightarrow→ severity →\rightarrow→ red flags →\rightarrow→ escalation) with strict negative constraints:
    
    -   **JSON-only rule:** No greetings, explanations, or markdown fences.
        
    -   **No hallucination rule:** Never invent vitals, labs, dosages, or diagnoses.
        
    -   **Verbatim extraction:** `detected_symptoms` must match the patient's exact words.
        
    -   **Enum constraint:** `routing_destination` is restricted to `emergency_room`, `urgent_care`, `general_practitioner`, or `self_care`.
        

## 4. Schema Enforcement

Both pathways enforce native JSON mode (`response_format={"type": "json_object"}` and `format="json"`) and validate output via `json.loads()`.

JSON

```
{
  "is_critical_emergency": true,
  "detected_symptoms": ["severe abdominal pain", "swollen hands and face", "seeing flashing lights"],
  "clinical_reasoning_summary": "Severe abdominal pain and signs of preeclampsia (swollen hands and face) with potential for eclampsia (seeing flashing lights).",
  "routing_destination": "emergency_room"
}

```

## 5. Resilience & Operational Reality

-   **Error handling:**  `call_cloud()` enforces `timeout=15.0` (relaxed from the 4.0s baseline to accommodate network and reasoning latency on the free tier), `max_retries=1`, and explicit `GEMINI_API_KEY` validation. Any exception triggers `call_local()`; if local also fails, a `[FATAL]` error is raised and the exception is re-raised.
    
-   **Intermittent cloud availability:** During free-tier testing, the Gemini cloud pathway was **unreliable but not entirely unavailable**. Most calls returned `NotFoundError` (404, model not found) or `APITimeoutError` (4.44s), but **one run succeeded in 4.05s** with valid JSON output (Sample 4). The fallback mechanism therefore dominated operationally, but the cloud code path is empirically confirmed to work when the model responds.
    
-   **Operational consequence:** All critical-emergency and routine inquiries that reached a successful model produced schema-conforming JSON. The system never crashed — the fallback design handled both failure modes (model-not-found and timeout) correctly.
    

## 6. Latency Benchmarks (Ubuntu 24.04 CPU)
| Scenario | Cloud (Gemini) | Local (Ollama llama3.2) | Outcome |
|----------|----------------|--------------------------|---------|
| Routine sore throat | Unavailable (404, 0.82s) | 14.36s | Fallback to local ✅ |
| Preeclampsia emergency (34 wks) — 404 | Failed in 0.75s (NotFoundError) | 19.43s | Fallback to local ✅ |
| Preeclampsia emergency (34 wks) — timeout | Failed in 4.44s (APITimeoutError) | 7.70s | Fallback to local ✅ |
| Preeclampsia emergency (34 wks) — success | **Success in 4.05s** | — (not used) | Cloud served ✅ |
| Forced cloud failure | Failed in 0.42s (NotFoundError) | 4.81s – 6.31s | Fallback to local ✅ |
## 7. Setup & Usage

Bash

```
python3 -m venv venv && source venv/bin/activate
pip install openai ollama python-dotenv
echo "GEMINI_API_KEY=your_key_here" > .env
python app.py

```

## 8. Files

-   `app.py` — Dual-pathway inference, v3 prompt, timeout/fallback logic, and JSON parser.
    
-   `README.md` — Project documentation.
    
-   `sample_outputs.txt` — Terminal logs for routine, emergency, and fallback test runs.
    
-   `.env` / `.gitignore` — Local secrets and repository exclusions.
    

## 9. Limitations

-   Cloud path is structurally verified but unbenchmarked end-to-end due to free-tier restrictions.
    
-   CPU inference takes ~5–8s per request; GPU or live cloud API is required for scale.
    
-   Prototype lacks deterministic post-LLM schema/clinical rule validation, conversation memory, and HIPAA/PHI encryption.
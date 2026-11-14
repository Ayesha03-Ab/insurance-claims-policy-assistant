"""Checks that your LLM key works BEFORE you start the app:  python scripts/check_llm.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config, llm

if __name__ == "__main__":
    model = llm.get_llm()
    print("provider setting :", config.LLM_PROVIDER)
    print("LLM in use       :", llm.llm_name())
    if model is None:
        print("\nNo LLM configured. The app will use template answers (that is fine).")
        print("To use Llama: put OPENROUTER_API_KEY=sk-or-... in the .env file.")
        sys.exit(0)
    try:
        reply = llm.call_llm(model, "You are a test. Answer in one short sentence.",
                             "Say that the connection works and name the model you are.")
    except Exception as exc:
        print("\nCALL FAILED:", exc)
        print("Common causes: wrong key, free model removed (check https://openrouter.ai/models),")
        print("rate limit reached (free models allow only a limited number of requests per day).")
        sys.exit(1)
    used = getattr(model, "last_used", None)
    print("model answered   :", used or llm.llm_name())
    print("reply            :", reply)

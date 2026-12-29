# scripts/eval/quality/lcb_local_entry.py
# Entry point for running the upstream LiveCodeBench harness against a local
# llama-server. LCB's LanguageModelStore only knows cloud models, so we
# register the local model (OpenAIChat style -> OpenAIRunner, which talks to
# $OPENAI_BASE_URL/v1/chat/completions) and delegate to LCB's main().
#
# MUST be run with CWD = repos/LiveCodeBench (LCB loads few-shot example
# JSONs via repo-relative paths). Invoked by scripts/eval/quality/eval_livecodebench.sh.
import os
from datetime import datetime

from lcb_runner.lm_styles import LMStyle, LanguageModel, LanguageModelStore

model_name = os.environ.get("LCB_MODEL", "coder-primary")
if model_name not in LanguageModelStore:
    LanguageModelStore[model_name] = LanguageModel(
        model_name=model_name,
        model_repr=os.environ.get("LCB_MODEL_REPR", model_name),
        model_style=LMStyle.OpenAIChat,
        release_date=datetime.now(),
        link=os.environ.get("LCB_LINK", "local llama-server"),
    )

from lcb_runner.runner.main import main  # noqa: E402

if __name__ == "__main__":
    main()
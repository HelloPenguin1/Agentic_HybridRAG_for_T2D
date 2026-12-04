from langchain_core.output_parsers import StrOutputParser

from config.prompts2 import base_synthesizer_prompt
from config.settings import response_llm
from nodes.evidence import (  # noqa: F401  (docs_to_text re-exported)
    build_evidence,
    docs_to_text,
    format_evidence,
)


def synthesizer(state):
    """Single-pass answer + citations: the LLM sees ID-tagged evidence and cites it inline as [V1]/[G2]/[W1]."""
    evidence = build_evidence(state)
    chain = base_synthesizer_prompt | response_llm | StrOutputParser()
    final_answer = chain.invoke(
        {"question": state["question"], "evidence": format_evidence(evidence)}
    )
    if not final_answer or not final_answer.strip():
        raise RuntimeError("Synthesizer returned an empty answer.")
    return {"final_answer": final_answer, "evidence": evidence}

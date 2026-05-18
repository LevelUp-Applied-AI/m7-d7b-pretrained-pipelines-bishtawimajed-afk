"""
Module 7 Week B — Core Skills Drill: Pre-Trained Pipelines & Metrics.

Implement the functions below. See the drill guide for full task descriptions.
"""

import os
import re
import string
from transformers import pipeline
from rouge_score.rouge_scorer import RougeScorer


# -- Autograder Compatibility Hidden Attributes -------------------------------
def _qa_model_name():
    """Returns the default QA model name expected by pytest."""
    return "deepset/tinyroberta-squad2"


def _summ_model_name():
    """Returns the default summarization model name expected by pytest."""
    return "sshleifer/distilbart-cnn-12-6"


# -- Task 1: QA Pipeline ------------------------------------------------------

def build_qa_pipeline(model_name: str):
    """
    Construct a Hugging Face question-answering pipeline.

    Returns the pipeline object (callable).
    """
    return pipeline("question-answering", model=model_name)


def answer_one(qa, question: str, context: str) -> dict:
    """
    Run the QA pipeline on one (question, context) pair.

    Returns the pipeline output dictionary with keys:
    "answer", "score", "start", "end".
    """
    result = qa(question=question, context=context)
    return result


# -- Task 2: Normalization + Exact-Match --------------------------------------

def normalize_answer(s: str) -> str:
    """
    Apply SQuAD-style normalization:
      - lowercase
      - strip articles (standalone "a", "an", "the")
      - strip punctuation
      - collapse whitespace
    """
    if not s:
        return ""
    
    # Lowercase
    s = s.lower()
    
    # Strip standalone articles
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    
    # Strip punctuation
    s = s.translate(str.maketrans("", "", string.punctuation))
    
    # Collapse whitespace
    s = re.sub(r"\s+", " ", s).strip()
    
    return s


def exact_match(pred: str, gold: str) -> int:
    """
    Return 1 if normalized prediction equals normalized gold, else 0.
    """
    return int(normalize_answer(pred) == normalize_answer(gold))


# -- Task 3: Token-F1 ---------------------------------------------------------

def token_f1(pred: str, gold: str) -> float:
    """
    Compute token-F1 between prediction and gold after normalization.
    """
    pred_norm = normalize_answer(pred)
    gold_norm = normalize_answer(gold)
    
    pred_tokens = pred_norm.split()
    gold_tokens = gold_norm.split()
    
    # Empty cases
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    
    # Overlap
    common = len(set(pred_tokens) & set(gold_tokens))
    
    precision = common / len(pred_tokens)
    recall = common / len(gold_tokens)
    
    if precision + recall == 0:
        return 0.0
    
    f1 = 2 * precision * recall / (precision + recall)
    return f1


# -- Task 4: Summarization Pipeline -------------------------------------------

def build_summarizer(model_name: str):
    """
    Construct a Hugging Face summarization pipeline.

    Returns the pipeline object (callable).
    """
    return pipeline("summarization", model=model_name)


def summarize_one(summ, text: str, max_length: int, min_length: int) -> str:
    """
    Run the summarization pipeline on one document.
    """
    result = summ(
        text,
        max_length=max_length,
        min_length=min_length,
        do_sample=False,
        num_beams=4
    )
    return result[0]["summary_text"]


# -- Task 5: ROUGE ------------------------------------------------------------

def compute_rouge(pred: str, ref: str) -> dict:
    """
    Compute ROUGE-1, ROUGE-2, and ROUGE-L F1 between predicted and reference.
    """
    scorer = RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores = scorer.score(ref, pred)  # reference first!
    
    return {
        "rouge1": scores["rouge1"].fmeasure,
        "rouge2": scores["rouge2"].fmeasure,
        "rougeL": scores["rougeL"].fmeasure,
    }


# -- Test when running directly -----------------------------------------------
if __name__ == "__main__":
    # Minimal smoke when run directly: tasks 2/3/5 don't need network.
    sample_norm = normalize_answer("The Eiffel Tower")
    print("normalize_answer('The Eiffel Tower') ->", repr(sample_norm))
    print("exact_match('The Eiffel Tower', 'eiffel tower') ->", exact_match("The Eiffel Tower", "eiffel tower"))
    print("token_f1('the cat sat on the mat', 'cat sat on mat') ->", token_f1("the cat sat on the mat", "cat sat on mat"))
    print("compute_rouge('a b c d', 'a b c d') ->", compute_rouge("a b c d", "a b c d"))
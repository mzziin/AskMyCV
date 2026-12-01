import os
import json
import argparse
from pathlib import Path
from time import perf_counter
from google.genai import types

import pandas as pd

from dotenv import load_dotenv
from google import genai

from ragas.llms import llm_factory
from ragas.metrics.collections import (
    Faithfulness,
    ContextPrecision,
    ContextRecall,
    FactualCorrectness
)

from main import build_pipeline


def run_evaluation(name: str):

    load_dotenv()

    pipeline = build_pipeline()

    # Initialize evaluator
    client = client = genai.Client(
        api_key=os.environ["GEMINI_API_KEY"],
        http_options=types.HttpOptions(
            timeout=60000,
            retry_options=types.HttpRetryOptions(
                attempts=5,
                initial_delay=30.0,
                max_delay=120.0,
                exp_base=2.0,
                http_status_codes=[
                    429,
                    500,
                    502,
                    503,
                    504
                ]
            )
        )
    )

    evaluator = llm_factory(
        os.environ["EVAL_MODEL"],
        provider="google",
        client=client
    )

    faithfulness = Faithfulness(llm=evaluator)
    precision = ContextPrecision(llm=evaluator)
    recall = ContextRecall(llm=evaluator)
    correctness = FactualCorrectness(llm=evaluator, mode="recall")

    # Load evaluation questions
    dataset = json.loads(
        Path("evaluation/dataset.json").read_text()
    )

    records = []

    for item in dataset:

        question = item["question"]
        reference = item["reference"]

        print(f"\nEvaluating: {question}")

        # Measure application latency
        start = perf_counter()

        result = pipeline.ask(question)

        latency = perf_counter() - start

        answer = result.answer

        contexts = [
            source.text for source in result.sources
        ]

        # Evaluate using Ragas
        records.append({
            "question": question,
            "reference": reference,
            "answer": answer,

            "faithfulness": faithfulness.score(
                user_input=question,
                response=answer,
                retrieved_contexts=contexts
            ).value,

            "context_precision": precision.score(
                user_input=question,
                reference=reference,
                retrieved_contexts=contexts
            ).value,

            "context_recall": recall.score(
                user_input=question,
                reference=reference,
                retrieved_contexts=contexts
            ).value,

            "factual_correctness": correctness.score(
                response=answer,
                reference=reference
            ).value,

            "latency_seconds": latency
        })

    # Generate report
    df = pd.DataFrame(records)

    report_dir = Path("evaluation/reports")
    report_dir.mkdir(parents=True, exist_ok=True)

    df.to_csv(report_dir / f"{name}.csv", index=False)

    print("\n--- Evaluation Summary ---")
    print(df.mean(numeric_only=True).round(4))


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--name", required=True)

    args = parser.parse_args()

    run_evaluation(args.name)
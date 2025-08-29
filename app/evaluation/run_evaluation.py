import json
from datasets import Dataset
from app.evaluation.evaluator import RAGEvaluator

def load_dataset():
    data = {"question": [], "answer": [], "contexts": [], "ground_truth": []}
    with open("app/evaluation/qa_log.jsonl") as f:
        for line in f:
            record = json.loads(line)
            data["question"].append(record["question"])
            data["answer"].append(record["answer"])
            data["contexts"].append(record["contexts"])
            data["ground_truth"].append(record.get("ground_truth", ""))
    return Dataset.from_dict(data)

if __name__ == "__main__":
    dataset = load_dataset()

    # ⚡ for quick testing, run only 3 samples
    dataset = dataset.select(range(min(3, len(dataset))))

    # Choose mode: "rag" (full) or "qa" (fast)
    evaluator = RAGEvaluator(mode="rag")

    results = evaluator.evaluate_run(dataset)

    print("Evaluation Results:")
    print(results)

    with open("app/evaluation/evaluation_results.json", "w") as f:
        f.write(json.dumps(results, indent=2))
    print("Results saved to app/evaluation/evaluation_results.json")

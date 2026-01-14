import os
import sys

# 把项目根目录（包含 Evaluation, Examples 的那一层）加入 sys.path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from run_hipporag2 import process_corpus, group_questions_by_source
# 下面是你自己的其它 import ...

import os
import json
import argparse
import logging
import asyncio
from pathlib import Path
from datasets import load_dataset

# 直接复用你的主流程中用到的函数和类
from run_hipporag2 import process_corpus, group_questions_by_source
from run_hipporag2 import BaseConfig

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)

RESULTS_DIR = "./results/hipporag2"
WORKSPACE_DIR = "./hipporag2_workspace"


def get_missing_novels(corpus_data):
    """Return list of corpus_name that do NOT have predictions_xxx.json."""
    missing = []
    for item in corpus_data:
        corpus_name = item["corpus_name"]
        pred_path = Path(f"{RESULTS_DIR}/{corpus_name}/predictions_{corpus_name}.json")
        if not pred_path.exists():
            missing.append(item)
    return missing


async def _run_all_missing(args, missing_corpus, grouped_questions):
    tasks = []
    for item in missing_corpus:
        corpus_name = item["corpus_name"]
        logging.info(f"🔄 Re-running missing novel: {corpus_name}")

        tasks.append(asyncio.to_thread(
            process_corpus,
            corpus_name,
            item["context"],
            args.base_dir,
            args.mode,
            args.model_name,
            args.embed_model_path,
            args.llm_base_url,
            args.llm_api_key,
            grouped_questions,
            sample=args.sample,
        ))
    results = await asyncio.gather(*tasks, return_exceptions=True)
    for r in results:
        if isinstance(r, Exception):
            logging.exception(f"❌ Task failed: {r}")


def main():
    parser = argparse.ArgumentParser("Re-run missing novel QA only")
    parser.add_argument("--subset", default="novel")
    parser.add_argument("--base_dir", default="./hipporag2_workspace")
    parser.add_argument("--mode", default="API")
    parser.add_argument("--model_name", default="gpt-4o-mini")
    parser.add_argument("--embed_model_path", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--llm_base_url", default="http://localhost:8001/v1")
    parser.add_argument("--llm_api_key", default="dummy")
    parser.add_argument("--sample", type=int, default=None)
    args = parser.parse_args()

    # Load corpus
    corpus_path = "./Datasets/Corpus/novel.parquet"
    dataset = load_dataset("parquet", data_files=corpus_path, split="train")
    corpus_data = [{"corpus_name": x["corpus_name"], "context": x["context"]} for x in dataset]

    # Load questions
    q_path = "./Datasets/Questions/novel_questions.parquet"
    q_dataset = load_dataset("parquet", data_files=q_path, split="train")
    question_data = [{
        "id": x["id"], "source": x["source"], "question": x["question"],
        "answer": x["answer"], "question_type": x["question_type"], "evidence": x["evidence"]
    } for x in q_dataset]
    grouped_questions = group_questions_by_source(question_data)

    # ======== FIND MISSING NOVELS ========
    missing = get_missing_novels(corpus_data)

    logging.info(f"📊 Total novels: {len(corpus_data)}")
    logging.info(f"📉 Already processed: {len(corpus_data) - len(missing)}")
    logging.info(f"🔧 Need to re-run: {len(missing)} novels")

    if not missing:
        logging.info("🎉 No missing novels! All predictions are complete.")
        return

    asyncio.run(_run_all_missing(args, missing, grouped_questions))


if __name__ == "__main__":
    main()

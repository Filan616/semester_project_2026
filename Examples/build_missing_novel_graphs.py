import os
import argparse
from datasets import load_dataset
from hipporag.HippoRAG import HippoRAG
from hipporag.utils.config_utils import BaseConfig

MISSING = [
    "Novel-10321",
    "Novel-10762",
    "Novel-40700",
    "Novel-44557",
    "Novel-47676",
    "Novel-51410",
]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm_base_url", required=True)
    parser.add_argument("--llm_api_key", default="dummy")
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--embed_model_path", required=True)
    parser.add_argument("--base_dir", default="./hipporag2_workspace")
    parser.add_argument("--corpus_path", default="./Datasets/Corpus/novel.parquet")
    args = parser.parse_args()

    os.makedirs(args.base_dir, exist_ok=True)

    # load corpus parquet once
    ds = load_dataset("parquet", data_files=args.corpus_path, split="train")
    corpus_map = {x["corpus_name"]: x["context"] for x in ds}

    for corpus_name in MISSING:
        print("=" * 80)
        print(f"[BUILD] {corpus_name}")

        if corpus_name not in corpus_map:
            print(f"[SKIP] {corpus_name} not found in parquet")
            continue

        save_dir = os.path.join(args.base_dir, corpus_name)

        config = BaseConfig(
            save_dir=save_dir,
            llm_base_url=args.llm_base_url,
            llm_name=args.model_name,
            embedding_model_name=args.embed_model_path,
            force_index_from_scratch=True,
            force_openie_from_scratch=True,
            retrieval_top_k=5,
            linking_top_k=5,
            max_qa_steps=3,
            qa_top_k=5,
            graph_type="facts_and_sim_passage_node_unidirectional",
            embedding_batch_size=8,
            max_new_tokens=None,
            openie_mode="online",
        )
        config.llm_mode = "openai"  # vLLM OpenAI-compatible server

        hipporag = HippoRAG(global_config=config)

        # IMPORTANT: no asyncio, no multi-thread, no QA. Only indexing.
        context = corpus_map[corpus_name]

        # Minimal chunking: keep it simple; HippoRAG internal pipeline will process docs.
        # Here we pass the whole doc as one "doc" string; HippoRAG can still chunk internally depending on implementation.
        docs = [f"0:{context}"]

        hipporag.index(docs)

        # Check graph.pickle created in model-specific subfolder
        model_folder = f"{args.model_name}_{args.embed_model_path}".replace("/", "_")
        # Not all versions use this naming; so we just search.
        graph_files = []
        for root, _, files in os.walk(save_dir):
            if "graph.pickle" in files:
                graph_files.append(os.path.join(root, "graph.pickle"))

        if graph_files:
            print(f"[OK] graph.pickle created:")
            for g in graph_files:
                print("  -", g)
        else:
            print(f"[ERROR] graph.pickle not found after indexing for {corpus_name}")

if __name__ == "__main__":
    main()

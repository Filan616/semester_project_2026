import os
import subprocess

BASE_PATH = "./hipporag2_workspace"
RESULTS_PATH = "./results/hipporag2"

LLM_EMBED_FOLDER = "mistralai_Mistral-7B-Instruct-v0.2_sentence-transformers_all-MiniLM-L6-v2"
METRICS_FILENAME = "indexing_metrics_mistral.txt"

def main():
    novel_dirs = sorted(
        d for d in os.listdir(BASE_PATH)
        if d.startswith("Novel-") and os.path.isdir(os.path.join(BASE_PATH, d))
    )

    print(f"Found {len(novel_dirs)} Novel corpora\n")

    for novel in novel_dirs:
        print("=" * 60)
        print(f"Processing {novel}")

        workspace_dir = os.path.join(BASE_PATH, novel, LLM_EMBED_FOLDER)
        graph_path = os.path.join(workspace_dir, "graph.pickle")

        output_dir = os.path.join(RESULTS_PATH, novel)
        os.makedirs(output_dir, exist_ok=True)

        output_file = os.path.join(output_dir, METRICS_FILENAME)

        # 1. Check graph.pickle exists
        if not os.path.exists(graph_path):
            print(f"[SKIP] graph.pickle not found for {novel}")
            continue

        # 2. Skip if metrics already exist
        if os.path.exists(output_file):
            print(f"[SKIP] indexing metrics already exist for {novel}")
            continue

        # 3. Run indexing_eval
        cmd = [
            "python",
            "-m", "Evaluation.indexing_eval",
            "--framework", "hipporag2",
            "--base_path", BASE_PATH,
            "--folder_name", f"{novel}/{LLM_EMBED_FOLDER}",
            "--output", output_file,
        ]

        print("[RUN] indexing_eval")
        print(" ".join(cmd))

        try:
            subprocess.run(cmd, check=True)
            print(f"[OK] Saved indexing metrics to {output_file}")
        except subprocess.CalledProcessError as e:
            print(f"[ERROR] indexing_eval failed for {novel}")
            print(e)

    print("\nAll Novel indexing evaluations completed.")

if __name__ == "__main__":
    main()

import pickle
from igraph import Graph
import networkx as nx
import matplotlib.pyplot as plt

# ===== 1) 读入 HippoRAG2 的 graph.pickle =====
GRAPH_PATH = r"D:\Learning\GraphRAG\Codes\GraphRAG-Benchmark-main\hipporag2_workspace\Medical\llama3.1_sentence-transformers_all-MiniLM-L6-v2\graph.pickle"

with open(GRAPH_PATH, "rb") as f:
    G: Graph = pickle.load(f)

print("Total nodes:", G.vcount())
print("Total edges:", G.ecount())

# ===== 2) 选一小块“好看的子图”（度数最高的 50 个节点） =====
deg = G.degree()
idx_sorted = sorted(range(len(deg)), key=lambda i: deg[i], reverse=True)

N = 50  # 子图节点数，PPT 里再多就看不清了
keep_nodes = idx_sorted[:min(N, len(idx_sorted))]

sub = G.induced_subgraph(keep_nodes)

print("Subgraph nodes:", sub.vcount())
print("Subgraph edges:", sub.ecount())

# ===== 3) 准备标签：优先用 entity / text / name / label =====
label_attr_name = None
for key in ["entity", "text", "name", "label"]:
    if key in sub.vs.attributes():
        label_attr_name = key
        break

if label_attr_name is not None:
    raw_labels = sub.vs[label_attr_name]

    def shorten(s, max_len=25):
        s = str(s).replace("\n", " ")
        return s[:max_len] + "…" if len(s) > max_len else s

    labels = {i: shorten(raw_labels[i]) for i in range(sub.vcount())}
else:
    # 图里没有任何语义属性，就用节点编号顶一下
    labels = {i: str(keep_nodes[i]) for i in range(sub.vcount())}

# ===== 4) 把 igraph 转成 networkx，方便 matplotlib 画图 =====
edges = sub.get_edgelist()
nx_g = nx.Graph()
nx_g.add_nodes_from(range(sub.vcount()))
nx_g.add_edges_from(edges)

# ===== 5) 画图（结构 + 标签），适合放 PPT =====
plt.figure(figsize=(10, 10))

# spring_layout 会自动把图摊开
pos = nx.spring_layout(nx_g, k=0.35, iterations=100)

nx.draw_networkx_nodes(nx_g, pos, node_size=600, alpha=0.9)
nx.draw_networkx_edges(nx_g, pos, width=0.8, alpha=0.6)
nx.draw_networkx_labels(nx_g, pos, labels=labels, font_size=7)

plt.axis("off")
plt.tight_layout()

OUT_PATH = r"D:\Learning\GraphRAG\Codes\GraphRAG-Benchmark-main\hipporag2_workspace\Medical\subgraph_ppt.png"
plt.savefig(OUT_PATH, dpi=400)
plt.close()

print("Saved figure to:", OUT_PATH)

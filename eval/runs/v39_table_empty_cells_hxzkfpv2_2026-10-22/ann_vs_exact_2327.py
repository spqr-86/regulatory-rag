"""Rows 23/27 of 29н: exact cosine rank vs Chroma HNSW rank per snapshot (read-only, query embeddings only)."""
import sys, numpy as np, chromadb
from config.settings import settings
from src.infra.llm_factory import get_embedding_model
emb = get_embedding_model()
Q = {"23": ("Какие врачи осматривают работников, контактирующих с пищевыми продуктами при производстве?", "пищев"),
     "27": ("Как часто проходят медосмотр работники медицинских организаций?", "медицинских организациях")}
qv = {k: np.array(emb.embed_query(v[0])) for k, v in Q.items()}
for s in sys.argv[1:]:
    c = chromadb.PersistentClient(path=s).get_collection(settings.CHROMA_COLLECTION_NAME)
    print("=====", s.rsplit('/',1)[1], "count", c.count(), "meta", c.metadata, "cfg", getattr(c, "configuration_json", None))
    allr = c.get(include=["embeddings","documents"])
    E = np.array(allr["embeddings"]); E = E / np.linalg.norm(E, axis=1, keepdims=True)
    for row,(q,kw) in Q.items():
        v = qv[row] / np.linalg.norm(qv[row])
        sims = E @ v; order = np.argsort(-sims)
        tgt = [i for i,d in enumerate(allr["documents"]) if f"Колонка 1: {row}" in d and kw in d]
        exact = sorted(int(np.where(order==i)[0][0])+1 for i in tgt)
        ann = c.query(query_embeddings=[qv[row].tolist()], n_results=200, include=[])["ids"][0]
        annr = [ann.index(allr["ids"][i])+1 if allr["ids"][i] in ann else None for i in tgt]
        recall = len(set(ann) & set(allr["ids"][i] for i in order[:200]))/200
        for k in (12, 60, 100):
            a2 = c.query(query_embeddings=[qv[row].tolist()], n_results=k, include=[])["ids"][0]
            ex = set(allr["ids"][i] for i in order[:k])
            print(f"   k={k}: target ANN ranks", [a2.index(allr["ids"][i])+1 if allr["ids"][i] in a2 else None for i in tgt], f"recall {len(set(a2)&ex)/k:.2f}")
        print(f" row {row}: exact ranks {exact} | ANN ranks {annr} | ANN recall@200 vs exact {recall:.3f}")

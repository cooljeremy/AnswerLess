from collections import defaultdict
import numpy as np
from .population import revealed


class CommunityIndex:
    def __init__(self, history, encoder, top_k=20):
        import faiss
        from sentence_transformers import SentenceTransformer

        self.encoder = SentenceTransformer(encoder)
        self.top_k = top_k
        self.rows = defaultdict(list)
        self.indices = {}
        for row in history:
            if row.get("split", "train") == "train" and row["readings"]:
                self.rows[row["community"]].append(row)
        for community, rows in self.rows.items():
            vectors = self.encode([r["question"] for r in rows])
            index = faiss.IndexFlatIP(vectors.shape[1])
            index.add(vectors)
            self.indices[community] = index

    def encode(self, texts):
        return np.ascontiguousarray(self.encoder.encode(texts, normalize_embeddings=True,
                                                       show_progress_bar=False), dtype="float32")

    def predict(self, question, readings, community, temperature=1., before=None):
        rows = self.rows[community]
        if not rows:
            return revealed(len(readings), [])
        _, ids = self.indices[community].search(self.encode([question]), len(rows))
        neighbors = []
        for idx in ids[0]:
            row = rows[idx]
            if row["question"] == question or (before is not None and row["created"] >= before):
                continue
            neighbors.append(row)
            if len(neighbors) == self.top_k:
                break
        targets = self.encode(readings)
        answers = []
        for row in neighbors:
            mapping = (self.encode(row["readings"]) @ targets.T).argmax(axis=1)
            for labels in row["answers"]:
                answers.append([int(mapping[i]) for i in labels
                                if type(i) is int and 0 <= i < len(mapping)])
        return revealed(len(readings), answers, temperature=temperature)

# ---------------------------------------------------------
# Rocchio algorithm demo (no NumPy)
# ---------------------------------------------------------
# Assignment (summary):
# * 50 documents, Bag of Words over 10 sports terms
# * TF is binary (0/1) – term appears in document or not
# * Each term gets one idf value in [2, 6]
# * 20% of documents are marked relevant to some query
# * Compute q_opt = 2 * mu_R - mu_NR
# * Show:
#       1. The 5 most important terms in q_opt
#       2. The 3 documents closest to q_opt (cosine similarity)
# ---------------------------------------------------------

import random
import math

# ---------- parameters ----------

terms = [
    "team", "coach", "hockey", "baseball", "soccer",
    "penalty", "score", "win", "loss", "season"
]

n_docs = 50
n_terms = len(terms)

random.seed(1)  # for reproducibility

# ---------- STEP A: build TF-IDF document vectors ----------

# tf: list of documents, each is a list of 0/1 indicating term presence
tf = []
for _ in range(n_docs):
    doc_tf = []
    for _ in range(n_terms):
        appears = random.random() < 0.5  # 50% chance
        doc_tf.append(1.0 if appears else 0.0)
    tf.append(doc_tf)

# idf: one value per term, in [2, 6]
idf = [random.uniform(2.0, 6.0) for _ in range(n_terms)]

# tf-idf = tf * idf (elementwise)
docs = []  # list of document vectors
for doc_tf in tf:
    vec = [doc_tf[i] * idf[i] for i in range(n_terms)]
    docs.append(vec)

# ---------- STEP B: choose relevant / non-relevant docs ----------

n_relevant = int(0.2 * n_docs)  # 20% of 50 = 10 docs
all_indices = list(range(n_docs))
relevant_indices = set(random.sample(all_indices, n_relevant))

# labels[i] = 1 if doc i is relevant, else 0
labels = [1 if i in relevant_indices else 0 for i in range(n_docs)]


def mean_vector(indices):
    """Compute mean vector of the documents whose indices are given."""
    if not indices:
        return [0.0] * n_terms

    sums = [0.0] * n_terms
    for idx in indices:
        for j in range(n_terms):
            sums[j] += docs[idx][j]

    count = float(len(indices))
    return [sums[j] / count for j in range(n_terms)]


# mu_R : mean TF-IDF vector of relevant docs
relevant_list = [i for i in range(n_docs) if labels[i] == 1]
mu_R = mean_vector(relevant_list)

# mu_NR : mean TF-IDF vector of non-relevant docs
non_relevant_list = [i for i in range(n_docs) if labels[i] == 0]
mu_NR = mean_vector(non_relevant_list)

# Rocchio: q_opt = 2 * mu_R - mu_NR
q_opt = [2.0 * mu_R[j] - mu_NR[j] for j in range(n_terms)]

# ---------- STEP C1: 5 most important terms in q_opt ----------

# sort term indices by descending weight in q_opt
sorted_term_indices = sorted(
    range(n_terms),
    key=lambda j: q_opt[j],
    reverse=True
)

top_k = 5
print("Top 5 terms in q_opt (Rocchio):")
for j in sorted_term_indices[:top_k]:
    print(f"  {terms[j]:8s}  weight = {q_opt[j]:.3f}")
print()


# ---------- cosine similarity helper ----------

def cosine_similarity(a, b):
    """Cosine similarity between two vectors a, b (lists of floats)."""
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b):
        dot += x * y
        norm_a += x * x
        norm_b += y * y

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


# ---------- STEP C2: 3 documents closest to q_opt ----------

sims = []
for i in range(n_docs):
    sim = cosine_similarity(q_opt, docs[i])
    sims.append((sim, i))  # (similarity, doc_index)

# sort by similarity descending
sims.sort(reverse=True)

print("Top 3 documents closest to q_opt (by cosine similarity):\n")
for rank in range(3):
    sim, idx = sims[rank]
    label = "relevant" if labels[idx] == 1 else "non-relevant"
    print(f"Rank {rank + 1}: doc #{idx}  sim = {sim:.3f}  [{label}]")

    # show which terms appear in the document (non-zero TF-IDF)
    doc_vec = docs[idx]
    present_terms = [terms[j] for j in range(n_terms) if doc_vec[j] > 0.0]
    print("   terms:", ", ".join(present_terms))
    print()

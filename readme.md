# Customer-Feedback Intelligence Pipeline (Capstone Mini-Project)

An end-to-end, fully offline, CPU-only NLP pipeline that transforms raw customer reviews for the fictional gadget store **Nimbus** into stakeholder-ready insights. The project evaluates three distinct NLP paradigms—classical machine learning, dense semantic embeddings, and a small instruction-tuned LLM—on the same 40-review dataset.

## Architecture & Models

| Stage | Technique / Model | Purpose | Hardware |
| :--- | :--- | :--- | :--- |
| **1. Preprocessing** | Regex normalization + stop-word filtering | Clean tokens for bag-of-words while preserving raw sentences for neural models | CPU |
| **2. Classical Baseline** | `TfidfVectorizer` (1–2 grams) + L2 `LogisticRegression` | Fast, interpretable binary sentiment classification with inspectable word weights | CPU |
| **3. Semantic Search** | `sentence-transformers/all-MiniLM-L6-v2` (384-dim) | Meaning-based retrieval using cosine similarity across reviews with zero lexical overlap | CPU |
| **4. Summarization** | `google/flan-t5-small` (~80M params) | Abstractive paragraph summary of recurring customer complaints | CPU |
| **5. Zero-Shot Labeling** | `google/flan-t5-small` + allowed-set snapping | Multi-class topic assignment (`shipping`, `battery`, `app/software`, `support`, `build quality`, `price`) without labeled topic training data | CPU |
| **6. Decision Output** | Plain-words ASCII dashboard | Sentiment split, ranked negative topics, and representative quote for the loudest issue | CPU |

## Quickstart

### Prerequisites
- Python 3.9+
- Pre-installed packages: `numpy`, `pandas`, `scikit-learn`, `sentence-transformers`, `transformers`, `torch`
- No external API keys or dataset downloads required (all 40 reviews are bundled inline).

### Running the Pipeline
1. Open `day26_capstone.ipynb` in JupyterLab.
2. Run all cells top-to-bottom (or execute the single consolidated pipeline cell).
3. Inspect the printed checkpoints, plain-words dashboard, and Step 7 side-by-side comparison.

---

## Written Analysis: Classical vs. Embeddings vs. LLM (Step 7)

### A. Where was TF-IDF enough, and where did it clearly fall short?
TF-IDF + Logistic Regression was sufficient for straightforward sentiment polarity when reviews used explicit sentiment cues (e.g., *"great"*, *"love"*, *"crashing"*, *"broke"*, *"late"*). It trained in milliseconds and exposed exact positive/negative feature weights for auditing. It fell short on vocabulary mismatch and phrasing subtlety: it cannot recognize that *"battery drains overnight"* and *"battery could honestly be better"* point to the same product weakness, and with only 40 samples, unseen words receive zero weight.

### B. What did embeddings let you do that the bag-of-words baseline could not?
`all-MiniLM-L6-v2` mapped sentences into a shared semantic vector space, enabling similarity search by **meaning rather than exact keywords**. Queries like `"the shipping was slow"` retrieved reviews mentioning *"late delivery"* and *"dented box"* without requiring shared tokens, grouping conceptually related feedback automatically.

### C. What did the LLM add that neither classical NLP nor raw embeddings gave you?
`google/flan-t5-small` added **generative synthesis and instruction-following without task-specific training data**. It condensed 20+ separate complaints into a readable manager summary (abstractive generation) and assigned topic categories purely from a natural-language prompt (zero-shot classification). Neither TF-IDF nor raw cosine similarity can generate prose or follow new label schemas on the fly.

### D. Handling mixed nuance (`"Love the design though the battery could honestly be better."`)
**Embeddings** handled the nuance most faithfully in isolation because the vector space captured the battery complaint and matched it to other battery-related reviews even while the review opened with praise. **TF-IDF** averaged positive (*"love"*) and weak negative signals into a flat probability score, losing the contrast. **flan-t5-small** could identify a single primary topic (`battery` or `build quality`), but single-label zero-shot prompting forced it to discard the second aspect of the sentence.

### E. Cost/Latency Ranking & When to Ship Classical Models
From lowest to highest compute and latency:
1. **Classical (TF-IDF + LogReg)** — microseconds per review on CPU.
2. **Semantic Embeddings (`all-MiniLM-L6-v2`)** — milliseconds per review on CPU.
3. **Small LLM (`flan-t5-small`)** — tens to hundreds of milliseconds per review on CPU (autoregressive decoding).

**When to ship classical to production:** When labeled training data exists, latency/cost budgets are strict, auditability is required (e.g., compliance or regulated triage), and the task is fixed-schema classification over high-volume streams.

---

## Capstone Reflection

**Tool fit:** For a team processing 10,000 weekly reviews on a tight CPU budget, I would keep preprocessing, the TF-IDF + Logistic Regression baseline for real-time sentiment triage, and `all-MiniLM-L6-v2` embeddings for semantic search and topic clustering. I would cut per-review zero-shot LLM labeling and replace it with a lightweight classifier trained on a few hundred seed-labeled embeddings, reserving the LLM solely for batch-summarizing weekly issue clusters. Running autoregressive LLM inference on every review wastes CPU cycles when embeddings handle routing at a fraction of the compute cost.

**The nuance question:** The pipeline handled mixed-sentiment reviews weakly—for example, *"Love the design though the battery could honestly be better"* and *"Good sound but the app notifications are relentless and annoying."* Document-level scoring forces one sentiment and one topic, erasing half the customer's feedback. I would improve this by splitting reviews into clauses (aspect-based preprocessing) and upgrading the labeler to a stronger instruction-tuned model (such as `flan-t5-base` or a quantized 7B model) with few-shot multi-label prompts. The trade-off is significantly higher RAM usage and slower inference, requiring asynchronous batch jobs or GPU hardware at scale.

**From insight to action:** When the dashboard flags a single loudest complaint category—such as `app/software` or `support`—a product manager can immediately scope a targeted sprint (e.g., fixing the settings-menu crash or auditing refund escalation times). However, the major risk of acting on a 40-review sample is mistaking noise for a trend: a handful of vocal users or one defective shipment can distort topic rankings without reflecting broader customer churn.
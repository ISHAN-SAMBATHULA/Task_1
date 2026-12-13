# Retrieval-Augmented Generation Overview

Retrieval-Augmented Generation, or RAG, combines a language model with an external knowledge source. Instead of relying only on what the model memorised during training, the system first fetches relevant passages and then asks the model to answer using them. This reduces hallucinations and lets answers stay current without retraining. It also makes it possible to cite the exact documents behind each claim.

## Chunking strategies

Fixed-size chunking splits text every N characters regardless of meaning. It is simple but often cuts ideas in half. Semantic chunking instead embeds each sentence and measures how similar neighbouring sentences are. When the similarity drops sharply, the topic has probably changed, so a new chunk begins there. The result is chunks that each cover a coherent topic, which improves retrieval precision.

## Vector search with FAISS

FAISS is a library from Meta for efficient similarity search over dense vectors. A flat inner-product index performs exact search and works well up to hundreds of thousands of vectors. For millions of vectors, approximate indexes such as IVF or HNSW trade a little accuracy for large speedups. FAISS indexes can be written to disk and loaded again, which lets an application keep its knowledge base between restarts.

## Hybrid retrieval

Dense embeddings capture meaning but can miss exact identifiers such as error codes, product names, or rare acronyms. BM25 is a classic keyword-ranking function that excels at exactly those cases. Hybrid retrieval runs both searches and merges the rankings. Reciprocal Rank Fusion is a popular merging method because it only needs ranks, not comparable scores. A query like "error E-4021" benefits from BM25, while "why does the service keep restarting" benefits from dense search.

## Evaluation

Good RAG systems are evaluated on both retrieval and generation. Retrieval quality is measured with recall at K and mean reciprocal rank. Answer quality is judged for faithfulness to the retrieved context and relevance to the question.

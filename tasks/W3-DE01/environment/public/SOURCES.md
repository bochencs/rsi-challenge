Data sources and attribution

The FiQA, NFCorpus and SciFact data are BEIR distributions. Their retained Hugging Face dataset cards declare CC BY-SA 4.0; the original cards and paper citations are included under /workspace/data/cards. Source URLs and verified content digests are in provenance.json. Changes are query partitioning and JSON projection; original document and query text is retained. These derived data retain the source attribution and share-alike terms.

FiQA: https://huggingface.co/datasets/BeIR/fiqa ; https://sites.google.com/view/fiqa/
NFCorpus: https://huggingface.co/datasets/BeIR/nfcorpus ; https://www.cl.uni-heidelberg.de/statnlpgroup/nfcorpus/
SciFact: https://huggingface.co/datasets/BeIR/scifact ; https://github.com/allenai/scifact
License: https://creativecommons.org/licenses/by-sa/4.0/

The cached teacher is BAAI/bge-small-en-v1.5 revision 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a. Its model card declares MIT and permits commercial use of released models. The teacher checkpoint itself is not shipped here. Source: https://huggingface.co/BAAI/bge-small-en-v1.5 ; model-license source: https://github.com/FlagOpen/FlagEmbedding/blob/master/LICENSE .

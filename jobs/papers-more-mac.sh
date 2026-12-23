# afterwards, not frozen: search methods that hand 30 or 100 passages on, and word search (BM25) for the bigger reader's shelves of sixty papers
export HF_HUB_OFFLINE=1
W="memories,texts,BM25/30: memories,BM25/30: texts,bge/30: memories,bge/30: texts,Qwen3/30: memories,Qwen3/30: texts,Qwen3/100: memories,Qwen3/100: texts"
python3 gpu_lock.py -- python3 -I -u library.py --out runs/library-papers-small-more --scans runs/library-papers-small --memory S:Q:runs/soup-book/maps-trained.pt --folder data/papers --sizes 10 --ways "$W"
python3 gpu_lock.py -- python3 -I -u library.py --out runs/library-papers-big-more --scans runs/library-papers-big --memory S:R:runs/soup-big/maps-trained.pt --folder data/papers --sizes 10 --half --ways "$W"
for s in test dev; do python3 gpu_lock.py -- python3 -I -u library.py --out runs/library-big-$s-bm25 --memory S:R:runs/soup-big/maps-trained.pt --folder data/covid/$s --half --ways BM25; done

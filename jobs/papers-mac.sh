# the ten papers in full, on the Mac, one after the other (frozen before the questions existed: runs/frozen-papers.txt)
W="memories,texts,keywords,BM25,found,quick,MiniLM,bge,Qwen3,given: memory,given: text"
export HF_HUB_OFFLINE=1
python3 gpu_lock.py -- python3 -I -u library.py --out runs/library-papers-small --memory S:Q:runs/soup-book/maps-trained.pt --folder data/papers --sizes 10 --ways "$W"
python3 gpu_lock.py -- python3 -I -u library.py --out runs/library-papers-big --memory S:R:runs/soup-big/maps-trained.pt --folder data/papers --sizes 10 --half --ways "$W"

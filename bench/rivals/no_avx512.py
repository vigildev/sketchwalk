"""The same race as run.py with AVX-512 switched off for everyone, to see what a chip without it would get.
First build Sketchwalk for AVX2: ARCH=-march=haswell sh build.sh. FAISS is told here to use AVX2. SymphonyQG has no such switch, so apply
symphonyqg_no_avx512.patch to its source (github.com/VectorDB-NTU/RaBitQ-Library), install that copy with pip install --target SOMEWHERE,
and give that folder as RABITQ. Usage: RABITQ=SOMEWHERE [K=10] python no_avx512.py DATASET ROUNDS sw ENGINE..."""
import os,sys;os.environ['RABITQ_NO_AVX512']='1'
if os.environ.get('RABITQ'): sys.path.insert(0,os.environ['RABITQ'])
if any(a.startswith('fa') for a in sys.argv[3:]): import faiss;faiss.SIMDConfig.set_level(faiss.SIMDLevel_AVX2)
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'run.py')).read())

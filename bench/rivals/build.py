"""Build and save indexes on four threads. Usage: python build.py DATASET ENGINE..."""
import sys,os;sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)));os.environ['PARLAY_NUM_THREADS']='4';from lib import *
ds=sys.argv[1];x=data(ds)[0]
for e in sys.argv[2:]:
    try:t=build(ds,e,x);s=sum(os.path.getsize(os.path.join(r,g)) for r,_,fs in os.walk(IX) for g in fs if (r+'/'+g).startswith(IX+'/'+f'{ds}_{e}') or os.path.join(r,g).startswith(IX+f'{ds}_{e}'));print(ds,e,'build_s',t,'bytes/vec',s//len(x),flush=True)
    except Exception as z:print(ds,e,'ERR',repr(z)[:300],flush=True)

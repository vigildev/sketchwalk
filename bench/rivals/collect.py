"""Turn the logs of run.py into one file for the table and chart. Usage: python collect.py OUT.json LOG..."""
import json, re, sys
out = {}
for log in sys.argv[2:]:
    for m in re.finditer(r'^(\w+) ([\d.]+) (\S+) +set=(.+?) rec=([\d.]+) .*?qps@T= *(\d+) \[(\d+)-(\d+)\] ref_faster=([\d.]+) \[([\d.]+)-([\d.]+)\]', open(log).read(), re.M):
        ds, t, e, setting, rec, *v = m.groups()
        out.setdefault(log.split('/')[-1].split('.')[0], {})[f'{t}|{e}'] = dict(setting=setting, recall=float(rec), qps=int(v[0]), lo=int(v[1]), hi=int(v[2]), sketchwalk_is_faster_by=float(v[3]), by_lo=float(v[4]), by_hi=float(v[5]))
json.dump(out, open(sys.argv[1], 'w'), indent=1)

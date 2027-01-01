"""chart.png, from results/races.json. Needs Chrome."""
import json, subprocess, sys, os, glob
R = json.load(open(os.environ.get('RESULTS', 'results') + '/races.json'))
def panel(races, title, y0, rows):
    v = {'Sketchwalk': R[races[0]]['0.95|sw']}
    for name, k in rows: v[name] = next(R[r]['0.95|' + k] for r in races if '0.95|' + k in R[r])
    m = v['Sketchwalk']['qps']; s = f'<text x="70" y="{y0}" font-size="31" font-weight="700">{title}</text>'
    for i, (name, r) in enumerate(sorted(v.items(), key=lambda z: -z[1]['qps'])):
        q = r['qps']; y = y0 + 26 + i * 52; w = max(8, 590 * q / m); a = name == 'Sketchwalk'
        s += f'<text x="350" y="{y+28}" font-size="26" text-anchor="end" font-weight="{700 if a else 400}">{name}</text><path d="M370 {y}h{w-5:.0f}q5 0 5 5v28q0 5 -5 5h-{w-5:.0f}z" fill="{"#e03c0c" if a else "#b9b4af"}"/><text x="{370+w+14:.0f}" y="{y+28}" font-size="26" font-weight="700">{q:,}<tspan dx="10" font-weight="400" fill="#5b5552">{"" if a else f"Sketchwalk is {r["sketchwalk_is_faster_by"]:.1f}x as fast"}</tspan></text>'
    return s
both = [('PAG', 'pag_1000_32_128', 'pag_1000_32_16'), ('SymphonyQG', 'sq8_r32_e1000', 'sq32_r32_e1000'), ('Intel SVS', 'svs_lean_64', 'svs_lv48_64'), ('PyNNDescent', 'pynn_sq4_p90', 'pynn_sq8_none'), ('Google GINGER', 'ging108', 'ging108'), ('FAISS, best setup', 'fa_ivf192', 'fa_ivf64'), ('FAISS, HNSW index', 'fa_hnsw', 'fa_hnsw')]
T = 'font-size="22" fill="#5b5552"'
h = '<meta charset="utf-8"><link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400;700&family=Sofia+Sans+Condensed:wght@800&display=swap"><body style="margin:0;background:#fff"><svg width="1200" height="1380" font-family="Instrument Sans,Helvetica,Arial,sans-serif" fill="#111"><text x="70" y="118" font-size="68" font-weight="800" font-family="Sofia Sans Condensed,Arial Narrow,Arial">Finding the top 10 on one CPU core</text><text x="70" y="172" font-size="28" fill="#5b5552">Searches a second when 95% of the true top 10 are found. Longer is better.</text>' + panel(['oai', 'oai_faiss'], 'OpenAI embeddings: 226,772 vectors of 1,536 numbers', 250, [(n, a) for n, a, b in both]) + panel(['sift', 'sift_faiss', 'sift_pynndescent'], 'SIFT1M: 1,000,000 vectors of 128 numbers', 762, [(n, b) for n, a, b in both]) + f'<text x="70" y="1262" {T}>One Intel Xeon core with AVX-512 and AMX, unseen questions sent in batches, engines taking turns, median of</text><text x="70" y="1294" {T}>5 rounds. The lead over SymphonyQG varies by chip: 1.2x to 3.3x on other AVX-512 chips, about level on</text><text x="70" y="1326" {T}>some ARM chips. On the OpenAI embeddings PAG is faster at 99.8%.</text></svg>'
open('/tmp/c.html', 'w').write(h); subprocess.run(['google-chrome', '--headless=new', '--no-sandbox', '--hide-scrollbars', '--virtual-time-budget=8000', '--window-size=1200,1380', f'--screenshot={sys.argv[1] if len(sys.argv) > 1 else "../chart.png"}', 'file:///tmp/c.html'], capture_output=True)

"""Persist paired size, cost, and break-even measurements for deduplicated native behaviors."""
from collections import Counter
import gzip
import json
import math
from pathlib import Path
from statistics import median

from fetch import OUT, sha

HERE = Path(__file__).resolve().parent


def main():
    cases = []
    observed = set()
    for font in sorted(json.loads((OUT / 'matrix.json').read_bytes()), key=lambda f: sha(f['path'].encode())):
        for i in font['instances']:
            if i['digest'] in observed:
                continue
            observed.add(i['digest'])
            batch = 4 * len(i['public'])
            diffs = [(t['original_ns'] - t['residual_ns']) / batch for t in i['timings']]
            savings = median(diffs)
            cases.append({'font':font['path'], 'native':i['digest'], 'ir':i['ir_sha256'],
                          'native_table_and_kernel_bytes':font['native_table_program_bytes']+(HERE/'kernel.js').stat().st_size,
                          'ir_bytes':i['ir_bytes'], 'glyphs':font['glyph_count'],
                          'pair_batch_size':batch, 'eight_pairs_ns':i['timings'],
                          'specialization_ns':i['specialization_ns'],
                          'break_even_applications':math.ceil(i['specialization_ns']/savings) if savings>0 else None})
    raw = gzip.compress(json.dumps(cases, separators=(',',':')).encode(),mtime=0)
    (HERE / 'costs.json.gz').write_bytes(raw)
    report = json.loads((OUT/'exports.json').read_bytes())
    report.update(fresh_world_submissions=json.loads((OUT/'submissions.json').read_bytes()),
                  cost_receipt_sha256=sha(raw), positive_median_savings=sum(c['break_even_applications'] is not None for c in cases),
                  smaller_serialized_residual=sum(c['ir_bytes'] < c['native_table_and_kernel_bytes'] for c in cases),
                  acquisition_failures=json.loads((OUT/'report.json').read_bytes())['failures'])
    (HERE/'observed.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    main()

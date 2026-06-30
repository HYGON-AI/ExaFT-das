#!/usr/bin/env python3
import argparse, json, re, zipfile
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

def parse_stage(path: Path):
    text = path.read_text(errors='replace')
    cfg = {}
    for line in text.splitlines():
        if '=' in line and not line.startswith('['):
            key, val = line.split('=', 1)
            if re.fullmatch(r'[A-Z0-9_]+', key.strip()):
                cfg[key.strip()] = val.strip()
    armed = re.search(r'generation=(\d+) armed .*?sampled_delay=([0-9.]+)s .*?current_failed=\[([^\]]*)\] physical_failed=\[([^\]]*)\]', text)
    kill = re.search(r'generation=(\d+) kill_monotonic=([0-9.]+) trigger_after_victims_exit=(\d+)', text)
    rec = re.search(r'generation=(\d+) recovery_latency=([0-9.]+)s', text)
    pass_line = re.search(r'FTCCL_HSDP_REAL_KILL_PASS events=(\d+) killed=\[([^\]]*)\] exit_codes=\{([^}]*)\}(?: logs=(\S+))?', text)
    fail_line = re.search(r'FTCCL_HSDP_REAL_KILL_FAIL.*', text)
    completed = re.findall(r'Megatron training completed iteration=(\d+) target=(\d+) runtime_target=(\d+)', text)
    if not completed and pass_line and pass_line.group(4):
        logdir = Path(pass_line.group(4))
        for rank_log in sorted(logdir.glob('rank*.log')):
            m = re.search(r'Megatron training completed iteration=(\d+) target=(\d+) runtime_target=(\d+)', rank_log.read_text(errors='replace'))
            if m:
                completed.append(m.groups())
                break
    result = dict(cfg)
    result.update({
        'stage_log': str(path),
        'status': 'PASS' if pass_line else ('FAIL' if fail_line else 'UNKNOWN'),
        'generation': int(rec.group(1)) if rec else (int(armed.group(1)) if armed else None),
        'sampled_delay_s': float(armed.group(2)) if armed else None,
        'current_failed': '[' + armed.group(3).strip() + ']' if armed else '',
        'physical_failed': '[' + armed.group(4).strip() + ']' if armed else '',
        'kill_monotonic': float(kill.group(2)) if kill else None,
        'trigger_after_victims_exit': int(kill.group(3)) if kill else None,
        'recovery_latency_s': float(rec.group(2)) if rec else None,
        'pass_events': int(pass_line.group(1)) if pass_line else None,
        'killed': '[' + pass_line.group(2).strip() + ']' if pass_line else '',
        'exit_codes': '{' + pass_line.group(3).strip() + '}' if pass_line else '',
        'completed_iteration': int(completed[-1][0]) if completed else None,
        'target_iteration': int(completed[-1][1]) if completed else None,
        'parsed_at': datetime.now().isoformat(timespec='seconds'),
    })
    return result

def col_name(n):
    s = ''
    while n:
        n, r = divmod(n - 1, 26)
        s = chr(65 + r) + s
    return s

def sheet_xml(rows):
    out = ['<?xml version="1.0" encoding="UTF-8" standalone="yes"?>', '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>']
    for r_idx, row in enumerate(rows, 1):
        out.append(f'<row r="{r_idx}">')
        for c_idx, value in enumerate(row, 1):
            cell = f'{col_name(c_idx)}{r_idx}'
            if value is None:
                out.append(f'<c r="{cell}"/>')
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                out.append(f'<c r="{cell}"><v>{value}</v></c>')
            else:
                out.append(f'<c r="{cell}" t="inlineStr"><is><t>{escape(str(value))}</t></is></c>')
        out.append('</row>')
    out.append('</sheetData></worksheet>')
    return ''.join(out)

def write_xlsx(path: Path, result):
    headers = [
        'status','job_id','nodes','world_size','tp','pp','cp','ep','hsdp_instances','train_iters',
        'failure_events','failure_replica','generation','current_failed','physical_failed','sampled_delay_s',
        'kill_monotonic','trigger_after_victims_exit','recovery_latency_s','killed','exit_codes',
        'completed_iteration','target_iteration','stage_log','parsed_at'
    ]
    row = [
        result.get('status'), result.get('JOB_ID'), result.get('NODELIST'), int(result.get('WORLD_SIZE', 0) or 0),
        int(result.get('TP', '0').split()[0] if result.get('TP') else 0),
        result.get('PP', ''), result.get('CP', ''), result.get('EP', ''),
        int(result.get('HSDP_INSTANCES', 0) or 0), int(result.get('TRAIN_ITERS', 0) or 0),
        int(result.get('FAILURE_EVENTS', 0) or 0), result.get('FAILURE_REPLICA'), result.get('generation'),
        result.get('current_failed'), result.get('physical_failed'), result.get('sampled_delay_s'),
        result.get('kill_monotonic'), result.get('trigger_after_victims_exit'), result.get('recovery_latency_s'),
        result.get('killed'), result.get('exit_codes'), result.get('completed_iteration'), result.get('target_iteration'),
        result.get('stage_log'), result.get('parsed_at')
    ]
    meta = [['Metric', 'Value'], ['Definition', 'recovery_latency_s is measured by launcher from kill_monotonic to recovery_ready marker after one replica real-kill'], ['Source log', result.get('stage_log')]]
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('[Content_Types].xml', '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/><Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/><Override PartName="/xl/worksheets/sheet2.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/></Types>''')
        z.writestr('_rels/.rels', '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>''')
        z.writestr('xl/workbook.xml', '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="Results" sheetId="1" r:id="rId1"/><sheet name="Notes" sheetId="2" r:id="rId2"/></sheets></workbook>''')
        z.writestr('xl/_rels/workbook.xml.rels', '''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/><Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet2.xml"/></Relationships>''')
        z.writestr('xl/worksheets/sheet1.xml', sheet_xml([headers, row]))
        z.writestr('xl/worksheets/sheet2.xml', sheet_xml(meta))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage-log', required=True)
    ap.add_argument('--output-xlsx', required=True)
    ap.add_argument('--output-json', required=True)
    args = ap.parse_args()
    result = parse_stage(Path(args.stage_log))
    Path(args.output_json).write_text(json.dumps(result, indent=2, ensure_ascii=False))
    write_xlsx(Path(args.output_xlsx), result)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f'WROTE_XLSX={args.output_xlsx}')

if __name__ == '__main__':
    main()

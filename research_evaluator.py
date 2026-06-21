
import json, re, sys
from pathlib import Path
from collections import defaultdict, Counter
from dataclasses import dataclass, field

sys.path.insert(0, '/home/claude')
from stage2.dataset_adapter import adapt
from stage2.pipeline        import run as stage2_run
from stage3.compiler        import compile_from_stage2

SQL_PATH = Path("/mnt/user-data/uploads/final_cleaned_dataset.jsonl")
IR_PATH  = Path("/mnt/user-data/uploads/S-FIR_GOLD_ICDCS_FINAL_2.jsonl")
OUT_PATH = Path("/mnt/user-data/outputs/research_accuracy_report.jsonl")


# ══════════════════════════════════════════════════════════════════════════════
# NORMALISATION
# ══════════════════════════════════════════════════════════════════════════════

# Master alias map: raw schema name → canonical name (union of all context_maps)
ALIAS_MAP = {
    # network fields
    "id_orig_h":          "SOURCE_IP",
    "id_resp_h":          "DESTINATION_IP",
    "uid":                "SESSION_ID",
    "fuid":               "FILE_ID",
    "ts":                 "TIMESTAMP",
    "name":               "ENTITY_NAME",
    "timedout":           "IS_TIMEDOUT",
    "tc":                 "TRUNCATED_FLAG",
    "host":               "HOST_NAME",
    "mime_type":          "MIME_TYPE",
    "status_msg":         "STATUS_MSG",
    "is_orig":            "IS_ORIG",
    # building fields
    "room_number":        "LOCATION_ID",
    "pir_motion_sensor":  "MOTION_ACTIVITY",
    "date_time_stamp":    "TIMESTAMP",
    "date_time":          "TIMESTAMP",
    # table names
    "iot23_http_log":     "HTTP_LOG",
    "iot23_weird_log":    "WEIRD_LOG",
    "iot23_files_log":    "FILES_LOG",
    "iot23_dns_log":      "DNS_LOG",
    "iot23_ntp_log":      "NTP_LOG",
    "iot23_conn_log":     "CONN_LOG",
    "building_pir_motion":"MOTION_LOG",
    "building_luminosity":"BUILDING_LUMINOSITY",
    "building_co2":       "BUILDING_CO2",
    "building_humidity":  "BUILDING_HUMIDITY",
    "building_temperature":"BUILDING_TEMPERATURE",
    "building_avg_temp":  "BUILDING_AVG_TEMP",
}

# Schema prefix patterns to strip
_PREFIX_RE  = re.compile(r'\biot23_|\biot\.|iot23\.', re.IGNORECASE)
_SPACE_RE   = re.compile(r'\s+')
_ALIAS_COMP = re.compile(
    r'\b(' + '|'.join(re.escape(k) for k in ALIAS_MAP) + r')\b',
    re.IGNORECASE
)

def normalise_sql(sql: str) -> str:
    """
    Normalise SQL for comparison:
    1. Lowercase
    2. Strip schema prefixes (iot., IoT23_)
    3. Map raw column/table names → canonical names
    4. Collapse whitespace
    5. Strip trailing semicolon
    """
    s = sql.lower().strip().rstrip(';').strip()
    s = _PREFIX_RE.sub('', s)
    s = _ALIAS_COMP.sub(lambda m: ALIAS_MAP[m.group(0).lower()].lower(), s)
    s = _SPACE_RE.sub(' ', s)
    return s


# ══════════════════════════════════════════════════════════════════════════════
# SQL STRUCTURAL PARSER
# ══════════════════════════════════════════════════════════════════════════════

def parse_sql_structure(sql: str) -> dict:
    """
    Extract structural components from a normalised SQL string.
    Returns dict with sets/values for each clause.
    """
    s = normalise_sql(sql)

    def between(s, start_kw, end_kws):
        """Extract text between start_kw and the first of end_kws."""
        pattern = rf'\b{re.escape(start_kw)}\b(.*?)(?:\b(?:' + \
                  '|'.join(re.escape(k) for k in end_kws) + r')\b|$)'
        m = re.search(pattern, s, re.IGNORECASE | re.DOTALL)
        return m.group(1).strip() if m else ''

    END_KWS = ['from','where','join','group by','having','order by','limit',';']

    # SELECT columns
    sel_raw  = between(s, 'select', ['from'])
    distinct = 'distinct' in sel_raw
    sel_raw  = sel_raw.replace('distinct','').strip()
    sel_cols = set(c.strip().split()[-1].split('.')[-1]
                   for c in sel_raw.split(',') if c.strip()) if sel_raw else set()

    # FROM / JOIN tables
    tables = set()
    for m in re.finditer(r'\b(?:from|join)\s+([\w.]+)', s):
        t = m.group(1).split('.')[-1]
        if t not in ('select','where','on','as'):
            tables.add(t)

    # WHERE conditions — extract column names
    where_raw  = between(s, 'where', ['group by','having','order by','limit'])
    where_cols = set(re.findall(r'\b([a-z_][a-z0-9_]*)\s*(?:=|!=|<|>|<=|>=|like|in\b|is\b)',
                                where_raw)) if where_raw else set()
    where_ops  = {}
    for m in re.finditer(r'\b([a-z_][a-z0-9_]*)\s*(=|!=|<>|<=|>=|<|>|like|in|is null|is not null)',
                         where_raw):
        where_ops[m.group(1)] = m.group(2).strip()

    # GROUP BY columns
    grp_raw  = between(s, 'group by', ['having','order by','limit'])
    grp_cols = set(c.strip().split('.')[-1]
                   for c in grp_raw.split(',') if c.strip()) if grp_raw else set()

    # HAVING
    hav_raw  = between(s, 'having', ['order by','limit'])
    has_having = bool(hav_raw.strip())
    hav_agg  = ''
    if has_having:
        m = re.search(r'\b(count|sum|avg|min|max)\s*\(', hav_raw)
        hav_agg = m.group(1).upper() if m else ''
    hav_op = ''
    if has_having:
        m = re.search(r'\b(?:count|sum|avg|min|max)\s*\([^)]*\)\s*(=|!=|<>|<=|>=|<|>)',hav_raw)
        hav_op = m.group(1) if m else ''

    # ORDER BY
    ord_raw = between(s, 'order by', ['limit'])
    has_order   = bool(ord_raw.strip())
    order_dir   = 'desc' if 'desc' in ord_raw else ('asc' if ord_raw.strip() else '')

    # LIMIT
    lim_m   = re.search(r'\blimit\s+(\d+)', s)
    limit   = int(lim_m.group(1)) if lim_m else None

    # Subquery detection
    has_subquery = s.count('select') > 1

    # Aggregates in SELECT
    aggs = set(m.upper() for m in re.findall(r'\b(count|sum|avg|min|max)\s*\(', sel_raw))

    return {
        'distinct':      distinct,
        'select_cols':   sel_cols,
        'tables':        tables,
        'where_cols':    where_cols,
        'where_ops':     where_ops,
        'group_by':      grp_cols,
        'has_having':    has_having,
        'having_agg':    hav_agg,
        'having_op':     hav_op,
        'has_order':     has_order,
        'order_dir':     order_dir,
        'limit':         limit,
        'has_subquery':  has_subquery,
        'select_aggs':   aggs,
    }


# ══════════════════════════════════════════════════════════════════════════════
# COMPLEXITY CLASSIFIER
# ══════════════════════════════════════════════════════════════════════════════

def classify_complexity(struct: dict) -> str:
    score = 0
    if struct['has_subquery']:  score += 3
    if struct['has_having']:    score += 2
    if struct['tables'] and len(struct['tables']) > 1: score += 2
    if struct['group_by']:      score += 1
    if struct['where_cols']:    score += 1
    if struct['has_order']:     score += 1
    if score <= 1: return 'SIMPLE'
    if score <= 3: return 'MEDIUM'
    return 'COMPLEX'


# ══════════════════════════════════════════════════════════════════════════════
# COMPONENT F1
# ══════════════════════════════════════════════════════════════════════════════

def set_f1(pred: set, gold: set) -> tuple[float,float,float]:
    if not gold and not pred: return 1.0, 1.0, 1.0
    if not gold: return 0.0, 1.0, 0.0
    if not pred: return 0.0, 0.0, 0.0
    tp = len(pred & gold)
    p  = tp / len(pred) if pred else 0.0
    r  = tp / len(gold)
    f1 = 2*p*r/(p+r) if (p+r) > 0 else 0.0
    return round(p,4), round(r,4), round(f1,4)

def compute_component_f1(pred: dict, gold: dict) -> dict:
    scores = {}

    # SELECT columns
    p,r,f = set_f1(pred['select_cols'], gold['select_cols'])
    scores['select'] = {'p':p,'r':r,'f1':f}

    # Tables
    p,r,f = set_f1(pred['tables'], gold['tables'])
    scores['tables'] = {'p':p,'r':r,'f1':f}

    # WHERE columns
    p,r,f = set_f1(pred['where_cols'], gold['where_cols'])
    scores['where'] = {'p':p,'r':r,'f1':f}

    # GROUP BY
    p,r,f = set_f1(pred['group_by'], gold['group_by'])
    scores['group_by'] = {'p':p,'r':r,'f1':f}

    # HAVING (binary)
    if gold['has_having'] == pred['has_having']:
        hav_score = 1.0
        if gold['has_having']:
            hav_score = 0.5
            if pred['having_agg'] == gold['having_agg']: hav_score += 0.25
            if pred['having_op']  == gold['having_op']:  hav_score += 0.25
    else:
        hav_score = 0.0
    scores['having'] = {'f1': round(hav_score,4)}

    # ORDER BY
    if not gold['has_order'] and not pred['has_order']:
        ord_score = 1.0
    elif gold['has_order'] != pred['has_order']:
        ord_score = 0.0
    else:
        ord_score = 1.0 if pred['order_dir'] == gold['order_dir'] else 0.5
    scores['order_by'] = {'f1': round(ord_score,4)}

    # DISTINCT
    scores['distinct'] = {'f1': 1.0 if pred['distinct'] == gold['distinct'] else 0.0}

    # Aggregate functions in SELECT
    p,r,f = set_f1(pred['select_aggs'], gold['select_aggs'])
    scores['aggregates'] = {'p':p,'r':r,'f1':f}

    return scores


# Weights for partial match score
COMPONENT_WEIGHTS = {
    'select':     0.20,
    'tables':     0.20,
    'where':      0.20,
    'group_by':   0.12,
    'having':     0.12,
    'order_by':   0.06,
    'distinct':   0.05,
    'aggregates': 0.05,
}

def partial_match_score(comp_f1: dict) -> float:
    return round(sum(
        COMPONENT_WEIGHTS[k] * comp_f1[k]['f1']
        for k in COMPONENT_WEIGHTS
    ), 4)


# ══════════════════════════════════════════════════════════════════════════════
# VALIDITY CHECK
# ══════════════════════════════════════════════════════════════════════════════

def is_valid_sql(sql: str) -> bool:
    """Lightweight syntactic validity check."""
    s = sql.strip().upper()
    if not s: return False
    if not s.startswith('SELECT'): return False
    if 'FROM' not in s: return False
    opens  = s.count('(')
    closes = s.count(')')
    return opens == closes


# ══════════════════════════════════════════════════════════════════════════════
# MAIN EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def evaluate():
    with open(SQL_PATH) as f:
        sql_records = [json.loads(l) for l in f]
    with open(IR_PATH) as f:
        ir_records  = [json.loads(l) for l in f]

    assert len(sql_records) == len(ir_records) == 599

    # Accumulators
    results         = []
    exact_matches   = 0
    valid_sql       = 0
    partial_scores  = []
    comp_f1_totals  = defaultdict(lambda: defaultdict(float))
    complexity_em   = Counter()
    complexity_tot  = Counter()
    subquery_em     = subquery_tot = 0
    join_em         = join_tot     = 0
    having_em       = having_tot   = 0

    for idx, (sql_rec, ir_rec) in enumerate(zip(sql_records, ir_records), 1):

        nl_query = sql_rec['input']
        gt_sql   = sql_rec['output']

        # ── Ground truth structure ────────────────────────────────────────
        gt_struct = parse_sql_structure(gt_sql)
        complexity = classify_complexity(gt_struct)
        complexity_tot[complexity] += 1

        # ── Predicted SQL — full pipeline ─────────────────────────────────
        adapted  = adapt(ir_rec)
        s2       = stage2_run(adapted.nl_query, adapted.canonical_ir)
        s3       = compile_from_stage2(s2, min_confidence=0.50)
        pred_sql = s3.sql if s3.success else ''

        # ── Validity ──────────────────────────────────────────────────────
        sql_valid = is_valid_sql(pred_sql)
        if sql_valid: valid_sql += 1

        # ── Normalise both sides ──────────────────────────────────────────
        gt_norm   = normalise_sql(gt_sql)
        pred_norm = normalise_sql(pred_sql)

        # ── Exact match ───────────────────────────────────────────────────
        exact = (gt_norm == pred_norm)
        if exact:
            exact_matches += 1
            complexity_em[complexity] += 1

        # ── Parse predicted structure ─────────────────────────────────────
        pred_struct = parse_sql_structure(pred_sql) if pred_sql else {
            'distinct':False,'select_cols':set(),'tables':set(),
            'where_cols':set(),'where_ops':{},'group_by':set(),
            'has_having':False,'having_agg':'','having_op':'',
            'has_order':False,'order_dir':'','limit':None,
            'has_subquery':False,'select_aggs':set()
        }

        # ── Component F1 ──────────────────────────────────────────────────
        comp_f1 = compute_component_f1(pred_struct, gt_struct)
        pm      = partial_match_score(comp_f1)
        partial_scores.append(pm)

        for comp, scores in comp_f1.items():
            for metric, val in scores.items():
                comp_f1_totals[comp][metric] += val

        # Complexity-specific tracking
        if gt_struct['has_subquery']:
            subquery_tot += 1
            if exact: subquery_em += 1
        if len(gt_struct['tables']) > 1:
            join_tot += 1
            if exact: join_em += 1
        if gt_struct['has_having']:
            having_tot += 1
            if exact: having_em += 1

        results.append({
            'record_id':    idx,
            'nl_query':     nl_query,
            'complexity':   complexity,
            'exact_match':  exact,
            'sql_valid':    sql_valid,
            'partial_score':pm,
            'component_f1': {k:{m:v for m,v in s.items()} for k,s in comp_f1.items()},
            'pred_sql':     pred_sql,
            'gt_sql':       gt_sql,
            'confidence':   s2.confidence,
            'repairs_made': len(s2.repair_log),
            'has_subquery': gt_struct['has_subquery'],
        })

    n = len(results)

    # ── Aggregate component F1 ────────────────────────────────────────────
    avg_comp_f1 = {}
    for comp, metrics in comp_f1_totals.items():
        avg_comp_f1[comp] = {m: round(v/n, 4) for m, v in metrics.items()}

    avg_partial = round(sum(partial_scores)/n, 4)

    summary = {
        'total_records':         n,
        'exact_match':           {'count': exact_matches,  'pct': round(100*exact_matches/n, 2)},
        'sql_validity_rate':     {'count': valid_sql,      'pct': round(100*valid_sql/n,     2)},
        'avg_partial_match':     avg_partial,
        'component_f1':          avg_comp_f1,
        'complexity_em': {
            c: {
                'em':    complexity_em[c],
                'total': complexity_tot[c],
                'pct':   round(100*complexity_em[c]/complexity_tot[c], 2) if complexity_tot[c] else 0
            }
            for c in ['SIMPLE','MEDIUM','COMPLEX']
        },
        'feature_em': {
            'subquery': {'em': subquery_em, 'total': subquery_tot,
                         'pct': round(100*subquery_em/subquery_tot,2) if subquery_tot else 0},
            'join':     {'em': join_em,     'total': join_tot,
                         'pct': round(100*join_em/join_tot,2)         if join_tot     else 0},
            'having':   {'em': having_em,   'total': having_tot,
                         'pct': round(100*having_em/having_tot,2)     if having_tot   else 0},
        },
        'avg_confidence':   round(sum(r['confidence']   for r in results)/n, 4),
        'avg_repairs':      round(sum(r['repairs_made'] for r in results)/n, 4),
    }

    # ── Write JSONL output ────────────────────────────────────────────────
    with open(OUT_PATH, 'w') as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
        f.write(json.dumps({'_summary': summary}) + '\n')

    # ── Print research report ─────────────────────────────────────────────
    W = 58
    print(f'\n{"═"*W}')
    print(f'  NL-to-SQL PIPELINE — RESEARCH ACCURACY REPORT')
    print(f'  Dataset: IoT23 + Building Sensors  |  N = {n}')
    print(f'{"═"*W}')

    print(f'\n  {"CORE METRICS":-<45}')
    print(f'  {"SQL Validity Rate":<35} {valid_sql:>4}/{n}  {100*valid_sql/n:>6.2f}%')
    print(f'  {"Exact Match (EM)":<35} {exact_matches:>4}/{n}  {100*exact_matches/n:>6.2f}%')
    print(f'  {"Avg Partial Match Score":<35} {"":>7}  {avg_partial:>6.4f}')

    print(f'\n  {"COMPONENT F1 SCORES":-<45}')
    print(f'  {"Component":<16} {"Precision":>10} {"Recall":>8} {"F1":>8}')
    print(f'  {"─"*44}')
    for comp in ['select','tables','where','group_by','having',
                 'order_by','aggregates','distinct']:
        s = avg_comp_f1.get(comp, {})
        p  = f"{s.get('p',  s.get('f1',0))*100:>8.2f}%" if 'p'  in s else '       —'
        r  = f"{s.get('r',  s.get('f1',0))*100:>8.2f}%" if 'r'  in s else '       —'
        f1 = f"{s.get('f1', 0)*100:>8.2f}%"
        print(f'  {comp:<16} {p:>10} {r:>8} {f1:>8}')

    print(f'\n  {"COMPLEXITY-STRATIFIED EXACT MATCH":-<45}')
    for c in ['SIMPLE','MEDIUM','COMPLEX']:
        d   = summary['complexity_em'][c]
        bar = '█' * int(d['pct']/5)
        print(f'  {c:<10} {d["em"]:>4}/{d["total"]:<6} {d["pct"]:>6.2f}%  {bar}')

    print(f'\n  {"FEATURE-SPECIFIC EXACT MATCH":-<45}')
    for feat, d in summary['feature_em'].items():
        bar = '█' * int(d['pct']/5) if d['total'] else ''
        print(f'  {feat:<12} {d["em"]:>4}/{d["total"]:<6} '
              f'{d["pct"]:>6.2f}%  {bar}')

    print(f'\n  {"STAGE 2 REPAIR STATS":-<45}')
    print(f'  {"Avg Stage 2 Confidence":<35} {summary["avg_confidence"]:>8.4f}')
    print(f'  {"Avg Repairs per Record":<35} {summary["avg_repairs"]:>8.4f}')

    print(f'\n  {"MISMATCHES — Sample (first 8 non-exact)":-<45}')
    shown = 0
    for r in results:
        if not r['exact_match'] and shown < 8:
            print(f'\n  [{r["record_id"]:>3}] {r["complexity"]}  '
                  f'pm={r["partial_score"]:.2f}  '
                  f'subq={r["has_subquery"]}')
            print(f'   NL:   {r["nl_query"][:60]}...')
            print(f'   PRED: {r["pred_sql"][:90]}')
            print(f'   GT:   {r["gt_sql"][:90]}')
            shown += 1

    print(f'\n  Full results → {OUT_PATH}')
    print(f'{"═"*W}\n')

    return summary


if __name__ == '__main__':
    evaluate()

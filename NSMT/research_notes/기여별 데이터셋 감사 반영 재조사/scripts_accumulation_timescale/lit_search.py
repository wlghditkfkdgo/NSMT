"""Paginated academic-API scoping search (OpenAlex, arXiv, Crossref, DBLP, Semantic Scholar once, OATD, DART-Europe).
Generic user agent, no personal data. Writes a log table and a JSON of retrieved records to the output dir.
Run: python3 -I lit_search.py <outdir>"""
import sys, os, json, time, re, urllib.request, urllib.parse, html, datetime

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
UA = {'User-Agent': 'Mozilla/5.0 (scoping-review client)'}
LOG = []; RECS = []
SCREEN = re.compile(r'EWMA|moving average|time constant|timescale|time scale|span|sequence length|look-?back|input length|'
                    r'history length|context length|memoryless|shuffl|permut|heterogene|ablation|window length|lag', re.I)


def get(url, tries=4, wait=6):
    last = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read().decode('utf-8', 'replace'), 200
        except urllib.error.HTTPError as e:
            last = e.code
            if e.code in (429, 503, 502):
                time.sleep(wait * (2 ** k)); continue
            return None, e.code
        except Exception as e:
            last = str(e)[:60]; time.sleep(wait)
    return None, last


def inv(ab):
    if not ab:
        return ''
    pos = []
    for w, ps in ab.items():
        for p in ps:
            pos.append((p, w))
    return ' '.join(w for p, w in sorted(pos))


def log(db, q, total, retrieved, pages, status, note=''):
    LOG.append(dict(date=str(datetime.date.today()), db=db, query=q, total=total, retrieved=retrieved, pages=pages,
                    status=status, note=note))


OA_BLOCKED = [os.environ.get('OA_BLOCKED') == '1']


def openalex(q, pages=2, flt=None):
    if OA_BLOCKED[0]:
        log('OpenAlex' + (' [' + flt + ']' if flt else ''), q, None, 0, 0, 'skipped', 'OpenAlex returned HTTP 429 (probe or earlier query, 2026-12-16)'); return
    cursor = '*'; n = 0; total = None; st = 200; p = 0
    for p in range(1, pages + 1):
        params = {'search': q, 'per-page': 200, 'cursor': cursor,
                  'select': 'id,doi,title,publication_year,type,primary_location,abstract_inverted_index'}
        if flt:
            params['filter'] = flt
        txt, st = get('https://api.openalex.org/works?' + urllib.parse.urlencode(params), tries=2, wait=20)
        if txt is None:
            if st == 429:
                OA_BLOCKED[0] = True
            p -= 1; break
        js = json.loads(txt); total = js['meta']['count']
        for w in js['results']:
            src = ((w.get('primary_location') or {}).get('source') or {}).get('display_name')
            RECS.append(dict(db='OpenAlex' + ('/' + flt if flt else ''), q=q, title=w.get('title'), year=w.get('publication_year'),
                             type=w.get('type'), venue=src, id=w.get('doi') or w.get('id'),
                             abstract=inv(w.get('abstract_inverted_index'))[:1500]))
            n += 1
        cursor = js['meta'].get('next_cursor')
        if not cursor:
            break
        time.sleep(1.5)
    log('OpenAlex' + (' [' + flt + ']' if flt else ''), q, total, n, p, st)


def arxiv(q):
    url = 'https://export.arxiv.org/api/query?' + urllib.parse.urlencode({'search_query': q, 'max_results': 200, 'start': 0})
    txt, st = get(url)
    if txt is None:
        log('arXiv API', q, None, 0, 0, st); return
    total = re.search(r'<opensearch:totalResults[^>]*>(\d+)<', txt)
    entries = re.findall(r'<entry>(.*?)</entry>', txt, re.S)
    for e in entries:
        t = re.search(r'<title>(.*?)</title>', e, re.S); a = re.search(r'<summary>(.*?)</summary>', e, re.S)
        i = re.search(r'<id>(.*?)</id>', e); y = re.search(r'<published>(\d{4})', e)
        RECS.append(dict(db='arXiv', q=q, title=' '.join(t.group(1).split()) if t else '', year=y.group(1) if y else None,
                         type='preprint', venue='arXiv', id=i.group(1) if i else '', abstract=' '.join(a.group(1).split())[:1500] if a else ''))
    log('arXiv API', q, int(total.group(1)) if total else None, len(entries), 1, st)
    time.sleep(3.5)


def crossref(q):
    url = 'https://api.crossref.org/works?' + urllib.parse.urlencode({'query.bibliographic': q, 'rows': 200,
                                                                      'select': 'DOI,title,issued,type,container-title,abstract'})
    txt, st = get(url)
    if txt is None:
        log('Crossref', q, None, 0, 0, st); return
    js = json.loads(txt)['message']
    for w in js['items']:
        RECS.append(dict(db='Crossref', q=q, title=(w.get('title') or [''])[0], year=((w.get('issued') or {}).get('date-parts') or [[None]])[0][0],
                         type=w.get('type'), venue=(w.get('container-title') or [''])[0], id='https://doi.org/' + w['DOI'],
                         abstract=re.sub('<[^>]+>', ' ', w.get('abstract') or '')[:1500]))
    log('Crossref', q, js.get('total-results'), len(js['items']), 1, st)
    time.sleep(1.5)


def dblp(q):
    url = 'https://dblp.org/search/publ/api?' + urllib.parse.urlencode({'q': q, 'format': 'json', 'h': 200})
    txt, st = get(url)
    if txt is None:
        log('DBLP', q, None, 0, 0, st); return
    js = json.loads(txt)['result']['hits']
    for h in js.get('hit', []):
        i = h['info']
        RECS.append(dict(db='DBLP', q=q, title=i.get('title'), year=i.get('year'), type=i.get('type'), venue=i.get('venue'),
                         id=i.get('ee') or i.get('url'), abstract=''))
    log('DBLP', q, int(js.get('@total', 0)), len(js.get('hit', [])), 1, st)
    time.sleep(1.5)


def s2(q):
    url = 'https://api.semanticscholar.org/graph/v1/paper/search?' + urllib.parse.urlencode(
        {'query': q, 'limit': 100, 'fields': 'title,year,venue,externalIds,abstract,publicationTypes'})
    txt, st = get(url, tries=3, wait=10)
    if txt is None:
        log('Semantic Scholar', q, None, 0, 0, st, 'one attempt series with backoff 10/20/40 s'); return
    js = json.loads(txt)
    for w in js.get('data', []):
        RECS.append(dict(db='S2', q=q, title=w.get('title'), year=w.get('year'), type=str(w.get('publicationTypes')),
                         venue=w.get('venue'), id=str(w.get('externalIds')), abstract=(w.get('abstract') or '')[:1500]))
    log('Semantic Scholar', q, js.get('total'), len(js.get('data', [])), 1, st)


def html_count(db, url, q, pat):
    try:
        _html_count(db, url, q, pat)
    except Exception as e:
        log(db, q, None, 0, 0, 'error', str(e)[:60])


def _html_count(db, url, q, pat):
    txt, st = get(url, tries=2)
    if txt is None:
        log(db, q, None, 0, 0, st, 'HTML search page'); return
    m = re.search(pat, txt, re.I | re.S)
    titles = re.findall(r'<a[^>]+class="[^"]*(?:etdTitle|title)[^"]*"[^>]*>(.*?)</a>', txt, re.S)[:50]
    for t in titles:
        RECS.append(dict(db=db, q=q, title=html.unescape(re.sub('<[^>]+>', '', t)).strip(), year=None, type='thesis', venue=db, id='', abstract=''))
    log(db, q, m.group(1) if m else 'count not parsed', len(titles), 1, st, 'HTML; titles parsed from first page only')
    with open(os.path.join(OUT, re.sub(r'\W+', '_', db + q)[:80] + '.html'), 'w') as f:
        f.write(txt[:400000])


def safe(fn, db, q, *a, **k):
    try:
        fn(q, *a, **k)
    except Exception as e:
        log(db, q, None, 0, 0, 'error', type(e).__name__ + ': ' + str(e)[:60])
    json.dump(RECS, open(os.path.join(OUT, 'records.json'), 'w'))
    json.dump(LOG, open(os.path.join(OUT, 'log.json'), 'w'), indent=1)


CORE_OA = ['electric motor temperature estimation machine learning',
           'permanent magnet synchronous motor temperature estimation exponentially weighted moving average',
           'rainfall runoff LSTM input sequence length',
           'cyclic alternating pattern sleep automatic detection',
           'spiking neural network heterogeneous membrane time constants',
           'multiple time scales recurrent model time series ablation single time constant']
for q in CORE_OA:
    safe(openalex, 'OpenAlex', q, pages=2)
for q in ['motor temperature estimation', 'rainfall runoff long short-term memory', 'cyclic alternating pattern',
          'spiking neural network time constant', 'seizure detection EEG temporal context', 'thermal modeling electric machine machine learning']:
    safe(openalex, 'OpenAlex [type:dissertation]', q, pages=2, flt='type:dissertation')
for q in ['all:"motor temperature" AND all:estimation', 'abs:spiking AND abs:heterogeneous AND abs:"time constants"',
          'abs:CAMELS AND abs:LSTM', 'abs:"cyclic alternating pattern"', 'abs:"N-CMAPSS"',
          'abs:"multi-timescale" AND abs:"time series"', 'abs:"exponential moving average" AND abs:features AND abs:temperature']:
    safe(arxiv, 'arXiv API', q)
for q in ['permanent magnet temperature estimation exponentially weighted moving average',
          'electric motor thermal model machine learning moving average features',
          'cyclic alternating pattern sequence detection deep learning',
          'LSTM rainfall runoff input sequence length memory CAMELS',
          'spiking neural network heterogeneous time constants time series']:
    safe(crossref, 'Crossref', q)
for q in ['motor temperature estimation', 'heterogeneous time constants spiking', 'cyclic alternating pattern', 'rainfall runoff LSTM']:
    safe(dblp, 'DBLP', q)
safe(s2, 'Semantic Scholar', 'motor temperature estimation exponentially weighted moving average spans')
try:
    html_count('OATD', 'https://oatd.org/oatd/search?' + urllib.parse.urlencode({'q': 'motor temperature estimation machine learning', 'form': 'basic'}),
           'motor temperature estimation machine learning', r'([\d,]+)\s+records? found|of\s+([\d,]+)')
except Exception as e:
    log('OATD', 'motor temperature estimation machine learning', None, 0, 0, 'error', str(e)[:60])
html_count('OATD', 'https://oatd.org/oatd/search?' + urllib.parse.urlencode({'q': 'spiking neural network time constants', 'form': 'basic'}),
           'spiking neural network time constants', r'([\d,]+)\s+records? found|of\s+([\d,]+)')
html_count('DART-Europe', 'https://www.dart-europe.org/basic-results.php?' + urllib.parse.urlencode({'kw[]': 'motor temperature estimation'}),
           'motor temperature estimation', r'([\d,]+)\s+(?:results|records)')

json.dump(RECS, open(os.path.join(OUT, 'records.json'), 'w'))
json.dump(LOG, open(os.path.join(OUT, 'log.json'), 'w'), indent=1)
print('| date | database | query | total hits | retrieved | pages | status | note |')
for l in LOG:
    print('| %s | %s | %s | %s | %s | %s | %s | %s |' % (l['date'], l['db'], l['query'], l['total'], l['retrieved'], l['pages'], l['status'], l['note']))
# dedup + screen
seen = {};
for r in RECS:
    key = re.sub(r'\W+', '', (r['title'] or '').lower())[:120]
    if key and key not in seen:
        seen[key] = r
print('retrieved total', len(RECS), 'unique titles', len(seen))
DOM = re.compile(r'motor|machine|PMSM|stator|rotor|hydrolog|runoff|streamflow|CAMELS|catchment|cyclic alternating|CAP |sleep|spiking|SNN|'
                 r'seizure|glucose|battery|state of charge|N-CMAPSS|load forecast|cardiotocograph|snow', re.I)
hits = [r for r in seen.values() if DOM.search((r['title'] or '') + ' ' + (r['abstract'] or '')) and SCREEN.search((r['title'] or '') + ' ' + (r['abstract'] or ''))]
print('screened (domain AND method keyword in title/abstract):', len(hits))
json.dump(hits, open(os.path.join(OUT, 'screened.json'), 'w'), indent=1)

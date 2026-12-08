"""Label rules: garment type (the Fitcast app's type keys) and fabric level.

Since 2026-11-13 the labels follow the app's warmth table (Web/src/closet/warmth.js,
docs/superpowers/specs/2026-11-13-garment-warmth-table.md):
  type   = shape, i.e. how much of the body it covers (app type key, e.g. long_sleeve_dress)
  fabric = thin / regular / thick / heavy  <- the main target of the project
           (renamed 2026-11-14: light -> thin, padded -> heavy; heavy = filling, or fur / shearling over the whole garment)
  clo    = table lookup of (type, fabric); warmth_name = the app's Light/Medium/Warm/Very warm

Sleeve length decides some types (shirts, dresses). When the text does not say,
`type` is None but `zone` is still known, and the row is still used for the fabric task.
"""
import re
from pathlib import Path

FABRICS = ['thin', 'regular', 'thick', 'heavy']


def parse_table(js_text):
    """Read GARMENT_TYPES out of the app's warmth.js: {key: (zone, [clo per fabric])}."""
    table = {}
    for m in re.finditer(r'key: "(\w+)", zone: "(\w+)".*?clo: \[([^\]]+)\]', js_text):
        vals = [None if v.strip() == 'null' else float(v) for v in m.group(3).split(',')]
        table[m.group(1)] = (m.group(2), vals)
    return table


_JS = Path(__file__).resolve().parents[2] / 'Web' / 'src' / 'closet' / 'warmth.js'
TABLE = parse_table(_JS.read_text(encoding='utf-8')) if _JS.exists() else None   # notebook 02 embeds it instead


def clo_of(t, fabric):
    if t not in TABLE: return None
    vals = TABLE[t][1]; i = FABRICS.index(fabric)
    while i > 0 and vals[i] is None: i -= 1
    return vals[i]


def nearest_fabric(t, fabric):
    if t not in TABLE: return fabric
    vals = TABLE[t][1]; i = FABRICS.index(fabric)
    while i > 0 and vals[i] is None: i -= 1
    return FABRICS[i]


def warmth_name(clo):
    if clo is None: return None
    return 'light' if clo < 0.15 else 'medium' if clo < 0.3 else 'warm' if clo < 0.5 else 'very warm'


# ---------------- shared word lists ----------------
SLEEVELESS = r'无袖|吊带|背心|sleeveless|strappy|shoulder straps|spaghetti|camisole|strapless|halterneck'
SHORT_SLEEVE = r'短袖|半袖|中袖|五分袖|short sleeves?|short-sleeved|cap sleeves'
LONG_SLEEVE = r'长袖|七分袖|九分袖|long sleeves?|long-sleeved|3/4-length sleeves'
LONG_LENGTH = r'长款|过膝|中长款|long coat|knee-length|calf-length|ankle-length|parka|trench'

# ---------------- fabric level: one word list PER GARMENT FAMILY (standard v3, 2026-12-06) ----------------
# The four levels mean "thin or thick FOR THIS TYPE" (the clo table is type x level), so the words differ by family:
# a normal wool sweater is regular for a sweater; wool trousers are thick for trousers; a trench is a regular coat.
# Written from Linzhi's 300 hand labels and her recheck of 50 (DL4M/label/standard_draft.md).
# Earlier rules (one list for every garment, until 2026-12-06) are in git history.
# Not used anywhere: season words (夏季, 秋冬, 冬季; Linzhi did not ask for them, removed 2026-12-06), "lined" / 保暖 (sales words), and 加厚 for knitwear and sweatshirts.

KNIT = {'sweater', 'cardigan', 'knit_vest'}
OUTER = {'blazer', 'short_jacket', 'long_coat', 'outer_vest'}
BOTTOM = {'trousers', 'shorts', 'skirt', 'leggings'}

WHOLE_FUR_ZH = r'(?:皮草|水貂|貂皮|羊剪绒|皮毛一体|仿皮草|人造皮草|环保皮草|羊羔毛|泰迪|人造毛)(?!领|边|袖|拼接|装饰|帽)'
WHOLE_FUR_EN = r'(?:\bin |\bof )(?:faux |imitation )?(?:fur|shearling)\b(?! (?:collar|trim|hood|cuffs?|detail))|\bteddy\b|\bpile\b(?!-lined)|\bborg\b|sherpa'
DOWN_ZH = r'羽绒|鸭绒|鹅绒|棉服|棉衣|棉袄|面包服|棉马甲|羽绒马甲|夹棉|棉裤|羽绒裤'
DOWN_EN = r'down[- ]filled|filled with down|down and feather|down padding|down jacket|\bfeathers?\b|puffer|wadded|(?<!lightly )(?<!lightweight, )(?<!lightweight )\bpadded\b(?! shoulders)|\bquilted\b(?! sections?| details?| panels?)'
LIGHT_PAD = r'lightly padded|lightweight,? padded|thinly padded|薄棉|轻薄棉|薄款夹棉'

WORDS = {   # family -> lang -> level -> regex; checked heavy, then thick, then thin; nothing found = regular
    'knit': {
        'zh': {'thick': r'粗针|粗棒针|马海毛|羊驼|阿尔巴卡|毛绒绒|毛毛|兔毛|貂绒',
               'thin': r'镂空|透视|薄款|超薄|冰丝|薄(?!荷)'},
        'en': {'thick': r'chunky|mohair|alpaca|fluffy|bouclé|boucle|\bthick\b|teddy|\bpile\b|\bfleece\b',
               'thin': r'\bairy\b|\bsheer\b|semi-transparent|\bmesh\b|\bthin\b|pointelle'},
    },
    'sweatshirt': {   # brushed inside / 加绒 is the normal sweatshirt
        'zh': {'thick': r'抓绒|摇粒绒|毛呢|呢子|羊羔|泰迪',
               'thin': r'超薄|网眼|冰丝'},
        'en': {'thick': r'\bfleece\b(?! lining)|teddy|\bpile\b|\bborg\b|sherpa|\bwool',
               'thin': r'\bmesh\b|\bsheer\b|\bthin\b'},
    },
    'outer': {
        'zh': {'heavy': DOWN_ZH + '|' + WHOLE_FUR_ZH,
               'thick': LIGHT_PAD + r'|毛呢|呢子|双面呢|双面绒|羊毛|羊绒|羊驼|马海毛|粗花呢|抓绒|摇粒绒|加绒|麂皮|灯芯绒|绒面',
               'thin': r'防晒|超薄|皮肤衣|冰丝|雪纺|网纱|镂空'},
        'en': {'heavy': DOWN_EN + '|' + WHOLE_FUR_EN,
               'thick': LIGHT_PAD + r'|\bwool|cashmere|felted|fleece|suede|corduroy|thermal|tweed|bouclé|fur-lined|faux fur lining|lined with (?:faux )?fur|pile-lined',
               'thin': r'\bthin\b|\bsheer\b|\bmesh\b|chiffon|lightweight(?!,? padded)'},
    },
    'bottom': {
        'zh': {'heavy': r'棉裤|羽绒裤',
               'thick': r'毛呢|呢子|妮子|羊毛|羊绒|加绒|加厚|抓绒|摇粒绒|灯芯绒|卫裤|绒面',
               'thin': r'亚麻|棉麻|雪纺|冰丝|网纱|超薄|镂空'},
        'en': {'heavy': r'down[- ]filled|\bpadded\b',
               'thick': r'\bwool|cashmere|fleece|brushed inside|sweatshirt fabric|sweatpants|corduroy|thermal|felted',
               'thin': r'chiffon|\bsheer\b|\bmesh\b|\bthin\b|lightweight|\bairy\b|\blinen\b(?! blend)'},
    },
    'top': {   # tops, shirts and dresses: thin means see-through or airy
        'zh': {'thick': r'法兰绒|灯芯绒|加绒|毛呢|呢子|抓绒|摇粒绒|加厚|粗针',
               'thin': r'雪纺|真丝|蕾丝|网纱|亚麻|棉麻|冰丝|天丝|镂空|透视|薄(?!荷)'},
        'en': {'thick': r'flannel|corduroy|fleece|brushed inside|chunky|felted|\bthick\b',
               'thin': r'chiffon|\bsilk\b|\blace\b|\bmesh\b|\bsheer\b|\blinen\b|\bairy\b|\bthin\b|lightweight|georgette|tulle|voile'},
    },
}

# Fur collar / trim: no warmth by itself, but shops put it on winter outerwear (Linzhi, 2026-11-14).
# So outerwear with a fur trim and no other fabric word counts as thick; other words still decide when present.
FUR_TRIM = r'(?:毛领|皮草领|狐狸毛领|貉子毛|貂毛领|毛毛领|人造毛领|羊羔毛领|毛边|毛帽)|(?:fur|faux fur|imitation fur)[- ](?:collar|trim|trimmed)|fur-trimmed|trim in faux fur'


def family(t):
    if t in KNIT: return 'knit'
    if t == 'sweatshirt': return 'sweatshirt'
    if t in OUTER: return 'outer'
    if t in BOTTOM: return 'bottom'
    return 'top'   # tops, shirts, dresses, and rows whose type is unknown


def fabric_of(t, text, lang):
    """(fabric, words that decided it). The garment family picks the word list; heavy beats thick beats thin."""
    fam = family(t)
    words = WORDS[fam]['zh' if lang == 'zh' else 'en']
    f, why = 'regular', []
    light = re.search(LIGHT_PAD, text, flags=re.I)
    if fam == 'outer' and light and not re.search(r'羽绒|鸭绒|鹅绒|\bdown\b|feather|puffer', text, flags=re.I):
        return nearest_fabric(t, 'thick'), [light.group(0)]   # lightly padded (even if also "quilted") = thick, not down-jacket warm
    for level in ('heavy', 'thick', 'thin'):
        if level in words:
            hit = [m.group(0) for m in re.finditer(words[level], text, flags=re.I)]
            if hit: f, why = level, hit; break
    if fam == 'outer' and t == 'blazer' and f == 'thick' and lang == 'en' and not re.search(LIGHT_PAD + r'|fleece|corduroy', text, flags=re.I):
        f, why = 'regular', why + ['wool blazer counts as regular']   # a wool-blend blazer is ordinary suiting
    if f == 'regular' and fam == 'outer' and re.search(FUR_TRIM, text, flags=re.I):
        f = 'thick'; why.append('fur trim on outerwear')
    return (nearest_fabric(t, f) if t else f), why


def sleeve(text):
    if re.search(SLEEVELESS, text, flags=re.I): return 'sleeveless'
    if re.search(SHORT_SLEEVE, text, flags=re.I): return 'short'
    if re.search(LONG_SLEEVE, text, flags=re.I): return 'long'
    return None


def by_sleeve(kind, text):
    """Shirts, tops and one-pieces whose type depends on sleeve length. Returns (type or None, zone)."""
    s = sleeve(text)
    if kind == 'dress':
        return {'sleeveless': 'sleeveless_dress', 'short': 'short_sleeve_dress', 'long': 'long_sleeve_dress'}.get(s), 'dress'
    if kind == 'shirt':
        return {'sleeveless': 'sleeveless_top', 'short': 'short_sleeve_shirt'}.get(s, 'long_sleeve_top'), 'top'
    if kind == 'top':
        return {'sleeveless': 'sleeveless_top', 'short': 't_shirt'}.get(s, 'long_sleeve_top'), 'top'
    if kind == 'tee':
        return {'sleeveless': 'sleeveless_top', 'long': 'long_sleeve_top'}.get(s, 't_shirt'), 'top'
    raise ValueError(kind)


# ---------------- POG (Chinese titles) ----------------
# Specific garment nouns; the LAST one in the title wins (Chinese is head-final: 呢子裤 is trousers).
POG_SPECIFIC = [
    ('puffer', r'羽绒服|羽绒衣|棉服|棉衣|棉袄|面包服|派克'),
    ('coat', r'大衣|风衣(?!服)|毛呢外套|呢子外套'),
    ('blazer', r'西装(?!裤|领|马甲)|西服(?!领)'),
    ('jacket', r'夹克|皮衣|棒球服|冲锋衣|牛仔外套|工装外套|飞行员'),
    ('sweatshirt', r'卫衣(?!裤)'),
    ('cardigan', r'开衫|针织外套|毛衣外套'),
    ('sweater', r'毛衣(?!链|裙|外套|背心|马甲)|针织衫|线衣|羊毛衫|羊绒衫'),
    ('knit_vest', r'毛衣背心|毛衣马甲|针织背心|针织马甲'),
    ('outer_vest', r'羽绒马甲|棉马甲|西装马甲|马甲'),
    ('cami', r'吊带(?!裙|裤)|背心(?!裙)'),
    ('shirt', r'衬衫(?!裙)|衬衣'),
    ('tee', r'[Tt]恤|体恤'),
    ('top', r'打底衫|打底衣'),
    ('jumpsuit', r'连体裤'),
    ('dress', r'连衣裙|衬衫裙|吊带裙|毛衣裙|针织裙|背心裙'),
    ('skirt', r'半身裙|短裙|长裙|百褶裙|[aA]字裙|包臀裙|纱裙|伞裙|鱼尾裙'),
    ('leggings', r'打底裤|紧身裤|瑜伽裤'),
    ('trousers', r'牛仔裤|九分裤|七分裤|阔腿裤|休闲裤|西裤|西装裤|长裤|直筒裤|哈伦裤|运动裤|卫裤|铅笔裤|小脚裤|喇叭裤|呢子裤|毛呢裤|老爹裤|工装裤|背带裤|棉裤'),
    ('shorts', r'短裤|热裤'),
]
POG_GENERIC = [('jacket', r'外套'), ('trousers', r'裤')]
POG_DROP = r'童装|儿童|宝宝|婴儿|男童|女童|亲子|内衣|内裤|文胸|睡衣|睡裙|家居服|泳衣|泳装|套装|两件套|三件套|袜|项链|毛衣链|配饰|饰品|挂件|胸针|包包|挎包|手拿包|单肩包|双肩包|钱包|皮带|连裤袜|丝袜'


def _kind_to_type(kind, text):
    """Turn a rough kind into (app type or None, zone)."""
    if kind in ('shirt', 'top', 'tee', 'dress'): return by_sleeve(kind, text)
    if kind == 'jumpsuit': return by_sleeve('dress', text)
    if kind == 'cami': return 'sleeveless_top', 'top'
    if kind == 'puffer':
        return ('long_coat' if re.search(LONG_LENGTH, text, flags=re.I) else 'short_jacket'), 'outerwear'
    if kind == 'coat': return 'long_coat', 'outerwear'
    if kind == 'jacket': return 'short_jacket', 'outerwear'
    zone = {'blazer': 'outerwear', 'outer_vest': 'outerwear', 'sweatshirt': 'top', 'sweater': 'top', 'cardigan': 'top',
            'knit_vest': 'top', 'skirt': 'bottom', 'leggings': 'bottom', 'trousers': 'bottom', 'shorts': 'bottom'}[kind]
    return kind, zone


def pog_label(title):
    """(type or None, zone or None, reason)."""
    if re.search(POG_DROP, title): return None, None, 'drop word'
    best, end = None, -1
    for k, r in POG_SPECIFIC:
        for m in re.finditer(r, title):
            if m.end() > end: best, end = k, m.end()
    if best is None:
        for k, r in POG_GENERIC:
            if re.search(r, title): best = k; break
    if best is None: return None, None, 'no garment word'
    if best == 'skirt' and '连衣裙' in title: best = 'dress'   # dresses are often described with skirt words
    t, zone = _kind_to_type(best, title)
    return t, zone, '' if t else 'sleeve length not stated'


# ---------------- H&M (product type + English description) ----------------
HM_KIND = {
    'T-shirt': 'tee', 'Polo shirt': 'short_sleeve_shirt', 'Top': 'top', 'Bodysuit': 'top', 'Vest top': 'sleeveless_top',
    'Blouse': 'shirt', 'Shirt': 'shirt', 'Sweater': 'sweater', 'Cardigan': 'cardigan', 'Hoodie': 'sweatshirt',
    'Jacket': 'jacket', 'Coat': 'coat', 'Blazer': 'blazer', 'Outdoor Waistcoat': 'outer_vest', 'Tailored Waistcoat': 'outer_vest',
    'Trousers': 'trousers', 'Outdoor trousers': 'trousers', 'Dungarees': 'trousers', 'Leggings/Tights': 'leggings',
    'Shorts': 'shorts', 'Skirt': 'skirt', 'Dress': 'dress', 'Jumpsuit/Playsuit': 'jumpsuit',
    # not used: Garment Set, Costumes
}


def hm_label(product_type, desc):
    kind = HM_KIND.get(product_type)
    if kind is None: return None, None, f'type {product_type} not used'
    text = str(desc)
    if kind == 'sweater' and re.search(r'sweatshirt fabric', text, flags=re.I): kind = 'sweatshirt'
    if kind in ('short_sleeve_shirt', 'sleeveless_top'): return kind, 'top', ''
    if kind == 'coat' and not re.search(LONG_LENGTH, text, flags=re.I) and re.search(r'\bshort\b', text, flags=re.I):
        kind = 'jacket'   # H&M files some short jackets under Coat
    t, zone = _kind_to_type(kind, text)
    return t, zone, '' if t else 'sleeve length not stated'

from PIL import ImageDraw
import re
from collections import defaultdict
import pytesseract
from pytesseract import Output
import spacy

nlp = spacy.load("en_core_web_sm")
from PIL import Image

def load_records(split):
    files = sorted((DATA/'annotations'/split).glob('*.json'))
    expected = SUMMARY['document_counts'][split]
    assert len(files) == expected, (split, len(files), expected)
    return [json.loads(p.read_text(encoding='utf-8')) for p in files]

def image_for(split, record):
    return DATA/'images'/split/(record['image_id']+'.png')

def ocr_words(image):
    df = pytesseract.image_to_data(image, config='--psm 11', output_type=Output.DATAFRAME)
    df = df.dropna(subset=['text']).copy()
    words = []
    for r in df.itertuples():
        t = str(r.text).strip()
        if not t or r.width <= 0 or r.height <= 0:
            continue
        words.append({'text':t, 'bbox':[int(r.left),int(r.top),int(r.left+r.width),int(r.top+r.height)],
                      'line':(int(r.block_num),int(r.par_num),int(r.line_num)),
                      'confidence':float(r.conf)})
    return words

def lines_from_words(words):
    groups = defaultdict(list)
    for w in words: groups[w['line']].append(w)
    lines=[]
    for key, group in groups.items():
        group=sorted(group,key=lambda w:w['bbox'][0])
        text=' '.join(w['text'] for w in group)
        box=[min(w['bbox'][0] for w in group),min(w['bbox'][1] for w in group),
             max(w['bbox'][2] for w in group),max(w['bbox'][3] for w in group)]
        lines.append({'text':text,'words':group,'bbox':box})
    return sorted(lines,key=lambda l:(l['bbox'][1],l['bbox'][0]))

PATTERNS = {
    'EMAIL': re.compile(r'\b[A-Z0-9._%+\-]+@[A-Z0-9.\-]+\.[A-Z]{2,}\b',re.I),
    'PHONE': re.compile(r'\b(?:\+?1[ .-]?)?\(?\d{3}\)?[ .-]?\d{3}[ .-]?\d{4}\b'),
    'DOB': re.compile(r'\b(?:0?[1-9]|1[0-2])[/\-](?:0?[1-9]|[12]\d|3[01])[/\-](?:19|20)\d{2}\b'),
    'ID_NUMBER': re.compile(r'\bSYN[ -]?ID[ -]?\d{5,8}\b',re.I),
    'ACCOUNT_NUMBER': re.compile(r'\bSYN[ -]?ACCT[ -]?\d{6,12}\b',re.I),
}

LABEL_RULES = {
    'PERSON': re.compile(r'full\s*name',re.I),
    'EMAIL': re.compile(r'email',re.I),
    'PHONE': re.compile(r'telephone|phone',re.I),
    'ADDRESS': re.compile(r'mailing\s*address|address',re.I),
    'DOB': re.compile(r'date\s*of\s*birth|\bdob\b',re.I),
    'ID_NUMBER': re.compile(r'customer\s*id|identification',re.I),
    'ACCOUNT_NUMBER': re.compile(r'account\s*reference|account\s*number',re.I),
}

def union_boxes(boxes):
    return [min(b[0] for b in boxes),min(b[1] for b in boxes),max(b[2] for b in boxes),max(b[3] for b in boxes)]

def span_to_box(line,start,end):
    # Reconstruct character spans for OCR words separated by one space
    spans=[];pos=0
    for w in line['words']:
        spans.append((pos,pos+len(w['text']),w['bbox']))
        pos+=len(w['text'])+1
    matches=[box for a,b,box in spans if a<end and b>start]
    return union_boxes(matches) if matches else None

def detect_pii(words, use_labels=True, use_ner=True):
    lines=lines_from_words(words)
    candidates=[]
    for line in lines:
        txt=line['text']
        for cat,pattern in PATTERNS.items():
            for m in pattern.finditer(txt):
                box=span_to_box(line,m.start(),m.end())
                if box:candidates.append({'category':cat,'bbox':box,'source':'regex','text':m.group()})
        if use_ner:
            doc=nlp(txt)
            for ent in doc.ents:
                if ent.label_=='PERSON':
                    box=span_to_box(line,ent.start_char,ent.end_char)
                    if box:candidates.append({'category':'PERSON','bbox':box,'source':'ner','text':ent.text})
    if use_labels:
        for i,line in enumerate(lines):
            for cat,pattern in LABEL_RULES.items():
                if not pattern.search(line['text']):continue
                # For our generated layout, the field value is on the next line.
                # Restrict to nearby lines with similar left alignment; don't skip other labels.
                for nxt in lines[i+1:i+4]:
                    gap=nxt['bbox'][1]-line['bbox'][3]
                    if gap < -2: continue
                    if gap > 40:break
                    if abs(nxt['bbox'][0]-line['bbox'][0])>65:continue
                    if any(p.search(nxt['text']) for p in LABEL_RULES.values()):break
                    candidates.append({'category':cat,'bbox':nxt['bbox'],
                                       'source':'label','text':nxt['text']})
                    break
    # Suppress near-duplicate detections of the same category
    order={'regex':0,'label':1,'ner':2}
    candidates.sort(key=lambda p:order[p['source']])
    kept=[]
    for p in candidates:
        if not any(q['category']==p['category'] and iou(q['bbox'],p['bbox'])>=0.5 for q in kept):
            kept.append(p)
    return kept

def iou(a,b):
    x1=max(a[0],b[0]);y1=max(a[1],b[1]);x2=min(a[2],b[2]);y2=min(a[3],b[3])
    inter=max(0,x2-x1)*max(0,y2-y1)
    area_a=max(0,a[2]-a[0])*max(0,a[3]-a[1])
    area_b=max(0,b[2]-b[0])*max(0,b[3]-b[1])
    return inter/(area_a+area_b-inter) if area_a+area_b-inter else 0


def detect_pii_ocr_ner(image):
    if image is None:
        return None, []

    image = image.convert("RGB")
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)

    words = ocr_words(image)

    predictions = detect_pii(
        words,
        use_labels=True,
        use_ner=True
    )

    results = []

    for prediction in predictions:
        x1, y1, x2, y2 = map(int, prediction["bbox"])

        category = prediction["category"]
        source = prediction["source"]

        draw.rectangle(
            [x1, y1, x2, y2],
            outline="blue",
            width=3
        )

        draw.text(
            (x1, max(0, y1 - 17)),
            f"{category} ({source})",
            fill="blue",
            stroke_width=1,
            stroke_fill="white"
        )

        results.append({
            "category": category,
            "source": source,
            "text": prediction["text"],
            "box": [x1, y1, x2, y2]
        })

    return annotated, results

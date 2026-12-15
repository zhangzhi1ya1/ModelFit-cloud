"""Local enterprise dataset import. Generate data only, never evaluate user code."""
import csv
import io
import json
import re
from pathlib import Path
from zipfile import ZipFile, BadZipFile

from llmdrift.datasets.schema import Category, GoldenItem
from llmdrift.metrics.deterministic import score_deterministic

FIELDS = ['用户问题','参考答案','场景','必要关键词']
ALIASES = dict(zip(['prompt','reference_answer','category','keywords'], FIELDS))
EXAMPLE = ['Kitty印花短袖多少钱什么面料？','Kitty印花短袖99元，100%棉，宽松版。','商品咨询','']
SCENES = [c.value for c in Category if not c.value.isascii() and c.value!='独立验证']
LIMIT = 500


def template(ext):
    if ext=='jsonl':
        return (json.dumps(dict(zip(FIELDS,EXAMPLE)),ensure_ascii=False)+'\n').encode()
    if ext=='csv':
        stream=io.StringIO()
        csv.writer(stream).writerows([FIELDS,EXAMPLE])
        return stream.getvalue().encode('utf-8-sig')
    from openpyxl import Workbook
    stream=io.BytesIO()
    workbook=Workbook()
    sheet=workbook.active
    from openpyxl.styles import Font, PatternFill, Alignment
    sheet.title='文本客服评测集'
    sheet.freeze_panes='A2'
    sheet.append(FIELDS)
    sheet.append(EXAMPLE)
    for column in 'ABCD':
        sheet.column_dimensions[column].width=34
    guide=workbook.create_sheet('填写说明')
    guide.append(['字段','填写要求','示例'])
    for key,desc,example in zip(FIELDS,[
        '必填，最多 2000 字。每行一个文字咨询问题。',
        '必填，最多 4000 字。请写出期望客服回复。',
        '选填，空白默认企业自定义。可选值见下方。',
        '选填，仅填写必须原样出现的客观字符串，用 | 分隔；语义要求留空。'],EXAMPLE):
        guide.append([key,desc,example])
    guide.append(['支持的场景','、'.join(SCENES)])
    guide.append(['上传前','请替换首张表的示例行，删除个人信息及公式，正式评测须填写30题。'])
    for sh in (sheet,guide):
        for cell in sh[1]:
            cell.font=Font(color='FFFFFF',bold=True)
            cell.fill=PatternFill('solid',fgColor='154661')
        sh.row_dimensions[1].height=25
        for row in sh:
            for cell in row:
                cell.alignment=Alignment(wrap_text=True,vertical='center')
    for col,size in zip('ABC',[20,72,32]):
        guide.column_dimensions[col].width=size
    guide.row_dimensions[7].height=55
    workbook.save(stream)
    return stream.getvalue()


def _normalize(keys):
    names=[str(k or '').strip() for k in keys]
    names=[ALIASES.get(n,n) for n in names]
    if len(set(names))!=len(names) or not all(n in FIELDS for n in names):
        raise ValueError('存在重复、空白或未知字段，请按模板填写。')
    if not set(FIELDS[:2])<=set(names):
        raise ValueError('必须包含用户问题和参考答案。')
    return names


def _object(pairs):
    if len(dict(pairs))!=len(pairs):
        raise ValueError('JSON 字段重复。')
    return dict(pairs)


def _rows(ext, data):
    if ext=='jsonl':
        for num,line in enumerate(data.decode('utf-8-sig').splitlines(),1):
            if not line.strip():
                continue
            try:
                obj=json.loads(line,object_pairs_hook=_object)
                if not isinstance(obj,dict):
                    raise ValueError()
                names=_normalize(obj)
            except (ValueError,RecursionError):
                raise ValueError(f'第 {num} 行需要合法 JSON 对象及模板字段，请检查问题与答案。') from None
            yield num,dict(zip(names,obj.values()))
        return
    book=None
    if ext=='xlsx':
        from openpyxl import load_workbook
        with ZipFile(io.BytesIO(data)) as z:
            if sum(i.file_size for i in z.infolist())>20_000_000:
                raise ValueError('Excel 解压后过大，请拆分。')
        book=load_workbook(io.BytesIO(data),read_only=True,keep_links=False)
        sheet=book.worksheets[0]
        if (sheet.max_row or 0)>LIMIT+1 or (sheet.max_column or 0)>len(FIELDS):
            book.close()
            raise ValueError('首张工作表超出模板范围，请删除多余行列。')
        rows=sheet.iter_rows(values_only=True)
    elif ext=='csv':
        rows=csv.reader(io.StringIO(data.decode('utf-8-sig')),strict=True)
    else:
        raise ValueError('仅支持 .xlsx、.csv 和 .jsonl。')
    try:
        names=_normalize(next(rows,[]))
        for num,values in enumerate(rows,2):
            if not any(v is not None and str(v).strip() for v in values):
                continue
            if len(values)!=len(names):
                raise ValueError(f'第 {num} 行字段数量与表头不一致。')
            yield num,dict(zip(names,values))
    finally:
        if book:
            book.close()


def suggest(answer):
    numbers=re.findall(r'(?<!\d)\d+(?:\.\d+)?%?',answer)
    if numbers:
        return '|'.join(dict.fromkeys(numbers[:6]))
    parts=[p.strip() for p in re.split(r'[，,。；;！!？?\n|]',answer) if p.strip()]
    return max(parts,key=len,default=answer)[:12]


def parse_upload(filename,data):
    if len(data)>5_000_000:
        raise ValueError('文件超过 5 MB，请拆分。')
    out=[]
    try:
        for num,record in _rows(Path(filename).suffix.lower()[1:],data):
            if len(out)>=LIMIT:
                raise ValueError('每批最多 500 题，请拆分。')
            if any(not isinstance(v,(str,int,float,type(None))) or isinstance(v,bool) for v in record.values()):
                raise ValueError(f'第 {num} 行仅支持文本或数字。')
            row={k:str(record[k]).strip() if record.get(k) is not None else '' for k in FIELDS}
            if any(v.startswith('=') for v in row.values()):
                raise ValueError(f'第 {num} 行不能使用公式，请粘贴纯文本。')
            if not row['用户问题'] or not row['参考答案']:
                raise ValueError(f'第 {num} 行缺少用户问题或参考答案。')
            row['场景']=row['场景'] or '企业自定义'
            out.append(row)
    except (UnicodeError,csv.Error,BadZipFile,KeyError):
        raise ValueError('文件无法读取，请使用 UTF-8 文本或有效的 Excel 模板。') from None
    if not out:
        raise ValueError('文件中没有评测题。')
    return out


def build_items(rows, knowledge=None):
    items=[]
    seen=set()
    for n,row in enumerate(rows,1):
        prompt,answer,scene,words=[str(row.get(k) or '').strip() for k in FIELDS]
        context=knowledge or ""
        if not prompt or not answer or len(prompt)>2000 or len(answer)>4000:
            raise ValueError(f'第 {n} 题请检查问题、答案及业务知识长度。')
        if prompt in seen:
            raise ValueError(f"第 {n} 题重复。")
        seen.add(prompt)
        if scene not in SCENES:
            raise ValueError(f'第 {n} 题请选择支持的场景，或使用企业自定义。')
        tokens=list(dict.fromkeys(w.strip() for w in words.split('|') if w.strip()))
        if len(tokens)>10 or any(len(w)>64 for w in tokens):
            raise ValueError(f'第 {n} 题需 1–10 个必要关键词，每个不超过 64 字。')
        def literal(word):
            value=re.escape(word)
            if word[0].isdigit():
                value=r'(?<![\d.])'+value
            if word[-1].isdigit():
                value+=r'(?!\d|\.\d)'
            return value
        pattern=r'(?s)\A'+''.join('(?=.*'+literal(w)+')' for w in tokens)
        item=GoldenItem(id=f'custom-{n:03}',category=scene,
                        prompt=prompt if len(prompt)>=5 else '用户提问：'+prompt,
                        reference_answer=answer,context=context or None,
                        checks=[dict(type='regex',pattern=pattern,flags='i')] if tokens else [],
                        source='企业上传 · 本地辅助配置')
        if not all(m.value==1 for m in score_deterministic(item,answer)):
            raise ValueError(f'第 {n} 题的关键词与参考答案不符，请修改。')
        items.append(item)
    return items


def preference_candidates(prefs):
    """Offline suggestions, never silently treated as confirmed rules."""
    rules=[]
    for keys, rule in [
        (('简洁','简明'), '回答直接回应问题，不重复相同信息。'),
        (('热情','同理心','礼貌'), '客户表达不满时，回应其情绪且不指责客户。'),
        (('营销','推销'), '不主动推荐与当前问题无关的商品或服务。'),
        (('澄清','主动'), '缺少回答所需信息时，询问必要信息而非猜测。'),
        (('专业','承诺'), '不保证知识库未授权的业务结果。')]:
        if any(k in prefs for k in keys): rules.append(rule)
    return rules or ['按企业偏好明确填写可观察的通过条件（请修改本行）。']

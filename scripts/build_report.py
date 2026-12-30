#!/usr/bin/env python3
"""Build the seven-page report, repository link, and runnable Ollama instructions."""
import argparse
from copy import deepcopy
from pathlib import Path
import os
import shutil
import subprocess
import tempfile
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt
from docx.oxml import OxmlElement
from docx.oxml import parse_xml
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from lxml import etree

ROOT=Path(__file__).resolve().parents[1]
URL='https://github.com/muhammettan28/llm_lecture'

OLLAMA_COMMANDS = [
    'git clone https://github.com/muhammettan28/llm_lecture.git',
    'cd llm_lecture',
    'bash scripts/setup_python.sh --replay-only',
    'source .venv/bin/activate',
    'curl -fsSL https://ollama.com/install.sh | OLLAMA_VERSION=0.35.0 sh',
    'ollama pull gemma3:4b',
    'python scripts/check_ollama.py',
    'ollama create cbrt-gemma3-baseline -f Modelfile',
    'ollama run cbrt-gemma3-baseline "[TARGET] Inflation expectations increased."',
    'python run.py ollama-evaluate --limit 5',
    'python run.py ollama-evaluate',
    'python run.py replay --quiet',
]

def replace_text(paragraph, text):
    """Keep paragraph formatting and any existing native footnote references."""
    runs = [r for r in paragraph.runs if r.text]
    if not runs: raise ValueError('Expected a paragraph with text')
    runs[0].text = text
    for run in runs[1:]: run.text = ''

def add_reference(doc, paragraph):
    """Add primary-source links to the existing native footnotes part."""
    part = next(p for p in doc.part.package.parts if p.content_type.endswith('footnotes+xml'))
    notes = parse_xml(part.blob)
    number = max(int(x.get(qn('w:id'))) for x in notes.findall(qn('w:footnote'))) + 1
    note = OxmlElement('w:footnote'); note.set(qn('w:id'),str(number))
    p = OxmlElement('w:p'); properties = OxmlElement('w:pPr')
    style = OxmlElement('w:pStyle'); style.set(qn('w:val'),'FootnoteText')
    properties.append(style); p.append(properties)
    r = OxmlElement('w:r'); r.append(OxmlElement('w:footnoteRef')); p.append(r)
    def text(value):
        r = OxmlElement('w:r'); t = OxmlElement('w:t')
        t.set(qn('xml:space'),'preserve'); t.text=value; r.append(t); p.append(r)
    text(' Ollama, ')
    for index,(title,url) in enumerate([
        ('Linux installation','https://docs.ollama.com/linux'),
        ('Modelfile reference','https://docs.ollama.com/modelfile')]):
        if index: text(' and ')
        link=OxmlElement('w:hyperlink');link.set(qn('r:id'),part.relate_to(url,RT.HYPERLINK,is_external=True))
        r=OxmlElement('w:r');t=OxmlElement('w:t');t.text=title;r.append(t);link.append(r);p.append(link)
    text('; project README.md and scripts/check_ollama.py (accessed 30 December 2026).')
    note.append(p);notes.append(note)
    part._blob=etree.tostring(notes,xml_declaration=True,encoding='UTF-8',standalone=True)
    run=paragraph.add_run();run.font.superscript=True
    ref=OxmlElement('w:footnoteReference');ref.set(qn('w:id'),str(number));run._r.append(ref)
    # Keep IDs and XML order aligned with body order for Word/LibreOffice.
    references=doc.element.xpath('.//w:footnoteReference')
    lookup={int(x.get(qn('w:id'))):x for x in notes.findall(qn('w:footnote'))}
    for item in list(notes):
        if int(item.get(qn('w:id'))) > 0: notes.remove(item)
    for index,reference in enumerate(references,1):
        item=lookup[int(reference.get(qn('w:id')))]
        item.set(qn('w:id'),str(index));reference.set(qn('w:id'),str(index));notes.append(item)
    part._blob=etree.tostring(notes,xml_declaration=True,encoding='UTF-8',standalone=True)

def add_ollama_instructions(doc):
    """Keep the six content pages by shortening prose on the training page."""
    def find(start): return next(p for p in doc.paragraphs if p.text.startswith(start))
    replace_text(find('The target sentence, label definitions'),
        'The instruction and label definitions were fixed. Only the context around the [TARGET] sentence changed; the model classified the target alone.')
    replace_text(find('The Retrieve condition used only texts'),
        'Retrieve used BGE embeddings to select sentences only from earlier meetings. Qwen3-8B generated continuations without seeing the task or correct label.')
    context_table=next(t for t in doc.tables if t.cell(0,0).text=='Condition')
    gap=context_table._tbl.getnext()
    if gap is not None and gap.tag==qn('w:p') and not gap.xpath('.//w:t[text()] | .//w:br | .//w:sectPr | .//w:drawing'):
        gap.getparent().remove(gap)
    replace_text(find('Gemma 3 4B was fine-tuned using QLoRA.'),
        'Gemma used separate QLoRA adapters per condition with 4-bit base weights. The 4B experiments ran on a 16 GB GPU.')
    table = next(t for t in doc.tables if t.cell(0,0).text=='Training setting')
    settings=doc.add_paragraph()
    pattern=find('Gemma used separate QLoRA adapters')
    if pattern._p.pPr is not None: settings._p.insert(0,deepcopy(pattern._p.pPr))
    settings.add_run('Training: 5 epochs; batch size 8; learning rate 0.0002; LoRA r = 16, alpha = 32, dropout = 0.05. Save the epoch with the highest validation macro-F1.')
    trailing=table._tbl.getnext()
    table._tbl.addprevious(settings._p);table._tbl.getparent().remove(table._tbl)
    if trailing is not None and trailing.tag==qn('w:p') and not trailing.xpath('.//w:t[text()] | .//w:br | .//w:sectPr | .//w:drawing'):
        trailing.getparent().remove(trailing)
    anchor=find('A separate adapter was trained for each context condition.')
    redundant=anchor
    def insert(text,style=None):
        nonlocal anchor
        para=doc.add_paragraph(text,style=style)
        anchor._p.addnext(para._p);anchor=para
        return para
    heading=insert('Run and test with Ollama','Heading 2')
    heading.paragraph_format.space_before=Pt(8)
    intro=insert('Linux prerequisites: git, curl, and Python 3.12 with venv. Start from a clean clone. After installing Ollama, use its service; if no server is running, leave ollama serve open in a second terminal.')
    intro.paragraph_format.space_after=Pt(5)
    add_reference(doc,intro)
    code=insert('\n'.join(OLLAMA_COMMANDS))
    code.paragraph_format.space_before=Pt(0);code.paragraph_format.space_after=Pt(5)
    code.paragraph_format.line_spacing=1.0
    for run in code.runs:
        run.font.name='Liberation Mono';run.font.size=Pt(9.5)
        fonts=run._r.get_or_add_rPr().rFonts
        for name in ['ascii','hAnsi','eastAsia','cs']:fonts.set(qn('w:'+name),'Liberation Mono')
    insert('Ollama runs a separate zero-shot control. Fine-tuned scores use PEFT. The 5/200-sentence tests save accuracy, F1 and confusion matrices in outputs/ollama/. Replay checks saved scores.')
    redundant._p.getparent().remove(redundant._p)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pdf',action='store_true',help='Also export PDF with LibreOffice.')
    a=p.parse_args()
    doc=Document(ROOT/'reports/report_template.docx')
    anchor=next(p for p in doc.paragraphs if p.text=='STUDENT NO: 250109003')
    para=doc.add_paragraph();para.alignment=WD_ALIGN_PARAGRAPH.CENTER
    para.paragraph_format.space_before=Pt(12);para.paragraph_format.space_after=Pt(0)
    run=para.add_run('Repository: ');run.font.size=Pt(10.5)
    link=OxmlElement('w:hyperlink');link.set(qn('r:id'),para.part.relate_to(URL,RT.HYPERLINK,is_external=True))
    r=OxmlElement('w:r');rpr=OxmlElement('w:rPr')
    font=OxmlElement('w:rFonts');font.set(qn('w:ascii'),'Times New Roman');font.set(qn('w:hAnsi'),'Times New Roman');rpr.append(font)
    size=OxmlElement('w:sz');size.set(qn('w:val'),'21');rpr.append(size)
    color=OxmlElement('w:color');color.set(qn('w:val'),'0563C1');rpr.append(color)
    u=OxmlElement('w:u');u.set(qn('w:val'),'single');rpr.append(u);r.append(rpr)
    text=OxmlElement('w:t');text.text=URL;r.append(text);link.append(r);para._p.append(link)
    anchor._p.addnext(para._p)
    old='The 4B model mislabeled 14 neutral sentences as hawkish, compared with 11 for 12B. Higher 12B accuracy and macro-F1 came with lower macro precision; it was not better on every measure.'
    new='Run python run.py replay to reproduce these metrics from the saved predictions. README.md documents a clean installation, fresh QLoRA training, random seeds, and a separate Ollama baseline. Ollama baseline scores are not the QLoRA results above.'
    target=next(p for p in doc.paragraphs if p.text==old)
    next(r for r in target.runs if r.text).text=new
    add_ollama_instructions(doc)
    doc.core_properties.identifier=URL
    dest=ROOT/'reports/final_report.docx';doc.save(dest)
    print(dest)
    if a.pdf:
        binary=os.environ.get('REPORT_SOFFICE') or shutil.which('soffice')
        if not binary:raise SystemExit('Install LibreOffice, or export the DOCX as PDF in Word. See reports/README.md.')
        with tempfile.TemporaryDirectory(prefix='llm-report-lo-') as profile:
            subprocess.run([binary,'--headless',f'-env:UserInstallation={Path(profile).as_uri()}',
                            '--convert-to','pdf','--outdir',str(dest.parent),str(dest)],check=True)
        if not dest.with_suffix('.pdf').is_file():raise SystemExit('LibreOffice did not create the PDF.')
        print(dest.with_suffix('.pdf'))

if __name__=='__main__':main()

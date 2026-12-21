"""Post-process the pandoc DOCX of the supplement: booktabs-style rules on every table (top and bottom rule,
a rule under the header row), bold header text, and document properties. Usage: python -I postprocess_supplement.py FILE.docx"""
import re, sys, zipfile, shutil, datetime

BORDERS = ('<w:tblBorders><w:top w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
           '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
           '<w:insideH w:val="nil" w:sz="8" w:space="0" w:color="000000"/>'
           '<w:insideV w:val="nil" w:sz="8" w:space="0" w:color="000000"/>'
           '<w:left w:val="nil" w:sz="8" w:space="0" w:color="000000"/>'
           '<w:right w:val="nil" w:sz="8" w:space="0" w:color="000000"/></w:tblBorders>')
HDR_TC = '<w:tcPr><w:tcBorders><w:bottom w:val="single" w:sz="6" w:color="000000"/></w:tcBorders></w:tcPr>'

def fix_table(t):
    t = re.sub(r'\s*/>', '/>', t)
    t = t.replace('</w:tblPr>', BORDERS + '</w:tblPr>', 1)
    def hdr(m):
        row = m.group(0).replace('<w:tcPr/>', HDR_TC)
        row = re.sub(r'<w:r><w:rPr>(?!<w:b/>)', '<w:r><w:rPr><w:b/>', row)
        return re.sub(r'<w:r>(?!<w:rPr>)', '<w:r><w:rPr><w:b/></w:rPr>', row)
    return re.sub(r'<w:tr><w:trPr><w:tblHeader w:val="true"/></w:trPr>.*?</w:tr>', hdr, t, count=1, flags=re.S)

def main(path):
    tmp = path + ".tmp"
    now = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for it in zin.infolist():
            b = zin.read(it.filename)
            if it.filename == "word/document.xml":
                s = b.decode()
                s = re.sub(r'<w:tbl>.*?</w:tbl>', lambda m: fix_table(m.group(0)), s, flags=re.S)
                b = s.encode()
            elif it.filename == "docProps/core.xml":
                s = b.decode()
                s = re.sub(r'<dc:title>.*?</dc:title>|<dc:title\s*/>', '<dc:title>Supplementary Material</dc:title>', s)
                s = re.sub(r'<dc:creator>.*?</dc:creator>|<dc:creator\s*/>', '<dc:creator>Aldi Cahya Muhammad</dc:creator>', s)
                s = re.sub(r'(<dcterms:(?:created|modified)[^>]*>)[^<]*', lambda m: m.group(1) + now, s)
                b = s.encode()
            zout.writestr(it, b)
    shutil.move(tmp, path)

if __name__ == "__main__":
    main(sys.argv[1])

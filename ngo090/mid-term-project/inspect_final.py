from docx import Document
p='docs/FRAUDINTEL_Technical_Report.docx'; d=Document(p)
with open('final_extract.txt','w',encoding='utf8') as f:
 for i,x in enumerate(d.paragraphs[185:]): f.write(f'{i+185}: {x.text} [{x.style.name}]\n')

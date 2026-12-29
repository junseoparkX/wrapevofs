"""Preserve the workflow and mark stages consistently."""
from pathlib import Path
import base64, io
import matplotlib as mpl
mpl.use('Agg')
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Circle
mpl.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
import pymupdf as pdf
from PIL import Image

root=Path(__file__).parent
base=root/'workflow'
out=root/'plates'
out.mkdir(exist_ok=True)
doc=pdf.open(base/'original.pdf')
page=doc[0]
k=page.rect.width/1000
font=root/'fonts'/'Inter-Medium.ttf'
rgb=lambda s:tuple(n/255 for n in bytes.fromhex(s[1:]))
svg=(base/'original.svg').read_text(encoding='utf8')
overlay=['<g id="stage-numbers">']
width,height=page.rect.width,page.rect.height
layer=Figure(figsize=(width/72,height/72))
# Circle the original numbers, without moving any pre-existing label or path.
stages=sorted((int(t[4]),(t[0]+t[2])/2,(t[1]+t[3])/2) for t in page.get_text('words') if t[4].isdigit() and t[1]>30)
assert [v[0] for v in stages]==list(range(1,9))
for i,x,y in stages:
    col='#8299A7'
    layer.add_artist(Circle((x/72,(height-y)/72),10.5*k/72,transform=layer.dpi_scale_trans,fill=False,ec=col,lw=1.5*k))
    overlay.append(f'<circle cx="{x/k:.3f}" cy="{y/k:.3f}" r="10.5" stroke="{col}" stroke-width="1.5" fill="none"/>')
overlay.append('</g>')
modified=svg.replace('</svg>','\n'.join(overlay)+'\n</svg>')
for file in [root/'Figure_1.svg',out/'fig1.svg']:file.write_text(modified,encoding='utf8')
buf=io.BytesIO()
layer.savefig(buf,format='pdf',transparent=True,metadata={'CreationDate':None})
with pdf.open(stream=buf.getvalue(),filetype='pdf') as guide:
    page.show_pdf_page(page.rect,guide,0)
doc.save(out/'fig1.pdf',garbage=4,deflate=True)
with pdf.open(out/'fig1.pdf') as final:
    pix=final[0].get_pixmap(dpi=600)
    im=Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
    im.save(out/'fig1.tiff',compression='tiff_lzw',dpi=(600,600))

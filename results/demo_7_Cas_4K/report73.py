import io,zipfile,csv,json,hashlib
from pathlib import Path
import numpy as np
from PIL import Image,ImageFont,ImageDraw
P=Path(__file__).resolve().parent
def main():
 z=zipfile.ZipFile(P/'result73.zip')
 doc=json.loads(z.read('scores.json'))
 o=P/'blind73_report';o.mkdir(exist_ok=True)
 win=doc['winner'];keys=list(dict.fromkeys(['0',win,'12000']))
 labels=['面部','手部','身体连接处','衣物褶皱']
 sub=['','面部','手部','颈部','衣物褶皱','腿间','腋下','手臂与躯干']
 def title(k):return '第三次最佳' if k=='0' else '第四次 · '+k+(' 步（优选）' if k==win else ' 步')
 def mean(k):return np.array(doc['averages'][k]).mean(0)
 with (o/'ranking.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(['排名','模型','MAE‰','P90‰','C5%','C10%']+[s+' MAE‰' for s in labels])
  for i,k in enumerate(['0']+doc['ranking']):w.writerow([i or '基线',title(k),*mean(k),*[a[0] for a in doc['averages'][k]]])
 with (o/'persons.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(['扫描','模型','区域','有效像素','MAE‰','P90‰','C5%','C10%'])
  for n,person in doc['people'].items():
   for k,rows in person.items():
    for label,vals in zip(labels,rows):w.writerow([n,title(k),label,*vals])
    for j in ('3','5','6','7'):
     if j in doc['subs'][n][k]:w.writerow([n,title(k),sub[int(j)],*doc['subs'][n][k][j]])
 body="""<!doctype html><html lang=zh><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>CasDiffMVS 4K 验证</title>
 <style>body{max-width:1160px;margin:auto;padding:30px;font:16px/1.65 system-ui;color:#162d40}h1,h2{line-height:1.3}img{width:100%}table{width:100%;border-collapse:collapse}td,th{padding:7px;text-align:right;border-bottom:1px solid #ccdbe0}tr:nth-child(even){background:#f1f6f8}summary{cursor:pointer;padding:12px;background:#e2f3ee}a{color:#11695e}code{overflow-wrap:anywhere}</style>
 <h1>CasDiffMVS · 第四次 A 组 4K 验证</h1><p>五位验证人物各 36 个参考视角，每个参考视角固定 4 个源视角。所有模型的 10,980 张深度图先计算哈希并冻结评估区域深度，再读取原始 THuman Mesh 生成的真值。评分包含相机标定误差。</p>"""
 body+='<h2>按等权 MAE 选出第 '+win+' 步</h2><p>同一人物同一区域合并全部可见像素，再对五人和四类区域等权平均。MAE 和 P90 越小越好，单位为身高千分之一。C5、C10 是误差不超过身高 5‰、10‰ 的可见表面比例，越高越好。未按置信度删点。区域由自动关键点和几何规则确定，可能混入邻近组织。此验证集此前用于短训对比，不能替代独立测试。</p>'
 body+='<table><tr><th>区域</th><th>模型</th><th>MAE ‰</th><th>P90 ‰</th><th>C5 %</th><th>C10 %</th></tr>'
 for j,label in enumerate(['综合']+labels):
  for k in keys:
   vals=mean(k) if j==0 else doc['averages'][k][j-1]
   body+='<tr><td>'+label+'</td><td>'+title(k)+'</td>'+''.join(f'<td>{v:.3f}</td>' for v in vals)+'</tr>'
 body+='</table><p><a href="ranking.csv">下载全部排名</a>　<a href="persons.csv">下载逐人分区结果</a></p><h2>局部放大对比</h2><p>各部位固定选择真值有效像素最密集的视角和窗口，同一行共用误差色标。灰色为未计分区域。点击图片查看原始大小。</p>'
 font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',19)
 pal=np.array([[24,64,136],[26,177,181],[255,214,87],[207,53,47],[99,11,32]])
 def color(e):
  return np.stack([np.interp(e,[0,2,5,10,20],v) for v in pal.T],-1).astype('u1')
 for n,regions in doc['examples'].items():
  body+=f'<details><summary>人物 {n}</summary>'
  for k in sorted(regions,key=int):
   _,i,x,y,w=regions[k];f=np.load(io.BytesIO(z.read(f'{n}_{k}.npz')))
   m=f['mask'];gt=f['gt']
   with Image.open(P/'validation'/n/'images'/f'view_{i:03}.png') as im:
    rgb=im.crop((x,y,x+w,y+w)).convert('RGB')
   canvas=Image.new('RGB',((w+8)*(1+len(keys))+8,w+112),'white')
   draw=ImageDraw.Draw(canvas)
   canvas.paste(rgb,(8,44));draw.text((10,8),f'{n} · {sub[int(k)]} · 视角 {i:02}',font=font,fill='#162d40')
   for j,key in enumerate(keys,1):
    arr=np.full((w,w,3),220,'u1')
    err=np.abs(f['d'+key][m]-gt[m])*1000
    arr[m]=color(err)
    left=j*(w+8)+8
    canvas.paste(Image.fromarray(arr),(left,44))
    draw.text((left,8),title(key)+f'   MAE {err.mean():.2f}‰',font=font,fill='#162d40')
   for t,v in enumerate([0,2,5,10,20]):
    left=16+t*135
    draw.rectangle([left,w+64,left+36,w+88],fill=tuple(map(int,color(np.array([v]))[0])))
    draw.text((left+44,w+61),str(v)+('+' if v==20 else '')+'‰',font=font,fill='#162d40')
   name=n+'_'+k+'.png';canvas.save(o/name)
   body+=f'<a href="{name}"><img loading="lazy" alt="{sub[int(k)]}" src="{name}"></a>'
  body+='</details>'
 body+='<p>冻结清单 SHA-256　<code>'+doc['digest']+'</code></p></html>'
 (o/'index.html').write_text(body,encoding='utf8')
 with zipfile.ZipFile(P/'blind73_report.zip','w',zipfile.ZIP_DEFLATED) as dest:
  for f in o.iterdir():dest.write(f,f.name)
if __name__=='__main__':main()

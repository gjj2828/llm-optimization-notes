from pathlib import Path
from html import escape
from math import sin,cos,pi
D=Path('dist/diagrams'); D.mkdir(parents=True,exist_ok=True)
INK='#183844'; MUT='#56747b'; TEAL='#087e79'; GREEN='#d4efeb'; BLUE='#dcecf9'; BBLUE='#317aae'; GOLD='#fae9bf'; ORANGE='#ae761a'; GREY='#e5ecef'; BORDER='#b6cbd0'
class SVG:
 def __init__(self,name,title,h=300,w=760):
  self.name=name; self.s=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img" aria-label="{escape(title)}"><title>{escape(title)}</title><defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10Z" fill="{MUT}"/></marker></defs><rect width="{w}" height="{h}" rx="16" fill="#f6fafb"/>']; self.text(w/2,31,title,22,INK,True)
 def text(self,x,y,t,size=17,color=INK,b=False,anchor='middle'):
  self.s.append(f'<text x="{x}" y="{y}" font-family="system-ui, sans-serif" font-size="{size}" font-weight="{700 if b else 500}" text-anchor="{anchor}" fill="{color}">{escape(t)}</text>')
 def box(self,x,y,w,h,lines,fill=GREY,stroke=BORDER):
  self.s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="9" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>')
  if isinstance(lines,str):lines=[lines]
  for i,t in enumerate(lines):self.text(x+w/2,y+h/2+6+(i-(len(lines)-1)/2)*22,t,18 if len(t)<20 else 15,INK,i==0)
 def line(self,x1,y1,x2,y2,arrow=True,color=MUT,dash=False):
  self.s.append(f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{color}" stroke-width="2" fill="none"'+(' stroke-dasharray="5 5"' if dash else '')+(' marker-end="url(#arrow)"' if arrow else '')+'/>')
 def path(self,d,arrow=True,color=MUT,dash=False):
  self.s.append(f'<path d="{d}" stroke="{color}" stroke-width="2" fill="none"'+(' stroke-dasharray="5 5"' if dash else '')+(' marker-end="url(#arrow)"' if arrow else '')+'/>')
 def block(self,x,y,w,h,txt='',fill=BLUE,stroke=BORDER):
  self.s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="{fill}" stroke="{stroke}"/>')
  if txt:self.text(x+w/2,y+h/2+5,txt,15)
 def done(self): D.joinpath(self.name+'.svg').write_text(''.join(self.s)+'</svg>',encoding='utf-8')
def flow(name,title,labels,desc=None):
 o=SVG(name,title,200); gap=22; margin=15; n=len(labels);w=(760-2*margin-(n-1)*gap)/n
 for i,t in enumerate(labels):
  x=margin+i*(w+gap);o.box(x,62,w,80,t,[BLUE,GREEN,GOLD,BLUE,GREEN][i%5])
  if i<n-1:o.line(x+w+2,102,x+w+gap-4,102)
 if desc:o.text(380,175,desc,15,MUT)
 o.done()
# MHA: fork of Q/K/V, addition of mask, multiply
o=SVG('mha','MHA：从相似度到内容聚合',280)
o.box(30,92,100,82,['输入 X','L × D']); 
for i,(txt,col) in enumerate([('Q：查询',BLUE),('K：索引',BLUE),('V：内容',GOLD)]):
 yy=57+i*71;o.box(182,yy,135,52,txt,col);o.path(f'M130 133 L152 133 L152 {yy+26} L178 {yy+26}')
o.box(369,74,160,69,['QK^T + Mask','Softmax'],GREEN);o.path('M317 83 L340 83 L340 93 L365 93');o.path('M317 154 L340 154 L340 126 L365 126')
o.box(584,99,148,70,['加权求和','Attention O'],GREEN);o.line(529,109,580,128);o.path('M317 225 L552 225 L552 151 L580 151');o.text(380,260,'各个 head 可并行，最后拼接并映射回隐藏维度',16,MUT);o.done()
# MQA: shared K/V, independently computed attention per head
o=SVG('mqa','MQA：共享 K/V，不共享注意力权重',350,500)
for i in range(4):
 x=17+i*120;o.box(x,57,106,46,[f'Query {i+1}'],BLUE)
 o.box(x,159,106,55,[f'A{i+1} · O{i+1}'],GREEN)
 o.line(x+53,105,x+53,156)
 o.line(250,259,x+53,217)
o.box(151,260,198,58,['共享 K/V','唯一一组历史缓存'],GOLD)
o.text(250,337,'每个 Query head 独立计算分数与输出',16,MUT)
o.done()
# MHA -> MQA -> GQA: vertical comparison readable on phones
o=SVG('gqa','从 MHA 到 MQA，再到 GQA',576,500)
for j,(name,groups,col) in enumerate([('MHA',4,BLUE),('MQA',1,GOLD),('GQA',2,GREEN)]):
 y=51+j*171
 o.text(250,y+19,f'{name} · {groups} KV heads',21,INK,True)
 for i in range(4):o.block(57+i*100,y+32,82,36,f'Q{i+1}',BLUE)
 for k in range(groups):
  cx=48+(k+0.5)*400/groups
  for i in range(k*4//groups,(k+1)*4//groups):o.line(98+i*100,y+70,cx,y+108)
  o.block(cx-41,y+111,82,31,f'KV{k+1}',col)
 o.text(250,y+163,{4:'每头独立',1:'所有头共享',2:'每两头共享'}[groups],17,MUT)
o.done()
# MLA 
o=SVG('mla','MLA：只缓存低维表示，位置分量单独保存',328)
o.box(20,113,113,85,['隐状态 h','D 维'])
o.box(180,61,169,81,['W_DKV 下投影','latent cKV'],GREEN);o.box(180,188,169,65,['RoPE 分量','共享 k_R'],GOLD)
o.path('M133 150 L151 150 L151 101 L176 101');o.path('M133 153 L151 153 L151 220 L176 220')
o.box(403,110,148,91,['KV cache','cKV + k_R'],BLUE);o.line(349,101,399,138);o.line(349,220,399,172)
o.box(602,109,136,91,['Attention','矩阵吸收'],GREEN);o.line(551,155,598,155);o.text(380,302,'示例 512 + 64 维；无需保存每头展开的完整 K 与 V',16,MUT);o.done()
# MLA joint compression, per-head reconstruction at illustrative V3 dimensions
o=SVG('mla-compression','MLA 联合压缩与逐头重构（V3）',365)
o.box(20,115,128,80,['隐藏向量 h(t)','7168 × 1'],BLUE)
o.box(187,115,155,80,['共享 latent c(t)','512 × 1'],GOLD)
o.line(148,155,183,155);o.text(168,104,'W_DKV',17,TEAL,True)
for j,(lab,mat) in enumerate([('内容 K1','W1_UK'),('内容 V1','W1_UV'),('内容 K2','W2_UK'),('内容 V2','W2_UV')]):
 y=52+j*68
 o.box(547,y,182,53,[lab,'128 × 1'],GREEN)
 o.path(f'M342 155 L378 155 L378 {y+26} L544 {y+26}')
 o.text(465,y+17,mat+' · 128 × 512',16,TEAL)
o.text(265,232,'只缓存一份 512 维 latent',16,MUT)
o.text(380,345,'各 head 使用不同的上投影；K 与 V 也不共用投影权重',16,MUT);o.done()
# Associative key absorption
o=SVG('mla-key-absorb','Key 侧：历史上投影 → 当前 Query 的一次变换',343)
o.text(20,60,'原始路径',18,INK,True,'start')
o.box(20,79,152,68,['历史 latent c(s)','d_c × 1'],GOLD)
o.box(205,79,170,68,['展开 K k(s,i)','d_h × 1'],BLUE)
o.box(411,79,153,68,['与当前 q(t,i)','做点积'],GREEN)
o.box(596,79,140,68,['分数 p(t,i,s)','标量'],GREEN)
for a,b in [(172,205),(375,411),(564,596)]:o.line(a,113,b-3,113)
o.text(188,72,'W_UK',15,TEAL)
o.text(20,174,'每个历史位置都要做上投影',16,MUT,False,'start')
o.text(20,205,'吸收路径',18,INK,True,'start')
o.box(20,221,152,68,['当前 Q q(t,i)','d_h × 1'],BLUE)
o.box(205,221,170,68,['变换后的 Q','d_c × 1'],GREEN)
o.box(411,221,153,68,['与 latent c(s)','直接点积'],GOLD)
o.box(596,221,140,68,['同一个分数','标量'],GREEN)
for a,b in [(172,205),(375,411),(564,596)]:o.line(a,255,b-3,255)
o.text(188,214,'(W_UK)^T',15,TEAL)
o.text(20,320,'当前每个 head 只变换一次 Query，再读取所有历史 latent',16,MUT,False,'start');o.done()
# Distributive value absorption
o=SVG('mla-value-absorb','Value 侧：先在潜空间聚合，最后上投影',355)
o.text(20,60,'原始路径',18,INK,True,'start')
o.box(20,79,156,68,['历史 latent','每条 d_c 维'],GOLD)
o.box(208,79,174,68,['逐条展开 V','每条 d_h 维'],BLUE)
o.box(414,79,171,68,['按 a(t,i,s) 加权','在 d_h 维聚合'],GREEN)
o.box(618,79,118,68,['输出 o','d_h 维'],GREEN)
for a,b in [(176,208),(382,414),(585,618)]:o.line(a,113,b-3,113)
o.text(192,72,'W_UV',15,TEAL)
o.text(20,174,'每个历史位置都要展开 Value',16,MUT,False,'start')
o.text(20,207,'吸收路径',18,INK,True,'start')
o.box(20,224,156,68,['历史 latent','每条 d_c 维'],GOLD)
o.box(208,224,174,68,['按相同权重聚合','z(t,i) · d_c 维'],GREEN)
o.box(414,224,171,68,['W_UV 上投影','d_c → d_h'],BLUE)
o.box(618,224,118,68,['相同输出','d_h 维'],GREEN)
for a,b in [(176,208),(382,414),(585,618)]:o.line(a,258,b-3,258)
o.text(20,324,'每头只对加权汇总后的 latent 做一次上投影',16,MUT,False,'start');o.done()
# DSA
o=SVG('dsa','DSA：Index 分数 → Top-K → 主 Attention',305)
scores=[0.2,2.1,0.3,4.0,0.9,3.5,0.1,1.5];chosen={1,3,5}
for i,v in enumerate(scores):
 x=37+i*87;o.block(x,55,76,40,f'KV {i+1}',GREEN if i in chosen else GREY)
 o.block(x+13,174-v*15,50,v*15+6,f'{v:.1f}',GREEN if i in chosen else BLUE)
 o.line(x+38,96,x+38,103,False)
 if i in chosen:o.path(f'M{x+38} 184 L{x+38} 202 L{238+(i//2)*100} 217',True,TEAL)
o.box(162,220,436,50,['主注意力仅聚合位置 4、6、2'],GREEN)
o.text(380,291,'未选中的 KV 仍保留，后续 query 的选择可以不同',16,MUT);o.done()
# SWA masks
o=SVG('swa','因果全注意力与滑动窗口可见矩阵',345)
for j,label in enumerate(['Full · 全历史','SWA · W=3']):
 left=95+381*j;top=83;n=7;size=27;o.text(left+90,61,label,18,INK,True)
 for r in range(n):
  for c in range(n):
   allowed=c<=r and(j==0 or c>=r-2);o.block(left+c*size,top+r*size,size-2,size-2,'',GREEN if allowed else '#f0f3f4',TEAL if allowed else '#dce4e6')
 o.text(left+90,294,'Key 位置 s',16,MUT);o.text(left-27,top+92,'Q',16,INK,True)
o.text(380,330,'绿色表示可参与当前 query 的位置；滑窗的宽度固定',16,MUT);o.done()
# compression rows
def compresspic(name,title,overlap=False):
 o=SVG(name,title,265)
 for i in range(8):o.block(33+i*88,60,74,44,f'T{i+1}',BLUE)
 for j in range(4 if not overlap else 3):
  cx=33+(j*2+(1 if overlap else .5))*88+37; o.box(cx-47,171,94,49,f'C{j+1}',GREEN)
  for i in range(j*2,min(8,j*2+(4 if overlap else 2))):o.line(33+i*88+37,106,cx,168,True,TEAL)
 o.text(380,246,'学习得到的聚合条目，不是可无损解压的 token',16,MUT);o.done()
compresspic('compress2','序列压缩示意：每 2 个历史 token 形成一个主 KV')
compresspic('overlap','CSA 重叠压缩示意：步长 2、每条覆盖 4 个位置',True)
# CSA 
o=SVG('csa','CSA 和 HCA 对压缩历史的两种读取方式',325)
o.box(20,113,138,74,['原始历史','L tokens'],BLUE);o.box(205,56,155,78,['CSA 压缩','例如 m=4'],GREEN);o.box(205,204,155,78,['HCA 重压缩','例如 m=128'],GOLD)
o.path('M158 150 L180 150 L180 95 L200 95');o.path('M158 150 L180 150 L180 243 L200 243')
o.box(408,56,134,78,['Indexer','选 Top-K'],GREEN);o.line(360,95,404,95)
o.box(594,56,146,78,['稀疏主注意力','+ 局部窗口'],BLUE);o.line(542,95,590,95);o.box(408,204,134,78,['压缩全历史','不用 Top-K'],GOLD);o.line(360,243,404,243);o.box(594,204,146,78,['密集压缩注意力','+ 局部窗口'],BLUE);o.line(542,243,590,243)
o.text(380,309,'两者都减少全局缓存条目数；HCA 仍依赖压缩后历史长度',15,MUT);o.done()
# CSA2: overview
o=SVG('csa2-flow','CSA2：全局压缩记忆 + 近期细节',328)
o.box(22,128,113,72,['当前 Q','与历史'])
o.box(181,55,167,70,['全局历史 KV','压缩/跨层共享'],GREEN)
o.box(181,224,167,67,['近期 SWA KV','当前层独有'],GOLD)
o.path('M135 154 L155 154 L155 90 L176 90');o.path('M135 172 L155 172 L155 257 L176 257')
o.box(399,55,134,70,['Indexer','Top-K'],GREEN);o.line(348,90,395,90)
o.box(579,140,155,73,['主 Attention','两路一起聚合'],BLUE);o.path('M533 90 L555 90 L555 160 L575 160');o.path('M348 257 L555 257 L555 195 L575 195');o.text(380,313,'远处信息稀疏选择，近期窗口不做序列压缩',16,MUT);o.done()
flow('csa2-projection','CSA2 主 KV 和 Indexer K 共用生成路径',[['隐藏状态'],['非重叠压缩器'],['主 KV'],['投影获得 Index K']],'主 KV 供主注意力使用；Index K 用于相关性评分')
# full/reindex/reuse main visualization
o=SVG('csa2-modes','跨层共享：Full / Reindex / Reuse',370)
for i,(lbl,rows) in enumerate([('Full',['新主 KV / Index K','新 Index Q','新 Top-K']),('Reindex',['共享主 KV / Index K','新 Index Q','新 Top-K']),('Reuse',['共享主 KV / Index K','无 Index Q','复用 Top-K'])]):
 x=22+i*247;o.text(x+111,62,lbl,22,INK,True)
 for k,r in enumerate(rows):o.box(x,82+k*65,223,49,r,GREEN if ('新' in r) else GOLD if ('复用' in r or '共享' in r) else GREY)
 o.box(x,285,223,54,['本层 Q、SWA KV','主 Attention'],BLUE)
 if i<2:o.line(x+224,106,x+243,106,True,TEAL)
 if i==1:o.line(x+224,236,x+243,236,True,TEAL)
 o.line(x+111,260,x+111,281)
o.text(380,357,'共享的是全局 KV 和/或索引；各层仍计算独立输出',16,MUT);o.done()
# individual modes
flow('csa2-full','Full 层：完整生成和选择',[['生成主 KV','投影 Index K'],['Index Q','全局打分'],['Top-K'],['主 Attention','本层 Q + SWA']])
flow('csa2-reindex','Reindex 层：共享缓存但重新选择',[['复用主 KV','复用 Index K'],['本层 Index Q','重新评分'],['新 Top-K'],['本层 Attention']])
flow('csa2-reuse','Reuse 层：共享缓存和最近选择',[['复用主 KV'],['复用 Top-K','不做 Indexer'],['本层 Q / SWA'],['本层 Attention']])
# individual vs shared caches
o=SVG('csa2-sharing','每层独立全局缓存 vs 多层共享全局缓存',330)
o.text(192,62,'普通架构',20,INK,True);o.text(560,62,'CSA2 示例',20,INK,True)
for j in range(4):
 y=80+j*54;o.box(28,y,110,41,f'Layer {j}',BLUE);o.box(212,y,120,41,f'KV {j}',GREY);o.line(138,y+20,209,y+20)
 o.box(412,y,110,41,['Full','Reuse','Reindex','Reuse'][j],BLUE)
o.box(612,138,122,79,['共享主 KV','Index K'],GREEN)
for j in range(4):o.path(f'M522 {100+j*54} L567 {100+j*54} L567 177 L608 177',True,TEAL)
o.text(380,310,'右图为示意；真模型的 Full 层、压缩比和缓存来源由 checkpoint 定义',15,MUT);o.done()
# CSA2 hierarchical
o=SVG('csa2-hier','分层索引：候选池与最终 Top-K 不是一回事',357)
o.box(20,107,155,79,['全部压缩位置','例如 500,000'],BLUE);o.box(220,107,154,79,['首个 Full','全域 Indexer'],GREEN);o.line(175,147,216,147)
o.box(425,57,145,64,['本层 Top-512','直接 Attention'],BLUE);o.path('M374 147 L398 147 L398 89 L421 89')
o.box(425,201,145,80,['高分块候选池','2048 × 8','最多 16,384'],GOLD);o.path('M374 147 L398 147 L398 241 L421 241')
for j in range(2):
 yy=173+j*94;o.box(616,yy,126,70,[f'Reindex {j+1}','新 Top-512'],GREEN);o.path(f'M570 241 L591 241 L591 {yy+35} L612 {yy+35}')
o.text(380,337,'初次全域扫描仍存在；后续 Reindex 只在候选池内打分',16,MUT);o.done()
# CED
o=SVG('ced','CED：绝大部分输入只经过 encoder，生成走完整路径',300)
o.text(31,66,'Prefill',20,INK,True,'start');o.box(24,78,112,55,['长 Prompt'],BLUE);o.box(181,78,180,55,['Causal Encoder'],GREEN);o.line(136,105,177,105);o.box(418,78,310,55,['全局共享 KV + 近期 decoder 状态'],GOLD);o.line(361,105,414,105)
o.text(31,185,'Decode',20,INK,True,'start');o.box(24,197,112,55,['新 token'],BLUE);o.box(181,197,180,55,['Causal Encoder'],GREEN);o.line(136,224,177,224);o.box(407,197,180,55,['Decoder'],BLUE);o.line(361,224,403,224);o.box(636,197,92,55,['logits'],GREEN);o.line(587,224,632,224);o.path('M573 133 L573 161 L497 161 L497 193',True,ORANGE);o.text(380,284,'图示省略局部窗口 replay 和训练细节',15,MUT);o.done()
# MOE
o=SVG('moe','MoE：按 token 选择专家，未激活专家不计算当前 token',310)
o.box(23,116,113,70,['Token x'],BLUE);o.box(182,116,122,70,['Router','Top-2'],GOLD);o.line(136,151,178,151)
for i in range(4):
 yy=52+i*59;o.box(360,yy,143,46,f'Expert {i+1}',GREEN if i in [0,2] else GREY)
 if i in [0,2]:o.path(f'M304 151 L331 151 L331 {yy+23} L356 {yy+23}',True,TEAL);o.path(f'M503 {yy+23} L550 {yy+23} L550 151 L584 151',True,TEAL)
o.box(588,116,148,70,['加权汇合','输出 y'],GREEN);o.text(380,292,'绿色为当前 token 激活专家；其它 token 可能选不同专家',16,MUT);o.done()
# Flash
o=SVG('flash','FlashAttention：中间 score 尽量留在片上',300)
for j,(label,col) in enumerate([('普通显式矩阵',GOLD),('FlashAttention',GREEN)]):
 y=61+j*113;o.text(15,y+37,label,17,INK,True,'start')
 o.box(180,y,142,74,['HBM','Q、K、V'],BLUE);o.box(368,y,142,74,['计算 / SRAM','score、softmax'],col);o.box(556,y,182,74,['HBM','L×L 矩阵 + O'] if j==0 else ['HBM','只写 O 等必要状态'],col);o.line(322,y+37,364,y+37);o.line(510,y+37,552,y+37)
 if j==0:o.path(f'M556 {y+57} L532 {y+57} L532 {y+65} L514 {y+65}',True,ORANGE)
o.text(380,285,'在线 softmax 跨 tile 归一化，完整数学定义不变',16,MUT);o.done()
# Paged
o=SVG('paged','逻辑序列连续，显存块不必连续',318)
for i,txt in enumerate(['A0','A1','A2']):o.block(123+i*196,64,110,48,txt,BLUE)
o.text(25,94,'逻辑块',17,INK,True,'start')
phys=[7,2,12];xs=[40,179,318,457,596]
for i,n in enumerate([2,5,7,10,12]):o.box(xs[i],211,122,52,f'P{n}',GREEN if n in phys else GREY)
for i,n in enumerate(phys):
 j=[2,5,7,10,12].index(n);o.line(178+i*196,113,xs[j]+61,207)
o.text(380,164,'Block table = [7, 2, 12]',20,INK,True);o.text(380,295,'未使用的物理块可分配给其它请求',16,MUT);o.done()
# Prefix
o=SVG('prefix','复用公共前缀，不同后缀分别计算',292)
o.box(22,112,142,67,['System'],GREEN);o.box(212,112,142,67,['聊天历史'],GREEN);o.line(164,146,208,146);o.box(401,112,142,67,['工具结果'],GREEN);o.line(354,146,397,146)
o.box(603,61,136,65,['请求 A','问题 A'],BLUE);o.box(603,195,136,65,['请求 B','问题 B'],GOLD);o.path('M543 146 L572 146 L572 93 L599 93');o.path('M543 146 L572 146 L572 227 L599 227');o.text(282,219,'公共前缀 KV 已计算并复用',17,TEAL,True);o.text(380,280,'中间 token 改变会让其后的缓存前缀不同',15,MUT);o.done()
# Quant
o=SVG('quant','低位宽表示 + Scale：量化不是直接删除数据',267)
o.box(24,63,184,66,['浮点数值','-1.4, -0.5, 0.3, 1.8'],BLUE);o.box(289,63,184,66,['INT4 编码','-5, -2, 1, 7'],GREEN);o.box(552,63,184,66,['重构近似值','-1.286, …, 1.8'],GOLD);o.line(208,96,285,96);o.line(473,96,548,96)
o.box(289,175,184,49,['Scale ≈ 0.257'],GOLD);o.path('M381 175 L381 135',True,ORANGE);o.path('M473 200 L644 200 L644 133',True,ORANGE);o.text(380,252,'数据位宽降低，但 scale、格式和计算路径仍有成本',16,MUT);o.done()
# Spec
o=SVG('spec','投机解码（Greedy 示例）：验证、接受前缀、校正',315)
o.text(23,81,'Draft',18,INK,True,'start')
for i,t in enumerate(['今天','天气','真','好']):o.block(145+i*143,55,127,53,t,GREEN if i<2 else GOLD if i==2 else GREY)
o.text(23,166,'Target',18,INK,True,'start')
for i,t in enumerate(['今天','天气','很','不可继续验证']) :o.block(145+i*143,139,127,53,t,GREEN if i<3 else GREY)
for i in range(3):o.line(208+i*143,109,208+i*143,136,True,TEAL if i<2 else ORANGE)
o.text(23,250,'提交',18,INK,True,'start')
for i,t in enumerate(['今天','天气','很']):o.block(145+i*143,222,127,53,t,GREEN)
o.text(715,252,'重新提议',16,MUT,True,'end');o.text(380,301,'错误位置后的草稿历史不可直接提交',16,MUT);o.done()
# P/D
flow('pd','P/D 分离：两个异构资源池独立调度',[['请求','Prompt'],['Prefill 池','并行处理输入'],['KV Transfer','网络 / 显存'],['Decode 池','连续 batch'],['流式输出']],'TTFT 关心首 token；TPOT 关心持续生成')
# Parallel
o=SVG('parallel','并行模式：拆不同轴，而不是同一种多 GPU',360)
labels=[('DP','请求 A → GPU 0','请求 B → GPU 1'),('TP','同一矩阵 W0','同一矩阵 W1'),('PP','Layer 0–19','Layer 20–39'),('EP','专家子集 A','专家子集 B'),('CP','Token 0–L/2','Token L/2–L')]
for i,(a,b,c) in enumerate(labels):
 y=51+i*57;o.text(25,y+22,a,18,INK,True,'start');o.box(112,y,267,43,b,BLUE);o.box(463,y,267,43,c,GREEN)
 if i>0:o.line(379,y+21,459,y+21,True,TEAL)
 else:o.text(421,y+27,'独立',15,MUT)
o.text(380,349,'同一物理卡可能在不同计算阶段属于不同逻辑并行组',16,MUT);o.done()

# MiniMax MSA: a score-only branch, group-specific historical block masks.
o=SVG('msa-branches','MSA：先选历史块，再按组执行主注意力',310)
o.box(25,60,130,62,['当前 token','隐藏状态'],GREY)
o.box(202,57,145,68,['轻量 Index','每组一条 Q'],BLUE)
o.box(397,57,145,68,['Max + Top-K','每组不同块'],GOLD)
o.box(202,175,145,68,['主 GQA','各组独立 K/V'],GREEN)
o.box(397,175,145,68,['块内 softmax','只读所选历史'],GREEN)
o.box(602,175,130,68,['各头输出','拼接投影'],BLUE)
o.line(155,91,202,91);o.line(347,91,397,91);o.path('M90 122 V209 H202');o.line(347,209,397,209);o.line(542,209,602,209);o.line(470,125,470,175)
o.text(470,151,'块 ID',14,ORANGE,True)
o.text(380,282,'索引器只提供选择集合，不替代主注意力权重。',16,MUT)
o.done()

o=SVG('msa-selection','每个 GQA 组独立选块：保留当前块',286)
xs=[165+i*106 for i in range(5)]
for i,x in enumerate(xs):o.text(x+45,70,f'块 {i+1}',17)
for label,y,scores,chosen in [('组 A',89,[.6,4,.4,2.1,1],{1,3,4}),('组 B',166,[3.2,.5,2.9,.7,1],{0,2,4})]:
 o.text(55,y+31,label,18,INK,True)
 for i,x in enumerate(xs):
  o.box(x,y,90,60,[str(scores[i]),'必选' if i==4 else '✓' if i in chosen else '未选'],GREEN if i in chosen else GREY)
o.text(380,260,'两组共享同一序列范围，但不同 KV head 可读取不同旧块。',16,MUT)
o.done()

o=SVG('msa2-layout','从 MSA 到 MSA2：减少 KV 的存储和重复读取',330)
o.text(178,65,'MSA：4 个 KV head',18,INK,True);o.text(565,65,'MSA2：1 个共享向量',18,INK,True)
for i in range(4):
 y=83+i*39
 o.box(45,y,120,32,f'K{i+1} · 128',BLUE); o.box(170,y,120,32,f'V{i+1} · 128',GOLD)
o.text(168,251,'合计 1,024 元素',18,INK,True)
o.line(302,155,384,155)
o.block(410,115,74,52,'64',BLUE);o.block(484,115,222,52,'192',GREEN)
o.text(447,100,'RoPE',15,BBLUE,True);o.text(595,100,'非旋转',15,TEAL,True)
o.path('M410 180 H706',False,BBLUE);o.text(558,202,'K 使用 256 维',16,BBLUE,True)
o.path('M484 215 H706',False,TEAL);o.text(595,239,'V 使用 192 维',16,TEAL,True)
o.text(558,264,'只存 256 元素',18,INK,True)
o.text(380,307,'同精度主 KV 占用变为 1/4；128 个 query head 共用。',17,MUT)
o.done()

o=SVG('msa2-index','MSA2：池化索引键，而非主 KV',326)
for i in range(16):
 x=42+i*43
 o.block(x,68,36,39,str(i+1),[BLUE,GREEN,GOLD,GREY][i//4])
for i in range(4):
 x=42+i*172
 o.path(f'M{x+82} 107 V130')
 o.box(x+21,137,111,44,f'Pool {i+1}',[BLUE,GREEN,GOLD,GREY][i])
 o.path(f'M{x+76} 181 V202 H380',False)
o.box(230,209,300,52,['16 个索引 head × 4 个池化键','取最大 logit → 块分数'],GOLD)
o.text(380,296,'主 KV 仍逐 token 保存；每块 16 token = 4 KiB（FP8）。',16,MUT)
o.done()

o=SVG('msa2-lookahead','第 n 层索引提前使用 n−2 层的状态',305)
o.box(24,67,180,68,['Layer n−2','Attention 后残差'],BLUE)
o.box(291,67,180,68,['Layer n−1','正常计算'],BLUE)
o.box(558,67,176,68,['Layer n','主 Attention'],GREEN)
o.line(204,101,291,101);o.line(471,101,558,101)
o.box(24,193,180,58,['目标 n 的索引','独立参数'],GOLD)
o.box(291,193,180,58,['选定块 + 预取','与中间层重叠'],GOLD)
o.line(114,135,114,193);o.line(204,222,291,222);o.path('M471 222 H646 V135')
o.text(380,284,'使用训练定义的真正选块结果，而非拷贝上一层 Top-K。',16,MUT)
o.done()

# MFlashKV: storage hierarchy, timing and global cache pool.
o=SVG('mflashkv-tier','MFlashKV：HBM 与 SSD 分工',300)
o.box(20,65,210,75,['GPU HBM','压缩 index + 热 KV'],GREEN)
o.box(275,65,210,75,['GPU I/O engine','批量异步请求'],BLUE)
o.box(530,65,210,75,['NVMe SSD 池','完整历史 KV'],GOLD)
o.line(230,103,275,103);o.line(485,103,530,103)
o.path('M635 140 V178 H125 V140',True,TEAL)
o.text(380,169,'缺失的 4 KiB 块',15,TEAL,True)
o.box(20,211,210,52,['Attention','从 HBM 读块'],BLUE)
o.line(125,178,125,211)
o.text(495,228,'SSD 容量大，GPU 热缓存低延迟',17,MUT)
o.text(495,253,'调度器提前发起读取，而非逐层同步等待',15,MUT)
o.done()

o=SVG('mflashkv-timeline','每层选择与读取的时间预算（示意）',300)
o.text(55,80,'主计算',16,INK,True);o.text(55,146,'索引',16,INK,True);o.text(55,212,'SSD I/O',16,INK,True)
o.box(120,53,205,48,'n−2 MoE',BLUE);o.box(325,53,270,48,'n−1 全层计算',BLUE);o.box(595,53,135,48,'n Attention',GREEN)
o.box(120,119,175,48,'选择 + 查缓存',GOLD)
o.box(325,185,224,48,'提交、异步读、完成',GOLD)
o.path('M295 143 H316 V209 H325',True)
o.path('M549 209 H582 V77 H595',True)
o.line(120,251,730,251,True);o.text(380,278,'时间 → 需要在 n 层消费 KV 前准备好。',16,MUT)
o.done()

o=SVG('mflashkv-pool','共享 HBM 热缓存池：缺失块才访问 SSD',300)
o.box(25,60,188,60,['请求 A · Layer 6','选块 4 / 8'],BLUE)
o.box(286,60,188,60,['请求 B · Layer 6','选块 2 / 7'],BLUE)
o.box(547,60,188,60,['请求 A · Layer 7','选块 3 / 9'],BLUE)
for x in (119,380,641):o.path(f'M{x} 120 V151 H380',False)
o.line(380,151,380,177)
o.box(26,177,708,73,['同一 GPU 的共享 LRU 池','命中 → 热端；缺失 → 取冷槽并读 4 KiB'],GREEN)
o.text(380,279,'缓存空间可跨层与请求分配，KV 本身仍按真实层与序列区分。',16,MUT)
o.done()


# LastKV: token-axis chunks, full stack completion, shared history
o=SVG('lastkv-chunks','LastKV：沿 token 序列分块',342,500)
for i,name in enumerate(['A 块','B 块','C 块']):
 x=25+i*155
 o.text(x+70,65,name,20,INK,True)
 for j in range(4):o.block(x+j*35,78,32,32,str(i*4+j+1),[BLUE,BLUE,GOLD][i])
 for k in range(4):
  y=138+k*42
  o.block(x+9,y,122,32,f'第 {k+1} 层',[BLUE,BLUE,BLUE,GREEN][k])
  if k:o.line(x+70,y-8,x+70,y-1)
 if i<2:o.path(f'M{x+131} 280 L{x+142} 280 L{x+142} 154 L{x+152} 154',True,TEAL)
o.text(250,324,'前块完成全部层，后块才读取其末层 KV',16,MUT)
o.done()
# Side-by-side comparisons as two vertical panels, readable on phones
o=SVG('lastkv-sharing','历史 KV：逐层独立 vs 末层共享',626,500)
for panel in range(2):
 y0=55+panel*283
 o.text(250,y0+17,['普通 Transformer','LastKV（忽略上一块混合）'][panel],20,INK,True)
 o.text(116,y0+49,'A/B 历史',17,MUT)
 o.text(370,y0+49,'C 当前块',17,MUT)
 for j in range(4):
  y=y0+62+j*46
  if panel==0:
   o.block(35,y,162,36,f'第 {j+1} 层 KV',BLUE)
   o.line(200,y+18,286,y+18)
  o.block(289,y,173,36,f'第 {j+1} 层 Q/K/V',GREEN)
 if panel==1:
  o.box(35,y0+110,162,66,['共享历史','第 4 层 KV'],GOLD)
  for j in range(4):
   yy=y0+80+j*46
   o.line(200,y0+143,286,yy,True,TEAL)
 o.text(250,y0+257,['历史有 4 份，按层读取','历史只有 1 份，各层共同读取'][panel],17,MUT)
o.done()
# At a completed boundary, preceding chunks shared, most recent retains all
o=SVG('lastkv-cache','完成 3 个块后的常驻缓存',342,500)
for p in range(2):
 x=28+p*244
 o.text(x+104,68,['普通模型','LastKV'][p],20,INK,True)
 for j in range(3):o.text(x+48+j*60,100,['A','B','C'][j],17,MUT,True)
 for i in range(4):
  y=112+i*36
  o.text(x-8,y+22,f'L{i+1}',14,MUT)
  for j in range(3):
   kept=p==0 or j==2 or i==3
   o.block(x+20+j*60,y,56,30,'KV' if kept else '',(GOLD if i==3 and p else BLUE) if kept else '#f6fafb',BORDER)
 o.text(x+104,284,['12 份层块','6 份层块'][p],20,TEAL,True)
o.text(250,322,'每个格子含一块的全部 token；C 为最新完成块',15,MUT)
o.done()


# DFlash: distinguish the sequential draft from parallel masked positions
o=SVG('dflash-draft','草稿生成：串行与块并行',410,500)
o.text(250,62,'普通自回归草稿：每一步依赖前一步',17,INK,True)
for i,t in enumerate(['A','B','C','D']):
 x=32+i*119
 o.box(x,83,80,47,t,BLUE if i==0 else GOLD)
 if i<3:o.line(x+82,107,x+115,107)
o.text(250,156,'3 个候选需要 3 次草稿前向',16,MUT)
o.text(250,193,'DFlash：一个锚点 + 三个掩码',17,INK,True)
for i,t in enumerate(['A','MASK','MASK','MASK']):
 x=32+i*119
 o.box(x,213,80,42,t,BLUE if i==0 else GREY)
 o.line(x+40,255,x+40,280)
o.box(32,281,437,48,'草稿一次并行前向',GREEN)
for i,t in enumerate(['B','C','D']):
 x=151+i*119
 o.line(x+40,329,x+40,350)
 o.box(x,351,80,37,t,GOLD)
o.done()
# DFlash context injection into every draft layer
o=SVG('dflash-injection','目标层特征注入草稿的每一层',430,500)
for i,t in enumerate(['浅层','中层','深层']):
 x=42+i*153
 o.box(x,55,110,43,t,BLUE);o.path(f'M{x+55} 98 V115 H250',False)
o.line(250,115,250,135)
o.box(98,137,304,51,['拼接 + 投影','历史特征 F'],GREEN)
o.line(250,188,250,205,False)
o.path('M250 205 H85 V365',False,TEAL)
for i in range(3):
 y=220+i*64
 o.box(209,y,255,48,f'草稿层 {i+1}：块注意力',BLUE)
 o.line(85,y+24,206,y+24,True,TEAL)
 o.text(144,y+16,'K/V',15,TEAL,True)
 if i<2:o.line(336,y+48,336,y+62)
o.text(250,411,'历史投影可缓存；每层有独立 K/V',16,MUT)
o.done()
# GGUFlash: one cycle and one pending anchor
o=SVG('gguflash-cycle','GGUFlash：一次验证与提交',404,500)
o.box(32,55,436,48,'草稿：后缀匹配或 DFlash',BLUE)
o.line(250,104,250,126)
for i,t in enumerate(['A 锚点','B','C','D']):
 x=32+i*112
 o.box(x,128,100,44,t,BLUE if i==0 else GOLD)
o.line(250,173,250,193)
o.box(32,195,436,54,'目标模型：因果块验证',GREEN)
o.line(250,249,250,271)
for i,(t,c) in enumerate([('B',GREEN),('C',GREEN),('E',GOLD)]):
 o.box(79+i*119,273,104,45,t,c)
o.text(250,342,'D 被拒绝，目标输出 E',17,INK,True)
o.text(250,370,'已提交状态：A、B、C',16,MUT)
o.text(250,392,'E 是下一轮尚未处理的锚点',16,MUT)
o.done()
# Weight traffic
o=SVG('gguflash-weights','权重读取：按轮摊薄',380,500)
o.text(250,61,'普通 decode：每个 token 一次权重读',17,INK,True)
for i in range(3):
 x=32+i*153
 o.box(x,76,130,48,'读 W',GOLD);o.line(x+65,124,x+65,145)
 o.box(x,147,130,39,f'token {i+1}',BLUE)
o.text(250,220,'块验证：同一权重分块被多行复用',17,INK,True)
o.box(99,237,302,48,'读 W（共享）',GOLD)
for i in range(3):
 x=32+i*153
 o.line(250,285,x+65,314)
 o.box(x,316,130,39,f'候选行 {i+1}',GREEN)
o.done()
# Tape-and-fold toy scalar state
o=SVG('gguflash-rollback','Tape-and-fold：只提交有效前缀',398,500)
o.box(130,55,240,51,'已提交状态 S = 10',BLUE)
o.line(250,107,250,130)
o.text(250,148,'验证期间记录增量（标量类比）',17,MUT)
for i,(t,c) in enumerate([('A: +2',GREEN),('B: +3',GREEN),('C: +1',GREEN),('D: +5',GOLD)]):
 o.box(30+i*115,166,105,47,t,c)
o.text(428,236,'拒绝',17,ORANGE,True)
o.line(83,213,83,256,False);o.line(198,213,198,256,False);o.line(313,213,313,256,False)
o.path('M83 256 H313',False,TEAL);o.line(198,256,198,279)
o.box(32,281,332,59,['Fold：只重放 A/B/C','10 + 2 + 3 + 1 = 16'],GREEN)
o.text(250,379,'无需把错误 D 写进长期状态',17,MUT)
o.done()


# BrowSA: semantic boundaries, calibrated envelopes, physical pages and decode
o=SVG('browsa-chunks','逻辑分块：控件不应被固定页截断',345,500)
o.text(250,62,'示意网页 DOM 与对应 token 数',17,MUT,True)
o.box(25,77,450,76,['表单','输入框 A(6) · 按钮 B(4) · 说明 C(6)'],BLUE)
o.text(26,183,'每页固定 8 token：按钮 B 跨页',17,INK,True,'start')
colors=[BLUE,GREEN,GREY,GOLD,BLUE]
def brow_slots(order,lengths,x0,y0):
 pos=0
 for k in order:
  for i in range(lengths[k]):
   xx=x0+(pos%8)*18+(pos//8)*153
   o.block(xx,y0,17,30,'',colors[k])
   if i==0:o.text(xx+9,y0+20,'ABCDE'[k],13,INK,True)
   pos+=1
 for page in range(3):
  x=x0+page*153
  o.s.append(f'<rect x="{x-2}" y="{y0-2}" width="147" height="34" rx="3" stroke="{MUT}" stroke-width="1.4" fill="none"/>')
brow_slots([0,1,2,3,4],[6,4,6,4,4],22,197)
o.text(250,254,'语义选择：B 作为一个完整块',18,INK,True)
x=22
for k,l in enumerate([6,4,6,4,4]):
 w=18*l
 o.block(x,269,w-2,38,'ABCDE'[k]+f'({l})',colors[k]);x+=w+3
o.text(250,331,'边界在逻辑序列上确定，物理页另行布局',15,MUT)
o.done()
o=SVG('browsa-score','评分：中心不变，只修正宽度',387,500)
o.text(250,63,'简化算例：A=2，alpha=1',15,MUT,True)
for row,(name,c,w,k) in enumerate([('短块 A (2 token)',3,1,1),('长块 B (8 token)',2,4,0.25)]):
 y=91+row*130
 o.text(32,y,name,17,INK,True,'start')
 o.text(32,y+30,'原始',15,MUT,False,'start')
 o.block(100,y+13,c*42,27,str(c),BLUE)
 o.block(100+c*42,y+13,w*42,27,str(w),GOLD)
 o.text(112+(c+w)*42,y+31,f'= {c+w}',15,INK,True,'start')
 o.text(32,y+69,'校准',15,MUT,False,'start')
 o.block(100,y+52,c*42,27,str(c),BLUE)
 o.block(100+c*42,y+52,w*k*42,27,str(int(w*k)),GOLD)
 o.text(112+(c+w*k)*42,y+70,f'= {c+w*k:g}',15,TEAL,True,'start')
o.block(90,344,25,20,'',BLUE);o.text(120,359,'带符号中心 c',15,MUT,False,'start')
o.block(280,344,25,20,'',GOLD);o.text(310,359,'修正宽度 w',15,MUT,False,'start')
o.done()
o=SVG('browsa-packing','物理重排：选 B、E 所需的页',319,500)
colors=[GREY,GREEN,BLUE,GREY,GREEN]
for y,order,label,selected in [(105,[0,1,2,3,4],'自然顺序：读 3 页',{0,1,2}),(220,[1,4,0,2,3],'重排：只读 1 页',{0})]:
 o.text(25,y-24,label,19,INK,True,'start')
 brow_slots(order,[6,4,6,4,4],22,y)
 for p in range(3):
  x=20+p*153;o.text(x+73,y+53,f'页 {p}'+(' · 读' if p in selected else ' · 跳过'),15,TEAL if p in selected else MUT,p in selected)
o.text(250,301,'始终存 24 token / 3 页；绿色是被选块',15,MUT)
o.done()
o=SVG('browsa-flow','BrowSA：一次建立布局，每步选择',500,500)
o.box(48,54,404,54,['解析 prompt：语义块'],BLUE)
o.line(250,110,250,126)
o.box(48,129,404,57,['普通 Prefill：缓存原始 K/V'],BLUE)
o.line(250,188,250,204)
o.box(48,207,404,62,['极值摘要与距离聚类','重排物理页 · 保存逻辑映射'],GOLD)
o.line(250,271,250,293)
o.box(48,296,404,56,['Decode：按 KV 头计算校准分数'],GREEN)
o.line(250,354,250,371)
o.box(48,374,404,57,['预算内选块 → 去重页号','原 Query 对有效位置算注意力'],GREEN)
o.path('M452 403 L477 403 L477 325 L455 325',True,TEAL)
o.text(250,472,'生成的新 KV 追加，原 prompt 布局不重排',15,MUT)
o.done()

print('SVG diagrams:',len(list(D.glob('*.svg'))))

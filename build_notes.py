from pathlib import Path
from html import escape, unescape
import re, subprocess
from html.parser import HTMLParser
out=Path('dist')
out.mkdir(parents=True,exist_ok=True)
out.joinpath('favicon.svg').write_bytes(Path('favicon.svg').read_bytes())
base=Path('index.src.html').read_text()
style=base.split('<style>',1)[1].split('</style>',1)[0]
entries=re.findall(r'<article class="entry" id="([^"]+)" data-cat="([^"]+)"><div class="entryhead"><div><div class="tag">.*?</div><h3>(.*?) <span>(.*?)</span></h3><p class="english">(.*?)</p>',base,re.S)
assert entries, "No entries in the index"
meta={id:(unescape(cat),unescape(n),unescape(cn),unescape(en)) for id,cat,n,cn,en in entries}
def esc(v):return escape(v,quote=True)
index_css='''
.readmore{display:inline-flex;align-items:center;gap:6px;padding:8px 13px;background:var(--soft);border:1px solid var(--accent);border-radius:7px;font-weight:700;text-decoration:none;color:var(--accent);font-size:.9rem;margin:4px 0 1px}.entry h3 a{color:var(--ink);text-decoration:none}.entry h3 a:hover{text-decoration:underline}.compact-mode .readmore{margin-top:10px}.entry .memory{margin:12px 0}
'''
index=base.replace('</style>',index_css+'</style>')
index=re.sub(r'(<span id="count" aria-live="polite">)\d+ 个词条</span>',lambda m: f'{m.group(1)}{len(entries)} 个词条 · 点击详细讲解</span>',index).replace('忘记某个缩写时，不必重读整篇论文。','忘记某个缩写时，先在首页速查，需要深入时点击「详细讲解」，阅读独立图文教程。')
for id,cat,n,cn,en in entries:
 old=f'<h3>{n} <span>{cn}</span></h3>'
 new=f'<h3><a href="{id}.html">{n} <span>{cn}</span></a></h3>'
 assert old in index,id
 index=index.replace(old,new,1)
 # attach read-more beside each summary without nesting any link inside button
 start=f'<article class="entry" id="{id}"'
 pos=index.index(start); p=index.index('<div class="detail">',pos)
 index=index[:p]+f'<a class="readmore" href="{id}.html" aria-label="{esc(n)} 详细讲解">详细讲解 · 图文版</a>'+index[p:]
out.joinpath('index.html').write_text(index)
detail_css=style+'''
.detail-layout{max-width:1210px;margin:auto;display:grid;grid-template-columns:230px minmax(0,1fr);gap:24px;padding:24px 22px 80px}.detail-layout aside{padding:8px 8px 16px 0;top:18px}.sidebrand{font-size:1.05rem;font-weight:800;text-decoration:none}.sidebarhead{font-size:.8rem;color:var(--sub);font-weight:700;padding:10px 8px 2px}.detail-layout aside nav a{font-size:.84rem;line-height:1.5;padding:7px 9px}.currentlink{background:var(--soft);font-weight:700;color:var(--accent)!important}.article-shell{min-width:0}.bread{margin:0 0 15px;color:var(--sub);font-size:.9rem}.bread a{text-decoration:none}.article-hero{background:var(--hero);color:white;padding:28px 29px;border-radius:16px 16px 0 0}.article-hero .eyebrow{color:#a6dbce}.article-hero h1{font-size:clamp(1.7rem,3.6vw,2.65rem);line-height:1.24;margin:8px 0}.article-hero .alias{font-size:1rem;color:#c4e4e5;margin:0}.article-hero p{font-size:.95rem;margin:9px 0 0;color:#d4e7e7}.article-body{background:var(--panel);padding:22px clamp(19px,3vw,35px) 30px;border:1px solid var(--line);border-top:0;border-radius:0 0 16px 16px;box-shadow:var(--shadow);overflow-wrap:anywhere}.article-body h2{font-size:1.35rem;margin:1.85em 0 .55em;padding-top:.15em;line-height:1.45;color:var(--ink);scroll-margin-top:20px}.article-body h2:first-child{margin-top:.5em}.article-body h3{font-size:1.12rem;margin:1.4em 0 .5em;line-height:1.5;color:var(--accent)}.article-body p{margin:.8em 0;font-size:1rem;line-height:1.85}.article-body li{margin:.25em 0}.article-body ul,.article-body ol{padding-left:1.55em}.article-body strong{color:var(--ink)}.article-body hr{border:0;border-bottom:1px solid var(--line);margin:28px 0}.article-body figure{margin:20px 0 25px;padding:9px 9px 5px;background:var(--formula);border:1px solid var(--line);border-radius:12px;overflow:hidden}.article-body figure img{width:100%;height:auto;max-width:760px;display:block;margin:0 auto}.article-body figure figcaption{font-size:.85rem;text-align:center;color:var(--sub);line-height:1.6;padding:7px 8px}.article-body pre{padding:13px 15px;background:var(--formula);border:1px solid var(--line);border-radius:8px;overflow:auto;font: .92rem/1.6 ui-monospace,SFMono-Regular,Consolas,monospace;color:var(--ink)}.article-body code{font-size:.93em;background:var(--formula);padding:2px 4px;border-radius:5px}.article-body pre code{padding:0;background:none}.article-body .math.display,.article-body math[display=block],.article-body p:has(>math[display=block]:only-child){display:block;margin:15px 0;padding:12px 8px;background:var(--formula);border-radius:8px;overflow-x:auto;max-width:100%;text-align:center;font-size:1.1rem;overflow-wrap:normal}.article-body math{font-size:1.03em}.article-body .article-table{border:1px solid var(--line);border-radius:10px;overflow:auto;margin:16px 0}.article-body table{min-width:0;width:100%}.article-body th,.article-body td{padding:10px 12px;font-size:.93rem;vertical-align:top}.article-body td:first-child{white-space:normal}.article-body table td p,.article-body table th p{margin:0;font-size:inherit;line-height:1.65}.article-body table strong{font-weight:700}.article-nav{display:grid;grid-template-columns:1fr 1fr;gap:9px;margin:19px 0 0}.article-nav a{display:block;padding:12px 15px;border:1px solid var(--line);border-radius:10px;background:var(--panel);text-decoration:none;font-size:.95rem;font-weight:700}.article-nav small{display:block;color:var(--sub);font-size:.8rem;font-weight:500}.mobiletoc{display:none}.mobiletoc details{background:var(--panel);border:1px solid var(--line);border-radius:9px;margin:10px 0;padding:10px 13px}.mobiletoc summary{font-weight:700;cursor:pointer;color:var(--accent)}.mobiletoc nav{display:grid;margin-top:8px;gap:5px}.mobiletoc a{font-size:.9rem;text-decoration:none;padding:2px}.article-body a{overflow-wrap:anywhere}
@media(max-width:800px){.detail-layout{display:block;padding:12px 12px 58px}.detail-layout aside{display:none}.article-hero{padding:22px 18px}.article-body{padding:16px 16px 22px}.article-body h2{font-size:1.25rem}.article-body p{line-height:1.75}.article-body .article-table table{min-width:420px}.mobiletoc{display:block}.article-body figure{overflow:auto;padding:5px}.article-body figure img{min-width:500px}.article-body figure img[src="diagrams/gqa.svg"],.article-body figure img[src="diagrams/mqa.svg"],.article-body figure img[src^="diagrams/lastkv-"],.article-body figure img[src^="diagrams/dflash-"],.article-body figure img[src^="diagrams/gguflash-"],.article-body figure img[src^="diagrams/browsa-"]{min-width:0;max-width:500px}.article-body figure figcaption{position:sticky;left:0;text-align:left}.article-nav{gap:7px}.article-nav a{font-size:.85rem;padding:9px}}
'''
out.joinpath('detail.css').write_text(detail_css)
for i,(id,cat,n,cn,en) in enumerate(entries):
 path=Path('notes')/(id+'.md'); assert path.is_file()
 # pandoc native mathml; all Local assets no npm/CDN. Inline/display math includes \( \) and \[ \].
 cp=subprocess.run(['pandoc','--from=markdown+tex_math_single_backslash+tex_math_dollars+implicit_figures-yaml_metadata_block-simple_tables-multiline_tables-grid_tables','--to=html5','--mathml',str(path)],check=True,text=True,capture_output=True)
 if cp.stderr:print(id,'pandoc:',cp.stderr[:500])
 body=cp.stdout
 # Keep source Markdown navigable on GitHub while preserving portable links in the built Site.
 body=body.replace('src="../dist/diagrams/', 'src="diagrams/')
 body=body.replace('href="../dist/index.html', 'href="index.html')
 body=re.sub(r'href="([a-z0-9-]+)\.md(#[^"]*)?"',lambda m: f'href="{m.group(1)}.html{m.group(2) or ""}"',body)
 toc=[]
 def section(m):
  txt=m.group(2); slug='section-'+str(len(toc)+1)
  toc.append((slug,re.sub('<[^>]+>','',txt)))
  return f'<h2 id="{slug}">{txt}</h2>'
 body=re.sub(r'<h2\s+id="([^"]*)">(.*?)</h2>',section,body,flags=re.S)
 if len(toc)<4:raise RuntimeError(f'{id}: not enough sections {toc}')
 body=re.sub(r'<table>(.*?)</table>',r'<div class="article-table"><table>\1</table></div>',body,flags=re.S)
 body=body.replace('<hr />','<hr>')
 toc_html=''.join(f'<a href="#{sec}">{txt}</a>' for sec,txt in toc)
 topic_list=''.join(f'<a class="{"currentlink" if q[0]==id else ""}" href="{q[0]}.html">{q[2]}</a>' for q in entries)
 prev=entries[i-1] if i else None; nxt=entries[i+1] if i+1<len(entries) else None
 def navlink(q,prefix):
  return f'<a href="{q[0]}.html"><small>{prefix}</small>{q[2]} · {q[3]}</a>' if q else '<a href="index.html#catalog"><small>词条索引</small>返回首页</a>'
 fmt=f'''<!DOCTYPE html><html lang="zh-CN"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{n} · {cn} 详解 | 大模型优化技术速查</title><link rel="icon" type="image/svg+xml" href="favicon.svg"><link rel="stylesheet" href="detail.css"></head><body id="top"><div class="detail-layout"><aside><a class="sidebrand" href="index.html">LLM / 技术速查</a><div class="sidebarhead">本页目录</div><nav aria-label="本页章节">{toc_html}</nav><div class="sidebarhead">其它词条</div><nav aria-label="技术词条">{topic_list}</nav></aside><main class="article-shell"><p class="bread"><a href="index.html#catalog">技术速查手册</a> / {cat} / {n}</p><header class="article-hero"><div class="eyebrow">{cat} · 图文详解</div><h1>{n}：{cn}</h1><p class="alias">{en}</p><p>阅读路径：问题背景 · 工作原理 · 公式与实例 · 性能取舍 · 原始资料</p></header><div class="mobiletoc"><details><summary>本页目录（{len(toc)} 节）</summary><nav>{toc_html}</nav></details></div><article class="article-body">{body}</article><nav class="article-nav" aria-label="相邻词条">{navlink(prev,'上一篇')}{navlink(nxt,'下一篇')}</nav><footer>技术手册 · 2027-01-01 · 图示为解释性简化，公式估算不代表实测性能。<a href="index.html"> 返回速查首页</a></footer></main></div><a class="top" href="#top">回到顶部</a></body></html>'''
 out.joinpath(id+'.html').write_text(fmt)
 print(id, len(toc),'sections;',len(body),'characters;', body.count('<math'),'formulas')

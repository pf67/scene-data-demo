"""Standalone comparison sheet with the unedited, post-export GLB renders."""
from html import escape
from pathlib import Path


def make_gallery(folder: Path, report: dict):
    import json
    geom = report["geometry"]
    names = [f"view_{i:03d}.jpg" for i in range(24)] + ["street.jpg", "top.jpg"]
    labels = [f"{i*15:03d}°" for i in range(24)] + ["街景", "俯视"]
    principal = {0: "正向", 6: "右侧", 12: "背面", 18: "左侧"}
    thumbs = "".join(
        f'<button data-id="{i}" aria-label="查看 {label}"><img src="orbit/{file}" alt="{label}">'
        f'<small>{label} {principal.get(i, "")}</small></button>'
        for i, (file, label) in enumerate(zip(names, labels))
    )
    stats = [
        ("闭合建筑", f'{geom["closed"]} / {geom["buildings"]}'),
        ("实体窗洞", f'{geom["openings"].get("window", 0):,}'),
        ("立体车辆", str(geom["objects"].get("parked_cars", 0))),
        ("树木", str(geom["objects"].get("trees", 0))),
        ("三角面", f'{geom["triangles"]:,}'),
    ]
    notes = []
    percentages = []
    review = ""
    if "fidelity" in report:
        from building_review import publish
        publish(folder,report)
        f=report["fidelity"]
        percentages=[[round(r["local"]*100,1),round(r["same_building"]*100,1),round(r["away_from_input"]*100,1)]
                     for r in f["angular"]["views"]]
        roof=f["roof_evidence"]
        stats.extend([("屋顶重合度中位数",f"{roof['median']:.3f}" if roof["count"] else "无外部轮廓"),
                      ("本墙取色",str(f["surface_summary"]["wall_outcomes"].get("local",0)))])
        review='<a href="buildings.html">逐栋核对原图、屋面轮廓与墙面</a>　<span id="evidence"></span>'
        notes.append('<a href="repair_plan.json">逐栋修正清单</a>')
        if report.get("errors"):
            notes.append("未通过的检查　"+escape("、".join(report["errors"])))
        else:
            notes.append('当前只通过指定的自动检查，照片级真实感未经确认。')
        notes.append("本墙取色、借用同栋、仅用基础材质的主外墙分别有 "+
                     "、".join(str(f["surface_summary"]["wall_outcomes"].get(k, 0))
                              for k in ("local","same_building","base"))+" 面。")
        for key,values in {**f["fit_views"],**f["holdouts"]}.items():
            role="只作验收" if key in f["holdouts"] else "用于建模"
            source="合成" if values["provenance"]=="synthetic" else "声明实拍"
            notes.append(f'<a href="qc/{escape(key)}_compare.png">{source}机位 {escape(key)} · {role} · 明暗相关 {values["luma_corr"]:.3f}</a>')
    tiles = "".join(f'<div><small>{k}</small><b>{v}</b></div>' for k,v in stats)
    if "weak_vehicle_evidence" in report.get("warnings", []):
        notes.append("未使用车辆框，请检查路面残影与漏检。")
    if "explicit_vehicle_annotations" in report.get("warnings", []):
        notes.append("车辆使用与原图逐像素匹配的外部检测框。")
    if (folder / "qc" / "01_ref_compare.png").exists():
        notes.append('<a href="qc/01_ref_compare.png">核对原机位和照片</a>')
    notes.append('<a href="report.json">完整检查数据</a>')
    markup = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>三维建筑 · 导出检查</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#10161c;color:#e9eef1;font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif}
main{width:min(1380px,96%);margin:auto;padding:25px 0 50px}header,nav,.metrics{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
header{justify-content:space-between}h1{font-size:clamp(22px,3vw,34px);margin:2px 0}small,footer{color:#afbcc5}
.tag{color:#93e0bb;border:1px solid #366353;border-radius:30px;padding:4px 12px}
section{display:grid;grid-template-columns:2fr 1fr;gap:14px;margin-top:18px}figure{margin:0}img{display:block;width:100%}
#main{aspect-ratio:1.6;object-fit:contain;background:#090e12;border-radius:10px}
nav{margin-top:10px}button{font:inherit;color:inherit;background:#202e3a;border:1px solid #314453;border-radius:6px;padding:5px 11px;cursor:pointer}
button:hover,button:focus-visible{border-color:#8accc7}output{color:#8fe4ce;font-weight:600;min-width:56px}
input{flex:1;accent-color:#80d4be;min-width:100px}
#frames{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:6px;align-content:start}
#frames button{overflow:hidden;padding:0;border:2px solid transparent}#frames img{aspect-ratio:1.6}#frames small{font-size:11px}
#frames [aria-current=true]{border-color:#8de6c9;background:#245141}
.metrics{margin:20px 0;justify-content:space-around;background:#19232d;border-radius:10px;padding:12px}
.metrics b{display:block;font-size:21px;font-variant-numeric:tabular-nums}a{color:#93e0bb;margin-right:16px}
@media(max-width:900px){section{display:block}#frames{margin-top:15px;grid-template-columns:repeat(5,1fr)}}
</style>
<main>
<header><div><small>PHOTO 3D　 /　 GLB　 ·　 24 + 2</small><h1>环绕检查</h1></div><span class="tag">导出检查通过 · 待目视复核</span></header>
<p>@REVIEW@</p>
<section><figure><img id="main" src="orbit/view_000.jpg" alt="当前机位">
<nav><button id="prev" aria-label="上一个角度">←</button><output>000°</output>
<input aria-label="环绕角度" type="range" min="0" max="23" step="1" value="0"><button id="next" aria-label="下一个角度">→</button>
<button id="cycle">自动旋转</button><a id="raw" href="orbit/view_000.jpg">原尺寸</a></nav>
<p>选择缩略图、拖动滑块或用左右方向键。逐一查看两侧、背面及街道上的车轮、门窗进深、穿插和地面残影。</p>
</figure><div id="frames">@FRAMES@</div></section>
<div class="metrics">@STATS@</div>
<footer>每 15° 一张，同一份 GLB、固定光源与镜头。环绕正向与原照片机位的距离不同。单图未拍到的立面、物体朝向与尺寸为推断。<br>
@NOTES@<br><small>GLB SHA-256　@HASH@</small></footer></main>
<script>
const $=q=>document.querySelector(q),frames=Array.from(document.querySelectorAll('#frames button'));
const coverage=@VALUES@;
let at=0,timer;
function show(i){at=i;const im=frames[i].querySelector('img');$('#main').src=im.src;$('#main').alt=im.alt;$('#raw').href=im.src;
if($('#evidence'))$('#evidence').textContent=coverage[i]?'主外墙投影中，本墙取色 '+coverage[i][0]+'%，借用同栋 '+coverage[i][1]+'%，背向原机位 '+coverage[i][2]+'%。':'补充视角，单独核对细节。';
$('output').textContent=im.alt;if(i<24)$('input').value=i;frames.forEach((b,k)=>b.setAttribute('aria-current',k===i));}
function step(d){show(at>=24?0:(24+at+d)%24)}
function stop(){clearInterval(timer);timer=null;$('#cycle').textContent='自动旋转'}
frames.forEach((b,i)=>b.onclick=()=>{stop();show(i)});
$('#prev').onclick=()=>{stop();step(-1)};$('#next').onclick=()=>{stop();step(1)};
$('input').oninput=e=>{stop();show(+e.target.value)};
$('#cycle').onclick=()=>{if(timer)return stop();timer=setInterval(()=>step(1),600);$('#cycle').textContent='暂停'};
document.onkeydown=e=>{if(e.target.tagName==='INPUT')return;if(['ArrowLeft','ArrowRight'].includes(e.key)){stop();step(e.key==='ArrowLeft'?-1:1)}};
show(0);
</script></html>"""
    html = (markup.replace("@FRAMES@", thumbs).replace("@STATS@", tiles)
            .replace("@VALUES@", json.dumps(percentages)).replace("@REVIEW@",review)
            .replace("@HASH@", escape(geom["sha256"])).replace("@NOTES@", "　".join(notes)))
    if report.get("errors"):
        html = html.replace("导出检查通过 · 待目视复核", "本轮未通过验收 · 仅供排查")
        html = html.replace("#93e0bb;border:1px solid #366353","#ffbf80;border:1px solid #9c5024")
    (folder / "index.html").write_text(html, encoding="utf-8")

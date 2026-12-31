"""Create the camera-space inspection guide and a machine-readable repair queue. No external assets."""
from __future__ import annotations
import json


def collect(folder, report):
    import numpy as np
    from projection import project, roof_planes
    from fidelity import read
    from revisit import priorities
    spec=read(folder/"village_spec.json")
    camera=spec["cameras"][0]
    surface=read(folder/"surface_evidence.json")
    faces={(s["building"],s["edge"]):s for s in surface["faces"] if s["edge"]>=0}
    survey=read(folder/"survey.json")
    score=report["fidelity"]["roof_evidence"]
    raw=report["fidelity"].get("raw_roof_evidence")
    marks={m["id"]:m["polygon"] for m in survey["roofs"]}
    paired={r["building"]:r for r in score["rows"] if r["building"]}
    from shapely.geometry import Polygon
    from shapely import STRtree
    layout = spec["layout_fit"]
    plans = [Polygon(b["footprint_xz"]) for b in spec["buildings"]]
    lookup = STRtree(plans)
    changes = layout["changed"]
    restored = {r["building"]:r for r in layout.get("recovered",[])}
    joins = {r["building"]:r for r in layout.get("joined",[])}
    result=dict(source_sha256=survey['source_sha256'],size=survey['size'],survey_source=survey['source'],
                facade_revision=spec.get("detail_evidence",{}).get("facade_revision"),
                errors=report["errors"], orbit_checked="angular" in report["fidelity"],
                weak_angles=report["fidelity"].get("angular",{}).get("weak_angles",[]),
                capture_priorities=priorities(report["fidelity"].get("angular", {})),
                roof_grouping=report["fidelity"].get("roof_grouping"),
                raw_overlap=raw.get("median") if raw else None, grouped_overlap=score.get("median"),
                unmatched=[q["id"] for q in score["rows"] if not q["building"]],buildings=[])
    for pos,b in enumerate(spec["buildings"]):
        k=b["id"]
        projected=[]
        for plane in roof_planes(b):
            uv,z=project(plane,camera)
            if z.min()>.1:
                projected.append(uv.round(2).tolist())
        point,z=project(np.asarray(b["points_3d"]),camera)
        match=paired.get(k,{})
        change = changes.get(k,{})
        nearby = set()
        if change or k in restored or k in joins:
            areas = [plans[pos]]
            if change.get("old"):
                areas.append(Polygon(change["old"]))
            for plan in areas:
                nearby.update(spec["buildings"][int(i)]["id"] for i in
                              lookup.query(plan,predicate="dwithin",distance=3.) if i!=pos)
        row=dict(id=k, projected_roof=projected, eaves=point.round(2).tolist() if z.min()>.1 else [],
                 adjustment=change or restored.get(k), joined=joins.get(k), affected_neighbors=sorted(nearby),
                 height_source=b.get("height_source"),profile_source=b.get("roof_profile_source"),
                 assigned=b.get('roof_observation'),best_reference=match.get('id'),
                 reference_polygon=marks.get(match.get('id')),iou=match.get('iou'),
                 height_m=b['height_m'],ridge_rise=b['ridge_rise'],stories=b['stories'],walls=[])
        for i,w in enumerate(b["walls"]):
            face=faces.get((k,i),{})
            row["walls"].append(dict(edge=i,role=w["role"],swatch=w["swatch"],
                source=face.get("outcome","unknown"),reason=face.get("reason","unknown"),
                measurements=face.get("samples",[]),votes=face.get("sources",{}),
                opening_source=w.get('opening_evidence','rule'),depth_offset_m=face.get('offset_m',0.),
                depth_gap_m=face.get('raw_median_m'),length_m=w["length_m"]))
        if not projected:
            row['priority']="out_of_view"
        elif row["iou"] is not None and row["iou"]<.5:
            row['priority']="review_outline"
        elif not any(w["source"]=="local" for w in row["walls"]):
            row['priority']="review_material"
        else:
            row['priority']="review_details"
        result["buildings"].append(row)
    result["buildings"].sort(key=lambda b: (b["priority"]!="review_outline", b["iou"] if b["iou"] is not None else 1.,b["id"]))
    return result


def publish(folder,report):
    from stages import save
    plan=collect(folder,report)
    save(folder/"repair_plan.json",plan)
    # Only numeric coordinates and validated IDs are embedded. All labels use textContent.
    payload=json.dumps(plan,ensure_ascii=True,allow_nan=False).replace("<","\\u003c")
    markup="""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' file: data:">
<title>按楼栋检查照片与模型</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#0f1c23;color:#e5eff3;font:15px/1.7 system-ui,"Microsoft YaHei",sans-serif}
main{width:min(1600px,96%);margin:22px auto}h1{font-size:clamp(22px,2.4vw,32px);margin:5px 0 8px}a{color:#85ddc5}
p{margin:.5em 0;color:#b4c9d2}nav{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin:16px 0}
button,select{background:#1c3642;color:inherit;padding:7px 12px;border:1px solid #53707f;border-radius:5px;font:inherit;cursor:pointer}
button[aria-pressed=true]{background:#83d9c3;color:#152e36}button:focus-visible,select:focus-visible{outline:3px solid #efbd80}
section{display:grid;grid-template-columns:minmax(0,1fr) minmax(320px,31%);gap:20px;align-items:start}
figure{margin:0;position:relative}figure img,svg{display:block;width:100%}svg{position:absolute;inset:0;height:100%;pointer-events:none}
polygon,line{vector-effect:non-scaling-stroke;fill:none;stroke-width:2.1px}
text{fill:white;stroke:#192d37;stroke-width:3px;paint-order:stroke;font-weight:bold}
aside{padding:15px;background:#172d38}small{color:#b4c9d2}table{width:100%;border-collapse:collapse}td,th{border-bottom:1px solid #42606e;font-size:13px;padding:7px 3px;text-align:left}
#building{min-width:190px;max-width:100%}.cyan{color:#77f3d6}.gold{color:#ffbb62}
@media(max-width:940px){section{display:block}aside{margin-top:18px}}
</style></head><body><main><a href="index.html">返回环绕检查</a>
<h1>逐栋核对屋顶与墙面</h1><p>选择楼栋，切换照片和同机位模型。橙色为模型屋面，绿色为最匹配的外部轮廓。数字为从该端出发的墙边编号。</p>
<nav><button id="prev">上一栋</button><select id="building" aria-label="选择建筑"></select><button id="next">下一栋</button>
<button id="photo" aria-pressed="true">原照片</button><button id="render" aria-pressed="false">渲染图</button>
<label><input id="outline" type="checkbox" checked>显示轮廓</label></nav>
<section><figure><img id="view" src="ref_clean.png" alt="当前场景的原机位"><svg id="drawing" aria-label="建筑轮廓"></svg></figure>
<aside><strong id="name"></strong><p id="facts"></p><table><thead><tr><th>边</th><th>取色</th><th>原因</th><th>长度</th></tr></thead><tbody></tbody></table>
<p id="match"></p><small>本墙表示通过局部颜色检查，不代表每个像素有照片依据。推断部分需要补拍或复核。</small>
<p><a href="repair_plan.json">逐栋修正清单</a>　<a href="surface_evidence.json">取色依据</a></p></aside></section>
<p id="summary"></p>
<section id="needs" hidden style="display:none"><div><h2>优先复查这些墙</h2><p>按环绕图的角度定位，点墙号切换楼栋。建议从能看清墙面的相邻位置补拍。遮挡和材质仍需核实。</p><div id="targets"></div></div></section></main>
<script type="application/json" id="plan">__PLAN__</script>
<script>
const el=id=>document.getElementById(id),plan=JSON.parse(el("plan").textContent),list=plan.buildings;
const causes={accepted:"通过",not_visible:"机位不足",depth_or_occlusion:"深度或遮挡",brightness:"亮度",chroma:"偏色",colour_spread:"色差过大",swatch_distance:"材料偏差",unknown:"未采样"};
const methods={base:"基础材质",same_building:"借用同栋",local:"本墙",unknown:"待查"};
const ns="http://www.w3.org/2000/svg",svg=el("drawing"),menu=el("building");
svg.setAttribute("viewBox","0 0 "+plan.size.join(" "));svg.setAttribute("preserveAspectRatio","none");
function draw(tag,attrs,content=""){const p=document.createElementNS(ns,tag);for(const [k,v] of Object.entries(attrs))p.setAttribute(k,v);p.textContent=content;svg.appendChild(p)}
list.forEach((b,i)=>{const opt=document.createElement("option");opt.textContent=b.id+(b.iou==null?" · 无外部轮廓":" · "+b.iou.toFixed(3));opt.value=i;menu.appendChild(opt)});
function show(index){
 menu.selectedIndex=(index+list.length)%list.length;const b=list[menu.selectedIndex];svg.replaceChildren();
 if(b.reference_polygon)draw("polygon",{points:b.reference_polygon.join(" "),stroke:"#77f3d6"});
 for(const q of b.projected_roof)draw("polygon",{points:q.join(" "),stroke:"#ffbb62"});
 b.eaves.forEach(([x,y],i)=>draw("text",{x,y,"font-size":plan.size[0]/90},i));
 el("name").textContent=b.id+"　"+(b.iou==null?"无对照轮廓":"重合度 "+b.iou.toFixed(3));
 el("facts").textContent="推断或指定 "+b.stories+" 层，檐高 "+b.height_m.toFixed(2)+" 米，屋脊起高 "+b.ridge_rise.toFixed(2)+" 米";
 const linked=b.affected_neighbors.length?"　附近需复查 "+b.affected_neighbors.join("、"):"";
 el("match").textContent="选址依据 "+(b.assigned||"未指定")+"  /  复核匹配 "+(b.best_reference||"无")+linked;
 const grid=document.querySelector("tbody");grid.replaceChildren();
 for(const w of b.walls){let row=grid.insertRow();for(const val of [w.edge,methods[w.source],w.role==="party_wall"?"共墙":causes[w.reason]||w.reason,w.length_m.toFixed(1)+" m"])row.insertCell().textContent=val}
}
menu.onchange=()=>show(menu.selectedIndex);el("next").onclick=()=>show(menu.selectedIndex+1);el("prev").onclick=()=>show(menu.selectedIndex-1);
el("outline").onchange=()=>svg.style.display=el("outline").checked?"block":"none";
for(const id of ["photo","render"])el(id).onclick=()=>{el("view").src=id==="photo"?"ref_clean.png":"qc/01_ref_raw.png";for(const k of ["photo","render"])el(k).setAttribute("aria-pressed",k===id)};
el("summary").textContent=(plan.orbit_checked?"需复查的低取色角度（度） "+(plan.weak_angles.join("、")||"无")+"。":"该轮还没有通过环绕检查。")+" 未匹配轮廓 "+plan.unmatched.length+" 个。";
if(plan.facade_revision){
 el("summary").textContent+=" 其中有 "+plan.facade_revision.walls.length+" 面墙采用单独复核的门窗或材质。";
}
if(plan.roof_grouping){
 el("summary").textContent+=" 机器轮廓重合度中位数，分组前 "+plan.raw_overlap.toFixed(3)+"，分组后 "+plan.grouped_overlap.toFixed(3)+"。合并 "+plan.roof_grouping.joined.length+" 片，另列 "+plan.roof_grouping.set_aside.length+" 片。两种分数均为同图对照。";
}
if(plan.capture_priorities.length){
 el("needs").hidden=false;el("needs").style.display="block";
 for(const view of plan.capture_priorities){
  const group=document.createElement("nav");
  group.textContent=view.degrees+"°";
  for(const wall of view.walls){
   const button=document.createElement("button");
   button.textContent=wall.building+" · 边 "+wall.edge+" · "+(100*wall.fraction).toFixed(1)+"%";
   button.title="该角度可见外墙中的投影面积占比，"+(causes[wall.reason]||wall.reason);
   button.onclick=()=>{show(list.findIndex(b=>b.id===wall.building));el("building").focus()};
   group.appendChild(button);
  }
  el("targets").appendChild(group);
 }
}
if(list.length)show(0);
</script></body></html>"""
    if plan["errors"] and not plan["orbit_checked"]:
        markup=markup.replace('<a href="index.html">返回环绕检查</a>',
                              '<strong id="failure">本轮未通过验收，请查看 report.json</strong>')
    (folder/"buildings.html").write_text(markup.replace("__PLAN__",payload),encoding="utf8")

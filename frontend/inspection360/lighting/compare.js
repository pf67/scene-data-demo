const el = selector => document.querySelector(selector);
const presets = {
  day: ['晴昼','对照白墙、树冠和屋檐。阳光从侧面照入，屋顶和墙面的明暗随朝向变化。'],
  sunset: ['日落','低角度暖光在窗沿和金属上形成高光，阴影向街道另一侧延伸。'],
  overcast: ['阴天','厚云削弱直射光。留意暗部和墙根的明暗层次，以及远处树木的轮廓。'],
  rain: ['雨天','比较路面与白墙的亮度。切换到街道机位，可见积水中的建筑倒影和雨丝。'],
  snow: ['雪天','朝上的屋顶、车顶和灌木开始积雪。村庄的路肩积雪较厚，通行处保留轮迹。'],
  night: ['夜景','窗户分户点亮，玻璃与窗框分别受光。村庄现有电杆上的灯头把光投向路面。'],
  'rain-night': ['雨夜','路灯、窗户和车辆的反射随水洼分布改变。打开实时模型后拖动视角查看倒影。']
};
const views = { village: '村庄航拍', street: '村庄街道', estate: '街区航拍', lane: '街区街道' };
let mode = 'rain', view = 'village';
const range = el('input'), fig = el('figure');
range.oninput = () => {
  fig.style.setProperty('--split', range.value + '%');
  el('#before').hidden = range.value < 12;
  el('#after').hidden = range.value > 88;
};
function group(parent, data, select) {
  for (const [key, value] of Object.entries(data)) {
    const button=document.createElement('button');
    button.textContent = Array.isArray(value) ? value[0] : value;
    button.dataset.key = key;
    button.onclick = () => { select(key); draw(); };
    el(parent).append(button);
  }
}
group('#presets', presets, key => { mode = key; if (mode === 'rain-night') view = 'street'; });
group('#views', views, key => { view = key; if(view !== 'street' && mode === 'rain-night') mode = 'rain'; });
function draw() {
  const side = view === 'village', low = view === 'street' || view === 'lane';
  document.querySelectorAll('nav button').forEach(b => b.setAttribute('aria-pressed', b.dataset.key === mode));
  document.querySelectorAll('#views button').forEach(b => b.setAttribute('aria-pressed', b.dataset.key === view));
  el('#now').src = view + '-' + mode + '.png';
  el('#now').alt = views[view] + presets[mode][0] + '新版';
  if (side) {
    el('#old').src = 'before-' + mode + '.png';
    el('#old').alt = views[view] + presets[mode][0] + '旧版';
  }
  for (const n of ['#old','#before','.rail','input']) el(n).hidden = !side;
  el('#after').textContent = side ? '优化后' : views[view];
  el('#after').hidden = false;
  if (side) range.oninput();
  el('h2').textContent = views[view] + ' · ' + presets[mode][0];
  el('#explain').textContent = presets[mode][1];
  el('#extra').textContent = side && mode === 'snow' ? '旧版采用阴天光照开启降雪，新版采用雪天预设。' : '';
  el('#help').textContent = side ? '左右拖动分界线，或用方向键对比同一机位的新旧画面。' : '当前展示新版。选择村庄航拍可拖动对比新旧效果。';
  const code = view === 'village' || view === 'street' ? 'VILLAGE_BLENDER' : 'UK_VILLAGE_HD';
  el('#view').href = (location.protocol === 'file:' ? 'http://127.0.0.1:8090' : '') +
    '/?route=blender&scene=' + code + '&lighting=' + mode + (low ? '&view=street' : '');
}
draw();

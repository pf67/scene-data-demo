// The build supplies only scenes that have all 24 rendered views.
const element = (selector) => document.querySelector(selector);
const viewer = element(".viewer");
const slider = element("input");
const frame = element("img");
const play = element("#play");
let current, timer, drag;
let index = Number(slider.value);

function source(i) {
  return current.site + "/orbit/view_" + String(i).padStart(3, "0") + ".jpg";
}

function pause() {
  clearInterval(timer);
  timer = undefined;
  play.textContent = "自动环绕";
}

function move(i) {
  index = (Math.round(i) % 24 + 24) % 24;
  const angle = index * 15 + "°";
  frame.src = source(index);
  frame.alt = current.label + " " + angle + " 三维渲染";
  slider.value = index;
  element("output").textContent = angle;
  slider.setAttribute("aria-valuetext", angle);
  document.querySelectorAll("[data-n]").forEach(button =>
    button.setAttribute("aria-pressed", Number(button.dataset.n) === index));
}

function show(scene) {
  pause();
  current = scene;
  move(index);
  const host = location.protocol === "file:" ? "http://127.0.0.1:8090" : "";
  element("#editor").href = host + "/?route=blender&scene=" + encodeURIComponent(scene.code);
  element("#street").hidden = !scene.hasStreet;
  element("#street").href = scene.site + "/qc/07_street_level.png";
  element("#counts").textContent = [
    [scene.buildings, " 栋主体建筑"], [scene.annexes, " 栋附属建筑"],
    [scene.cars, " 辆车"], [scene.trees, " 棵树"],
  ].filter(([count]) => count > 0).map(([count, unit]) => count + unit).join(" · ");
  document.querySelectorAll("[data-site]").forEach(button =>
    button.setAttribute("aria-pressed", button.dataset.site === scene.site));
  for (let i = 0; i < 24; i++) new Image().src = source(i);
}

for (const scene of scenes) {
  const button = document.createElement("button");
  button.textContent = scene.label;
  button.dataset.site = scene.site;
  button.onclick = () => show(scene);
  element("#sites").append(button);
}
viewer.onpointerdown = event => {
  pause();
  viewer.setPointerCapture(event.pointerId);
  drag = { x: event.clientX, index };
};
viewer.onpointermove = event => {
  if (drag) move(drag.index + (drag.x - event.clientX) * 24 / viewer.clientWidth);
};
viewer.onlostpointercapture = () => { drag = undefined; };
document.querySelectorAll("[data-n]").forEach(button => {
  button.onclick = () => { pause(); move(Number(button.dataset.n)); };
});
slider.oninput = () => { pause(); move(Number(slider.value)); };
element("#next").onclick = () => { pause(); move(index + 1); };
element("#prev").onclick = () => { pause(); move(index - 1); };
play.onclick = () => {
  if (timer) return pause();
  play.textContent = "暂停环绕";
  timer = setInterval(() => move(index + 1), 480);
};
document.onkeydown = event => {
  if (event.target === slider || !["ArrowLeft", "ArrowRight"].includes(event.key)) return;
  event.preventDefault();
  pause();
  move(index + (event.key === "ArrowLeft" ? -1 : 1));
};
show(scenes[0]);

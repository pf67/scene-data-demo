import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";
import type { Plugin } from "vite";

// Only publish the listed demo renders. Build logs, source photos, .blend files
// and other local reconstruction products must stay out of the web root.
const samples = [
  { site: "estate", label: "英伦街区", code: "UK_VILLAGE_HD" },
  { site: "village", label: "村庄", code: "VILLAGE_BLENDER" },
];
const frames = Array.from({ length: 24 }, (_, i) => "orbit/view_" + String(i).padStart(3, "0") + ".jpg");
const street = "qc/07_street_level.png";
const conditions = ["day", "sunset", "overcast", "rain", "snow", "night"];
const lightingFrames = ["before", "village", "street", "estate", "lane"]
  .flatMap(view => conditions.map(weather => view + "-" + weather + ".png"))
  .concat("street-rain-night.png");

export function inspectionGallery(): Plugin {
  return {
    name: "inspection-gallery",
    apply: "build",
    generateBundle() {
      // Rebuild the local comparison only when every matched frame exists.
      // Never copy arbitrary capture folders or scripts from the QA output.
      const comparison = resolve(import.meta.dirname, "../../artifacts/lighting-qa/comparison");
      if (lightingFrames.every(file => existsSync(resolve(comparison, file)))) {
        for (const file of [...lightingFrames, "index.html", "compare.js"]) {
          const dir = file.endsWith(".png") ? comparison : resolve(import.meta.dirname, "lighting");
          this.emitFile({ type: "asset", fileName: "lighting/" + file, source: readFileSync(resolve(dir, file)) });
        }
      }
      const scenes = [];
      const emit = (name: string, source: string | Buffer) =>
        this.emitFile({ type: "asset", fileName: "360/" + name, source });
      for (const sample of samples) {
        const dir = resolve(import.meta.dirname, "../../artifacts/orbit360", sample.site);
        const manifest = resolve(dir, "orbit/views.json");
        if (!existsSync(manifest)) continue;
        // A partial render or a different angular step would mislabel the side views.
        try {
          const views = JSON.parse(readFileSync(manifest, "utf8"));
          if (!Array.isArray(views) || views.length !== frames.length || !frames.every((file, i) =>
            views[i]?.degrees === i * 15 && "orbit/" + views[i].filename === file && existsSync(resolve(dir, file))
          )) throw new Error("需要 24 张间隔 15° 的环绕图");
        } catch (error) {
          this.warn("跳过 " + sample.label + " 的环绕预览，" + String(error));
          continue;
        }
        const hasStreet = existsSync(resolve(dir, street));
        for (const file of hasStreet ? [...frames, street] : frames) {
          emit(sample.site + "/" + file, readFileSync(resolve(dir, file)));
        }
        const info = resolve(import.meta.dirname, "../../assets/scene_meshes", sample.code + ".json");
        const meta = existsSync(info) ? JSON.parse(readFileSync(info, "utf8")) : {};
        const counts = meta.modeled_objects;
        scenes.push({ ...sample, hasStreet, buildings: meta.building_count, cars: counts?.parked_cars,
          trees: counts?.trees, annexes: counts?.outbuildings });
      }
      if (!scenes.length) return;
      emit("index.html", readFileSync(resolve(import.meta.dirname, "index.html")));
      emit("preview.js", "const scenes = " + JSON.stringify(scenes) + ";\n" +
        readFileSync(resolve(import.meta.dirname, "preview.js"), "utf8"));
    },
  };
}

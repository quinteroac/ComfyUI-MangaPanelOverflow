from pathlib import Path

import cv2
import numpy as np
import torch
from shapely.geometry import Polygon, box
from ultralytics import YOLO

import folder_paths
from comfy_api.latest import ComfyExtension, io


def panel_mask(panel, ink):
    mask = np.zeros(ink.shape, np.uint8)
    if panel.area < 0.9 * panel.envelope.area:
        parts = panel.geoms if panel.geom_type == "MultiPolygon" else [panel]
        contours = [np.asarray(part.exterior.coords).round().astype(np.int32) for part in parts]
        return cv2.fillPoly(mask, contours, 1)

    x0, y0, x1, y1 = map(round, panel.bounds)

    # Align approximate YOLO boxes to long ink strokes near each edge.
    def edge(lines, pos):
        radius = round(len(lines) * 0.035)
        start = max(0, pos - radius)
        score = lines[start:pos + radius + 1].mean(axis=1)
        return start + int(score.argmax()) if score.max() > 0.48 else pos

    rows = ink[:, x0:x1]
    cols = ink[y0:y1].T
    left, right = edge(cols, x0), edge(cols, x1)
    top, bottom = edge(rows, y0), edge(rows, y1)
    if right > left + 8 and bottom > top + 8:
        mask[top + 3:bottom - 2, left + 3:right - 2] = 1
    else:
        mask[y0:y1, x0:x1] = 1
    return mask


class MangaFrameDetector(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MangaFrameDetector", display_name="Manga · Detectar marcos (YOLO)",
            category="image/manga",
            inputs=[io.Image.Input("image"),
                    io.Float.Input("confidence", default=0.25, min=0.01, max=1.0, step=0.01),
                    io.Int.Input("image_size", default=1280, min=320, max=4096, step=32)],
            outputs=[io.Custom("POLYGON").Output(display_name="panels", is_output_list=True)],
        )

    @classmethod
    def execute(cls, image, confidence, image_size):
        path = Path(folder_paths.models_dir) / "yolo" / "manga_panel.pt"
        if not path.is_file():
            raise FileNotFoundError(f"Install the Manga109 YOLO checkpoint at {path}")
        page = (image[0, :, :, :3].cpu().numpy() * 255).round().astype(np.uint8)
        result, = YOLO(str(path)).predict(page, conf=confidence, imgsz=image_size, device="cpu", verbose=False)
        outlines = result.masks.xy if result.masks is not None else None
        panels = []
        for i, detection in enumerate(result.boxes):
            if result.names[int(detection.cls.item())].lower() != "frame":
                continue
            if outlines is not None and len(outlines[i]) >= 3:
                shape = Polygon(outlines[i])
                if not shape.is_valid:
                    shape = shape.buffer(0)
            else:
                shape = box(*detection.xyxy[0].tolist())
            if shape.area > 1:
                panels.append(shape)
        return io.NodeOutput(panels)


class MangaPanelOverflow(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MangaPanelOverflow", display_name="Manga · Conservar personajes fuera del marco",
            category="image/manga", is_input_list=True,
            inputs=[io.Image.Input("image"), io.Custom("POLYGON").Input("panels"),
                    io.Mask.Input("subjects"), io.Int.Input("padding", default=16, min=0, max=512)],
            outputs=[io.Image.Output(display_name="paneles", is_output_list=True)],
        )

    @classmethod
    def execute(cls, image, panels, subjects, padding):
        page = image[0][0].cpu().numpy()
        h = page.shape[0]
        if not panels:
            raise ValueError("No se detectaron viñetas. Baja confidence en YOLO.")
        remaining = sorted(panels, key=lambda p: p.bounds[1])
        frames = []
        while remaining:
            top = remaining[0].bounds[1]
            row = [p for p in remaining if p.bounds[1] <= top + h * 0.05]
            frames.extend(sorted(row, key=lambda p: -p.bounds[0]))
            remaining = remaining[len(row):]

        ink = page.mean(axis=2) < 0.32
        masks = [panel_mask(p, ink) for p in frames]
        owned = [np.zeros_like(ink) for _ in frames]
        for matte in subjects[0].cpu().numpy():
            subject = (matte > 0.25).astype(np.uint8)
            overlap = [np.count_nonzero(subject & m) for m in masks]
            if max(overlap):
                owner = overlap.index(max(overlap))
                owned[owner] |= cv2.dilate(subject, np.ones((5, 5), np.uint8)).astype(bool)

        foreground = np.logical_or.reduce(owned)
        crops = []
        for mask, subject in zip(masks, owned):
            keep = mask.astype(bool) | subject
            x, y, width, height = cv2.boundingRect(keep.astype(np.uint8))
            crop = np.s_[y:y + height, x:x + width]
            pixels = np.where(keep[crop][..., None], page[crop], 1.0)
            missing = (mask.astype(bool) & foreground & ~subject)[crop]
            if missing.any():
                # Reflect nearby texture into occlusions before generative reconstruction.
                holes = cv2.dilate(missing.astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool)
                holes &= mask[crop].astype(bool) & ~subject[crop]
                for row in np.flatnonzero(holes.any(axis=1)):
                    edges = np.flatnonzero(np.diff(np.pad(~holes[row], 1))).reshape(-1, 2)
                    if len(edges):
                        start, end = max(edges, key=lambda pair: pair[1] - pair[0])
                        strip = pixels[row, start:end]
                        tiled = np.pad(strip, ((start, width - end), (0, 0)), mode="reflect")
                        pixels[row, holes[row]] = tiled[holes[row]]
                    else:
                        pixels[row] = 1.0
            padded = np.pad(pixels, ((padding[0], padding[0]), (padding[0], padding[0]), (0, 0)), constant_values=1)
            crops.append(torch.from_numpy(padded).unsqueeze(0))
        return io.NodeOutput(crops)


class MangaExtension(ComfyExtension):
    async def get_node_list(self):
        return [MangaFrameDetector, MangaPanelOverflow]


async def comfy_entrypoint():
    return MangaExtension()

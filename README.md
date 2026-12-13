# ComfyUI Manga Panel Overflow

Extrae una ilustración por viñeta y conserva los personajes que sobresalen del marco. El [workflow de ejemplo](example_workflows/Manga%20-%20Paneles%20a%20ilustraciones.json) limpia el texto con MOSS, amplía cada viñeta con Real-ESRGAN Anime, reconstruye el fondo con Ideogram 4.6 y el LoRA FUSION, y colorea cada imagen con Anima Base 1.0 y [Manga Doujinshi Colorizer ANIMA Edit v1](https://civitai.com/models/2685547/manga-doujinshi-colorizer-anima-edit).

| [Mensajera · 2 viñetas](examples/manga_correo.png) | [Relojera · 3 viñetas](examples/manga_reloj.png) |
| --- | --- |
| ![La cabeza y la bufanda cruzan el marco](examples/manga_correo.png) | ![Tres viñetas de un taller de relojería](examples/manga_reloj.png) |

Resultados de referencia con Anima Edit antes de añadir la ampliación.

![Cinco ilustraciones coloreadas con Anima Edit](examples/Resultados.jpg)

## Instalación

Desde la carpeta de ComfyUI, con su entorno de Python activo, ejecuta

```bash
git clone https://github.com/quinteroac/ComfyUI-MangaPanelOverflow.git custom_nodes/ComfyUI-MangaPanelOverflow
python -m pip install -r custom_nodes/ComfyUI-MangaPanelOverflow/requirements.txt
```

Para detectar marcos, coloca un modelo YOLO de Manga109 con la clase `frame` en `ComfyUI/models/yolo/manga_panel.pt`. Usa un checkpoint de confianza. El detector se ejecuta en CPU. Si ya tienes polígonos de otro detector, puedes conectarlos directamente a `MangaPanelOverflow`.

## Workflow completo

Usa una versión de ComfyUI con soporte para Ideogram 4.6, `Ideogram4Scheduler` y `ReferenceMultiLatent`. Instala también [MOSS Toolkit](https://github.com/sorryhyun/ComfyUI-MOSS-Toolkit), [Spectrum KSampler](https://github.com/sorryhyun/ComfyUI-Spectrum-KSampler), [WeVisOne-VL de paralaif](https://huggingface.co/paralaif/ComfyUI-WeVisOne-VL), [Cosmos Reference](https://github.com/Mirumo0u0/ComfyUI-Cosmos-Reference) y [ComfyUI Essentials](https://github.com/cubiq/ComfyUI_essentials).

Los pesos se instalan por separado. Estos son los archivos seleccionados en el ejemplo, relativos a `ComfyUI/models/`.

| Carpeta | Archivos |
| --- | --- |
| `upscale_models/` | `realesrganX4plusAnime_v1.pt` |
| `diffusion_models/` | `moss/moss_image_base_int8_convrot.safetensors`, `ideogram_4.6_int8_convrot.safetensors`, `anima/anima-base-v1.0.safetensors` |
| `text_encoders/` | `moss/qwen3.5_9b_int8_convrot.safetensors`, `wevisone_vl_4b_int8_convrot.safetensors`, `qwen3vl_8b_int8_convrot.safetensors`, `qwen_3_06b_base.safetensors` |
| `vae/` | `flux2-vae.safetensors`, `qwen_image_vae.safetensors` |
| `loras/` | `moss/i2i/moss_i2i_sanitize_v3.safetensors`, `ideogram46/IG46_FUSION_v0.1.safetensors`, `colorMangaAnima.safetensors` |

1. Reinicia ComfyUI e importa el JSON de `example_workflows/`.
2. En el primer nodo carga una página de `examples/` o una página propia. Si tus pesos tienen otros nombres, selecciónalos en sus cargadores.
3. Ejecuta el workflow. Revisa la página limpia, los recortes y la reconstrucción en blanco y negro. Los PNG finales se guardan en `output/Manga/`.

## Ampliación antes de Ideogram

Real-ESRGAN Anime amplía cada recorte 4×. El nodo «Resolución de entrada · Ideogram» lo ajusta a 1,5 MP con lados múltiplos de 32. Puedes bajar a 1 MP para reducir el coste de reconstrucción. Para conservar más trama de impresión, omite «Ampliar cada viñeta antes de reconstruir» con Ctrl+B.

El mismo detalle antes de la reconstrucción, con Lanczos a la izquierda y con Real-ESRGAN seguido de Lanczos a la derecha. Ambos recortes se muestran a la misma escala.

![Comparación del trazo en el cabello y la bufanda](examples/Upscale.png)

## Color con Anima Edit

Cada viñeta reconstruida se ajusta a 1536 píxeles en el lado largo y a múltiplos de 16. El VAE de Qwen Image codifica la referencia para Cosmos. El LoRA usa fuerza 1, 20 pasos y CFG 5. Deja ambos prompts vacíos para colorear automáticamente o añade una indicación breve al positivo para orientar la paleta.

## Cómo se reparten las siluetas

`MangaFrameDetector` devuelve una lista de polígonos. `MangaPanelOverflow` recibe una página, esos polígonos y un lote de máscaras individuales de la misma resolución. Asigna cada silueta a la viñeta con mayor superficie de intersección y amplía el recorte para incluirla. En las viñetas vecinas refleja textura de la misma fila para orientar la reconstrucción. Devuelve una lista de imágenes en orden de arriba abajo y de derecha a izquierda por fila.

Si falta un marco, reduce `confidence`. Si falta una bufanda u otro objeto, descríbelo en la consulta de WeVisOne y mantén activo `individual_masks`. El ajuste `padding` añade margen para reconstruir. Los fondos ocultos pueden mostrar patrones repetidos y las máscaras que unen varios personajes pueden asignarse a una viñeta equivocada.

Las páginas de prueba se crearon con GPT Image.

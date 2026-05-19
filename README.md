# mob_yolo_demo

A standalone YOLOv8n object-detection demo built on [Mob](https://hexdocs.pm/mob)
(BEAM-on-device mobile framework for Elixir) and
[nx_tflite_mob](https://hexdocs.pm/nx_tflite_mob) (TFLite NIF with full vendor
accelerator access).

Boots straight into the camera view — bounding boxes and class labels render
on top of the live preview, with a status overlay showing FPS, per-stage
inference timing, frame count, and drop count.

```
camera frame  →  640×640 RGB f32  →  NxTfliteMob.call  →  YOLOv8n decoder  →  Mob.Canvas overlay
```

## Measured performance

| Device                                 | Delegate path                    | Inference time |
|----------------------------------------|----------------------------------|----------------|
| iPhone SE A15                          | Core ML → Apple Neural Engine    | ~24 ms         |
| Moto G Power 5G (Dimensity / BXM-8-256)| NNAPI → mtk-gpu_shim             | ~75–117 ms     |
| Moto G Power (2021)                    | XNNPACK FP16                     | ~500–750 ms    |

Same Elixir code on both platforms; per-platform delegate is picked by
`MobYoloDemo.TfliteInit.best/0`.

## Running the demo

You'll need:

* A real device (iPhone or Android — the demo needs the camera)
* Elixir 1.18+, Erlang/OTP 28+
* Xcode (for iOS) or Android Studio + NDK 27 (for Android)
* `mix archive.install hex mob_new` to get the `mix mob.new` task (this app
  itself was scaffolded that way)

```bash
git clone https://github.com/genericjam/mob_yolo_demo
cd mob_yolo_demo

mix deps.get
mix mob.install               # writes android/local.properties, fetches OTP cache, generates app icon
mix mob.regen_driver_tab      # registers the TFLite NIF in the static-NIF table

# Android — find the device serial with `adb devices` first
mix mob.deploy --native --android --device <serial>

# iOS simulator
mix mob.deploy --native --ios

# iOS device — one-time setup
mix mob.provision
mix mob.deploy --native --ios
```

The first `--native` build will download a ~6 MB TFLite Android AAR (or
~77 MB iOS framework) into `~/.mob/cache/`. Subsequent builds reuse that
cache.

## How the parts fit together

* **`lib/mob_yolo_demo/app.ex`** — entry point. Boots `LiveYoloScreen` as
  the root screen; no menu, no DB.
* **`lib/mob_yolo_demo/live_yolo_screen.ex`** — the screen itself. Owns
  the camera frame stream, the inference loop, and the bounding-box
  overlay. Status bar overlaid on the camera shows FPS / timing / drops
  / detection count.
* **`lib/mob_yolo_demo/tflite_init.ex`** — picks the model file
  (`yolov8n_full_integer_quant.tflite` for iOS Core ML INT8, or
  `yolov8n_float16.tflite` for Android FP16) and the per-platform
  delegate config.
* **`lib/mob_yolo_demo/yolo.ex`** — pure-BEAM YOLOv8n output decoder
  (anchor decode → confidence filter → NMS). Avoids `Nx.BinaryBackend`
  for the post-process pipeline because it's >50× slower than handwritten
  binary parsing for this output shape.

The visible camera preview is locked to a 1:1 square (`<Box fill_width
aspect_ratio={1.0}>`) so the model's center-cropped 640×640 input matches
what the user sees, and the bounding-box overlay (Mob.Canvas, also 640×640
logical viewport) aligns pixel-for-pixel with the preview.

## Versions

* `mob ~> 0.6.9` — ships `Mob.Camera.start_frame_stream/2` on both iOS and Android
* `mob_dev ~> 0.5.9` — handles TFLite static linking when `nx_tflite_mob` is in deps
* `nx_tflite_mob ~> 0.0.3` — the TFLite NIF (NOT an Nx backend; see its docs)

The Mob template that generated this project (`mob_new 0.3.6`) bakes in
the JNI bindings, Compose Z-order fixes (`PreviewView.ImplementationMode.COMPATIBLE`,
`Modifier.clipToBounds`, `LaunchedEffect`-driven camera bind), and the
`aspect_ratio` modifier prop — so a freshly-generated project from
`mix mob.new` works against `mob 0.6.9` without manual patches.

## Known follow-ups upstream

* The TFLite-related `build.zig` options (`-Dtflite_static`, `-Dtflite_lib`)
  are wired into this project's `android/app/src/main/jni/build.zig` and
  `ios/build.zig`. `mob_new 0.3.7` should bake those into the template
  so `mix mob.enable tflite` is fully self-contained.
* `mix mob.enable tflite` should auto-run `mix mob.regen_driver_tab`
  so the demo above can drop step 3.

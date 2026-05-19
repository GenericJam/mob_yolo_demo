defmodule MobYoloDemo.MixProject do
  use Mix.Project

  def project do
    [
      app: :mob_yolo_demo,
      version: "0.1.0",
      elixir: "~> 1.18",
      start_permanent: false,
      deps: deps(),
      erlc_paths: ["src"],
      erlc_options: [:debug_info]
    ]
  end

  def application do
    [extra_applications: [:logger]]
  end

  defp deps do
    [
      # Mob 0.6.9 ships the Mob.Camera.start_frame_stream/2 API
      # the demo uses to feed frames into the TFLite inference loop;
      # mob_new 0.3.6 bakes the matching MobBridge.kt / beam_jni.c
      # wiring into the scaffold, so a freshly-generated project
      # works against this version out of the box.
      {:mob, "~> 0.6.9"},
      {:mob_dev, "~> 0.5.9", only: :dev, runtime: false},

      # Nx + TFLite. nx_tflite_mob is NOT an Nx backend — it's a
      # wrapper around pre-compiled .tflite models with full vendor
      # accelerator access (Core ML / ANE on iOS, NNAPI / vendor
      # GPU on Android). See hexdocs.pm/nx_tflite_mob.
      {:nx, "~> 0.10"},
      {:nx_tflite_mob, "~> 0.0.3"},

      # exqlite — the scaffolded build.zig hardcodes building
      # libsqlite3_nif.so. We don't use SQLite ourselves but the
      # dep has to be present for the native build to find the C
      # sources. Future: make this conditional in the template.
      {:exqlite, "~> 0.36"},

      # Code quality
      {:credo, "~> 1.7", only: [:dev, :test], runtime: false}
    ]
  end
end

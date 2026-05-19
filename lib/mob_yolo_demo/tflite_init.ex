defmodule MobYoloDemo.TfliteInit do
  @moduledoc """
  Per-platform default TFLite delegate config for this app.

  See `NxTfliteMob` and the `nx_tflite_mob` delegates guide for the
  full decision matrix.
  """

  @doc """
  Returns `{model_file, opts}` for the best TFLite path on this device.
  Model files are relative to `priv/yolo/yolov8n_saved_model/`.
  """
  def best do
    case :mob_nif.platform() do
      :ios ->
        # Core ML routes ~56% of FP16 YOLOv8n nodes to the Apple Neural
        # Engine → 24-25ms median on iPhone SE A15. INT8 doesn't
        # delegate via Core ML (0/256 nodes) — use FP16.
        {"yolov8n_float16.tflite", [delegate: "coreml", coreml_ane_only: false]}

      :android ->
        # FP16 model + XNNPACK CPU. We use the FP16 model on Android
        # specifically because mob 0.6.7's Android camera only emits
        # `:rgb_f32` frames (the `:bgra_u8` path is iOS-only). The
        # FP16 model accepts FP32 input directly, so we get a
        # zero-cost input "conversion" — pass the camera bytes
        # straight to NxTfliteMob.
        #
        # NNAPI / `mtk-gpu_shim` is faster on Dimensity chips for the
        # INT8 model, but with the rgb_f32 camera constraint we'd
        # need a per-frame f32→int8 conversion that costs ~80ms in
        # BEAM (negating the GPU win). FP16 + XNNPACK on Dimensity
        # 7020 hits ~98ms inference, beats the alternative.
        {"yolov8n_float16.tflite", [delegate: "xnnpack"]}

      _ ->
        # Mac dev host etc. — XNNPACK CPU.
        {"yolov8n_full_integer_quant.tflite", [delegate: "xnnpack"]}
    end
  end

  @doc """
  Camera frame format that matches the model's expected input dtype.

  Note: Mob 0.6.7's Android side only emits `:rgb_f32`; `:bgra_u8` is
  iOS-only. We pick FP16 on Android specifically to keep input conv
  zero-cost — see `best/0`.
  """
  def camera_format(:fp16), do: :rgb_f32
  def camera_format(:int8), do: :bgra_u8

  @doc "Quant type derived from a model filename."
  def quant_of("yolov8n_float16.tflite"), do: :fp16
  def quant_of("yolov8n_float32.tflite"), do: :fp16
  def quant_of(_), do: :int8
end

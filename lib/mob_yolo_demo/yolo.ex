defmodule MobYoloDemo.Yolo do
  @moduledoc """
  YOLOv8n input prep + output decode helpers.

  The model produces a fixed `{1, 84, 8400}` output tensor where:

    * Channels 0..3 are box coords (cx, cy, w, h)
    * Channels 4..83 are 80 class probabilities

  For INT8 the bytes are quantized with `scale ≈ 0.00659`, `zero_point
  = -128`. For FP16/FP32 export the bytes are float32 with box coords
  normalised to [0, 1] (multiply by 640 to get model-space pixels).

  The decoders here are pure-BEAM (no Nx). The equivalent
  Nx.BinaryBackend decoder benched at 1700ms — pure-BEAM
  `:binary.at/2` for INT8 is 13ms (130x faster). The 4-byte float
  reads in the FP32 decoder are slower (60-85ms) but still
  acceptable.
  """

  @model_w 640
  @model_h 640
  @n_anchors 8400
  @n_classes 80

  # INT8 output quantization params (Ultralytics full_integer_quant
  # default — verify with `flatc` if you re-export with different
  # calibration).
  @yolo_out_scale 0.00659
  @yolo_out_zero -128

  # COCO 80-class labels in the order YOLOv8 was trained on.
  @coco ~w(
    person bicycle car motorcycle airplane bus train truck boat
    traffic-light fire-hydrant stop-sign parking-meter bench bird
    cat dog horse sheep cow elephant bear zebra giraffe backpack
    umbrella handbag tie suitcase frisbee skis snowboard sports-ball
    kite baseball-bat baseball-glove skateboard surfboard
    tennis-racket bottle wine-glass cup fork knife spoon bowl banana
    apple sandwich orange broccoli carrot hot-dog pizza donut cake
    chair couch potted-plant bed dining-table toilet tv laptop mouse
    remote keyboard cell-phone microwave oven toaster sink
    refrigerator book clock vase scissors teddy-bear hair-drier
    toothbrush
  )

  @doc "Model input dimension (640)."
  def model_w, do: @model_w
  def model_h, do: @model_h

  @doc "COCO class name for index 0..79."
  def coco_class(idx) when idx in 0..79, do: Enum.at(@coco, idx)
  def coco_class(_), do: "unknown"

  # ── Input prep ────────────────────────────────────────────────────────────

  @doc """
  Convert a `:bgra_u8` camera frame (4 bytes/px: B,G,R,A) into an
  INT8 NHWC RGB binary the model expects (3 bytes/px in [-128, 127]).
  """
  @spec bgra_u8_to_int8_rgb(binary()) :: binary()
  def bgra_u8_to_int8_rgb(bytes) do
    for <<b, g, r, _a <- bytes>>, into: <<>> do
      <<r - 128::signed-8, g - 128::signed-8, b - 128::signed-8>>
    end
  end

  @doc """
  Pass-through for `:rgb_f32` camera frames. The FP16/FP32 .tflite
  exports accept FP32 input directly (the model casts to FP16
  internally on the GPU/ANE).
  """
  @spec rgb_f32_passthrough(binary()) :: binary()
  def rgb_f32_passthrough(bytes), do: bytes

  # ── Output decode (INT8 path) ─────────────────────────────────────────────

  @doc """
  Decode a YOLOv8n INT8 output binary into a list of detection maps.

  Expected input size: `84 * 8400 = 705600 bytes`.

  Returns `[%{class_id, class, confidence, box: %{x1, y1, x2, y2}}]`,
  sorted by descending confidence, NMS-deduped, capped at `:max_det`.

  Options:
    * `:conf_threshold` — class-prob cutoff (default 0.25)
    * `:iou_threshold` — NMS IoU cutoff (default 0.45)
    * `:max_det` — hard cap on returned detections (default 20)
  """
  @spec decode_int8(binary(), keyword()) :: [map()]
  def decode_int8(bytes, opts \\ []) do
    expected = 84 * @n_anchors

    if byte_size(bytes) != expected do
      []
    else
      conf_th = Keyword.get(opts, :conf_threshold, 0.25)
      iou_th = Keyword.get(opts, :iou_threshold, 0.45)
      max_det = Keyword.get(opts, :max_det, 20)

      # Threshold in INT8 space — avoids dequantizing every max-class.
      int8_th = trunc(conf_th / @yolo_out_scale) + @yolo_out_zero

      bytes
      |> collect_int8(int8_th)
      |> Enum.sort_by(& &1.confidence, :desc)
      |> Enum.take(max_det)
      |> nms(iou_th)
      |> Enum.map(&candidate_to_detection/1)
    end
  end

  defp collect_int8(bytes, int8_th) do
    Enum.reduce(0..(@n_anchors - 1), [], fn j, acc ->
      {cls, max_v} = max_class_int8(bytes, j, 0, 0, -129)

      if max_v > int8_th do
        [build_int8(bytes, j, cls, max_v) | acc]
      else
        acc
      end
    end)
  end

  defp max_class_int8(_bytes, _j, @n_classes, max_cls, max_v),
    do: {max_cls, max_v}

  defp max_class_int8(bytes, j, cls, max_cls, max_v) do
    raw = :binary.at(bytes, 4 * @n_anchors + cls * @n_anchors + j)
    v = if raw > 127, do: raw - 256, else: raw

    if v > max_v do
      max_class_int8(bytes, j, cls + 1, cls, v)
    else
      max_class_int8(bytes, j, cls + 1, max_cls, max_v)
    end
  end

  defp build_int8(bytes, j, class_id, max_v) do
    cx = int8_to_f32(:binary.at(bytes, j))
    cy = int8_to_f32(:binary.at(bytes, @n_anchors + j))
    w = int8_to_f32(:binary.at(bytes, 2 * @n_anchors + j))
    h = int8_to_f32(:binary.at(bytes, 3 * @n_anchors + j))

    %{
      class_id: class_id,
      confidence: int8_to_f32(max_v),
      x1: cx - w / 2,
      y1: cy - h / 2,
      x2: cx + w / 2,
      y2: cy + h / 2
    }
  end

  defp int8_to_f32(b) do
    signed = if b > 127, do: b - 256, else: b
    (signed - @yolo_out_zero) * @yolo_out_scale
  end

  # ── Output decode (FP32 path) ─────────────────────────────────────────────

  @doc """
  Decode a YOLOv8n FP32 output binary into a list of detection maps.

  Expected input size: `84 * 8400 * 4 = 2_822_400 bytes`.

  Ultralytics FP16/FP32 exports normalise box coords to [0, 1] —
  multiplied by 640 in this decoder so downstream callers see
  model-space pixels uniformly across quant variants.
  """
  @spec decode_f32(binary(), keyword()) :: [map()]
  def decode_f32(bytes, opts \\ []) do
    expected = 84 * @n_anchors * 4

    if byte_size(bytes) != expected do
      []
    else
      conf_th = Keyword.get(opts, :conf_threshold, 0.10)
      iou_th = Keyword.get(opts, :iou_threshold, 0.45)
      max_det = Keyword.get(opts, :max_det, 20)

      bytes
      |> collect_f32(conf_th)
      |> Enum.sort_by(& &1.confidence, :desc)
      |> Enum.take(max_det)
      |> nms(iou_th)
      |> Enum.map(&candidate_to_detection/1)
    end
  end

  defp collect_f32(bytes, conf_th) do
    box_scale = @model_w * 1.0

    Enum.reduce(0..(@n_anchors - 1), [], fn j, acc ->
      {cls, max_v} = max_class_f32(bytes, j, 0, 0, -1.0)

      if max_v > conf_th do
        cx = float_at(bytes, j) * box_scale
        cy = float_at(bytes, @n_anchors + j) * box_scale
        w = float_at(bytes, 2 * @n_anchors + j) * box_scale
        h = float_at(bytes, 3 * @n_anchors + j) * box_scale

        [
          %{
            class_id: cls,
            confidence: max_v,
            x1: cx - w / 2,
            y1: cy - h / 2,
            x2: cx + w / 2,
            y2: cy + h / 2
          }
          | acc
        ]
      else
        acc
      end
    end)
  end

  defp max_class_f32(_bytes, _j, @n_classes, max_cls, max_v),
    do: {max_cls, max_v}

  defp max_class_f32(bytes, j, cls, max_cls, max_v) do
    v = float_at(bytes, 4 * @n_anchors + cls * @n_anchors + j)

    if v > max_v do
      max_class_f32(bytes, j, cls + 1, cls, v)
    else
      max_class_f32(bytes, j, cls + 1, max_cls, max_v)
    end
  end

  defp float_at(bytes, idx) do
    <<f::float-32-little>> = :binary.part(bytes, idx * 4, 4)
    f
  end

  # ── NMS + shaping ─────────────────────────────────────────────────────────

  defp nms([], _), do: []

  defp nms([best | rest], iou_th) do
    rest = Enum.reject(rest, &(iou(best, &1) > iou_th))
    [best | nms(rest, iou_th)]
  end

  defp iou(a, b) do
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter
    if union <= 0, do: 0.0, else: inter / union
  end

  defp candidate_to_detection(d) do
    %{
      class_id: d.class_id,
      class: coco_class(d.class_id),
      confidence: d.confidence,
      box: %{x1: d.x1, y1: d.y1, x2: d.x2, y2: d.y2}
    }
  end
end

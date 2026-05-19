defmodule MobYoloDemo.LiveYoloScreen do
  @moduledoc """
  Live YOLOv8n object detection — full-screen camera preview with
  bounding-box overlay, plus a status bar with FPS + per-stage timing.

  Pipeline per frame:

      camera → prepare_input → NxTfliteMob.call → decode → Mob.Canvas overlay

  See `MobYoloDemo.TfliteInit` for per-platform model + delegate
  selection and the `nx_tflite_mob` YOLO walkthrough guide for the
  pipeline rationale.
  """
  use Mob.Screen

  require Logger

  alias MobYoloDemo.{TfliteInit, Yolo}

  # iOS hits 25ms inference (Core ML → ANE) — camera at 25 FPS keeps
  # the mailbox drained. Android hits 75-117ms (NNAPI → GPU HAL) — we
  # cap camera at 6.6 Hz so frame delivery doesn't outpace inference.
  defp throttle_ms_for(:ios), do: 40
  defp throttle_ms_for(:android), do: 150
  defp throttle_ms_for(_), do: 200

  def mount(_params, _session, socket) do
    IO.puts("[mob_yolo_demo] LiveYoloScreen.mount/3 entered")
    {model_file, opts} = TfliteInit.best()
    quant = TfliteInit.quant_of(model_file)
    platform = :mob_nif.platform()
    IO.puts("[mob_yolo_demo] platform=#{inspect(platform)} quant=#{inspect(quant)} model=#{model_file}")

    tflite_handle = load_model(model_file, opts)
    IO.puts("[mob_yolo_demo] tflite_handle=#{inspect(tflite_handle)}")

    socket =
      socket
      |> Mob.Socket.assign(:platform, platform)
      |> Mob.Socket.assign(:quant, quant)
      |> Mob.Socket.assign(:tflite, tflite_handle)
      |> Mob.Socket.assign(:throttle_ms, throttle_ms_for(platform))
      |> Mob.Socket.assign(:detections, [])
      |> Mob.Socket.assign(:fps, 0.0)
      |> Mob.Socket.assign(:last_inference_ms, 0)
      |> Mob.Socket.assign(:timing, %{conv: 0, call: 0, dec: 0})
      |> Mob.Socket.assign(:frame_count, 0)
      |> Mob.Socket.assign(:dropped_total, 0)
      |> Mob.Socket.assign(:fps_window_start_ms, now_ms())
      |> Mob.Socket.assign(:fps_window_frames, 0)
      |> Mob.Socket.assign(:camera_started, false)
      |> Mob.Permissions.request(:camera)

    {:ok, socket}
  end

  # ── Render ──────────────────────────────────────────────────────────────

  def render(assigns) do
    %{
      detections: detections,
      fps: fps,
      last_inference_ms: ms,
      timing: t,
      frame_count: count,
      dropped_total: dropped
    } = assigns

    overlay_ops = detection_overlay(detections)
    top_inset = round(Map.get(assigns[:safe_area] || %{}, :top, 0))

    timing =
      if t.call > 0 do
        " (conv=#{t.conv}ms call=#{t.call}ms dec=#{t.dec}ms)"
      else
        ""
      end

    status =
      "fps: #{:erlang.float_to_binary(fps, decimals: 1)}  •  inference: #{ms}ms#{timing}  •  " <>
        "frames: #{count}  •  dropped: #{dropped}  •  detections: #{length(detections)}"

    # Camera preview + Canvas overlay locked to a 1:1 square so the
    # model's center-cropped 640×640 input matches what the user sees,
    # and Mob.Canvas's 640×640 logical viewport overlays the preview
    # pixel-for-pixel. Status bar sits above the square; the area
    # below stays surface-coloured.
    ~MOB"""
    <Column background={:background} fill_width={true} fill_height={true} padding_top={top_inset}>
      <Box fill_width={true} aspect_ratio={1.0} background={:surface}>
        <CameraPreview facing="back" fill_width={true} fill_height={true} />
        <Canvas
          width={Yolo.model_w()}
          height={Yolo.model_h()}
          draw={overlay_ops}
          fill_width={true}
          fill_height={true}
        />
        <Column fill_width={true} padding={8}>
          <Text
            text={status}
            text_size={14.0}
            text_color={0xFFFFFFFF}
            background={0xFF000000}
            padding={8}
            fill_width={true}
          />
        </Column>
      </Box>
    </Column>
    """
  end

  # ── Camera permission flow ──────────────────────────────────────────────

  def handle_info({:permission, :camera, :granted}, socket) do
    IO.puts("[mob_yolo_demo] camera permission GRANTED — starting frame stream")
    {:noreply, start_camera(socket)}
  end

  def handle_info({:permission, :camera, :denied}, socket) do
    Logger.error("[mob_yolo_demo] camera permission denied")
    {:noreply, socket}
  end

  # ── Inference loop ──────────────────────────────────────────────────────

  def handle_info({:camera, :frame, frame}, socket) do
    {frame, extra_dropped} = drain_to_latest_frame(frame, 0)
    %{bytes: bytes, dropped: dropped} = frame

    if rem(socket.assigns.frame_count, 30) == 0 do
      IO.puts(
        "[mob_yolo_demo] frame #{socket.assigns.frame_count} bytes=#{byte_size(bytes)} dropped=#{dropped}"
      )
    end

    {detections, total_ms, timing} =
      run_yolo(socket.assigns.tflite, socket.assigns.quant, bytes)

    {fps, window_start, window_frames} =
      tick_fps(socket.assigns.fps_window_start_ms, socket.assigns.fps_window_frames)

    socket =
      socket
      |> Mob.Socket.assign(:detections, detections)
      |> Mob.Socket.assign(:last_inference_ms, total_ms)
      |> Mob.Socket.assign(:timing, timing)
      |> Mob.Socket.assign(:frame_count, socket.assigns.frame_count + 1)
      |> Mob.Socket.assign(:dropped_total, socket.assigns.dropped_total + dropped + extra_dropped)
      |> Mob.Socket.assign(:fps, fps)
      |> Mob.Socket.assign(:fps_window_start_ms, window_start)
      |> Mob.Socket.assign(:fps_window_frames, window_frames)

    {:noreply, socket}
  end

  def handle_info(_msg, socket), do: {:noreply, socket}

  defp drain_to_latest_frame(current, extra) do
    receive do
      {:camera, :frame, newer} -> drain_to_latest_frame(newer, extra + 1)
    after
      0 -> {current, extra}
    end
  end

  defp start_camera(%{assigns: %{camera_started: true}} = socket), do: socket

  defp start_camera(socket) do
    format = TfliteInit.camera_format(socket.assigns.quant)

    socket
    |> Mob.Camera.start_preview(facing: :back)
    |> Mob.Camera.start_frame_stream(
      width: Yolo.model_w(),
      height: Yolo.model_h(),
      format: format,
      facing: :back,
      throttle_ms: socket.assigns.throttle_ms
    )
    |> Mob.Socket.assign(:camera_started, true)
  end

  # ── Model load ──────────────────────────────────────────────────────────

  defp load_model(model_file, opts) do
    priv = :code.priv_dir(:mob_yolo_demo) |> to_string()
    path = Path.join([priv, "yolo", model_file])

    if File.exists?(path) do
      case NxTfliteMob.load_module(File.read!(path), opts) do
        {:ok, h} ->
          Logger.info("[mob_yolo_demo] TFLite ready: #{model_file}; opts=#{inspect(opts)}")
          h

        {:error, reason} ->
          Logger.error("[mob_yolo_demo] TFLite load_module failed: #{inspect(reason)}")
          nil
      end
    else
      Logger.error("[mob_yolo_demo] model not found at #{path}")
      nil
    end
  rescue
    e ->
      Logger.error("[mob_yolo_demo] model load failed: #{Exception.message(e)}")
      nil
  end

  # ── Inference ──────────────────────────────────────────────────────────

  defp run_yolo(nil, _quant, _bytes), do: {[], 0, %{conv: 0, call: 0, dec: 0}}

  defp run_yolo(handle, quant, bytes) do
    t0 = System.monotonic_time(:millisecond)
    input = prepare_input(quant, bytes)
    t_call = System.monotonic_time(:millisecond)

    case NxTfliteMob.call(handle, [input]) do
      {:ok, [out | _]} ->
        t_dec = System.monotonic_time(:millisecond)
        detections = decode(quant, out)
        t_end = System.monotonic_time(:millisecond)

        timing = %{
          conv: t_call - t0,
          call: t_dec - t_call,
          dec: t_end - t_dec
        }

        {detections, t_end - t0, timing}

      {:error, reason} ->
        Logger.error("[mob_yolo_demo] TFLite call failed: #{inspect(reason)}")
        {[], 0, %{conv: 0, call: 0, dec: 0}}
    end
  rescue
    e ->
      Logger.error("[mob_yolo_demo] inference exc: #{Exception.message(e)}")
      {[], 0, %{conv: 0, call: 0, dec: 0}}
  end

  defp prepare_input(:int8, bgra), do: Yolo.bgra_u8_to_int8_rgb(bgra)
  defp prepare_input(:fp16, rgb_f32), do: Yolo.rgb_f32_passthrough(rgb_f32)

  defp decode(:int8, out), do: Yolo.decode_int8(out)
  defp decode(:fp16, out), do: Yolo.decode_f32(out)

  # ── Drawing ────────────────────────────────────────────────────────────

  defp detection_overlay(detections) do
    Enum.flat_map(detections, &detection_ops/1)
  rescue
    e ->
      Logger.error("[mob_yolo_demo] overlay build failed: #{Exception.message(e)}")
      []
  end

  defp detection_ops(d) do
    box = d.box
    x = trunc(box.x1)
    y = trunc(box.y1)
    width = trunc(box.x2 - box.x1)
    height = trunc(box.y2 - box.y1)
    label = "#{d.class} #{round(d.confidence * 100)}%"
    color = color_for(d.class_id)

    text_size = 18
    label_h = 26
    label_w = 14 + 11 * String.length(label)

    # Pin label inside the model-space canvas so partly-offscreen
    # detections still show a readable label.
    preferred_y = y - label_h - text_size
    label_y = preferred_y |> max(0) |> min(Yolo.model_h() - label_h)
    label_x = x |> max(0) |> min(Yolo.model_w() - label_w)

    [
      Mob.Canvas.rect(x, y, width, height, color: color, width: 4),
      Mob.Canvas.rect(label_x, label_y, label_w, label_h, color: color, fill: true),
      Mob.Canvas.text(label_x + 7, label_y + 4, label,
        color: "#000000",
        size: text_size,
        weight: :bold
      )
    ]
  end

  # 80 COCO classes — give common ones distinct colours, rotate a
  # palette for the rest.
  @palette ~w(#ff5c93 #5cffaf #ff5c5c #5c8aff #ffe65c #5cffe6 #ff9c5c #c75cff)

  defp color_for(0), do: "#00ff66"
  defp color_for(2), do: "#ff7a00"
  defp color_for(5), do: "#ffd000"
  defp color_for(15), do: "#9b5cff"
  defp color_for(16), do: "#5cd5ff"
  defp color_for(class_id), do: Enum.at(@palette, rem(class_id, length(@palette)))

  # ── FPS rolling window ─────────────────────────────────────────────────

  defp tick_fps(window_start_ms, window_frames) do
    now = now_ms()
    next_frames = window_frames + 1
    elapsed = max(now - window_start_ms, 1)
    fps = next_frames * 1000.0 / elapsed

    if elapsed >= 1000 do
      {fps, now, 0}
    else
      {fps, window_start_ms, next_frames}
    end
  end

  defp now_ms, do: System.system_time(:millisecond)
end

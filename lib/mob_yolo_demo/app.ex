defmodule MobYoloDemo.App do
  @moduledoc """
  Application entry for the `mob_yolo_demo` showpiece.

  Boots straight into `LiveYoloScreen` — no menu, no home screen,
  no DB. Camera permission is requested on mount; on grant the
  preview + frame stream + TFLite inference loop start.
  """

  use Mob.App

  @impl Mob.App
  def navigation(_platform) do
    stack(:main, root: MobYoloDemo.LiveYoloScreen)
  end

  @impl Mob.App
  def on_start do
    # iOS-friendly DNS fallback. Harmless on Android.
    Mob.DNS.configure_pure_beam()

    Mob.Screen.start_root(MobYoloDemo.LiveYoloScreen)
    Mob.Dist.ensure_started(node: :"mob_yolo_demo_android@127.0.0.1", cookie: :mob_secret)
  end
end

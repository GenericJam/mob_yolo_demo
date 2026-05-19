import Config

# This demo doesn't persist any screen state (it boots straight into the
# live YOLO view with no per-screen settings), so we don't wire up an
# Ecto repo. To enable Mob.ScreenState persistence in your own app, add
# a Repo module and:
#
#     config :mob_yolo_demo, ecto_repos: [MyApp.Repo]
#     config :mob, :repo, MyApp.Repo

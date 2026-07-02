# Robotiq 2F-85

The MJCF and mesh assets are vendored from Google DeepMind's MuJoCo Menagerie
`robotiq_2f85` model at commit `accb6df40a9a1d1e49eff88157f6818b63a49335`.
`xmls/2f85.xml` is copied byte-for-byte from Menagerie. The Python wrapper only
provides asset loading and control helpers.

Control uses the Menagerie tendon actuator range: `0.0` is open and `255.0` is
closed. Use `robotiq_2f85_ctrl_from_open_fraction(1.0)` for open,
`robotiq_2f85_ctrl_from_open_fraction(0.0)` for closed, and intermediate values
for partial closure.

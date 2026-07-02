# Franka Emika Panda

The MJCF and mesh assets are vendored from Google DeepMind's MuJoCo Menagerie
`franka_emika_panda` model at commit `accb6df40a9a1d1e49eff88157f6818b63a49335`.
`xmls/mjx_panda.xml` is copied byte-for-byte from Menagerie. The Python wrapper
only adapts that asset to mjlab's `EntityCfg` factory and XML actuator APIs.

`get_panda_robotiq_2f85_robot_cfg()` composes Menagerie's byte-for-byte
`mjx_panda_nohand.xml` with the vendored Robotiq 2F-85 model.

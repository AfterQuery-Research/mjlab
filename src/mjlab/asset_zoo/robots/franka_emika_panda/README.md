# Franka Emika Panda

The MJCF and mesh assets are vendored from Google DeepMind's MuJoCo Menagerie
`franka_emika_panda` model at commit `accb6df40a9a1d1e49eff88157f6818b63a49335`.
`xmls/mjx_panda.xml` is copied byte-for-byte from Menagerie. The Python wrapper
only adapts that asset to mjlab's `EntityCfg` factory and XML actuator APIs.

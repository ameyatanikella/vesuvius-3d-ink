"""Fixed native-voxel dimensions and model revision for every scan."""

SIDE = 256
STEP = 128
HALO = 40
SUPPORT = STEP + 2 * HALO
WIDTH = 256
PLANES = 79
SPACING = 3
# Below this score a crop is read from both faces.
UNSURE = 0.5
VERSION = "09"

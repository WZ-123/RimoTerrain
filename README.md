# RimoTerrain — DEM super-resolution for alpine terrain

RimoTerrain is a local digital elevation model (DEM) super-resolution and terrain heightmap upsampling tool for Apple Silicon. It turns an 8 m alpine elevation grid into a 4 m grid over the same extent using two bundled pretrained MLX models, ridge geometry, and optional snow guidance. Use it to generate plausible mountain relief for game terrain pipelines, 3D visualization, or offline heightmap processing.

**中文简介：**在 Apple Silicon Mac 上本地运行的高山地形超分辨率工具。用内置预训练模型和山脊几何将 8 米 DEM 高程网格上采样为 4 米，可选积雪引导。适合游戏地形和可视化，不代表 4 米测绘精度。

![Hillshade of a synthetic mountain before and after inference](hillshade.png)

**Left** — the synthetic 8 m input from `example.py`. **Right** — the 4 m output with snow guidance. Both views use the same lighting and cover the same 2.048 km square.

The model synthesizes plausible relief and can change heights even at original sample locations. The 4 m spacing describes the output grid. It does not imply survey accuracy.

## At a glance

| Decision | What to use |
| --- | --- |
| Entry point | [`python upscale.py INPUT.npy OUTPUT.npy [--snow COVERAGE.npy]`](upscale.py) |
| Runtime | Apple Silicon Mac, macOS with Metal, Python 3.12, Apple Clang from Xcode Command Line Tools |
| Input | Square NumPy elevation grid (`.npy`), at least 128 × 128 nodes, 8 m spacing, heights in metres; optional aligned snow coverage in [0, 1] |
| Output | New `.npy` elevation grid at 4 m spacing, `(2N − 1) × (2N − 1)`; same extent, no georeferencing embedded |
| Models | Bundled [relief and branch-flow weights](weights/); inference only, no training or separate weight download |
| Fit | Alpine heightmap detail for games and visualization; not a survey-grade DEM, GIS reprojection pipeline, or game-engine plugin |

## Quick start

Tested on Apple Silicon with macOS, Metal, Python 3.12 and Xcode Command Line Tools. The pipeline uses MLX and compiles five C++17 modules with Apple Clang in a temporary directory on each run. No game engine or separate model download is needed.

```sh
git clone https://github.com/WZ-123/RimoTerrain.git
cd RimoTerrain
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python example.py
python upscale.py demo.npy fine.npy --snow snow.npy
```

The example generates a 257 × 257 input and a snow map. The last command writes a 513 × 513 elevation grid. Choose fresh filenames when running again. The scripts refuse to overwrite existing files.

## Use your own DEM

```sh
python upscale.py elevation.npy terrain.npy
```

- Supply a square, finite, real-valued NumPy array of at least 128 × 128 nodes. Elevations are in metres. Space nodes 8 m apart along both axes. Rows run south to north and columns west to east.
- Reproject, resample and fill voids (including numeric NoData codes) before exporting. Flip the rows of north-first rasters. Keep the spatial reference and node coordinates separately because the arrays contain no geographic metadata.
- Optionally pass `--snow coverage.npy` with the same dimensions and values from 0 to 1. Omitting this flag sets coverage to zero.
- An N × N grid becomes (2N − 1) × (2N − 1) over the same extent. Process a small tile first to check memory use and edge detail. Independently generated tiles may differ along shared boundaries.

## Integration checklist

- Check `uname -m` for `arm64`, `python3.12 --version`, and `xcrun --find clang++` before installing dependencies. No Windows, Linux, or Intel Mac support is claimed.
- Use [`example.py`](example.py) as the first smoke test. Confirm the CLI exits successfully and writes a finite 513 × 513 array from the bundled synthetic workflow before using real terrain.
- For GIS or game-engine input, prepare the 8 m elevation grid upstream, and convert the resulting NumPy heightmap downstream as needed. GeoTIFF/CRS handling, engine import and tile seam stitching are outside this CLI.
- Do not treat generated elevations as measurements. If original sample heights must remain exact, use a different method or validate an explicit downstream constraint.

## How it works

The pipeline estimates local slope, crest strength and snow cover. It uses these signals to guide relief synthesis and refine ridge branches, flanks and drainage. A second pass combines the learned detail with the terrain geometry. See [the stage runner](RimoCombined/run.py), [network inference](RimoCombined/net.py) and [geometry processing](RimoCombined/geometry.py).

The included pretrained files are [`weights/relief.npz`](weights/relief.npz) for the relief pass and [`weights/branch-flow.npz`](weights/branch-flow.npz) for the branch-flow pass. The repo also includes branch-angle statistics and a synthetic example. Training scripts, source DEMs and game assets are excluded.

## Data credits

The terrain research used alpine samples from the Siachen region and the western Himalayas. The example above is entirely synthetic.

- Shean, D. (2017). [High Mountain Asia 8-meter DEM Mosaics Derived from Optical Imagery, Version 1](https://doi.org/10.5067/KXOVQ9L172S2). NASA National Snow and Ice Data Center DAAC.
- Copernicus DEM GLO-30. Produced using Copernicus WorldDEM-30 © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018 provided under COPERNICUS by the European Union and ESA. All rights reserved.
- © ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data 2021 processed by ESA WorldCover consortium ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
- RGI Consortium (2017). [Randolph Glacier Inventory, Version 6.0](https://doi.org/10.7265/4m1f-gd79) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).

## License

This version’s original code, documentation, bundled weights and synthetic illustration are source-available under the [Public No-Anthropic License 1.0](LICENSE), as scoped in [NOTICE](NOTICE). This license does not authorize Anthropic use or giving Claude or Claude Code access to covered material, including for private work. Other AI tools are generally permitted under the terms. Earlier MIT grants and third-party terms are unchanged; see the [preserved MIT notice](LICENSES/MIT.txt).

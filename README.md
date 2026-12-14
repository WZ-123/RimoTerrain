# RimoTerrain

RimoTerrain turns an 8 m digital elevation model (DEM) into a 4 m terrain grid for games and visualization. Two pretrained networks work with ridge geometry and an optional snow map to add branching ridges, sharpen peaks and keep snow-covered shoulders smooth.

![Hillshade of a synthetic mountain before and after inference](hillshade.png)

**Left** — the synthetic 8 m input from `example.py`. **Right** — the 4 m output with snow guidance. Both views use the same lighting and cover the same 2.048 km square.

The model synthesizes plausible relief and can change heights even at original sample locations. The 4 m spacing describes the output grid. It does not imply survey accuracy.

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

## How it works

The pipeline estimates local slope, crest strength and snow cover. It uses these signals to guide relief synthesis and refine ridge branches, flanks and drainage. A second pass combines the learned detail with the terrain geometry. See [the stage runner](RimoCombined/run.py), [network inference](RimoCombined/net.py) and [geometry processing](RimoCombined/geometry.py).

This release includes the inference code, pretrained relief and branch-flow weights, branch-angle statistics and synthetic example. Training scripts, source DEMs and game assets are excluded.

## Data credits

The terrain research used alpine samples from the Siachen region and the western Himalayas. The example above is entirely synthetic.

- Shean, D. (2017). [High Mountain Asia 8-meter DEM Mosaics Derived from Optical Imagery, Version 1](https://doi.org/10.5067/KXOVQ9L172S2). NASA National Snow and Ice Data Center DAAC.
- Copernicus DEM GLO-30. Produced using Copernicus WorldDEM-30 © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018 provided under COPERNICUS by the European Union and ESA. All rights reserved.
- © ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data 2021 processed by ESA WorldCover consortium ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
- RGI Consortium (2017). [Randolph Glacier Inventory, Version 6.0](https://doi.org/10.7265/4m1f-gd79) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).

## License

The original code and included model weights are available under the [MIT License](LICENSE). Third-party datasets and dependencies retain their own terms.

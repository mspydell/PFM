# LV4 forecast movie images

`generate_PFM_images_LV4.py` makes the images of the PFM LV4 forecast movies: surface dye_01 (Punta Bandera), dye_02 (Tijuana River) and temperature with surface current vectors, and the significant wave height H<sub>s</sub>. It is the LV4 counterpart of `sdpm_py_util/generate_PFM_images_LV123.py` in the PFM repository and, like it, only makes the images; the movies are made by `make_movies.sh` (ffmpeg).

## Running

```bash
python generate_PFM_images_LV4.py                  # operational: his file, grid and plot folder from /scratch/PFM_Simulations/forecast_info.pkl
python generate_PFM_images_LV4.py --his /dataSIO/PFM_Simulations/Archive/LV4_His/LV4_ocean_his_202611300000.nc --out test_images
python generate_PFM_images_LV4.py --his ... --out test_images --vars dye_01 tempuv --hours 0 60 120 --dx 2
```

Options: `--zooms` (add the zoom panels), `--vars` (dye_01 dye_02 tempuv Hwave, default all), `--every` (hours between images, default 2), `--hours` (only these forecast hours), `--dx` (current-vector box, km, default 1), `--dxw` (wave-direction box, km, default 1), `--szdx` (surfzone-current spacing along the coast, km, default 1; 0 = none), `--zdx` (zoom: current box, km, default 0.5), `--zszdx` (zoom: surfzone spacing, km, default 0.5), `--workers` (default 8). A full run (61 images × 4 variables = 244 images) takes about 47 s with the default 8 workers and 33 s with 12 (on swell/backwash, 64 cores; 2026-12-04 run); with `--zooms` 80 s and 55 s.

## Images

- Same names as the earlier LV4 images, so `make_movies.sh` and `copy_forecast_to_dataSIO.sh` find them: `his_<var>_LV4_<YYYYMMDDHH of the run>_<hhh>hr.png` (e.g. `his_dye_02_LV4_2026120600_000hr.png`), var = `dye_01`, `dye_02`, `tempuv`, `Hwave`, every 2 h from hour 0 to 120.
- True aspect ratio (the map is scaled by cos latitude), 1080 × 2102 pixels (with `--zooms`: 2906 × 2102 for dye and temperature), the same for every image and even (libx264 / yuv420p).
- Colours: top model layer. Dye: log<sub>10</sub> of the fraction, −5.5 to −1 in steps of 0.5, `magma_r` (as before). Temperature: cmocean `thermal` without its darkest 15 % (so the black arrows stay visible), 2nd–98th percentile of the run over water at least 10 m deep (`TEMP_DEPTH`; the bay and the estuary would otherwise stretch the scale past the ocean signal). H<sub>s</sub>: cmocean `amp`, 0 to the 99th percentile. One colour scale per movie (`turbo` for both if cmocean is not installed). Colour-bar labels with one decimal; temperature and H<sub>s</sub> ticks at steps of 0.1, 0.2, 0.5, … (at most about 7).
- Fonts: title 13 pt, colour-bar label 12 pt, ticks 11 pt (`FS_*`); the arrow note is on a second line of the colour-bar label.
- Wave direction (H<sub>s</sub> images): arrows along the direction the waves travel, `Dwave` + 180°. `Dwave` is the nautical direction the waves come from, geographic (exactly opposite the Stokes drift heading, although its attribute says "to direction"). Box mean of unit vectors over 1 km boxes (`--dxw`, was 1.5 km until 2026-12-07), every arrow the same length; none where the box-mean H<sub>s</sub> is below 0.2 m (`WAVE_MIN_HS`, mostly the bay), nor where the model cell at the box centre (where the arrow is drawn) is land, dry or has H<sub>s</sub> below 0.2 m: boxes straddling the coast, the TJ estuary or the bay mouth otherwise drew an ocean-wave arrow inside the estuary or bay.
- Current vectors (dye and temperature images): the top-layer velocity at rho points, rotated to east/north, averaged over 1 km boxes (`--dx`) of wet cells; boxes less than half wet get no arrow. One arrow scale per movie (the 95th percentile speed is 1.2 boxes long), key arrow 0.5 m/s in the bottom right corner of the map (land). Arrow shaft and heads: `ARROW_STYLE`, shared by the current and wave-direction arrows.
- Surfzone currents (dye and temperature images; Sarah's and Falk's request, 2026-12-04): the 1 km boxes leave few arrows in the surfzone, so white arrows (same scale as the black ones) show the surfzone current every 1 km (`--szdx`) along the open coast, from the southern edge of the domain to the west end of Coronado (`SZ_WEST_LON`), plus blue labelled arrows at the three stations of Hydro_QC/Surfzone_Shelf_Currents_Dye (IB Pier, guard shack, Avenida Lunar; `SZ_STATIONS`). Method of that QC code: a cross-shore transect (7 m points, 100 m onshore to 800 m offshore, inverse-distance weights of the 4 nearest cells) normal to the smoothed coast; shoreline = last wet point going shoreward; surfzone = shoreline to the first local H<sub>s</sub> maximum going offshore (else the largest H<sub>s</sub>); current = mean of the depth-averaged ubar, vbar (wet faces) over it, drawn from the middle of the surfzone. The coast is found with eastward rays (south of `SZ_BEND_LAT`) and northward rays (Coronado), with a running min/max filter so inlets do not pull it inland; no regular point within 500 m of the Tijuana River mouth (`SZ_SKIP`), where the transect would run up the channel. Point Loma (rocky) has no surfzone points.
- Two zooms, only with `--zooms` (off by default: Falk wants the movies without them, 2026-12-04; dye and temperature images only; right of the full map, same height; dashed boxes A and B on the map; `ZOOMS`): A, Avenida Lunar to the border, 32.54–32.685°N, 117.195–117.115°W; B, the Tijuana River mouth to the south end of the domain, 32.42–32.57°N, 117.16–117.08°W; each about 7.5 × 16 km, about 2.3× the full map. They overlap at 32.54–32.57°N so that both show the whole river mouth (32.555–32.56°N) and the start of its plume. Current arrows in 500 m boxes (`--zdx`), surfzone every 500 m (`--zszdx`); the arrow scale is relative to the box (the 95th percentile speed is 1.2 boxes long), so each zoom has its own key arrow (on a white box, `key` in `ZOOMS`).
- Isobaths: 10, 20 and 50 m (`ISOBATHS`, as in the HF radar figures), dark grey with depth labels, on every image.
- Land: the grid mask (grey), dry intertidal cells lighter grey, coastline = mask edge. No cartopy.
- Times: Pacific time (PDT/PST) of each record, with the forecast hour and the run time (UTC): "hour 060 of run 2026-12-04 00 UTC".

## Test output

`test_images/` and `test_movies/` hold the images and review movies of the 2026-12-04 00 UTC run (mpeg4: ffmpeg on backwash has no libx264). The movies were made with `-framerate 8 -pattern_type glob` (all 61 images; a `%03d` pattern stops at hour 000 because the hours step by 2).

## Note on make_movies.sh

`make_movies.sh` puts `-r 8` after `-i`, so ffmpeg reads the images at its default 25 per second and drops frames to make 8 per second: the website LV4 movies have 21 of the 61 images (2.6 s). `-framerate 8` before `-i` would keep all of them. Not changed yet (Falk: the ffmpeg step is for later).

# Results

## Summary by configuration (means)

| config | clip_score | clip_top1 | grid_cleanliness | n_colors | ciede2000 | one_cell_regions_hard | one_cell_regions_easy | auto_usable | gen_seconds |
|---|---|---|---|---|---|---|---|---|---|
| base_clean | 27.424 | 0.570 | nan | 10.860 | 2.604 | 50.440 | 0.230 | 0.665 | 5.264 |
| base_naive | 27.293 | 0.650 | nan | 677.525 | nan | nan | nan | nan | 5.264 |
| base_raw | 28.814 | 0.825 | 24.941 | 57483.335 | nan | nan | nan | nan | 5.264 |
| lora_r16_clean | 26.017 | 0.350 | nan | 6.890 | 0.728 | 0.120 | 0.000 | 0.980 | 5.216 |
| lora_r16_half_clean | 26.342 | 0.435 | nan | 8.480 | 0.940 | 7.890 | 0.115 | 0.855 | 5.233 |
| lora_r16_half_naive | 26.218 | 0.525 | nan | 440.920 | nan | nan | nan | nan | 5.233 |
| lora_r16_half_raw | 26.166 | 0.480 | 12.309 | 16048.400 | nan | nan | nan | nan | 5.233 |
| lora_r16_naive | 25.567 | 0.390 | nan | 423.965 | nan | nan | nan | nan | 5.216 |
| lora_r16_raw | 25.412 | 0.365 | 2.171 | 11876.325 | nan | nan | nan | nan | 5.216 |
| lora_v2_clean | 25.768 | 0.395 | nan | 7.215 | 0.852 | 9.855 | 0.040 | 0.950 | 5.552 |
| lora_v2_half_clean | 26.509 | 0.480 | nan | 8.805 | 0.880 | 10.770 | 0.280 | 0.900 | 5.399 |
| lora_v2_half_naive | 26.240 | 0.550 | nan | 436.465 | nan | nan | nan | nan | 5.399 |
| lora_v2_half_raw | 26.294 | 0.525 | 14.251 | 16384.935 | nan | nan | nan | nan | 5.399 |
| lora_v2_naive | 25.579 | 0.430 | nan | 408.155 | nan | nan | nan | nan | 5.552 |
| lora_v2_raw | 25.448 | 0.435 | 2.356 | 13236.910 | nan | nan | nan | nan | 5.552 |

## Safety filter flags (images flagged by SD's built-in checker)

| variant | images | flagged | flag_rate |
|---|---|---|---|
| base | 200 | 12 | 0.060 |
| lora_r16 | 200 | 151 | 0.755 |
| lora_r16_half | 200 | 74 | 0.370 |
| lora_v2 | 200 | 122 | 0.610 |
| lora_v2_half | 200 | 73 | 0.365 |

## Cleaned sprites by category

| config | category | clip_score | auto_usable |
|---|---|---|---|
| base_clean | accessories | 25.599 | 0.725 |
| base_clean | creatures | 28.134 | 0.750 |
| base_clean | food | 27.465 | 0.550 |
| base_clean | furniture | 27.659 | 0.575 |
| base_clean | plants | 28.262 | 0.725 |
| lora_r16_clean | accessories | 24.199 | 0.975 |
| lora_r16_clean | creatures | 26.439 | 0.950 |
| lora_r16_clean | food | 26.694 | 1.000 |
| lora_r16_clean | furniture | 25.864 | 1.000 |
| lora_r16_clean | plants | 26.888 | 0.975 |
| lora_r16_half_clean | accessories | 24.700 | 0.875 |
| lora_r16_half_clean | creatures | 27.916 | 0.875 |
| lora_r16_half_clean | food | 25.256 | 0.850 |
| lora_r16_half_clean | furniture | 26.841 | 0.800 |
| lora_r16_half_clean | plants | 26.996 | 0.875 |
| lora_v2_clean | accessories | 23.344 | 0.975 |
| lora_v2_clean | creatures | 27.960 | 0.925 |
| lora_v2_clean | food | 26.609 | 0.950 |
| lora_v2_clean | furniture | 24.305 | 0.900 |
| lora_v2_clean | plants | 26.622 | 1.000 |
| lora_v2_half_clean | accessories | 24.493 | 0.950 |
| lora_v2_half_clean | creatures | 28.432 | 0.975 |
| lora_v2_half_clean | food | 26.218 | 0.925 |
| lora_v2_half_clean | furniture | 25.666 | 0.750 |
| lora_v2_half_clean | plants | 27.735 | 0.900 |

## Palette-reduction ablation

| variant | method | ciede2000 | n_colors | one_cell_regions |
|---|---|---|---|---|
| base | fixed | 11.016 | 8.380 | 35.080 |
| base | kmeans | 2.604 | 10.860 | 50.440 |
| base | median_cut | 4.387 | 6.935 | 44.780 |
| lora_r16 | fixed | 11.854 | 5.030 | 1.690 |
| lora_r16 | kmeans | 0.728 | 6.890 | 0.120 |
| lora_r16 | median_cut | 1.897 | 5.530 | 0.370 |
| lora_r16_half | fixed | 11.066 | 6.000 | 6.275 |
| lora_r16_half | kmeans | 0.940 | 8.480 | 7.890 |
| lora_r16_half | median_cut | 2.170 | 5.570 | 6.665 |
| lora_v2 | fixed | 10.284 | 5.410 | 7.265 |
| lora_v2 | kmeans | 0.852 | 7.215 | 9.855 |
| lora_v2 | median_cut | 2.199 | 5.540 | 9.280 |
| lora_v2_half | fixed | 9.681 | 6.220 | 9.130 |
| lora_v2_half | kmeans | 0.880 | 8.805 | 10.770 |
| lora_v2_half | median_cut | 2.287 | 5.545 | 9.290 |

## Paired tests (Wilcoxon signed-rank, matched on prompt + seed)

| stage | metric | a | b | pairs | mean_a | mean_b | diff_b_minus_a | wilcoxon_p |
|---|---|---|---|---|---|---|---|---|
| raw | grid_cleanliness | base | lora_r16 | 200 | 24.94 | 2.171 | -22.77 | 1.436e-34 |
| raw | grid_cleanliness | base | lora_r16_half | 200 | 24.94 | 12.31 | -12.63 | 1.051e-30 |
| raw | grid_cleanliness | base | lora_v2 | 200 | 24.94 | 2.356 | -22.59 | 1.436e-34 |
| raw | grid_cleanliness | base | lora_v2_half | 200 | 24.94 | 14.25 | -10.69 | 1.291e-28 |
| raw | grid_cleanliness | lora_r16 | lora_r16_half | 200 | 2.171 | 12.31 | 10.14 | 1.503e-34 |
| raw | grid_cleanliness | lora_r16 | lora_v2 | 200 | 2.171 | 2.356 | 0.1851 | 0.06631 |
| raw | grid_cleanliness | lora_r16 | lora_v2_half | 200 | 2.171 | 14.25 | 12.08 | 1.458e-34 |
| raw | grid_cleanliness | lora_r16_half | lora_v2 | 200 | 12.31 | 2.356 | -9.953 | 1.436e-34 |
| raw | grid_cleanliness | lora_r16_half | lora_v2_half | 200 | 12.31 | 14.25 | 1.942 | 5.021e-05 |
| raw | grid_cleanliness | lora_v2 | lora_v2_half | 200 | 2.356 | 14.25 | 11.89 | 1.436e-34 |
| raw | n_colors | base | lora_r16 | 200 | 5.748e+04 | 1.188e+04 | -4.561e+04 | 1.94e-34 |
| raw | n_colors | base | lora_r16_half | 200 | 5.748e+04 | 1.605e+04 | -4.143e+04 | 6.722e-34 |
| raw | n_colors | base | lora_v2 | 200 | 5.748e+04 | 1.324e+04 | -4.425e+04 | 7.242e-34 |
| raw | n_colors | base | lora_v2_half | 200 | 5.748e+04 | 1.638e+04 | -4.11e+04 | 2.543e-34 |
| raw | n_colors | lora_r16 | lora_r16_half | 200 | 1.188e+04 | 1.605e+04 | 4172 | 0.0009098 |
| raw | n_colors | lora_r16 | lora_v2 | 200 | 1.188e+04 | 1.324e+04 | 1361 | 0.08647 |
| raw | n_colors | lora_r16 | lora_v2_half | 200 | 1.188e+04 | 1.638e+04 | 4509 | 6.188e-08 |
| raw | n_colors | lora_r16_half | lora_v2 | 200 | 1.605e+04 | 1.324e+04 | -2811 | 0.09316 |
| raw | n_colors | lora_r16_half | lora_v2_half | 200 | 1.605e+04 | 1.638e+04 | 336.5 | 0.004503 |
| raw | n_colors | lora_v2 | lora_v2_half | 200 | 1.324e+04 | 1.638e+04 | 3148 | 0.0003685 |
| raw | clip_score | base | lora_r16 | 200 | 28.81 | 25.41 | -3.401 | 7.785e-22 |
| raw | clip_score | base | lora_r16_half | 200 | 28.81 | 26.17 | -2.648 | 1.495e-16 |
| raw | clip_score | base | lora_v2 | 200 | 28.81 | 25.45 | -3.366 | 9.56e-19 |
| raw | clip_score | base | lora_v2_half | 200 | 28.81 | 26.29 | -2.52 | 7.384e-14 |
| raw | clip_score | lora_r16 | lora_r16_half | 200 | 25.41 | 26.17 | 0.7534 | 0.004452 |
| raw | clip_score | lora_r16 | lora_v2 | 200 | 25.41 | 25.45 | 0.03535 | 0.929 |
| raw | clip_score | lora_r16 | lora_v2_half | 200 | 25.41 | 26.29 | 0.8813 | 0.0009198 |
| raw | clip_score | lora_r16_half | lora_v2 | 200 | 26.17 | 25.45 | -0.718 | 0.005955 |
| raw | clip_score | lora_r16_half | lora_v2_half | 200 | 26.17 | 26.29 | 0.1279 | 0.5647 |
| raw | clip_score | lora_v2 | lora_v2_half | 200 | 25.45 | 26.29 | 0.8459 | 6.023e-05 |
| clean | clip_score | base | lora_r16 | 200 | 27.42 | 26.02 | -1.407 | 1.489e-08 |
| clean | clip_score | base | lora_r16_half | 200 | 27.42 | 26.34 | -1.082 | 8.253e-06 |
| clean | clip_score | base | lora_v2 | 200 | 27.42 | 25.77 | -1.656 | 2.958e-10 |
| clean | clip_score | base | lora_v2_half | 200 | 27.42 | 26.51 | -0.915 | 6.085e-05 |
| clean | clip_score | lora_r16 | lora_r16_half | 200 | 26.02 | 26.34 | 0.325 | 0.2142 |
| clean | clip_score | lora_r16 | lora_v2 | 200 | 26.02 | 25.77 | -0.2488 | 0.2169 |
| clean | clip_score | lora_r16 | lora_v2_half | 200 | 26.02 | 26.51 | 0.4919 | 0.03416 |
| clean | clip_score | lora_r16_half | lora_v2 | 200 | 26.34 | 25.77 | -0.5738 | 0.02324 |
| clean | clip_score | lora_r16_half | lora_v2_half | 200 | 26.34 | 26.51 | 0.1668 | 0.391 |
| clean | clip_score | lora_v2 | lora_v2_half | 200 | 25.77 | 26.51 | 0.7406 | 0.001239 |
| clean | one_cell_regions_hard | base | lora_r16 | 200 | 50.44 | 0.12 | -50.32 | 1.428e-34 |
| clean | one_cell_regions_hard | base | lora_r16_half | 200 | 50.44 | 7.89 | -42.55 | 8.742e-33 |
| clean | one_cell_regions_hard | base | lora_v2 | 200 | 50.44 | 9.855 | -40.59 | 6.199e-27 |
| clean | one_cell_regions_hard | base | lora_v2_half | 200 | 50.44 | 10.77 | -39.67 | 3.757e-32 |
| clean | one_cell_regions_hard | lora_r16 | lora_r16_half | 200 | 0.12 | 7.89 | 7.77 | 9.839e-28 |
| clean | one_cell_regions_hard | lora_r16 | lora_v2 | 200 | 0.12 | 9.855 | 9.735 | 1.535e-11 |
| clean | one_cell_regions_hard | lora_r16 | lora_v2_half | 200 | 0.12 | 10.77 | 10.65 | 6.246e-30 |
| clean | one_cell_regions_hard | lora_r16_half | lora_v2 | 200 | 7.89 | 9.855 | 1.965 | 3.429e-06 |
| clean | one_cell_regions_hard | lora_r16_half | lora_v2_half | 200 | 7.89 | 10.77 | 2.88 | 2.614e-05 |
| clean | one_cell_regions_hard | lora_v2 | lora_v2_half | 200 | 9.855 | 10.77 | 0.915 | 1.01e-10 |
| clean | auto_usable | base | lora_r16 | 200 | 0.665 | 0.98 | 0.315 | 5.532e-15 |
| clean | auto_usable | base | lora_r16_half | 200 | 0.665 | 0.855 | 0.19 | 4.139e-08 |
| clean | auto_usable | base | lora_v2 | 200 | 0.665 | 0.95 | 0.285 | 4.648e-11 |
| clean | auto_usable | base | lora_v2_half | 200 | 0.665 | 0.9 | 0.235 | 4.806e-10 |
| clean | auto_usable | lora_r16 | lora_r16_half | 200 | 0.98 | 0.855 | -0.125 | 3.444e-06 |
| clean | auto_usable | lora_r16 | lora_v2 | 200 | 0.98 | 0.95 | -0.03 | 0.1088 |
| clean | auto_usable | lora_r16 | lora_v2_half | 200 | 0.98 | 0.9 | -0.08 | 0.0006467 |
| clean | auto_usable | lora_r16_half | lora_v2 | 200 | 0.855 | 0.95 | 0.095 | 0.001787 |
| clean | auto_usable | lora_r16_half | lora_v2_half | 200 | 0.855 | 0.9 | 0.045 | 0.07186 |
| clean | auto_usable | lora_v2 | lora_v2_half | 200 | 0.95 | 0.9 | -0.05 | 0.05878 |

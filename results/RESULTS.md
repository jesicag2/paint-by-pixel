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

## Safety filter flags (images flagged by SD's built-in checker)

| variant | images | flagged | flag_rate |
|---|---|---|---|
| base | 200 | 12 | 0.060 |
| lora_r16 | 200 | 151 | 0.755 |
| lora_r16_half | 200 | 74 | 0.370 |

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

## Paired tests (Wilcoxon signed-rank, matched on prompt + seed)

| stage | metric | a | b | pairs | mean_a | mean_b | diff_b_minus_a | wilcoxon_p |
|---|---|---|---|---|---|---|---|---|
| raw | grid_cleanliness | base | lora_r16 | 200 | 24.94 | 2.171 | -22.77 | 1.436e-34 |
| raw | grid_cleanliness | base | lora_r16_half | 200 | 24.94 | 12.31 | -12.63 | 1.051e-30 |
| raw | grid_cleanliness | lora_r16 | lora_r16_half | 200 | 2.171 | 12.31 | 10.14 | 1.503e-34 |
| raw | n_colors | base | lora_r16 | 200 | 5.748e+04 | 1.188e+04 | -4.561e+04 | 1.94e-34 |
| raw | n_colors | base | lora_r16_half | 200 | 5.748e+04 | 1.605e+04 | -4.143e+04 | 6.722e-34 |
| raw | n_colors | lora_r16 | lora_r16_half | 200 | 1.188e+04 | 1.605e+04 | 4172 | 0.0009098 |
| raw | clip_score | base | lora_r16 | 200 | 28.81 | 25.41 | -3.401 | 7.785e-22 |
| raw | clip_score | base | lora_r16_half | 200 | 28.81 | 26.17 | -2.648 | 1.495e-16 |
| raw | clip_score | lora_r16 | lora_r16_half | 200 | 25.41 | 26.17 | 0.7534 | 0.004452 |
| clean | clip_score | base | lora_r16 | 200 | 27.42 | 26.02 | -1.407 | 1.489e-08 |
| clean | clip_score | base | lora_r16_half | 200 | 27.42 | 26.34 | -1.082 | 8.253e-06 |
| clean | clip_score | lora_r16 | lora_r16_half | 200 | 26.02 | 26.34 | 0.325 | 0.2142 |
| clean | one_cell_regions_hard | base | lora_r16 | 200 | 50.44 | 0.12 | -50.32 | 1.428e-34 |
| clean | one_cell_regions_hard | base | lora_r16_half | 200 | 50.44 | 7.89 | -42.55 | 8.742e-33 |
| clean | one_cell_regions_hard | lora_r16 | lora_r16_half | 200 | 0.12 | 7.89 | 7.77 | 9.839e-28 |
| clean | auto_usable | base | lora_r16 | 200 | 0.665 | 0.98 | 0.315 | 5.532e-15 |
| clean | auto_usable | base | lora_r16_half | 200 | 0.665 | 0.855 | 0.19 | 4.139e-08 |
| clean | auto_usable | lora_r16 | lora_r16_half | 200 | 0.98 | 0.855 | -0.125 | 3.444e-06 |

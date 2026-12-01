# Training data sources

Only CC0 / public-domain sprites / CC-BY 4.0

## Dataset v1
| Folder in `data/raw/` | Pack / page name | URL | Author | License | Sprites kept | Downloaded |
|---|---|---|---|---|---|---|
| `food16` | 16x16 Food | https://opengameart.org/content/16x16-food | ARoachIFoundOnMyPillow | CC0 | 188 of 188 | 11-28-2026 |
| `kenney_indoor` | Roguelike Indoor Pack | https://opengameart.org/content/roguelike-indoor-pack | Kenney (kenney.nl) | CC0 | 60 of 461 | 11-28-2026 |


## Dataset v2 (rebalanced + cozier)

v1 was 75% food and the LoRA overfit to food-icon shapes. v2 balances four categories of food, furniture, creatures, plants and uses cozier art. food16 is not used in v2, and the Kenney tiles are reused.

| Folder in `data/raw_v2/` | Pack / page name | URL | Author | License | Sprites kept | Downloaded |
|---|---|---|---|---|---|---|
| `kenney_indoor` | Roguelike Indoor Pack | https://opengameart.org/content/roguelike-indoor-pack | Kenney (kenney.nl) | CC0 | 60 of 461 | 11-28-2026 |
| `cozy_food` | Pixel Food 32×32 | https://ghostpixxells.itch.io/pixelfood | ghostpixxells | CC0 | 60 of 461 | 12-01-2026 |
| `cute_food_tiles` | Cute Food Sprites | https://opengameart.org/content/cute-food-sprites | cwendeku | CC0 | 10 of 17 | 12-01-2026 |
| `tiny_creatures` | Tiny Creatures | https://opengameart.org/content/tiny-creatures | Clint Bellanger | CC0 | 32 of 180 | 12-01-2026 |
| `karsiori_flowers` | Free Pixel Art Flower Pack | https://karsiori.itch.io/free-pixel-art-flower-pack | karsiori | CC0 | 15 of 80 | 12-01-2026 |
| `flower_icons_tiles` | Pixel Flower Icons | https://opengameart.org/content/pixel-flower-icons | sicklyseraph | CC-BY 4.0 | 9 of 10 | 12-01-2026 |
| `plants_flowers` | Plants and Flowers Pixel Art | https://opengameart.org/content/plants-and-flowers-pixel-art | peony | CC-BY 4.0 | 8 of 19 | 12-01-2026 |

**Processing (both versions):** transparent PNGs are scaled up by a whole number (nearest-neighbor) onto a white
32×32 canvas, then enlarged to 512×512 (`scripts/prepare_dataset.py`). Sprite sheets (Kenney, Cute Food Sprites,
Pixel Flower Icons) were cut into single sprites with `scripts/split_sheet.py`.
- Tiny Creatures: opaque black background removed by flood-filling from the tile border. Plants and Flowers: shipped at 10× scale, shrunk back to 16×16 without loss. One training sprite (bonsai tree) was removed because it matches a held-out test prompt.

- Images are not stored in this repo (see .gitignore). Download each pack from its URL
  into `data/raw/<folder>/` to reproduce the dataset.


<!-- | | | | | | | | -->

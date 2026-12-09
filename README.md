# Multimodal Fake News Detection & CrisisMMD Damage Experiments

Repository for multimodal classification experiments and data splits related to CrisisMMD and the MDF-FND framework.

## Repository Contents

- `multimodal_fake_news_detection.py`: PyTorch script covering feature extraction (BERT & ResNet-50), MDF-FND model architecture (UEM, GAT, D-S dynamic fusion), baseline comparisons, and evaluation/plotting routines.
- `crisismmd_damage_train.csv`: Training split (2,468 rows; columns: `event_name`, `tweet_id`, `image_id`, `tweet_text`, `image_path`, `label`).
- `crisismmd_damage_dev.csv`: Validation/dev split (529 rows).
- `crisismmd_damage_test.csv`: Test split (529 rows).

## Dataset Notes

- The three `crisismmd_damage_*.csv` files contain 3,526 total records across 7 disaster events (`california_wildfires`, `hurricane_harvey`, `hurricane_irma`, `hurricane_maria`, `iraq_iran_earthquake`, `mexico_earthquake`, `srilanka_floods`) with integer labels `0`, `1`, and `2`.
- Image files referenced by `image_path` (`data_image/...`) are stored separately rather than inside the CSV files.
- `multimodal_fake_news_detection.py` currently includes Hugging Face `QCRI/CrisisMMD` (`informative`) loading / feature loading paths and can be adapted to local CSV + image paths and target class counts (`num_classes`) as needed.

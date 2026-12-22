# Recommendation proxies (50 on-view queries, index /content/drive/MyDrive/CPSC 4800 Final Project/yuagle code/indexes/clip-l14)

| method          |   same_classification@5 |   same_culture@5 |   off_view_rate |   mean_similarity |   intra_list_similarity |
|:----------------|------------------------:|-----------------:|----------------:|------------------:|------------------------:|
| random_offview  |                   0.084 |            0.18  |               1 |             0.577 |                   0.606 |
| visual+meta+mmr |                   0.872 |            0.804 |               1 |             0.837 |                   0.811 |
| visual_only     |                   0.78  |            0.532 |               1 |             0.846 |                   0.85  |

# Recommendation proxies (50 on-view queries, index /content/drive/MyDrive/CPSC 4800 Final Project/yuagle code/indexes/dinov2-b)

| method          |   same_classification@5 |   same_culture@5 |   off_view_rate |   mean_similarity |   intra_list_similarity |
|:----------------|------------------------:|-----------------:|----------------:|------------------:|------------------------:|
| random_offview  |                   0.084 |            0.18  |               1 |             0.116 |                   0.177 |
| visual+meta+mmr |                   0.856 |            0.712 |               1 |             0.647 |                   0.569 |
| visual_only     |                   0.808 |            0.592 |               1 |             0.657 |                   0.632 |

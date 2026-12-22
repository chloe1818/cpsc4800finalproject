# Real gallery photos (237 photos)

|                                                                                                               |   top1 |   top5 |   n |   detector_class_only_top1 |
|:--------------------------------------------------------------------------------------------------------------|-------:|-------:|----:|---------------------------:|
| ('/content/drive/MyDrive/CPSC 4800 Final Project/yuagle code/indexes/clip-l14', 'none', 'embed')              |  0.62  |  0.886 | 237 |                      0     |
| ('/content/drive/MyDrive/CPSC 4800 Final Project/yuagle code/indexes/clip-l14', 'none', 'embed+detvote+sift') |  0.705 |  0.92  | 237 |                      0     |
| ('/content/drive/MyDrive/CPSC 4800 Final Project/yuagle code/indexes/clip-l14', 'none', 'embed+sift')         |  0.705 |  0.92  | 237 |                      0     |
| ('/content/drive/MyDrive/CPSC 4800 Final Project/yuagle code/indexes/clip-l14', 'yolo', 'embed')              |  0.616 |  0.878 | 237 |                      0.376 |
| ('/content/drive/MyDrive/CPSC 4800 Final Project/yuagle code/indexes/clip-l14', 'yolo', 'embed+detvote+sift') |  0.671 |  0.886 | 237 |                      0.376 |
| ('/content/drive/MyDrive/CPSC 4800 Final Project/yuagle code/indexes/clip-l14', 'yolo', 'embed+sift')         |  0.675 |  0.89  | 237 |                      0.376 |
| ('/content/drive/MyDrive/CPSC 4800 Final Project/yuagle code/indexes/dinov2-b', 'none', 'embed')              |  0.899 |  0.975 | 237 |                      0     |
| ('/content/drive/MyDrive/CPSC 4800 Final Project/yuagle code/indexes/dinov2-b', 'none', 'embed+detvote+sift') |  0.916 |  0.983 | 237 |                      0     |
| ('/content/drive/MyDrive/CPSC 4800 Final Project/yuagle code/indexes/dinov2-b', 'none', 'embed+sift')         |  0.916 |  0.983 | 237 |                      0     |
| ('/content/drive/MyDrive/CPSC 4800 Final Project/yuagle code/indexes/dinov2-b', 'yolo', 'embed')              |  0.916 |  0.958 | 237 |                      0.376 |
| ('/content/drive/MyDrive/CPSC 4800 Final Project/yuagle code/indexes/dinov2-b', 'yolo', 'embed+detvote+sift') |  0.848 |  0.958 | 237 |                      0.376 |
| ('/content/drive/MyDrive/CPSC 4800 Final Project/yuagle code/indexes/dinov2-b', 'yolo', 'embed+sift')         |  0.886 |  0.958 | 237 |                      0.376 |

## Top-1 by object type (flat vs 3D)

|                                                                                                               |   ceramic |   flat |   metalwork |   other |   sculpture |   textile |
|:--------------------------------------------------------------------------------------------------------------|----------:|-------:|------------:|--------:|------------:|----------:|
| ('/content/drive/MyDrive/CPSC 4800 Final Project/yuagle code/indexes/clip-l14', 'none', 'embed')              |     0.438 |  0.484 |       0.808 |   0.333 |       0.84  |         1 |
| ('/content/drive/MyDrive/CPSC 4800 Final Project/yuagle code/indexes/clip-l14', 'none', 'embed+detvote+sift') |     0.551 |  0.968 |       0.846 |   0.444 |       0.753 |         1 |
| ('/content/drive/MyDrive/CPSC 4800 Final Project/yuagle code/indexes/clip-l14', 'none', 'embed+sift')         |     0.551 |  0.968 |       0.846 |   0.444 |       0.753 |         1 |
| ('/content/drive/MyDrive/CPSC 4800 Final Project/yuagle code/indexes/clip-l14', 'yolo', 'embed')              |     0.393 |  0.871 |       0.615 |   0.222 |       0.802 |         1 |
| ('/content/drive/MyDrive/CPSC 4800 Final Project/yuagle code/indexes/clip-l14', 'yolo', 'embed+detvote+sift') |     0.517 |  0.968 |       0.808 |   0.222 |       0.728 |         1 |
| ('/content/drive/MyDrive/CPSC 4800 Final Project/yuagle code/indexes/clip-l14', 'yolo', 'embed+sift')         |     0.528 |  0.968 |       0.769 |   0.222 |       0.741 |         1 |
| ('/content/drive/MyDrive/CPSC 4800 Final Project/yuagle code/indexes/dinov2-b', 'none', 'embed')              |     0.944 |  0.516 |       1     |   0.778 |       0.975 |         1 |
| ('/content/drive/MyDrive/CPSC 4800 Final Project/yuagle code/indexes/dinov2-b', 'none', 'embed+detvote+sift') |     0.921 |  0.871 |       1     |   0.778 |       0.914 |         1 |
| ('/content/drive/MyDrive/CPSC 4800 Final Project/yuagle code/indexes/dinov2-b', 'none', 'embed+sift')         |     0.921 |  0.871 |       1     |   0.778 |       0.914 |         1 |
| ('/content/drive/MyDrive/CPSC 4800 Final Project/yuagle code/indexes/dinov2-b', 'yolo', 'embed')              |     0.91  |  0.968 |       0.885 |   0.667 |       0.938 |         1 |
| ('/content/drive/MyDrive/CPSC 4800 Final Project/yuagle code/indexes/dinov2-b', 'yolo', 'embed+detvote+sift') |     0.798 |  0.968 |       0.885 |   0.667 |       0.864 |         1 |
| ('/content/drive/MyDrive/CPSC 4800 Final Project/yuagle code/indexes/dinov2-b', 'yolo', 'embed+sift')         |     0.843 |  0.968 |       0.885 |   0.667 |       0.926 |         1 |

## Confidence threshold for ('/content/drive/MyDrive/CPSC 4800 Final Project/yuagle code/indexes/dinov2-b', 'none', 'embed+detvote+sift')

- tau=0.34: answers 100% of photos, precision 0.915
- tau=0.712: answers 90% of photos, precision 0.939
- tau=0.788: answers 80% of photos, precision 0.942
- tau=0.832: answers 70% of photos, precision 0.945
- tau=0.877: answers 60% of photos, precision 0.944
- tau=0.915: answers 50% of photos, precision 0.958
- tau=0.954: answers 40% of photos, precision 0.958
- tau=1.033: answers 30% of photos, precision 0.972
- tau=1.118: answers 20% of photos, precision 1.000
- tau=1.206: answers 10% of photos, precision 1.000

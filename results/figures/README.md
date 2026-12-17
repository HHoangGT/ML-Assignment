# Captions

`src/report.py` writes the figures. Each caption says what the error bars mean.

| Figure | Caption |
|---|---|
| `few_label` | Linear probe on frozen features against the share of labelled training images. Pets shows the mean accuracy per class, the other datasets show accuracy. Bars at 1% and 10%: standard deviation over 3 labelled subsets. Bars at 100%: 95% bootstrap interval over the test images, or over whole bursts on Paddy Doctor. Each panel has its own y axis. Points with the same share are moved sideways so that they do not overlap. |
| `methods` | kNN, linear probe and fine-tuning on CIFAR-100 and Paddy Doctor. The bars are the ones of `few_label`. SimCLR was not fine-tuned. |
| `group_split` | Macro F1 on Paddy Doctor when random images, whole bursts or whole sessions are held out. A session is a pair of variety and age. Bars: standard deviation over 10 random splits. |
| `reproduction` | Our score minus the published score, in points. The grey band marks 1 point. Larger differences carry their value. |
| `ablation` | Change of the linear probe when the default feature is replaced, as the mean over 3 seeds. Bars: paired 95% bootstrap interval over the test images, or over whole bursts on Paddy Doctor. They do not cover the choice of the labelled images. Each panel has its own x axis. |
| `paddy_confusion` | Predictions of the DINOv2 ViT-B/14 linear probe on Paddy Doctor with all labels, as the mean over 3 seeds. Each row adds up to 100%. |

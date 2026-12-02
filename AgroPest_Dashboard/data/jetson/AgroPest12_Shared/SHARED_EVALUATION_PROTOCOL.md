# Cross-model evaluation protocol

DATA: Same corrected AgroPest-12 v2 training split and unchanged original validation/test splits, same class mapping, same test image IDs.
NO test-derived checkpoint selection; use validation AP50:95 to choose best checkpoint.
COCO category IDs 0..11; COCO bbox [x,y,width,height] ORIGINAL pixel coordinates.
Export test predictions to JSON records: {image_id,category_id,bbox,score}.
COCO bbox AP: IoU .50:.05:.95, 101-point interpolated, all areas, maxDets 100; AP50 uses IoU .50.
Prediction export score minimum 0.001, top 100 predictions/image. Same for each model.
Detection P/R/F1: micro TP/FP/FN with class-aware greedy matching, IoU >=.50, confidence >=.25.
Unmatched predictions are FPs; unmatched ground truths are FNs.
Per-class P/R uses the same operating point; macro can be computed as unweighted mean of 12 class P/R values.
DO NOT use COCO Average Recall as ordinary recall; do not mix COCO recall and operating-point recall.
RT-DETR inference uses no NMS; YOLO variants must document their NMS conf/IoU/max_det and export at low conf.
Image input size for all three models: 640x640, but letterboxing/direct resize must be documented.
Some frameworks' raw predictions differ; report each postprocess and any unavoidable variation.
No architecture-specific GFLOPs should be presented as a directly measured comparable number unless measured with the same verified convention.
Frozen benchmark subset is for Jetson latency repeatability; report detection accuracy on ALL 546 test images (if confirmed).
Do not alter splits when fixing leakage without team coordination and a versioned corrected manifest.


MANDATORY DATASET CORRECTION:
Use train_manifest.csv containing exactly 11500 images.
Exclude the files in excluded_training_images.csv.
Do not train directly on the uncorrected training directory.

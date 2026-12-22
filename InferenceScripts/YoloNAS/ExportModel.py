from super_gradients.common.object_names import Models
from super_gradients.training import models
from super_gradients.conversion import DetectionOutputFormatMode
from super_gradients.conversion.conversion_enums import ExportQuantizationMode
from super_gradients.conversion import ExportTargetBackend

#model = models.get(Models.YOLO_NAS_L, pretrained_weights="coco")


model = models.get(Models.YOLO_NAS_S, pretrained_weights="coco")
"""model = models.get(
    Models.YOLO_NAS_L,
    num_classes=3,
    checkpoint_path=f"average_model.pth"
)"""

export_result = model.export(
    "yolonas_m.onnx",
    confidence_threshold = 0.1,
    nms_threshold = 0.5,
    num_pre_nms_predictions = 1000,
    max_predictions_per_image = 1000,
    output_predictions_format = DetectionOutputFormatMode.FLAT_FORMAT,
    engine=ExportTargetBackend.TENSORRT
)

print(export_result)

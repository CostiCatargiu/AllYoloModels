import torch
from super_gradients.training import models

device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
model = models.get("yolo_nas_s", pretrained_weights="coco").to(device)
# out = model.predict("/home/constantin/Doctorat/YoloModels/testVideos/_trafficintersection7.mp4").save("kitchen_small_items_detections.mp4")
# out.show()

predictions = model.predict('/home/constantin/Doctorat/YoloModels/testVideos/_trafficintersection7.mp4').save('/home/constantin/Doctorat/YoloModels/testVideos/1result.mp4')
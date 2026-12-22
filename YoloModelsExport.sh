#!/bin/bash

source UtilFunctions.sh
##Delete cache labels
#delete_cache

datasetPath=$(yq e '.datasetPath' parameters.yaml)
conf_thr=0.4
device=0
thr_metric=0.6
fontSize=1.0
fontThickness=4
ypos=40
labelTextColor="white"
labelTextSize=1
video_index=1
initialypos=20
nrCompareFrames=4
boxSimilarity=5
saveConfusedPred=true
weightsType=pytorch
display_info=1

export PARAMETER="$select_model"
export VIDEO_PATH="$source_video"
export CONF_THR="$conf_thr"
export METRIC_THR="$thr_metric"
export LABEL_SIZE="$labelTextSize"
export LABEL_COLOR="$labelTextColor"
export INITIALYPOS="$initialypos"
export NR_COMPARE_FRAMES="$nrCompareFrames"
export BOX_SIMILARITY="$boxSimilarity"

export FONT_SCALE="$fontSize"
export FONT_THICKNESS="$fontThickness"
export POS_SCALE="$ypos"
export DISPLAY_INFO="$display_info"



datasetPath=$(yq e '.datasetPath' parameters.yaml)

# Check if the required parameter is provided
if [ "$#" -eq 0 ]; then
    usage
    exit 1
fi

# Assign required parameter to a variable
select_model="$1"
shift


usage() {
    echo "Usage: $0 <required param> [optional_param1] ... [optional_param13]"
    echo "Parameters:"
    echo "  required_param: YoloModel that want to use for export: [yolov5n, yolov5s, yolov5m, yolov5l, yolov5x], [yolov6n, yolov6s, yolov6m, yolov6l]"
    echo "  required_param: YoloModel that want to use for inference: [yolov7, yolov7-x, yolov7-w6, yolov7-d6, yolov7-e6e]"
    echo "  required_param: YoloModel that want to use for inference: [yolov8n, yolov8s, yolov8m, yolov8l, yolov8x], [yolov9-c, yolov9-e, gelan-c, gelan-e]"
    echo "  optional_param1 (-p1 || --weights): default: = /ExperimentalResults/YoloV.../weights/model.pt"
    echo "  optional_param2 (-p2 || --exportType): default: = $exportType (choose between onnx and engine)"

}

# Parse optional parameters
while [[ "$#" -gt 0 ]]; do
    case $1 in
        -p1|--weights)
            weights="$2"
            shift 2
            ;;
        -p2|--exportType)
            exportType="$2"
            shift 2
            ;;

        *)  # Unknown option
            echo "Unknown option: $1"
            usage
            exit 1
            ;;
    esac
done


export LABEL_SIZE="$labelTextSize"
export LABEL_COLOR="$labelTextColor"

current_location=$(pwd)
experimetsPath=$current_location/ExperimentalResults
inferenceScriptsPath=$current_location/InferenceScripts/

if [[ "$select_model" == *"yolov5"* ]]; then

    if [[ "$weights" == *"exp"* ]]; then
        weight=${current_location}/ExperimentalResults/YoloV5/train/${weights}/weights/best.pt
   elif [ -z "$weights" ]; then
      weight=$experimetsPath/YoloV5/weights/$select_model.pt
    fi

    cd "$current_location/YoloModels/YoloV5/"
    if [[ "$exportType" == *"engine"* ]]; then
        python3 export.py \
          --weights $weight \
          --include $exportType \
          --device 0 \
          --half

    elif [[ "$exportType" == *"onnx"* ]]; then
        python3 export.py \
          --weights $weight \
          --include $exportType \
          --device 0
    fi

elif [[ "$select_model" == *"yolov6"* ]]; then

    if [[ "$weights" == *"exp"* ]]; then
        weight=${current_location}/ExperimentalResults/YoloV6/train/${weights}/weights/best.pt
   elif [ -z "$weights" ]; then
      weight=$experimetsPath/YoloV6/weights/$select_model.pt
    fi

  if [[ "$exportType" == *"engine"* ]]; then
      echo "weights $weight"
      base_weight_path="${weight%.*}"
      echo "path is $base_weight_path"
      new_weight_path=${base_weight_path}.onnx
      trt_weight_path=${base_weight_path}.trt
      cd "$current_location/YoloModels/YoloV6/TensorRT-For-YOLO-Series"
      python3 export.py -o $new_weight_path -e $trt_weight_path --end2end

  elif [[ "$exportType" == *"onnx"* ]]; then
    cd "$current_location/YoloModels/YoloV6/deploy/ONNX"
#      python3 export_onnx.py --weights $weight --end2end --topk-all 1000 --iou-thres 0.65 --conf-thres 0.35 --img-size 640 --simplify
      python3 export_onnx.py --weights $weight --img  640 --batch 1 --trt-version 8 --end2end
  fi

elif [[ "$select_model" == *"yolov7"* ]]; then

    if [[ "$weights" == *"exp"* ]]; then
        weight=${current_location}/ExperimentalResults/YoloV7/train/${weights}/weights/best.pt
   elif [ -z "$weights" ]; then
      weight=$experimetsPath/YoloV7/weights/$select_model.pt
    fi

  cd "$current_location/YoloModels/YoloV7/"
  if [[ "$exportType" == *"engine"* ]]; then
      python3 export.py --weights $weight --grid --end2end --simplify --topk-all 100 --iou-thres 0.65 --conf-thres 0.35 --img-size 640 640
      base_weight_path=${weight%.pt}
      new_weight_path=${base_weight_path}.onnx
      trt_weight_path=${base_weight_path}.trt
      cd "$current_location/YoloModels/YoloV7/tensorrt-python/"
        python3 export.py -o $new_weight_path -e $trt_weight_path -p fp16

  elif [[ "$exportType" == *"onnx"* ]]; then
      python3 export.py --weights $weight --grid --end2end --simplify --topk-all 100 --iou-thres 0.65 --conf-thres 0.35 --img-size 640 640
  fi

elif [[ "$select_model" == *"yolov8"* ]]; then

    if [[ "$weights" == *"exp"* ]]; then
        weight=${current_location}/ExperimentalResults/YoloV8/train/${weights}/weights/best.pt
   elif [ -z "$weights" ]; then
      weight=$experimetsPath/YoloV8/weights/$select_model.pt
    fi

    cd "$current_location/YoloModels/YoloV7/"
    if [[ "$exportType" == *"engine"* ]]; then
      yolo export model=$weight \
            format=engine half=True \
            simplify opset=13 workspace=16

    elif [[ "$exportType" == *"onnx"* ]]; then
      yolo export model=$weight format=onnx simplify=False half=False
    fi

elif [[ "$select_model" == *"yolov9"* ]]; then

    if [[ "$weights" == *"exp"* ]]; then
        weight=${current_location}/ExperimentalResults/YoloV9/train/${weights}/weights/best.pt
   elif [ -z "$weights" ]; then
      weight=$experimetsPath/YoloV9/weights/$select_model.pt
    fi

    cd "$current_location/YoloModels/YoloV9/"
    if [[ "$exportType" == *"engine"* ]]; then
        python3 export.py \
          --weights $weight \
          --data $datasetPath \
          --include $exportType \
          --device 0 \
          --half

    elif [[ "$exportType" == *"onnx"* ]]; then
        python3 export.py \
          --weights $weight \
          --data $datasetPath \
          --include $exportType \
          --device 0
    fi


elif [[ "$select_model" == *"gelan"* ]]; then

    if [[ "$weights" == *"exp"* ]]; then
        weight=${current_location}/ExperimentalResults/YoloV9/trainGelan/${weights}/weights/best.pt
   elif [ -z "$weights" ]; then
      weight=$experimetsPath/YoloV9/weightsGelan/$select_model.pt
    fi

    cd "$current_location/YoloModels/YoloV9/"
    if [[ "$exportType" == *"engine"* ]]; then
        python3 export.py \
          --weights $weight \
          --data $datasetPath \
          --include $exportType \
          --device 0 \
          --imgsz 640 \
          --half

    elif [[ "$exportType" == *"onnx"* ]]; then
        python3 export.py \
          --weights $weight \
          --data $datasetPath \
          --include $exportType \
          --device 0
    fi

elif [[ "$select_model" == *"yolov10"* ]]; then

    if [[ "$weights" == *"exp"* ]]; then
        weight=${current_location}/ExperimentalResults/YoloV10/train/${weights}/weights/best.pt
   elif [ -z "$weights" ]; then
      weight=$experimetsPath/YoloV10/weights/$select_model.pt
    fi

    cd "$current_location/YoloModels/YoloV5/"
    if [[ "$exportType" == *"engine"* ]]; then
      yolo export model=$weight \
            format=engine half=True \
            simplify opset=13 workspace=16

    elif [[ "$exportType" == *"onnx"* ]]; then
      yolo export model=$weight \
            format=onnx opset=13 simplify
    fi


elif [[ "$select_model" == *"yolo_nas"* ]]; then
  if [[ "$weights" == *"exp"* ]]; then
        weight=${current_location}/ExperimentalResults/YoloV10/train/${weights}/weights/best.pt
  elif [ -z "$weights" ]; then
      weight=$experimetsPath/YoloV10/weights/$select_model.pt
  fi

  cd "$current_location/InferenceScripts/YoloNAS/"
  python3 ExportModel.py
#      python3 /home/constantin/Doctorat/YoloModels/Yolo-TensorRT/YOLO-NAS/pytorch2onnx.py --weights yolo_nas_s.pt --output yolo_nas_s2.onnx
#      python3  /home/constantin/Doctorat/YoloModels/Yolo-TensorRT/YOLO-NAS/add_nms_plugins.py\
#              --model /home/constantin/Doctorat/YoloModels/YoloLib2/InferenceScripts/YoloNAS/yolo_nas_s2.onnx
  else
    echo "Invalid model. Please provide either 'yolov5', 'yolov6', 'yolov7', 'yolov8', 'yolov9' or 'yolonas'."
fi


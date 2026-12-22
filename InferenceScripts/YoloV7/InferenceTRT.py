import os
import re
import sys
import cv2
import torch
import random
import time
import numpy as np
import tensorrt as trt
from collections import OrderedDict, namedtuple
import argparse
sys.path.append('../../InferenceScripts')
from UtilFunctions import generate_color_mapping, compute_brightness, best_text_color, get_class_names, CalcFPS, average_conf, avg_time, show_detailsV7


labelSize = float(os.environ.get('LABEL_SIZE'))
class_names = get_class_names()
class_names = [item.lower() for item in class_names]
txtcolor = generate_color_mapping(len(class_names))

classesFilter = os.environ.get('FILTER_LIST', '').split(',')
conf_list = []
conf_scpre = []

def get_incremented_path_and_create_dir(base_output_dir, input_video_path):
    input_file_name = os.path.basename(input_video_path)

    existing_dirs = [d for d in os.listdir(base_output_dir) if
                     re.match(r'^exp_trafficp\d*$', d) and os.path.isdir(os.path.join(base_output_dir, d))]

    if existing_dirs:
        existing_nums = [int(d[3:] or 0) for d in existing_dirs]
        next_num = max(existing_nums) + 1
    else:
        next_num = 1

    new_exp_dir = f"exp{next_num}"
    new_exp_dir_path = os.path.join(base_output_dir, new_exp_dir)
    os.makedirs(new_exp_dir_path, exist_ok=True)
    new_path = os.path.join(new_exp_dir_path, input_file_name)
    return new_path

def main(input_video_path, weights):
    w = weights
    device = torch.device('cuda:0')
    fps_calculator = CalcFPS()

    # Set default output resolution to Full HD
    output_width = 1280
    output_height = 720
    base_output_dir = '/home/constantin/Doctorat/YoloLib/ExperimentalResults/YoloV7/infer'
    output_video_path = get_incremented_path_and_create_dir(base_output_dir, input_video_path)
    # Infer TensorRT Engine
    Binding = namedtuple('Binding', ('name', 'dtype', 'shape', 'data', 'ptr'))
    logger = trt.Logger(trt.Logger.INFO)
    trt.init_libnvinfer_plugins(logger, namespace="")
    with open(w, 'rb') as f, trt.Runtime(logger) as runtime:
        model = runtime.deserialize_cuda_engine(f.read())

    bindings = OrderedDict()

    # Print all binding names
    print("Binding names in the model:")
    for index in range(model.num_bindings):
        name = model.get_binding_name(index)
        print(name)

    for index in range(model.num_bindings):
        name = model.get_binding_name(index)
        dtype = trt.nptype(model.get_binding_dtype(index))
        shape = tuple(model.get_binding_shape(index))
        if any(dim < 0 for dim in shape):
            raise ValueError("Shape contains negative dimensions.")
        data = torch.from_numpy(np.empty(shape, dtype=np.dtype(dtype))).to(device)
        bindings[name] = Binding(name, dtype, shape, data, int(data.data_ptr()))
    binding_addrs = OrderedDict((n, d.ptr) for n, d in bindings.items())
    context = model.create_execution_context()

    def letterbox(im, new_shape=(640, 640), color=(114, 114, 114), auto=True, scaleup=True, stride=32):
        shape = im.shape[:2]
        if isinstance(new_shape, int):
            new_shape = (new_shape, new_shape)
        r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
        if not scaleup:
            r = min(r, 1.0)
        new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
        dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
        if auto:
            dw, dh = np.mod(dw, stride), np.mod(dh, stride)
        dw /= 2
        dh /= 2
        if shape[::-1] != new_unpad:
            im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
        return im, r, (dw, dh)

    def postprocess(boxes, r, dwdh):
        dwdh = torch.tensor(dwdh * 2).to(boxes.device)
        boxes -= dwdh
        boxes /= r
        return boxes

    names = get_class_names()
    names = [item.lower() for item in names]
    colors = {name: [random.randint(0, 255) for _ in range(3)] for i, name in enumerate(names)}

    # Open the input video
    cap = cv2.VideoCapture(input_video_path)
    if not cap.isOpened():
        print("Error: Could not open input video.")
        exit()

    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Define the codec and create VideoWriter object
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (output_width, output_height))

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = img.copy()
        image, ratio, dwdh = letterbox(image, auto=False)
        image = image.transpose((2, 0, 1))
        image = np.expand_dims(image, 0)
        image = np.ascontiguousarray(image)

        im = image.astype(np.float32)
        im = torch.from_numpy(im).to(device)
        im /= 255

        # Inference
        start = time.perf_counter()
        binding_addrs['images'] = int(im.data_ptr())
        context.execute_v2(list(binding_addrs.values()))
        inf_time = time.perf_counter() - start
        fps_calculator.update(1.0 / inf_time)
        avg_fps = fps_calculator.accumulate()

        nums = bindings['num_dets'].data
        boxes = bindings['det_boxes'].data
        scores = bindings['det_scores'].data
        classes = bindings['det_classes'].data

        boxes = boxes[0, :nums[0][0]]
        scores = scores[0, :nums[0][0]]
        classes = classes[0, :nums[0][0]]
        dets = []
        confidence_list = []

        for box, score, cl in zip(boxes, scores, classes):
            colorr = txtcolor[cl.item()]
            txt_color = best_text_color(colorr)
            for i in range(0, len(classesFilter)):
                if classesFilter[i] != names[cl]:
                    box = postprocess(box, ratio, dwdh).round().int()
                    name = names[cl]
                    dets.append(name)
                    color = colors[name]

                    name += ' ' + str(round(float(score), 2))
                    # Draw the rectangle and text with background
                    text_size = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, labelSize, 8)[0]
                    text_x, text_y = int(box[0]), int(box[1]) - 2
                    cv2.rectangle(frame, (text_x, text_y - text_size[1]), (text_x + text_size[0], text_y), colorr, -1)
                    cv2.putText(frame, name, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, labelSize, txt_color, thickness=4)
                    confidence = float(score)
                    confidence_str = f"{confidence:.2f}"
                    confidence_list.append(int(cl.item()))
                    confidence_list.append(confidence_str)

                    # Draw the bounding box with increased thickness
                    cv2.rectangle(frame, box[:2].tolist(), box[2:].tolist(), colorr, 4)  # Increased thickness to 7

        conf_list.append(confidence_list)
        # Resize the frame to the desired output size
        resized_frame = cv2.resize(frame, (output_width, output_height))


        show_detailsV7(resized_frame, dets,inf_time, avg_fps)

        # cv2.imshow('Frame', resized_frame)
        # if cv2.waitKey(1) & 0xFF == ord('q'):
        #     break

        # Write the resized frame to the output video
        out.write(resized_frame)

    # Release the video capture and writer
    cap.release()
    out.release()

    # Close all OpenCV windows
    cv2.destroyAllWindows()

    print(f"Video saved to {output_video_path}")
    new_path = os.path.dirname(output_video_path)
    coord_list = []
    average_conf(conf_list, coord_list, new_path)
    avg_time(new_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Video Inference Script")
    parser.add_argument("input_video_path", type=str, help="Path to the input video file")
    parser.add_argument("weights", type=str, help="Path to the output video file")

    args = parser.parse_args()

    t1 = time.time()
    main(args.input_video_path, args.weights)
    print("total time", time.time()-t1)
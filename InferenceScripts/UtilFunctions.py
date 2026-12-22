# from supervision.draw.utils import draw_text
import os, cv2
from collections import deque
import numpy as np
import json, time
from ultralytics.utils.plotting import colors
import yaml, torch
from tabulate import tabulate
from collections import Counter

nas_fps=0
nas_time=0
fps_list=[]
inf_list = []
frames = -1
yolo_model = os.environ.get('PARAMETER')
conf_thr = os.environ.get('CONF_THR')
metric_thr = float(os.environ.get('METRIC_THR'))
device_name = os.environ.get('DEVICE_PARAMETER')
classesCount = os.environ.get('COUNT_LIST', '').split(',')
countFlag = os.environ.get('COUNT_FLAG')
fontScale = float(os.environ.get('FONT_SCALE'))
font_thickness = int(os.environ.get('FONT_THICKNESS'))
posScale = int(os.environ.get('POS_SCALE'))
maxCompareFrames = int(os.environ.get('NR_COMPARE_FRAMES'))
weights_used = os.environ.get('WEIGHTS_USED')
box_similarity = int(os.environ.get('BOX_SIMILARITY'))

video_path = ""
initialypos = int(os.environ.get('INITIALYPOS'))
frames_extract = []


current_dir = os.path.dirname(os.path.abspath(__file__))
yaml_file_path = os.path.join(current_dir, '../parameters.yaml')

colorss = [
    {"name": "Red", "rgb": (255, 0, 0)},
    {"name": "Orange", "rgb": (255, 165, 0)},
    {"name": "Blue", "rgb": (0, 0, 255)},
    {"name": "Black", "rgb": (0, 0, 0)},
    {"name": "Purple", "rgb": (128, 0, 128)},
    {"name": "Green", "rgb": (0, 128, 0)},
    {"name": "Magenta", "rgb": (255, 0, 255)},
    {"name": "Pink", "rgb": (255, 192, 203)}
]

from typing import List, Tuple
import random


def generate_color_mapping(num_classes: int) -> List[Tuple[int, ...]]:
    """Generate a unique BGR color for each class from a predefined list of 10 colors
    and additional generated colors if needed.

    :param num_classes: The number of classes in the dataset.
    :return:            List of BGR colors for each class.
    """
    # Predefined list of 10 BGR colors
    predefined_colors = [
    (255, 0, 0),    # Red
    (0, 255, 0),    # Green
    (0, 0, 255),    # Blue
    (255, 255, 0),  # Yellow
    (255, 0, 255),  # Magenta
    (0, 255, 255),  # Cyan
    (128, 0, 128),  # Purple
    (255, 165, 0),  # Orange
    (128, 128, 0),  # Olive
    (0, 128, 128)   # Teal
]

    # If the number of classes is less than or equal to 10, return the predefined colors
    if num_classes <= len(predefined_colors):
        return predefined_colors[:num_classes]

    # Generate additional colors if num_classes > 10
    additional_colors = []
    for _ in range(num_classes - len(predefined_colors)):
        color = tuple(random.randint(0, 255) for _ in range(3))
        while color in predefined_colors or color in additional_colors:
            color = tuple(random.randint(0, 255) for _ in range(3))
        additional_colors.append(color)

    return predefined_colors + additional_colors

def best_text_color(background_color: Tuple[int, int, int]) -> Tuple[int, int, int]:
    """Determine the best color for text to be visible on a given background color.

    :param background_color: RGB values of the background color.
    :return: RGB values of the best text color for the given background color.
    """

    # If the brightness is greater than 0.5, use black text; otherwise, use white text.
    if compute_brightness(background_color) > 0.5:
        return (0, 0, 0)  # Black
    else:
        return (255, 255, 255)  # White


def compute_brightness(color: Tuple[int, int, int]) -> float:
    """Computes the brightness of a given color in RGB format. From https://alienryderflex.com/hsp.html

    :param color: A tuple of three integers representing the RGB values of the color.
    :return: The brightness of the color.
    """
    return (0.299 * color[0] + 0.587 * color[1] + 0.114 * color[0]) / 255

# Function to read the YAML file
def read_yaml(file_path):
    with open(file_path, 'r') as file:
        lines = file.readlines()

    # Filter out commented lines and join them
    active_lines = [line for line in lines if not line.strip().startswith('#')]
    active_content = ''.join(active_lines)

    # Parse the active YAML content
    data = yaml.safe_load(active_content)
    return data

used_config = read_yaml(yaml_file_path)
dataset_path = used_config.get('datasetPath')

def get_class_names():
    with open(dataset_path, 'r') as file:
        data = yaml.safe_load(file)
        names = data['names']
    return names

def get_nr_frames():
    global video_path
    video_path = os.environ.get('VIDEO_PATH')
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: Unable to open the video file.")
        exit()
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return total_frames

def get_nas_fps(avg_fps, inf_time):
    global nas_time, nas_fps
    nas_fps = avg_fps
    nas_time = inf_time
    return nas_fps, nas_time

def draw_text(
        img,
        text,
        font=cv2.FONT_HERSHEY_SIMPLEX,
        pos=(0, 0),
        font_scale=2,
        font_thickness=2,
        text_color=(255, 255, 0),
        text_color_bg=(0, 0, 0)
):
    offset = (5, 5)
    x, y = pos
    text_size, _ = cv2.getTextSize(text, font, font_scale, font_thickness)
    text_w, text_h = text_size
    rec_start = tuple(x - y for x, y in zip(pos, offset))
    rec_end = tuple(x + y for x, y in zip((x + text_w, y + text_h), offset))
    cv2.rectangle(img, rec_start, rec_end, text_color_bg, -1)
    cv2.putText(
        img,
        text,
        (x, int(y + text_h + font_scale - 1)),
        font,
        font_scale,
        text_color,
        font_thickness,
        cv2.LINE_AA,
    )
    return text_size

def show_details(p, im0, dets, inference_time, avg_fps):
    global nrFrames, frames, yolo_model, conf_thr, metric_thr, device_name, classesCount, countFlag, font_thickness, fontScale, posScale, fps_list, inf_list, initialypos, colorss
    nrFrames = get_nr_frames()
    frames +=1
    avg_fps = int(round(avg_fps))
    fps_list.append(avg_fps)
    inference_time_ms = inference_time *1000
    inf_list.append(inference_time_ms)
    # dets = [item.lower() for item in dets]
    dets = [item.lower() if isinstance(item, str) else item for item in dets]
    draw_text(im0, f"{device_name} | Model: {yolo_model}", pos=(20, initialypos), font_scale=fontScale,
              text_color=colors(15,True), text_color_bg=(255, 255, 255), font_thickness=font_thickness,)

    draw_text(im0, f"Frames: {frames}/{nrFrames} | FPS: {avg_fps:0.1f}  | Time: {inference_time_ms:0.1f}ms/frame", pos=(20, initialypos+posScale), font_scale=fontScale,
              text_color=(204, 85, 17), text_color_bg=(255, 255, 255), font_thickness=font_thickness,)

    if countFlag =='ok':
        nr_dets = []
        for i in range(0, len(classesCount)):
            ok = 0
            for j in range(0, (len(dets))):
                if dets[j] == classesCount[i] or str(dets[j])[:-1] == classesCount[i]:
                    nr_dets.append(str(dets[j-1]))
                    ok = 1
            if ok == 0:
                nr_dets.append('0')
        # total_det=sum(nr_dets)
        total_det = sum([int(i) for i in nr_dets if type(i)== int or i.isdigit()])
        for i in range(0, len(classesCount)):
            color = colorss[i]  # Use modulo to cycle through colors if classesCount is longer than colors
            rgb = color["rgb"]
            draw_text(im0, f"{classesCount[i]}:{nr_dets[i]}",
                      pos=(20, initialypos + posScale * (i + 2)), font_scale=fontScale,
                      text_color=rgb, text_color_bg=(255, 255, 255), font_thickness=font_thickness)

        draw_text(im0, f"total: {total_det}",
                  pos=(20, initialypos + posScale * (len(classesCount) + 2)), font_scale=fontScale,
                  text_color=(100, 149, 237), text_color_bg=(255, 255, 255), font_thickness=font_thickness)

    cv2.imshow(str(p), im0)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        exit(1)
    if frames == nrFrames:
        cv2.destroyAllWindows()
    return im0

def show_detailsV7(im0, dets, inference_time, avg_fps):
    global nrFrames, frames, yolo_model, conf_thr, metric_thr, device_name, classesCount, countFlag, font_thickness, fontScale, posScale, fps_list, inf_list, initialypos
    nrFrames = get_nr_frames()
    frames +=1
    avg_fps = int(round(avg_fps))
    fps_list.append(avg_fps)
    inference_time_ms = inference_time * 1000
    inf_list.append(inference_time_ms)
    counts = {}
    for item in dets:
        if item in counts:
            counts[item] += 1
        else:
            counts[item] = 1
    result = []
    for key, value in counts.items():
        result.extend([value, key])

    draw_text(im0, f"{device_name} | Model: {yolo_model}", pos=(20, initialypos), font_scale=fontScale,
              text_color=colors(15,True), text_color_bg=(255, 255, 255), font_thickness=font_thickness)

    draw_text(im0, f"Frames: {frames}/{nrFrames} | FPS: {avg_fps:0.1f}  | Time: {inference_time_ms:0.1f}ms/frame", pos=(20, initialypos+posScale), font_scale=fontScale,
              text_color=(204, 85, 17), text_color_bg=(255, 255, 255), font_thickness=font_thickness)

    if countFlag =='ok':
        nr_dets = []
        for i in range(0, len(classesCount)):
            ok = 0
            for j in range(0, (len(result))):
                if result[j] == classesCount[i] or str(result[j])[:-1] == classesCount[i]:
                    nr_dets.append(str(result[j-1]))
                    ok = 1
            if ok == 0:
                nr_dets.append('0')
        # total_det=sum(nr_dets)
        total_det = sum([int(i) for i in nr_dets if type(i)== int or i.isdigit()])
        for i in range(0, len(classesCount)):
            color = colorss[i]  # Use modulo to cycle through colors if classesCount is longer than colors
            rgb = color["rgb"]
            draw_text(im0, f"{classesCount[i]}:{nr_dets[i]}",
                      pos=(20, initialypos + posScale * (i + 2)), font_scale=fontScale,
                      text_color=rgb, text_color_bg=(255, 255, 255), font_thickness=font_thickness)

        draw_text(im0, f"total: {total_det}",
                  pos=(20, initialypos + posScale * (len(classesCount) + 2)), font_scale=fontScale,
                  text_color=(100, 149, 237), text_color_bg=(255, 255, 255), font_thickness=font_thickness)

    cv2.imshow("result", im0)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        exit(1)
    if frames == nrFrames:
        cv2.destroyAllWindows()
    return im0

def show_detailsNAS(im0,dets):

    global nas_time, nas_fps, nrFrames, frames, yolo_model, conf_thr, metric_thr, device_name, classesCount, countFlag, font_thickness, fontScale, posScale, fps_list, inf_list, initialypos
    nrFrames = get_nr_frames()
    frames +=1
    avg_fps = nas_fps
    inference_time = nas_time
    avg_fps = int(round(avg_fps))
    fps_list.append(avg_fps)
    inference_time_ms = inference_time *1000
    inf_list.append(inference_time_ms)

    draw_text(im0, f"{device_name} | Model: {yolo_model}", pos=(20, initialypos), font_scale=fontScale,
              text_color=colors(15,True), text_color_bg=(255, 255, 255), font_thickness=font_thickness,)

    draw_text(im0, f"Frames: {frames}/{nrFrames} | FPS: {avg_fps:0.1f}  | Time: {inference_time_ms:0.1f}ms/frame", pos=(20, initialypos+posScale), font_scale=fontScale,
              text_color=(204, 85, 17), text_color_bg=(255, 255, 255), font_thickness=font_thickness,)

    if countFlag =='ok':
        nr_dets = []
        for i in range(0, len(classesCount)):
            ok = 0
            for j in range(0, (len(dets))):
                if dets[j] == classesCount[i] or str(dets[j])[:-1] == classesCount[i]:
                    nr_dets.append(str(dets[j-1]))
                    ok = 1
            if ok == 0:
                nr_dets.append('0')


        # total_det=sum(nr_dets)
        total_det = sum([int(i) for i in nr_dets if type(i)== int or i.isdigit()])
        for i in range(0, len(classesCount)):
            color = colorss[i]  # Use modulo to cycle through colors if classesCount is longer than colors
            rgb = color["rgb"]
            draw_text(im0, f"{classesCount[i]}:{nr_dets[i]}",
                      pos=(20, initialypos + posScale * (i + 2)), font_scale=fontScale,
                      text_color=rgb, text_color_bg=(255, 255, 255), font_thickness=font_thickness)

        draw_text(im0, f"total: {total_det}",
                  pos=(20, initialypos + posScale * (len(classesCount) + 2)), font_scale=fontScale,
                  text_color=(100, 149, 237), text_color_bg=(255, 255, 255), font_thickness=font_thickness)

    im0_resized = cv2.resize(im0, (1280, 720))
    cv2.imshow("result", im0_resized)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        exit(1)
    if frames == nrFrames:
        cv2.destroyAllWindows()

    return im0

def avg_time(path):
    inf_time_list = []
    avg_fps_list = []
    for i in range(10, len(inf_list)):
        rounded_inf = "{:.2f}".format(inf_list[i])
        inf_time_list.append(float(rounded_inf))

    for i in range(10, len(fps_list)):
        avg_fps_list.append(fps_list[i])

    total_sum = sum(avg_fps_list)
    average = total_sum / len(avg_fps_list)
    print("Average FPS: {}.".format(int(round(average))))
    inf_sum = sum(inf_time_list)
    average_inf = inf_sum / len(inf_time_list)
    average_inf = "{:.2f}".format(average_inf)
    print(f"Average InfTime: {average_inf}ms per frame.")
    total_inf_time = (float(average_inf) * int(nrFrames)) / 1000
    total_inf_time = "{:.2f}".format(total_inf_time)
    print(f"Total Inference time:{total_inf_time}s")
    if not os.path.exists(path):
        os.makedirs(path)
    file_path = os.path.join("/",path, f"{yolo_model}.txt")
    with open(file_path, "a") as f:
        f.write("\nAverage FPS: ")
        f.write(str(round(average)))
        f.write("\nAverage InfTime: ")
        f.write(str(average_inf))
        f.write("ms per frame.\n")
        f.write(f"Total inference time: {str(total_inf_time)}s for {str(nrFrames)} frames.")
        f.write(f"\nVideo used for inference: {video_path}")
        f.write(f"\nWeights used for inference: {weights_used}")

def average_conf(dets_list, coord_list, path):
    global frames_extract
    if 'yolov8' not in yolo_model:
        new_data = []
        for sublist in coord_list:
            new_sublist = []
            for item in sublist:
                new_item = (item[0],) + tuple(int(t.item()) if isinstance(t, torch.Tensor) else t for t in item[1:])
                new_sublist.append(new_item)
            new_data.append(new_sublist)
    else:
        new_data = coord_list

    with open(dataset_path, 'r') as file:
        data = yaml.safe_load(file)
        nc = data['names']
        nc = [item.lower() for item in nc]

    if 'yolov10' in yolo_model or 'yolov8' in yolo_model or 'yolo_nas' in yolo_model:
        # Create a dictionary to map categories to numbers
        category_mapping = {category: index for index, category in enumerate(nc)}

        # Verify the contents of the category mapping
        # print("Category Mapping:", category_mapping)

        # Convert the input list according to the mapping
        converted_list = []
        for sublist in dets_list:
            converted_sublist = []
            for item in sublist:
                category, value = item.rsplit(' ', 1)
                category=category.lower()
                converted_sublist.append(category_mapping[category])
                converted_sublist.append(float(value))
            converted_list.append(converted_sublist)

        dets_list = converted_list
    else:
        print("ok")

    if 'yolov6' in yolo_model:
        new_list = []
        for sub_list in dets_list:
            new_sub_list = []
            for i in range(len(sub_list)):
                if i % 2 == 0:  # Class name index
                    new_sub_list.append(int(sub_list[i]))
                else:  # Class score index
                    new_sub_list.append(sub_list[i])
            new_list.append(new_sub_list)
        dets_list = new_list

    unique_class_names = set()
    for sublist in dets_list:
        for item in sublist:
            if isinstance(item, int):  # Only consider integers as class names
                unique_class_names.add(item)
    mapped_names = [nc[i] for i in unique_class_names if i < len(nc)]

    # Load class names from YAML file
    with open(dataset_path, 'r') as file:
        class_names = [name.lower() for name in yaml.safe_load(file)['names']]

    # Specify the inferior limit
    inferior_limit = float(conf_thr)

    overall_precision_sums = {i: 0 for i in range(len(class_names))}
    overall_detection_counts = {i: 0 for i in range(len(class_names))}

    # Iterate over the data to sum precisions and count detections
    for sublist in dets_list:
        for i in range(0, len(sublist), 2):
            class_id = sublist[i]
            precision = float(sublist[i + 1])
            if precision >= inferior_limit:
                overall_precision_sums[class_id] += precision
                overall_detection_counts[class_id] += 1

    # Calculate the average precision for each class
    overall_average_precisions = {
        class_id: overall_precision_sums[class_id] / overall_detection_counts[class_id] if overall_detection_counts[class_id] > 0 else 0 for class_id in overall_precision_sums
    }

    # Total number of detections
    total_detections = sum(overall_detection_counts.values())

    # Initialize thresholds
    thresholds = [(0.9, float('inf')), (0.8, 0.9), (0.7, 0.8), (0.6, 0.7), (0.5, 0.6), (0.4, 0.5)]

    # Filter thresholds based on the inferior limit
    filtered_thresholds = [thr for thr in thresholds if thr[0] >= inferior_limit]

    # Function to get the summary for a given threshold range
    def get_summary(data, class_ids, lower_thr, upper_thr):
        precision_sums = {i: 0 for i in class_ids}
        detection_counts = {i: 0 for i in class_ids}

        for sublist in data:
            for i in range(0, len(sublist), 2):
                class_id = sublist[i]
                precision = float(sublist[i + 1])
                if class_id in class_ids and lower_thr < precision <= upper_thr:
                    precision_sums[class_id] += precision
                    detection_counts[class_id] += 1

        average_precisions = {
            class_id: (precision_sums[class_id] / detection_counts[class_id]) if detection_counts[class_id] > 0 else 0 for class_id in precision_sums
        }

        return detection_counts, average_precisions

    # Only include classes that were detected
    detected_classes = [class_names.index(name) for name in mapped_names]

    # Track the interval with the most predictions for each class
    max_detections = {i: 0 for i in detected_classes}
    max_interval = {i: None for i in detected_classes}
    max_avg_precisions = {i: 0 for i in detected_classes}

    # Gather results for each threshold range
    results = []
    for lower_thr, upper_thr in filtered_thresholds:
        detection_counts, average_precisions = get_summary(dets_list, detected_classes, lower_thr, upper_thr)
        results.append(
            f"\nTotal number of detections and average of confidence score between {lower_thr} and {upper_thr} for each class.\n")
        results.append(f"{'Class':<15} {'AvgP':<10} {'NrDet':<10}\n")
        for class_id in detected_classes:
            class_name = class_names[class_id]
            results.append(f"{class_name:<15} {average_precisions[class_id]:<10.3f} {detection_counts[class_id]:<10}\n")
            if detection_counts[class_id] > max_detections[class_id]:
                max_detections[class_id] = detection_counts[class_id]
                max_interval[class_id] = (lower_thr, upper_thr)
                max_avg_precisions[class_id] = average_precisions[class_id]

    # Prepare table data for intervals with the most predictions for each class
    table_data = []
    for class_id in detected_classes:
        interval = max_interval[class_id]
        if interval:
            table_data.append([class_names[class_id], f"({interval[0]}, {interval[1]})", max_detections[class_id], f"{max_avg_precisions[class_id]:.3f}"])
        else:
            table_data.append([class_names[class_id], "None", 0, "0.000"])

    # Print the results to terminal
    print(f"Total number of detections: {total_detections} with a confidence threshold: {inferior_limit}.")
    print(f"Total number of detections for each class and average precision per class using a conf_thr={conf_thr}")
    print(f"{'Class':<10} {'AvgP':<10} {'NrDet':<10}")
    for class_id in detected_classes:
        if overall_detection_counts[class_id] > 0:
            print(f"{class_names[class_id]:<10} {overall_average_precisions[class_id]:<10.3f} {overall_detection_counts[class_id]:<10}")
    print("".join(results))
    print("\nIntervals with the most predictions for each class:")
    print(tabulate(table_data, headers=["Class", "Interval", "NrDet", "AvgP"], tablefmt="grid"))

    if not os.path.exists(path):
        os.makedirs(path)
    file_path = os.path.join("/",path, f"{yolo_model}.txt")

    # Write the results to a text file
    with open(file_path, 'w') as file:
        file.write(f"Total number of detections: {total_detections} with a confidence threshold: {inferior_limit}.\n")
        file.write(
            f"Total number of detections for each class and average precision per class using a conf_thr={conf_thr}\n")
        file.write(f"{'Class':<15} {'AvgP':<10} {'NrDet':<10}\n")
        for class_id in detected_classes:
            if overall_detection_counts[class_id] > 0:
                file.write(
                    f"{class_names[class_id]:<15} {overall_average_precisions[class_id]:<10.3f} {overall_detection_counts[class_id]:<10}\n")
        file.write("".join(results))
        file.write("\n\nIntervals with the most predictions for each class:\n")
        file.write(tabulate(table_data, headers=["Class", "Interval", "NrDet", "AvgP"], tablefmt="grid"))

    print(f"Results written to {file_path}")
    detector.process_detections(new_data, file_path)



def yolov8_statisctics(data_list):
    # Initialize lists to store the final results
    l1_final = []
    l2_final = []

    # Process each sublist independently
    for sublist in data_list:
        class_counts = {}
        precision_lists = {}

        # Process each item in the current sublist
        for item in sublist:
            # Split item at the last occurrence of a space to separate class label from precision
            last_space_index = item.rfind(' ')
            class_label = item[:last_space_index]
            precision = float(item[last_space_index + 1:])

            # Increment the count for each class
            if class_label in class_counts:
                class_counts[class_label] += 1
            else:
                class_counts[class_label] = 1

            # Append the precision to the list corresponding to the class
            if class_label in precision_lists:
                precision_lists[class_label].append(precision)
            else:
                precision_lists[class_label] = [precision]

        # Creating l1 for the current sublist
        l1 = []
        for class_label, count in sorted(class_counts.items()):
            l1.extend([count, class_label])
        l1_final.append(l1)

        # Creating l2 for the current sublist: a single list containing all precision values for this sublist
        l2 = []
        for class_label in sorted(precision_lists):
            l2.extend(precision_lists[class_label])
        l2_final.append(l2)

    # Output the lists
    # print("l1:", l1_final)
    # print("l2:", l2_final)
    return l1_final, l2_final

def average_precision_classes_yolov8(list, path):
    # Dictionary to store cumulative confidence scores and counts for each class
    class_scores = {}

    # Iterate through each sublist in the data
    for sublist in list:
        # Iterate through each pair of confidence score and class
        for i in range(0, len(sublist), 2):
            confidence = sublist[i]
            class_name = sublist[i + 1]
            if class_name not in class_scores:
                class_scores[class_name] = [confidence, 1]  # Initialize with confidence score and count 1
            else:
                class_scores[class_name][0] += confidence  # Add confidence score
                class_scores[class_name][1] += 1  # Increment count

    # Calculate average confidence for each class and round to two decimal places
    class_averages = {class_name: round(score[0] / score[1], 2) for class_name, score in class_scores.items()}

    # Convert to list of tuples for sorting
    result_list = [(class_name, average) for class_name, average in class_averages.items()]

    # Sort the list by class name
    result_list.sort(key=lambda x: x[0])
    print("The average precision per classes is:")
    print(result_list)

    if not os.path.exists(path):
        os.makedirs(path)
    file_path = os.path.join("/",path, f"{yolo_model}.txt")
    with open(file_path, "a") as f:
        f.write("The average precision per classes is: \n")
        json.dump(result_list, f)


class CalcFPS:
    def __init__(self, nsamples: int = 100):
        self.framerate = deque(maxlen=nsamples)

    def update(self, duration: float):
        self.framerate.append(duration)

    def accumulate(self):
        if len(self.framerate) > 1:
            return np.average(self.framerate)
        else:
            return 0.0


import yaml
from collections import defaultdict



class MismatchDetector:
    def __init__(self, yaml_file_path):
        self.class_names = self.load_class_names_from_yaml(yaml_file_path)

    def load_class_names_from_yaml(self, file_path):
        with open(file_path, 'r') as file:
            data = yaml.safe_load(file)
        return data['names']

    def calculate_similarity(self, t1, t2, threshold=box_similarity):
        # Check the similarity of coordinates with a threshold
        coordinate_matches = sum(1 for i in range(1, 5) if abs(t1[i] - t2[i]) <= threshold)
        # Check if at least three out of four coordinates are similar
        return coordinate_matches >= 4

    def find_similarities_within_frame(self, frame, threshold=box_similarity):
        similarities = []
        frame_mismatches = defaultdict(set)
        for i in range(len(frame)):
            for j in range(i + 1, len(frame)):
                if self.calculate_similarity(frame[i], frame[j], threshold):
                    if frame[i][0] != frame[j][0]:
                        similarities.append((frame[i], frame[j]))
        return similarities

    def find_mismatches_between_frames(self, detections, max_compare_frames=maxCompareFrames):
        class_mismatches = defaultdict(lambda: defaultdict(set))
        n = len(detections)
        mismatches = defaultdict(lambda: defaultdict(set))

        for i in range(n):
            for j in range(i + 1, min(i + 1 + max_compare_frames, n)):
                list1 = detections[i]
                list2 = detections[j]
                for item1 in list1:
                    for item2 in list2:
                        if self.calculate_similarity(item1, item2) and item1[0] != item2[0]:
                            mismatches[i][item1[0]].add(item1)
                            mismatches[i + 1][item2[0]].add(item2)
                            class_pair = tuple(sorted([self.class_names[item1[0]], self.class_names[item2[0]]]))
                            class_mismatches[class_pair][i].add(item1)
                            class_mismatches[class_pair][j].add(item2)

        return mismatches, class_mismatches


    def process_detections(self, detections, path_to_metric):
        # Find similarities within each frame
        frame_similarities = [self.find_similarities_within_frame(frame) for frame in detections]

        # Track intra-frame mismatches
        intra_frame_mismatches = defaultdict(lambda: defaultdict(set))
        for frame_idx, similarities in enumerate(frame_similarities):
            for item1, item2 in similarities:
                if item1[0] != item2[0]:
                    class_pair = tuple(sorted([self.class_names[item1[0]], self.class_names[item2[0]]]))
                    intra_frame_mismatches[class_pair][frame_idx].add(item1)
                    intra_frame_mismatches[class_pair][frame_idx].add(item2)

        # Compare similarities between frames within a range of max_compare_frames
        mismatched_dict, inter_frame_mismatches = self.find_mismatches_between_frames(detections, max_compare_frames=maxCompareFrames)

        # Print the results with class names
        print("\nMismatched items by frame:")
        for frame, items in mismatched_dict.items():
            for cls, tuples in items.items():
                items_with_names = [(self.class_names[cls], *t[1:]) for t in tuples]
                print(f"Frame {frame}: {items_with_names}")

        # Combine intra-frame and inter-frame mismatches
        combined_class_mismatches = defaultdict(lambda: defaultdict(set))
        for classes, frames_dict in inter_frame_mismatches.items():
            combined_class_mismatches[classes].update(frames_dict)
        for classes, frames_dict in intra_frame_mismatches.items():
            combined_class_mismatches[classes].update(frames_dict)

        # Convert class_counts to total counts for each class
        class_counts = defaultdict(int)
        for frames_dict in combined_class_mismatches.values():
            for items in frames_dict.values():
                for item in items:
                    class_counts[item[0]] += 1

        with open(path_to_metric, "a") as f:
            if not combined_class_mismatches:
                print("No mismatched items found.")
                f.write("No mismatched items found.\n")
                return

            all_affected_frames = set()
            class_pair_frames = defaultdict(set)
            # Include internal mismatched frames in the all_affected_frames set
            frames_with_internal_mismatches = [i for i, similarities in enumerate(frame_similarities) if similarities]
            all_affected_frames.update(frames_with_internal_mismatches)

            # Print all unique affected frames for classes with fewer appearances
            unique_frames_fewer_appearances = set()
            for classes, frames in class_pair_frames.items():
                class1, class2 = classes
                class1_count = sum(1 for items in combined_class_mismatches[classes].values() for item in items if self.class_names[item[0]] == class1)
                class2_count = sum(1 for items in combined_class_mismatches[classes].values() for item in items if self.class_names[item[0]] == class2)
                if class1_count <= class2_count:
                    unique_frames_fewer_appearances.update(frames)
                else:
                    unique_frames_fewer_appearances.update(frames)


            # Print the number of frames with mismatches within the same frame

            f.write(f"\n-------------------------------------------------------------------------------\n")
            if frames_with_internal_mismatches:
                print(f"\nNumber of frames with internal mismatches: {len(frames_with_internal_mismatches)}")
                f.write(f"\nNumber of frames with internal mismatches: {len(frames_with_internal_mismatches)}\n")
            else:
                print("\nNo internal mismatches found.")
                f.write("\nNo internal mismatches found.\n")

            listclass = []
            count = 0
            # Print detailed class confusion information
            for classes, frames_dict in combined_class_mismatches.items():
                class1, class2 = classes
                frames = sorted(frames_dict.keys())
                internal_mismatches_count = sum(1 for frame in frames_dict if len(frames_dict[frame]) > 1)

                # Update class1_count and class2_count to only include mismatched appearances
                class1_count = sum(len([item for item in items if self.class_names[item[0]] == class1]) for items in frames_dict.values())
                class2_count = sum(len([item for item in items if self.class_names[item[0]] == class2]) for items in frames_dict.values())

                print(f"\nClasses {class1} and {class2} mismatched in {len(frames)} frames.")
                print(f"Class {class1} was predicted: {class1_count} times in these frames.")
                print(f"Class {class2} was predicted: {class2_count} times in these frames.")
                print(f"Classes {class1} and {class2} were mismatched in the same frame {internal_mismatches_count} times.")
                print(f"Frames in which {class1} were predicted to be {class2} or vice versa: {frames}")

                f.write(f"\nClasses {class1} and {class2} mismatched in {len(frames)} frames.\n")
                f.write(f"Class {class1} was predicted: {class1_count} times in these frames.\n")
                f.write(f"Class {class2} was predicted: {class2_count} times in these frames.\n")
                f.write(f"Classes {class1} and {class2} were mismatched in the same frame {internal_mismatches_count} times.\n")
                f.write(f"Frames in which {class1} were predicted to be {class2} or vice versa: {frames}\n")


            print("\nSummary of Confused Predictions:")
            f.write(f"\nSummary:\n")
            for classes, frames_dict in combined_class_mismatches.items():
                class1, class2 = classes
                class1_frames = {frame for frame, items in frames_dict.items() if
                                 any(self.class_names[item[0]] == class1 for item in items)}
                class2_frames = {frame for frame, items in frames_dict.items() if
                                 any(self.class_names[item[0]] == class2 for item in items)}

                # Update class1_count and class2_count to only include mismatched appearances
                class1_count = sum(len([item for item in items if self.class_names[item[0]] == class1]) for items in
                                   frames_dict.values())
                class2_count = sum(len([item for item in items if self.class_names[item[0]] == class2]) for items in
                                   frames_dict.values())

                if len(class1_frames) < len(class2_frames):
                    print(f"{class2} was confused to be {class1} for {class1_count} time in frames : {sorted(class1_frames)}")
                    f.write(f"{class2} was confused to be {class1} for {class1_count} time in frames : {sorted(class1_frames)}\n")
                    listclass.append(class1_frames)
                    count +=class1_count
                else:
                    print(f"{class1} was confused to be {class2} for {class2_count} time in frames : {sorted(class2_frames)}")
                    f.write(f"{class1} was confused to be {class2} for {class2_count} time in frames : {sorted(class2_frames)}\n")
                    listclass.append(class2_frames)
                    count +=class2_count


            flattened_list = [item for sublist in listclass for item in sublist]
            sorted_list = sorted(flattened_list)
            print(f"\nTotal number of frames affected by confused predictions: {len(sorted_list)}.")
            print(f"\nTotal number of error predictions for all classes: {count}.")
            f.write(f"\nTotal number of frames affected by confused predictions: {len(sorted_list)}.")
            f.write(f"\nTotal number of error predictions for all classes: {count}.\n")


# Example usage:
yaml_file_path = dataset_path  # Update this with the correct path to your YAML file

# Create an instance of the MismatchDetector class
detector = MismatchDetector(yaml_file_path)

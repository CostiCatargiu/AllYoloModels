from super_gradients.training import models
import torch
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import argparse, yaml, re


script_dir = os.path.abspath(os.path.dirname(__file__))
parent_dir = os.path.abspath(os.path.join(script_dir, "../.."))
conf_thr = float(os.environ.get('CONF_THR'))

print(script_dir)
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

def infer():
    model, datasetpath, source, weights = opt.model, opt.datasetpath, opt.source, opt.weights

    with open(datasetpath, 'r') as file:
        data = yaml.safe_load(file)
        names = data['names']

    base_output_dir = parent_dir + '/ExperimentalResults/YoloNAS/infer'
    output_video_path = get_incremented_path_and_create_dir(base_output_dir, source)
    new_path = os.path.dirname(output_video_path)

    device = 0 if torch.cuda.is_available() else "cpu"
    weights_path = "{}".format(weights[0])
    best_weights_path = weights_path
    print(best_weights_path)
    if "ExperimentalResults" in best_weights_path:
        model = models.get(model,
                                num_classes=len(names),
                                checkpoint_path=best_weights_path).to(device)
    else:
        model = models.get(model, pretrained_weights="coco").to(device)

    model.predict(source, conf=conf_thr).save(output_video_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', nargs='+', type=str, default='yolov8s.pt', help='model.pt path(s)')
    parser.add_argument('--datasetpath', type=str, default='inference/images', help='source')  # file/folder, 0 for webcam
    parser.add_argument('--source', type=str, default='inference/images', help='source')  # file/folder, 0 for webcam
    parser.add_argument('--model', type=str, default='inference/images', help='source')  # file/folder, 0 for webcam
    opt = parser.parse_args()

    infer()


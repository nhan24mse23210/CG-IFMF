'''
    This script helps convert raw json data into category json
'''
import os.path as osp
import json
import os

from tqdm import tqdm

def to_categorical_json(path_data_ori, mode):

    # source
    ori_img_path = osp.join(path_data_ori, 'images')
    ori_label_path = osp.join(path_data_ori, 'labels')


    all_json_names = os.listdir(ori_label_path)
    json_category_save = {}

    for json_name in tqdm(all_json_names):
        full_json_name = osp.join(ori_label_path, json_name)
        
        # read json data
        # NOTE: For your dataset, each JSON file is a LIST of box dicts:
        # [{"x": ..., "y": ..., "h": ..., "w": ..., "label": 64}, ...]
        with open(full_json_name, 'r') as fp:
            boxes_info = json.load(fp)

        # infer image name from json filename (e.g. 0001.json -> 0001.jpg)
        base_name = osp.splitext(json_name)[0]
        img_name = base_name + ".jpg"

        full_img_name = osp.join(ori_img_path, img_name)
        
        # iterate over all boxes in this image
        for index, box in enumerate(boxes_info):
            xmin, xmax = box["x"], box["x"] + box["w"]
            ymin, ymax = box["y"], box["y"] + box["h"]

            # enforce size constraint 64x64
            if box["w"] < 64 or box["h"] < 64:
                continue

            # your labels are numeric (e.g. 64) -> convert to string key
            label = str(box['label'])

            if label not in json_category_save:
                json_category_save[label] = []

            instance_add = {
                'path_img': full_img_name,
                'bbox': [xmin, xmax, ymin, ymax],
            }

            json_category_save[label].append(instance_add)
    
    out_json_name = "by_category_"+mode+".json"

    with open(out_json_name, 'w') as fp:
        json.dump(json_category_save, fp, indent=4)

if __name__ == '__main__':
    path_train = r'D:\archive (3)\content\dataset\train\pill'
    path_test  = r'D:\archive (3)\content\dataset\test\pill'

    # prepare train
    to_categorical_json(path_train, 'train')

    # # prepare test
    to_categorical_json(path_test, 'test')
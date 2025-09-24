import cv2
import numpy as np
import argparse
import time
import os.path


# Load yolo
def load_yolo():
    yolo_weights = os.path.join(os.getcwd(), 'media', 'models', 'yolov3.weights')
    yolo_cfg = os.path.join(os.getcwd(), 'media', 'models', 'yolov3.cfg')
    yolo_obj = os.path.join(os.getcwd(), 'media', 'models', 'obj.names')
    net = cv2.dnn.readNet(yolo_weights, yolo_cfg)
    classes = []
    with open(yolo_obj, "r") as f:
        classes = [line.strip() for line in f.readlines()]

    layers_names = net.getLayerNames()
    output_layers = [layers_names[i - 1] for i in net.getUnconnectedOutLayers()]
    colors = np.random.uniform(0, 255, size=(len(classes), 3))
    return net, classes, colors, output_layers


def load_image(img_path):
    # image loading
    img = cv2.imread(img_path)
    img = cv2.resize(img, None, fx=0.4, fy=0.4)
    height, width, channels = img.shape
    return img, height, width, channels


def detect_objects(img, net, outputLayers):
    blob = cv2.dnn.blobFromImage(img, scalefactor=0.00392, size=(320, 320), mean=(0, 0, 0), swapRB=True, crop=False)
    net.setInput(blob)
    outputs = net.forward(outputLayers)
    return blob, outputs


def get_box_dimensions(outputs, height, width):
    boxes = []
    confs = []
    class_ids = []
    for output in outputs:
        for detect in output:
            scores = detect[5:]
            class_id = np.argmax(scores)
            conf = scores[class_id]
            if conf > 0.3:
                center_x = int(detect[0] * width)
                center_y = int(detect[1] * height)
                w = int(detect[2] * width)
                h = int(detect[3] * height)
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)
                boxes.append([x, y, w, h])
                confs.append(float(conf))
                class_ids.append(class_id)

    return boxes, confs, class_ids


def draw_labels(boxes, confs, colors, class_ids, classes, img):
    indexes = cv2.dnn.NMSBoxes(boxes, confs, 0.5, 0.4)
    font = cv2.FONT_HERSHEY_PLAIN
    msg = ''
    for i in range(len(boxes)):
        if i in indexes:
            x, y, w, h = boxes[i]
            label = str(classes[class_ids[i]])
            color = colors[i]
            cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
            cv2.putText(img, label, (x, y - 5), font, 1, color, 1)
            msg = label
    img = cv2.resize(img, (800, 600))
    # cv2.imshow("Alex Corp Pres Q", img)
    return msg


def image_detect(img_path):
    model, classes, colors, output_layers = load_yolo()
    image, height, width, channels = load_image(img_path)
    blob, outputs = detect_objects(image, model, output_layers)
    boxes, confs, class_ids = get_box_dimensions(outputs, height, width)
    label = draw_labels(boxes, confs, colors, class_ids, classes, image)
    # while True:
    #     key = cv2.waitKey(1)
    #     if key == 27:
    #         break
    return label

def start_prediction(file_name):
    test_image = os.path.join(os.getcwd(), 'media', file_name)
    print('Image Name is:', test_image)
    label= image_detect(test_image)
    return label


def new_prediction(filename):
    from django.conf import settings
    from matplotlib import pyplot as plt
    from keras_preprocessing.image import load_img
    from tensorflow import keras

    
    
    imagepath = os.path.join(settings.MEDIA_ROOT,filename)
    modelpath = os.path.join(settings.MEDIA_ROOT,'models','pcos_model.h5')

    

    model = keras.models.load_model(modelpath,compile=False)
    image = load_img(imagepath, target_size=(224, 224))
    img = np.array(image)
    img = img / 255.0
    img = img.reshape(1,224,224,3)
    prediction = model.predict(img)

    l={"infected":prediction[0][0],"notinfected":prediction[0][1]}
    def get_key(val):
        for key, value in l.items():
            if val == value:
                return key
    
        return "key doesn't exist"
    
    j=prediction.max()
    label = get_key(j)
    return label
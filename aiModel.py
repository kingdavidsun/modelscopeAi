import math

from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks
from modelscope.outputs import OutputKeys
import numpy as np
import cv2
import datetime
import sys
import platform


def order_point(coor):
    arr = np.array(coor).reshape([4, 2])
    sum_ = np.sum(arr, 0)
    centroid = sum_ / arr.shape[0]
    theta = np.arctan2(arr[:, 1] - centroid[1], arr[:, 0] - centroid[0])
    sort_points = arr[np.argsort(theta)]
    sort_points = sort_points.reshape([4, -1])
    if sort_points[0][0] > centroid[0]:
        sort_points = np.concatenate([sort_points[3:], sort_points[:3]])
    sort_points = sort_points.reshape([4, 2]).astype('float32')
    return sort_points


# scripts for crop images
def crop_image(img, position):
    def distance(x1, y1, x2, y2):
        return math.sqrt(pow(x1 - x2, 2) + pow(y1 - y2, 2))

    position = position.tolist()
    for i in range(4):
        for j in range(i + 1, 4):
            if (position[i][0] > position[j][0]):
                tmp = position[j]
                position[j] = position[i]
                position[i] = tmp
    if position[0][1] > position[1][1]:
        tmp = position[0]
        position[0] = position[1]
        position[1] = tmp

    if position[2][1] > position[3][1]:
        tmp = position[2]
        position[2] = position[3]
        position[3] = tmp

    x1, y1 = position[0][0], position[0][1]
    x2, y2 = position[2][0], position[2][1]
    x3, y3 = position[3][0], position[3][1]
    x4, y4 = position[1][0], position[1][1]

    corners = np.zeros((4, 2), np.float32)
    corners[0] = [x1, y1]
    corners[1] = [x2, y2]
    corners[2] = [x4, y4]
    corners[3] = [x3, y3]

    img_width = distance((x1 + x4) / 2, (y1 + y4) / 2, (x2 + x3) / 2, (y2 + y3) / 2)
    img_height = distance((x1 + x2) / 2, (y1 + y2) / 2, (x4 + x3) / 2, (y4 + y3) / 2)

    corners_trans = np.zeros((4, 2), np.float32)
    corners_trans[0] = [0, 0]
    corners_trans[1] = [img_width - 1, 0]
    corners_trans[2] = [0, img_height - 1]
    corners_trans[3] = [img_width - 1, img_height - 1]

    transform = cv2.getPerspectiveTransform(corners, corners_trans)
    dst = cv2.warpPerspective(img, transform, (int(img_width), int(img_height)))
    print(f'crop_image:{dst}')
    return dst


class AiModel:
    def __init__(self):
        self.license_plate_detection = None
        self.ocr_recognition = None
        self.safety_hat_detection = None
        self.rts_face_recognition_func = None

    def initFace(self):
        # 加载模型
        self.rts_face_recognition_func = pipeline(Tasks.face_recognition, 'damo/cv_ir_face-recognition-ood_rts')
        # 操作一组数据，激活模型
        img1 = 'https://modelscope.oss-cn-beijing.aliyuncs.com/test/images/face_recognition_1.png'
        img2 = 'https://modelscope.oss-cn-beijing.aliyuncs.com/test/images/face_recognition_2.png'

        result1 = self.rts_face_recognition_func(img1)
        result2 = self.rts_face_recognition_func(img2)

        emb1 = result1[OutputKeys.IMG_EMBEDDING]
        score1 = result1[OutputKeys.SCORES][0][0]

        emb2 = result2[OutputKeys.IMG_EMBEDDING]
        score2 = result2[OutputKeys.SCORES][0][0]

        sim = np.dot(emb1[0], emb2[0])
        print(f'Cos similarity={sim:.3f}, img1:{img1}  img2:{img2}')
        print(f'OOD score: img1:{score1:.3f}  img2:{score2:.3f}')

    # 返回一个url相关特征值，如果为空表示没有人脸信息
    def getFaceData(self, url):
        result = self.rts_face_recognition_func(url)
        emb1 = result[OutputKeys.IMG_EMBEDDING]
        print(f'faceinfo:{result}')
        jsonObj = {}
        if emb1 is None:
            return None
        else:
            return np.array2string(emb1[0], precision=None, separator=',').replace('[', '').replace(']', '')

    # 传入两个nparray，对比相似度
    def compareFace(self, emb1, emb2):
        # print(emb1)
        # print(emb2)
        arr1 = np.fromstring(emb1, dtype=np.float32, count=-1, sep=',')
        arr2 = np.fromstring(emb2, dtype=np.float32, count=-1, sep=',')
        return float(np.dot(arr1, arr2))

    def initCar(self):
        # self.license_plate_detection = pipeline(Tasks.license_plate_detection,
        #                                         model='C:\\Users\\david\\.cache\\modelscope\\hub'
        #                                               '\\damo\\cv_resnet18_license-plate'
        #                                               '-detection_damo')

        # self.license_plate_detection = pipeline(Tasks.license_plate_detection,
        #                                         model='C:\\Users\\david\\.cache\\modelscope\\hub'
        #                                               '\\damo\\cv_resnet18_license-plate'
        #                                               '-detection_damo')

        self.license_plate_detection = pipeline(Tasks.license_plate_detection,
                                                model='damo/cv_resnet18_license-plate-detection_damo')
        self.ocr_recognition = pipeline(Tasks.ocr_recognition,
                                        model='damo/cv_convnextTiny_ocr-recognition-licenseplate_damo')
        # 通过一个测试用例进行初始化
        if sys.platform.startswith('linux'):
            url = '/home/ai/license_plate_detection.jpg'
        else:
            url = 'D:\\aistudy\\material\\license_plate_detection.jpg'
        # url = 'D:\\aistudy\\material\\license_plate_detection.jpg'
        img = cv2.imread(url)
        result = self.license_plate_detection(url)
        points = result.get("polygons")
        n = len(points[0])
        left_x = int(points[0][0])
        left_y = int(points[0][1])
        right_x = int(points[0][4])
        right_y = int(points[0][5])
        cropped_image = img[left_y - 20:right_y + 20, left_x - 20:right_x + 20]  # Slicing to crop the image

        if sys.platform.startswith('linux'):
            save_path = '/home/ai/temp.jpg'
        else:
            save_path = 'D:\\aistudy\\material\\temp.jpg'
        cv2.imwrite(save_path, cropped_image)
        self.ocr_recognition(save_path)

    def text_detection(self, image_full):
        det_result = self.license_plate_detection(image_full)
        print(det_result)
        det_result = det_result['polygons']
        det_result_list = det_result.tolist()
        det_result_list = sorted(det_result_list, key=lambda x: 0.01 * sum(x[::2]) / 4 + sum(x[1::2]) / 4)
        return np.array(det_result_list)

    def text_recognition(self, det_result, image_full):
        output = []
        points = []  # 坐标
        json_obj = {}
        for i in range(det_result.shape[0]):
            pts = order_point(det_result[i])
            image_crop = crop_image(image_full, pts)
            result = self.ocr_recognition(image_crop)
            seq = str(i + 1)
            license = result['text']
            for e in list(pts.reshape(-1)):
                points.append(float(e))
            license_obj = {'seq': seq, 'license': license[0], 'points': points}
            output.append(license_obj)
            # output.append()
            # output.append([str(i + 1), result['text'], ','.join([str(e) for e in list(pts.reshape(-1))])])
        json_obj['license'] = output
        return output

    def licensePlateRecognition(self, url):
        img = cv2.imread(url)
        print(img)
        det_result = self.text_detection(img)
        result = self.text_recognition(det_result, img)
        print(f'licensePlateRecognition result:{result}')
        return result
        # result = self.license_plate_detection(img)
        # print(f'license_plate_detection result:{result}')
        # points = result.get("polygons")
        # n = len(points[0])
        # if n < 5:
        #     return None
        # left_x = int(points[0][0])
        # left_y = int(points[0][1])
        # right_x = int(points[0][4])
        # right_y = int(points[0][5])
        # cropped_image = img[left_y - 20:right_y + 20, left_x - 20:right_x + 20]  # Slicing to crop the image
        # save_path = 'E:\\AIStudy\\temp.jpg'
        # cv2.imwrite(save_path, cropped_image)
        # return self.ocr_recognition(save_path)

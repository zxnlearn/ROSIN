import glob

import cv2
import numpy as np
#
    # 使用glob.glob函数获取指定目录下的所有HDR和PNG图像文件路径。
    # 遍历HDR图像列表，对每张图像进行一系列处理。
    # 加载HDR图像并缩放至200x100像素大小。
    # 如果存在对应的PNG图像，则加载该PNG图像并进行一定的处理。
    # 计算HDR图像与PNG图像之间的残差。
    # 对残差图像进行平滑处理和阈值化。
    # 进行形态学操作，找到图像中的最大连通区域。
    # 找到最大连通区域中的最亮点，并在原始HDR图像上标记出来。
    # 保存结果图像。

from internal.hdr_relight.sh_utils import world2latlong, latlong2world
from scipy.stats import multivariate_normal

hdr_list=glob.glob("./hdr/*.hdr")



for hdrname_i in hdr_list:
    name = (hdrname_i.split("/")[-1]).split("_2k")[0]


    image = cv2.imread("./hdr/" + name + "_2k.hdr", cv2.IMREAD_UNCHANGED)

    result=image
    gaussian_out=image*0
    residual = image
    # residual = residual.max(-1)
    point=[]
    for lightN in range(3):

        residual_float32 = residual.max(-1).astype(np.float32)

        residual_normalized = cv2.normalize(residual_float32, None, 0, 255, cv2.NORM_MINMAX)

        residual_uint8 = residual_normalized.astype(np.uint8)

        blurred_image = residual_uint8

        min_threshold = np.percentile(blurred_image, 85)
        max_threshold = np.percentile(blurred_image, 100)
        _, thresholded_image = cv2.threshold(blurred_image, min_threshold, max_threshold, cv2.THRESH_BINARY)


        kernel = np.ones((5, 5), np.uint8)
        morphed_image = cv2.morphologyEx(thresholded_image, cv2.MORPH_CLOSE, kernel)

        _, labels, stats, _ = cv2.connectedComponentsWithStats(morphed_image, connectivity=8)


        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        largest_region = (labels == largest_label).astype(np.uint8) * 255


        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(residual.max(-1).astype(np.uint8), mask=largest_region)


        center_pixel = (int(max_loc[0]), int(max_loc[1]))



        x, y, z ,valid= latlong2world(center_pixel[0]/2048., center_pixel[1]/1024.)


        mean = [x, y, z]

        cov = [[0.005, 0, 0], [0, 0.005, 0], [0, 0, 0.005]]

        cols = np.linspace(0, 1, 2048 * 2 + 1)
        rows = np.linspace(0, 1, 1024 * 2 + 1)

        cols = cols[1::2]
        rows = rows[1::2]

        x1, y1, z1, valid = latlong2world(*[d.astype('float32') for d in np.meshgrid(cols, rows)])
        pos=np.concatenate([x1[...,None],y1[...,None],z1[...,None]],axis=-1)
        gaussian = multivariate_normal(mean=mean, cov=cov)
        gaussian_values = gaussian.pdf(pos)




        gaussian_values /= gaussian_values.max()
        gaussian_values = gaussian_values.astype(image.dtype)
        gaussian_values=np.where(gaussian_values<0.05,0,gaussian_values)


        peak_value = np.sum(residual.max(-1) * gaussian_values)/np.sum(gaussian_values)
        gaussian_values*=peak_value


        color=residual[int(max_loc[1]), int(max_loc[0])]/residual.max(-1)[int(max_loc[1]), int(max_loc[0])][...,None]
        gaussian_values_color = np.broadcast_to(residual[int(max_loc[1]), int(max_loc[0])]/residual.max(-1)[int(max_loc[1]), int(max_loc[0])][...,None],image.shape)*gaussian_values[...,None]
        gaussian_values_color=np.where(gaussian_values_color<0,0,gaussian_values_color)

        result = cv2.addWeighted(result, 1, gaussian_values_color, -1, 0)
        result = np.where(result<0, 0, result)
        residual = np.where(gaussian_values_color<0.05, residual, 0)

        gaussian_out=cv2.addWeighted(gaussian_out, 1, gaussian_values_color, 1, 0)
        point.append([x,y,z,peak_value,color[0],color[1],color[2]])


    gaussian_out=cv2.resize(gaussian_out, (200, 100))


    np.savetxt("./hdr/" + name + "_pointlight3gs.txt", point)


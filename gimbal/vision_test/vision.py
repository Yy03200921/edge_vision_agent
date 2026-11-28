import serial
import time
import cv2
import numpy as np

prev_error_x = None
prev_error_y = None

# 滤波
last_error_x = 0
last_error_y = 0
alpha = 0.85

last_valid_error = 0
lost_cnt = 0

# 帧号用于让STM32判断串口链路中是否有整帧丢失。
frame_seq = 0

def smooth(x, y):
    global last_error_x, last_error_y
    last_error_x = alpha * last_error_x + (1 - alpha) * x
    last_error_y = alpha * last_error_y + (1 - alpha) * y
    return round(last_error_x, 2), round(last_error_y, 2)

def change(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blur, 50, 150)
    contours, _ = cv2.findContours(
        edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    return contours

def replace(pts, img):
    rect = np.zeros((4, 2), np.float32)
    s = np.sum(pts, axis=1)
    diff = np.diff(pts, axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[1] = pts[np.argmin(diff)]
    rect[2] = pts[np.argmax(s)]
    rect[3] = pts[np.argmax(diff)]
    W, H = 297, 210
    target = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    matrix = cv2.getPerspectiveTransform(rect, target)
    warped = cv2.warpPerspective(img, matrix, (W, H))
    return warped, matrix

def find_shape_max(contours):
    max_shape = None
    max_area = 0
    contour = 0
    circularity = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 1000:
            continue
        perimeter = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * perimeter, True)
        circularity = 4 * np.pi * area / (perimeter * perimeter)
        if area > max_area:
            max_area = area
            #print(max_area)
            max_shape = approx
            contour = cnt
    return max_shape, contour, circularity

def find_shape_min(contours):
    max_shape = None
    min_area = 0
    contour = 0
    circularity = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        #print(area)
        if area < 30000:
            min_area = area
            perimeter = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * perimeter, True)

            circularity = 4 * np.pi * area / (perimeter * perimeter)

            max_area = area
            max_shape = approx
            contour = cnt
    return max_shape, contour, circularity

def find_center(pts):
    sum_x = 0
    sum_y = 0
    for i in pts:
        x = i[0][0]
        y = i[0][1]
        sum_x += x
        sum_y += y
    return sum_x/len(pts), sum_y/len(pts)

def serial_send(error_x, error_y):
    global frame_seq
    data = f'{frame_seq},{error_x},{error_y}\n'
    frame_seq = (frame_seq + 1) & 0xFFFF
    #data = f'0,{error_y}\n'
    ser.write(data.encode())

def main():
    global prev_error_x, prev_error_y
    cap = cv2.VideoCapture(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
    cap.set(4, 30)
    sys_center_x = 320
    sys_center_y = 220

    last_time = time.time()

    while True:
        success, img = cap.read()
        if not success:
            break
        contours_a4 = change(img)
        shape_cnt_cir_a4 = find_shape_max(contours_a4)
        shape_a4 = shape_cnt_cir_a4[0]
        
        try:
            if len(shape_a4) == 4:
                pts_a4 = shape_a4.reshape(-1, 2)
                img_a4, matrix = replace(pts_a4, img)
                #cv2.imshow('img_a4', img_a4)

            contours_shape = change(img_a4)
            shape, contour, circularity = find_shape_max(contours_shape)

            matrix_inv = np.linalg.inv(matrix)

            if shape is not None:
                pts_bk = shape.reshape(-1,1,2).astype(np.float32)
                pts_back = np.int32(cv2.perspectiveTransform(pts_bk, matrix_inv))
            
                #cv2.drawContours(img, [shape_a4], -1, (0,255,0), 5)
                #cv2.drawContours(img_a4, [shape], -1, (0,255,0), 5)
                #cv2.drawContours(img, [pts_back], -1, (0,255,0), 5)
                #print(pts_back)
                center_x, center_y = find_center(pts_back)
                x = int(center_x)
                y = int(center_y)
                #print((center_x, center_y))
                cv2.circle(img, (x, y), 3, (0,255,0), -1)
                error_x = x - sys_center_x
                error_y = y - sys_center_y
                
                #print((error_x, error_y))
                now_time = time.time()
                if prev_error_x is None or prev_error_y is None:
                    prev_error_x = error_x
                    prev_error_y = error_y
                
                if now_time - last_time >= 0.02:
                    error_x, error_y = smooth(error_x, error_y)
                    print((error_x, error_y))
                    if abs(error_x) > 150:
                        continue
                    serial_send(error_x, error_y)
                    last_time = now_time

                    prev_error_x = error_x
                    prev_error_y = error_y

            elif shape is None:
                print('None')
                serial_send(0, 0)
        except Exception as e:
            pass

        cv2.imshow('img', img)
        #cv2.imshow('img2', img_a4)
        if cv2.waitKey(1) & 0xFF == 27:
            ser.close()
            break

    cap.release()
    cv2.destroyAllWindows()

ser = serial.Serial('COM9', 115200)
main()
#ser = serial.Serial('COM9', 115200)
#serial_send(0, 0)
#ser.close()


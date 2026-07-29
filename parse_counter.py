import cv2
import numpy as np
import pytesseract

img = cv2.imread('FPV_OSD.png')

# define a video capture object

# img = cv2.resize(img, (0, 0), fx=0.4, fy=0.4)

long_rect = img[28:55, 83:330]
lat_rect = img[28:55, 395:609]


def parse_block(block):

    gray = cv2.cvtColor(block,cv2.COLOR_BGR2GRAY)
    copy = block.copy();

    copy = cv2.resize(
        copy,
        None,
        fx=2,
        fy=2,
        interpolation=cv2.INTER_CUBIC
    )

    gray = cv2.resize(
        gray,
        None,
        fx=2,
        fy=2,
        interpolation=cv2.INTER_CUBIC
    )

    lower_white = np.array([200])
    upper_white = np.array([255])
    mask = cv2.inRange(gray, lower_white, upper_white)
    blurred_img = cv2.GaussianBlur(gray, (21, 21), 0)
    result = np.where(mask == 255, gray, blurred_img)

    # result = np.where(mask[...,None] == 255, gray, blurred_img)


    cv2.imshow('gray', result)

    _, thresh = cv2.threshold(
        result,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    cv2.imshow('frame1', thresh)



    adaptive = cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,\
                 cv2.THRESH_BINARY,15,5)
    # cv2.imshow('adaptive', adaptive)

    contours, hierarhy = cv2.findContours(adaptive.copy(),cv2.RETR_TREE,cv2.CHAIN_APPROX_SIMPLE)


    cv2.drawContours(copy, contours, -1, (0, 255, 0), 1)

    cv2.imshow('contours', copy)


    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2,2))
    #thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    # kernel = np.ones((2,2),np.uint8)
    #thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    #thresh = cv2.erode(thresh, kernel) 

    thresh = cv2.erode(thresh,kernel,iterations = 1)


    cv2.imshow('dialte', thresh)


    #erode = cv2.erode(adaptive, kernel) 
    #erode = cv2.dilate(erode,kernel,iterations = 1)

    #cv2.imshow('erode', erode)

    config = (
        "--psm 7 "
        "-c tessedit_char_whitelist=0123456789.VWNEwn"
    )

    text = pytesseract.image_to_string(thresh, config=config)

    print(text)
    # print(repr(text))

    # blur = cv2.GaussianBlur(gray, (5, 5), 0)
    # edges = cv2.Canny(gray, 50, 150)
    # cv2.imwrite('long_rect.png', long_rect)

    # cv2.imshow('frame', gray)

    # the 'q' button is set as the
    # quitting button you may use any
    # desired button of your choice
    # lines = cv2.HoughLines(gray, 1, np.pi/180, threshold=400)

    # if lines is not None:
    #     for line in lines:
    #         rho, theta = line[0]

    #         a = np.cos(theta)
    #         b = np.sin(theta)

    #         x0 = a * rho
    #         y0 = b * rho

    #         # Two far points on the line
    #         x1 = int(x0 + 1000 * (-b))
    #         y1 = int(y0 + 1000 * (a))

    #         x2 = int(x0 - 1000 * (-b))
    #         y2 = int(y0 - 1000 * (a))

            # cv2.line(img, (x1, y1), (x2, y2), (0, 0, 255), 2)

# cv2.imshow('frame', img)

# the 'q' button is set as the
# quitting button you may use any
# desired button of your choice


parse_block(long_rect)
parse_block(lat_rect)

cv2.waitKey(0)
# & 0xFF == ord('q')
# Destroy all the windows
cv2.destroyAllWindows() 


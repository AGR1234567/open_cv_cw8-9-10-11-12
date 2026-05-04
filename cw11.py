import cv2
import os

vid=cv2.VideoCapture('C:/Users/shuvo/OneDrive/Documents/Aurin - Home/Python classes/practice/Open CV/videos/cars2.mp4')
platexml=cv2.CascadeClassifier('C:/Users/shuvo/OneDrive/Documents/Aurin - Home/Python classes/practice/Open CV/license_plate.xml')

while True:
    boolvalue,img=vid.read()
    print(boolvalue)
    img_gray=cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    plate=platexml.detectMultiScale(img_gray,1.2,1)
    for x,y,w,h in plate:
        cv2.rectangle(img,(x,y),((x+w),(y+h)),(255,0,0),3)
        cv2.imshow('Image', img)
        key=cv2.waitKey(10)
        if key==27:
            break
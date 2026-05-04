import cv2
import os

catxml=cv2.CascadeClassifier(r'C:\Users\shuvo\OneDrive\Documents\Aurin - Home\Python classes\practice\Open CV\cw\detection\xml\cars.xml')
cat1=r'C:\Users\shuvo\OneDrive\Documents\Aurin - Home\Python classes\practice\Open CV\cw\detection\images\cats\cat1.jpg'
cat2=r'C:\Users\shuvo\OneDrive\Documents\Aurin - Home\Python classes\practice\Open CV\cw\detection\images\cats\cat2.jpg'
cat3=r'C:\Users\shuvo\OneDrive\Documents\Aurin - Home\Python classes\practice\Open CV\cw\detection\images\cats\cat3.jpg'
cats=[cat1,cat2,cat3]

#for i in cats:
img=cv2.imread(cat3)
img_gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
cat=catxml.detectMultiScale(img_gray,1.2,1)
for x,y,w,h in cat:
    cv2.rectangle(img,(x,y),((x+w),(y+h)),(255,0,0),3)
    cv2.imshow('Image',img)
    cv2.waitKey(0)